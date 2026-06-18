import asyncio
import websockets
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable
from collections import deque
import threading
import time

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.flightshield.data_collector import OpenSkyCollector, FlightDataProcessor
from src.flightshield.features import FeatureEngineer
from src.flightshield.models import SpoofingDetector
from src.flightshield.spoofing_engine import PhysicsViolationDetector
from core.logger import log
from core.database import SessionLocal, FlightRecord, AnomalyRecord


class RealTimeDataStream:
    def __init__(self, max_size: int = 1000):
        self.data_queue = deque(maxlen=max_size)
        self.subscribers = []
        self.lock = threading.Lock()
        self.running = False
    
    def add_data(self, data: Dict):
        with self.lock:
            self.data_queue.append(data)
            self._notify_subscribers(data)
    
    def get_recent_data(self, n: int = 100) -> List[Dict]:
        with self.lock:
            return list(self.data_queue)[-n:]
    
    def subscribe(self, callback: Callable):
        self.subscribers.append(callback)
    
    def _notify_subscribers(self, data: Dict):
        for callback in self.subscribers:
            try:
                callback(data)
            except Exception as e:
                log.error(f"Error in subscriber callback: {e}")
    
    def start(self):
        self.running = True
    
    def stop(self):
        self.running = False


class AnomalyAlertSystem:
    def __init__(self):
        self.alert_rules = {
            'position_jump': {'threshold': 5000, 'severity': 'high'},
            'velocity_spike': {'threshold': 400, 'severity': 'medium'},
            'altitude_anomaly': {'threshold': 10000, 'severity': 'high'},
            'rapid_descent': {'threshold': -30, 'severity': 'critical'},
            'engine_failure': {'threshold': 0, 'severity': 'critical'}
        }
        self.alert_history = deque(maxlen=1000)
        self.alert_callbacks = []
    
    def check_anomaly(self, data: Dict) -> Optional[Dict]:
        alerts = []
        
        if 'velocity' in data and data['velocity'] > self.alert_rules['velocity_spike']['threshold']:
            alerts.append({
                'type': 'velocity_spike',
                'severity': self.alert_rules['velocity_spike']['severity'],
                'value': data['velocity'],
                'threshold': self.alert_rules['velocity_spike']['threshold'],
                'timestamp': datetime.now().isoformat()
            })
        
        if 'vertical_rate' in data and data['vertical_rate'] < self.alert_rules['rapid_descent']['threshold']:
            alerts.append({
                'type': 'rapid_descent',
                'severity': self.alert_rules['rapid_descent']['severity'],
                'value': data['vertical_rate'],
                'threshold': self.alert_rules['rapid_descent']['threshold'],
                'timestamp': datetime.now().isoformat()
            })
        
        if 'engine_rpm' in data and data['engine_rpm'] < self.alert_rules['engine_failure']['threshold']:
            alerts.append({
                'type': 'engine_failure',
                'severity': self.alert_rules['engine_failure']['severity'],
                'value': data['engine_rpm'],
                'threshold': self.alert_rules['engine_failure']['threshold'],
                'timestamp': datetime.now().isoformat()
            })
        
        for alert in alerts:
            self.alert_history.append(alert)
            self._notify_alerts(alert)
        
        return alerts[0] if alerts else None
    
    def _notify_alerts(self, alert: Dict):
        for callback in self.alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                log.error(f"Error in alert callback: {e}")
    
    def subscribe_alerts(self, callback: Callable):
        self.alert_callbacks.append(callback)
    
    def get_recent_alerts(self, n: int = 50) -> List[Dict]:
        return list(self.alert_history)[-n:]
    
    def get_alert_statistics(self) -> Dict:
        if not self.alert_history:
            return {}
        
        severity_counts = {}
        type_counts = {}
        
        for alert in self.alert_history:
            severity = alert['severity']
            alert_type = alert['type']
            
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
            type_counts[alert_type] = type_counts.get(alert_type, 0) + 1
        
        return {
            'total_alerts': len(self.alert_history),
            'severity_distribution': severity_counts,
            'type_distribution': type_counts
        }


class WebSocketServer:
    def __init__(self, host: str = '0.0.0.0', port: int = 8765):
        self.host = host
        self.port = port
        self.clients = set()
        self.running = False
    
    async def handle_client(self, websocket, path):
        self.clients.add(websocket)
        log.info(f"Client connected: {websocket.remote_address}")
        
        try:
            async for message in websocket:
                await self.handle_message(websocket, message)
        except websockets.exceptions.ConnectionClosed:
            log.info(f"Client disconnected: {websocket.remote_address}")
        finally:
            self.clients.remove(websocket)
    
    async def handle_message(self, websocket, message):
        try:
            data = json.loads(message)
            
            if data['type'] == 'subscribe':
                await websocket.send(json.dumps({
                    'type': 'subscription_confirmed',
                    'message': 'Subscribed to real-time updates'
                }))
            
            elif data['type'] == 'get_status':
                await websocket.send(json.dumps({
                    'type': 'status',
                    'data': {
                        'connected_clients': len(self.clients),
                        'server_time': datetime.now().isoformat()
                    }
                }))
        
        except Exception as e:
            log.error(f"Error handling message: {e}")
    
    async def broadcast(self, message: Dict):
        if self.clients:
            await asyncio.gather(
                *[client.send(json.dumps(message)) for client in self.clients],
                return_exceptions=True
            )
    
    async def start(self):
        self.running = True
        server = await websockets.serve(self.handle_client, self.host, self.port)
        log.info(f"WebSocket server started on {self.host}:{self.port}")
        
        await server.wait_closed()
    
    def stop(self):
        self.running = False


class RealTimeMonitor:
    def __init__(self, update_interval: int = 10):
        self.collector = OpenSkyCollector()
        self.processor = FlightDataProcessor()
        self.feature_engineer = FeatureEngineer()
        self.detector = SpoofingDetector()
        self.physics_detector = PhysicsViolationDetector()
        self.alert_system = AnomalyAlertSystem()
        self.data_stream = RealTimeDataStream()
        self.websocket_server = WebSocketServer()
        
        self.update_interval = update_interval
        self.running = False
        self.db = SessionLocal()
        
        self.data_stream.subscribe(self._process_stream_data)
        self.alert_system.subscribe_alerts(self._handle_alert)
    
    def _process_stream_data(self, data: Dict):
        try:
            anomaly = self.alert_system.check_anomaly(data)
            
            if anomaly:
                self._store_anomaly(data, anomaly)
                
                asyncio.run_coroutine_threadsafe(
                    self.websocket_server.broadcast({
                        'type': 'alert',
                        'data': anomaly
                    }),
                    asyncio.get_event_loop()
                )
        
        except Exception as e:
            log.error(f"Error processing stream data: {e}")
    
    def _handle_alert(self, alert: Dict):
        log.warning(f"Alert triggered: {alert['type']} - {alert['severity']}")
    
    def _store_anomaly(self, flight_data: Dict, alert: Dict):
        try:
            anomaly_record = AnomalyRecord(
                flight_id=None,
                timestamp=datetime.now(),
                anomaly_type=alert['type'],
                severity=alert['severity'],
                description=f"{alert['type']} detected. Value: {alert['value']}",
                confidence=0.9
            )
            
            self.db.add(anomaly_record)
            self.db.commit()
        
        except Exception as e:
            log.error(f"Error storing anomaly: {e}")
            self.db.rollback()
    
    async def collect_and_process(self):
        while self.running:
            try:
                result = self.collector.get_states()
                
                if result['success'] and not result['data'].empty:
                    records = self.processor.process_raw_states(result['data'])
                    self.processor.save_records(records)
                    
                    for _, row in result['data'].iterrows():
                        data_point = {
                            'icao24': row['icao24'],
                            'callsign': row['callsign'],
                            'timestamp': datetime.now().isoformat(),
                            'latitude': row['latitude'],
                            'longitude': row['longitude'],
                            'altitude': row['baro_altitude'],
                            'velocity': row['velocity'],
                            'heading': row['true_track'],
                            'vertical_rate': row['vertical_rate']
                        }
                        
                        self.data_stream.add_data(data_point)
                        
                        await self.websocket_server.broadcast({
                            'type': 'flight_update',
                            'data': data_point
                        })
                    
                    log.info(f"Processed {len(records)} records")
                
            except Exception as e:
                log.error(f"Error in collection loop: {e}")
            
            await asyncio.sleep(self.update_interval)
    
    async def start(self):
        self.running = True
        self.data_stream.start()
        
        log.info("Starting real-time monitor")
        
        tasks = [
            self.websocket_server.start(),
            self.collect_and_process()
        ]
        
        await asyncio.gather(*tasks)
    
    def stop(self):
        self.running = False
        self.data_stream.stop()
        self.processor.close()
        self.db.close()
        
        log.info("Real-time monitor stopped")
    
    def get_monitoring_status(self) -> Dict:
        return {
            'running': self.running,
            'update_interval': self.update_interval,
            'data_queue_size': len(self.data_stream.data_queue),
            'alert_history_size': len(self.alert_system.alert_history),
            'websocket_clients': len(self.websocket_server.clients),
            'alert_statistics': self.alert_system.get_alert_statistics()
        }


class MonitoringDashboard:
    def __init__(self, monitor: RealTimeMonitor):
        self.monitor = monitor
        self.metrics_history = deque(maxlen=100)
    
    def update_metrics(self):
        status = self.monitor.get_monitoring_status()
        
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'active_flights': status['data_queue_size'],
            'total_alerts': status['alert_statistics'].get('total_alerts', 0),
            'connected_clients': status['websocket_clients']
        }
        
        self.metrics_history.append(metrics)
        
        return metrics
    
    def get_metrics_trend(self, metric: str = 'active_flights') -> List[float]:
        return [m.get(metric, 0) for m in self.metrics_history]
    
    def generate_status_report(self) -> Dict:
        status = self.monitor.get_monitoring_status()
        recent_alerts = self.monitor.alert_system.get_recent_alerts(10)
        
        return {
            'status': status,
            'recent_alerts': recent_alerts,
            'metrics_trend': {
                'active_flights': self.get_metrics_trend('active_flights'),
                'total_alerts': self.get_metrics_trend('total_alerts')
            }
        }
