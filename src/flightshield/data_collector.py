import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from core.logger import log
from core.database import FlightRecord, SessionLocal, compute_hash
from config.settings import settings


class OpenSkyCollector:
    def __init__(self):
        self.base_url = settings.OPENSKY_API_URL
        self.username = settings.OPENSKY_USERNAME
        self.password = settings.OPENSKY_PASSWORD
        self.session = requests.Session()
        
        if self.username and self.password:
            self.session.auth = (self.username, self.password)
    
    def get_states(self, time: Optional[int] = None, bbox: Optional[List[float]] = None) -> Dict:
        endpoint = f"{self.base_url}/states/all"
        
        params = {}
        if time is not None:
            params['time'] = time
        if bbox is not None:
            params[' lamin, lomin, lamax, lomax'] = ','.join(map(str, bbox))
        
        try:
            response = self.session.get(endpoint, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if data['states']:
                columns = [
                    'icao24', 'callsign', 'origin_country', 'time_position', 
                    'last_contact', 'longitude', 'latitude', 'baro_altitude',
                    'on_ground', 'velocity', 'true_track', 'vertical_rate',
                    'sensors', 'geo_altitude', 'squawk', 'spi', 'position_source'
                ]
                
                df = pd.DataFrame(data['states'], columns=columns)
                return {
                    'success': True,
                    'data': df,
                    'time': data['time']
                }
            else:
                return {
                    'success': True,
                    'data': pd.DataFrame(),
                    'time': data['time']
                }
                
        except requests.exceptions.RequestException as e:
            log.error(f"Failed to fetch states from OpenSky: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_flights_in_area(self, lamin: float, lomin: float, lamax: float, lomax: float, 
                           time: Optional[int] = None) -> Dict:
        bbox = [lamin, lomin, lamax, lomax]
        return self.get_states(time=time, bbox=bbox)
    
    def get_arrivals(self, airport: str, begin: int, end: int) -> Dict:
        endpoint = f"{self.base_url}/flights/arrival"
        
        params = {
            'airport': airport,
            'begin': begin,
            'end': end
        }
        
        try:
            response = self.session.get(endpoint, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            return {
                'success': True,
                'data': data
            }
            
        except requests.exceptions.RequestException as e:
            log.error(f"Failed to fetch arrivals: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_departures(self, airport: str, begin: int, end: int) -> Dict:
        endpoint = f"{self.base_url}/flights/departure"
        
        params = {
            'airport': airport,
            'begin': begin,
            'end': end
        }
        
        try:
            response = self.session.get(endpoint, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            return {
                'success': True,
                'data': data
            }
            
        except requests.exceptions.RequestException as e:
            log.error(f"Failed to fetch departures: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_flight_track(self, icao24: str, time: int) -> Dict:
        endpoint = f"{self.base_url}/tracks/{icao24}"
        
        params = {'time': time}
        
        try:
            response = self.session.get(endpoint, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if 'path' in data:
                columns = [
                    'timestamp', 'latitude', 'longitude', 'altitude', 
                    'true_track', 'on_ground'
                ]
                df = pd.DataFrame(data['path'], columns=columns)
                
                return {
                    'success': True,
                    'data': df,
                    'icao24': icao24
                }
            else:
                return {
                    'success': False,
                    'error': 'No track data available'
                }
                
        except requests.exceptions.RequestException as e:
            log.error(f"Failed to fetch flight track: {e}")
            return {
                'success': False,
                'error': str(e)
            }


class FlightDataProcessor:
    def __init__(self):
        self.db = SessionLocal()
    
    def process_raw_states(self, df: pd.DataFrame) -> List[FlightRecord]:
        records = []
        
        for _, row in df.iterrows():
            try:
                timestamp = datetime.fromtimestamp(row['time_position']) if pd.notna(row['time_position']) else datetime.utcnow()
                
                record_data = {
                    'icao24': row['icao24'],
                    'callsign': row['callsign'] if pd.notna(row['callsign']) else None,
                    'timestamp': timestamp,
                    'latitude': row['latitude'] if pd.notna(row['latitude']) else None,
                    'longitude': row['longitude'] if pd.notna(row['longitude']) else None,
                    'altitude': row['baro_altitude'] if pd.notna(row['baro_altitude']) else None,
                    'velocity': row['velocity'] if pd.notna(row['velocity']) else None,
                    'heading': row['true_track'] if pd.notna(row['true_track']) else None,
                    'vertical_rate': row['vertical_rate'] if pd.notna(row['vertical_rate']) else None,
                    'on_ground': bool(row['on_ground'])
                }
                
                existing = self.db.query(FlightRecord).filter(
                    FlightRecord.icao24 == record_data['icao24'],
                    FlightRecord.timestamp == record_data['timestamp']
                ).first()
                
                if not existing:
                    last_record = self.db.query(FlightRecord).filter(
                        FlightRecord.icao24 == record_data['icao24']
                    ).order_by(FlightRecord.timestamp.desc()).first()
                    
                    previous_hash = last_record.data_hash if last_record else None
                    data_hash = compute_hash(record_data, previous_hash)
                    
                    flight_record = FlightRecord(
                        **record_data,
                        data_hash=data_hash,
                        previous_hash=previous_hash
                    )
                    
                    records.append(flight_record)
                    
            except Exception as e:
                log.error(f"Error processing row: {e}")
                continue
        
        return records
    
    def save_records(self, records: List[FlightRecord]) -> int:
        try:
            self.db.add_all(records)
            self.db.commit()
            log.info(f"Saved {len(records)} flight records")
            return len(records)
        except Exception as e:
            self.db.rollback()
            log.error(f"Failed to save records: {e}")
            return 0
    
    def get_flight_trajectory(self, icao24: str, start_time: datetime, 
                            end_time: datetime) -> pd.DataFrame:
        records = self.db.query(FlightRecord).filter(
            FlightRecord.icao24 == icao24,
            FlightRecord.timestamp >= start_time,
            FlightRecord.timestamp <= end_time
        ).order_by(FlightRecord.timestamp).all()
        
        if not records:
            return pd.DataFrame()
        
        data = []
        for record in records:
            data.append({
                'timestamp': record.timestamp,
                'latitude': record.latitude,
                'longitude': record.longitude,
                'altitude': record.altitude,
                'velocity': record.velocity,
                'heading': record.heading,
                'vertical_rate': record.vertical_rate,
                'on_ground': record.on_ground
            })
        
        return pd.DataFrame(data)
    
    def close(self):
        self.db.close()


class RealTimeMonitor:
    def __init__(self, update_interval: int = 10):
        self.collector = OpenSkyCollector()
        self.processor = FlightDataProcessor()
        self.update_interval = update_interval
        self.running = False
    
    def start_monitoring(self, bbox: Optional[List[float]] = None):
        self.running = True
        log.info("Starting real-time monitoring")
        
        while self.running:
            try:
                result = self.collector.get_states(bbox=bbox)
                
                if result['success'] and not result['data'].empty:
                    records = self.processor.process_raw_states(result['data'])
                    self.processor.save_records(records)
                    
                    log.info(f"Processed {len(records)} records")
                
            except Exception as e:
                log.error(f"Error in monitoring loop: {e}")
            
            import time
            time.sleep(self.update_interval)
    
    def stop_monitoring(self):
        self.running = False
        log.info("Stopping real-time monitoring")
        self.processor.close()
