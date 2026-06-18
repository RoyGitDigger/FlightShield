import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
from core.logger import log
from core.utils import haversine_distance, calculate_bearing, calculate_velocity, calculate_vertical_rate
import random


class SpoofingPattern:
    JUMP = "position_jump"
    VELOCITY_SPIKE = "velocity_spike"
    ALTITUDE_ANOMALY = "altitude_anomaly"
    TRAJECTORY_DEVIATION = "trajectory_deviation"
    GHOST_AIRCRAFT = "ghost_aircraft"
    MEANDER = "meander"
    TELEPORT = "teleport"


class SyntheticSpoofingEngine:
    def __init__(self):
        self.patterns = {
            SpoofingPattern.JUMP: self._inject_position_jump,
            SpoofingPattern.VELOCITY_SPIKE: self._inject_velocity_spike,
            SpoofingPattern.ALTITUDE_ANOMALY: self._inject_altitude_anomaly,
            SpoofingPattern.TRAJECTORY_DEVIATION: self._inject_trajectory_deviation,
            SpoofingPattern.GHOST_AIRCRAFT: self._inject_ghost_aircraft,
            SpoofingPattern.MEANDER: self._inject_meander,
            SpoofingPattern.TELEPORT: self._inject_teleport
        }
    
    def inject_spoofing(self, df: pd.DataFrame, pattern: str, 
                       intensity: float = 0.5, start_idx: Optional[int] = None,
                       end_idx: Optional[int] = None) -> Tuple[pd.DataFrame, Dict]:
        if df.empty:
            return df, {'error': 'Empty dataframe'}
        
        df_copy = df.copy()
        
        if start_idx is None:
            start_idx = len(df_copy) // 4
        if end_idx is None:
            end_idx = len(df_copy) - len(df_copy) // 4
        
        start_idx = max(0, min(start_idx, len(df_copy) - 1))
        end_idx = max(start_idx + 1, min(end_idx, len(df_copy)))
        
        if pattern in self.patterns:
            spoofed_df, metadata = self.patterns[pattern](
                df_copy, intensity, start_idx, end_idx
            )
            spoofed_df['is_spoofed'] = True
            return spoofed_df, metadata
        else:
            log.warning(f"Unknown spoofing pattern: {pattern}")
            return df_copy, {'error': f'Unknown pattern: {pattern}'}
    
    def _inject_position_jump(self, df: pd.DataFrame, intensity: float, 
                           start_idx: int, end_idx: int) -> Tuple[pd.DataFrame, Dict]:
        df_copy = df.copy()
        
        jump_idx = random.randint(start_idx, end_idx - 1)
        jump_distance = 5000 + intensity * 20000
        
        lat = df_copy.iloc[jump_idx]['latitude']
        lon = df_copy.iloc[jump_idx]['longitude']
        
        bearing = random.uniform(0, 360)
        distance = jump_distance
        
        new_lat, new_lon = self._displace_position(lat, lon, bearing, distance)
        
        df_copy.loc[jump_idx:, 'latitude'] = new_lat
        df_copy.loc[jump_idx:, 'longitude'] = new_lon
        
        metadata = {
            'pattern': SpoofingPattern.JUMP,
            'jump_index': jump_idx,
            'jump_distance_m': distance,
            'original_position': (lat, lon),
            'spoofed_position': (new_lat, new_lon)
        }
        
        return df_copy, metadata
    
    def _inject_velocity_spike(self, df: pd.DataFrame, intensity: float,
                             start_idx: int, end_idx: int) -> Tuple[pd.DataFrame, Dict]:
        df_copy = df.copy()
        
        spike_idx = random.randint(start_idx, end_idx - 1)
        spike_duration = random.randint(3, 10)
        
        normal_velocity = df_copy['velocity'].mean()
        spike_velocity = normal_velocity + intensity * 400
        
        end_spike = min(spike_idx + spike_duration, len(df_copy))
        df_copy.loc[spike_idx:end_spike, 'velocity'] = spike_velocity
        
        metadata = {
            'pattern': SpoofingPattern.VELOCITY_SPIKE,
            'spike_index': spike_idx,
            'spike_duration': spike_duration,
            'normal_velocity': normal_velocity,
            'spike_velocity': spike_velocity
        }
        
        return df_copy, metadata
    
    def _inject_altitude_anomaly(self, df: pd.DataFrame, intensity: float,
                                start_idx: int, end_idx: int) -> Tuple[pd.DataFrame, Dict]:
        df_copy = df.copy()
        
        anomaly_idx = random.randint(start_idx, end_idx - 1)
        anomaly_duration = random.randint(5, 15)
        
        current_alt = df_copy.iloc[anomaly_idx]['altitude']
        
        if random.random() > 0.5:
            new_alt = current_alt + intensity * 10000
        else:
            new_alt = max(0, current_alt - intensity * 10000)
        
        end_anomaly = min(anomaly_idx + anomaly_duration, len(df_copy))
        df_copy.loc[anomaly_idx:end_anomaly, 'altitude'] = new_alt
        
        vertical_rate = (new_alt - current_alt) / anomaly_duration
        df_copy.loc[anomaly_idx:end_anomaly, 'vertical_rate'] = vertical_rate
        
        metadata = {
            'pattern': SpoofingPattern.ALTITUDE_ANOMALY,
            'anomaly_index': anomaly_idx,
            'anomaly_duration': anomaly_duration,
            'original_altitude': current_alt,
            'anomaly_altitude': new_alt,
            'vertical_rate': vertical_rate
        }
        
        return df_copy, metadata
    
    def _inject_trajectory_deviation(self, df: pd.DataFrame, intensity: float,
                                    start_idx: int, end_idx: int) -> Tuple[pd.DataFrame, Dict]:
        df_copy = df.copy()
        
        deviation_start = random.randint(start_idx, end_idx - 20)
        deviation_duration = random.randint(10, 30)
        
        deviation_angle = random.uniform(30, 90) * intensity
        if random.random() > 0.5:
            deviation_angle *= -1
        
        for i in range(deviation_start, min(deviation_start + deviation_duration, len(df_copy))):
            lat = df_copy.iloc[i]['latitude']
            lon = df_copy.iloc[i]['longitude']
            
            step_distance = 100 + intensity * 500
            new_lat, new_lon = self._displace_position(lat, lon, deviation_angle, step_distance)
            
            df_copy.loc[i, 'latitude'] = new_lat
            df_copy.loc[i, 'longitude'] = new_lon
            
            df_copy.loc[i, 'heading'] = (df_copy.iloc[i]['heading'] + deviation_angle) % 360
        
        metadata = {
            'pattern': SpoofingPattern.TRAJECTORY_DEVIATION,
            'deviation_start': deviation_start,
            'deviation_duration': deviation_duration,
            'deviation_angle': deviation_angle
        }
        
        return df_copy, metadata
    
    def _inject_ghost_aircraft(self, df: pd.DataFrame, intensity: float,
                              start_idx: int, end_idx: int) -> Tuple[pd.DataFrame, Dict]:
        df_copy = df.copy()
        
        ghost_start = random.randint(start_idx, end_idx - 20)
        ghost_duration = random.randint(15, 40)
        
        offset_lat = random.uniform(-0.5, 0.5) * intensity
        offset_lon = random.uniform(-0.5, 0.5) * intensity
        
        ghost_data = []
        for i in range(ghost_start, min(ghost_start + ghost_duration, len(df_copy))):
            original_lat = df_copy.iloc[i]['latitude']
            original_lon = df_copy.iloc[i]['longitude']
            
            ghost_lat = original_lat + offset_lat
            ghost_lon = original_lon + offset_lon
            
            ghost_row = df_copy.iloc[i].copy()
            ghost_row['latitude'] = ghost_lat
            ghost_row['longitude'] = ghost_lon
            ghost_row['callsign'] = f"GHOST{random.randint(1000, 9999)}"
            ghost_row['icao24'] = f"{random.randint(0, 0xFFFFFF):06x}"
            
            ghost_data.append(ghost_row)
        
        ghost_df = pd.DataFrame(ghost_data)
        combined_df = pd.concat([df_copy, ghost_df], ignore_index=True)
        combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)
        
        metadata = {
            'pattern': SpoofingPattern.GHOST_AIRCRAFT,
            'ghost_start': ghost_start,
            'ghost_duration': ghost_duration,
            'ghost_count': len(ghost_data),
            'offset': (offset_lat, offset_lon)
        }
        
        return combined_df, metadata
    
    def _inject_meander(self, df: pd.DataFrame, intensity: float,
                      start_idx: int, end_idx: int) -> Tuple[pd.DataFrame, Dict]:
        df_copy = df.copy()
        
        meander_start = random.randint(start_idx, end_idx - 30)
        meander_duration = random.randint(20, 50)
        meander_amplitude = 0.1 * intensity
        meander_frequency = 0.2
        
        for i in range(meander_start, min(meander_start + meander_duration, len(df_copy))):
            lat = df_copy.iloc[i]['latitude']
            lon = df_copy.iloc[i]['longitude']
            
            offset = meander_amplitude * np.sin(meander_frequency * (i - meander_start))
            
            df_copy.loc[i, 'latitude'] = lat + offset
            df_copy.loc[i, 'longitude'] = lon + offset
            
            heading_change = meander_amplitude * 100 * np.cos(meander_frequency * (i - meander_start))
            df_copy.loc[i, 'heading'] = (df_copy.iloc[i]['heading'] + heading_change) % 360
        
        metadata = {
            'pattern': SpoofingPattern.MEANDER,
            'meander_start': meander_start,
            'meander_duration': meander_duration,
            'amplitude': meander_amplitude,
            'frequency': meander_frequency
        }
        
        return df_copy, metadata
    
    def _inject_teleport(self, df: pd.DataFrame, intensity: float,
                        start_idx: int, end_idx: int) -> Tuple[pd.DataFrame, Dict]:
        df_copy = df.copy()
        
        teleport_idx = random.randint(start_idx, end_idx - 1)
        
        lat1 = df_copy.iloc[teleport_idx]['latitude']
        lon1 = df_copy.iloc[teleport_idx]['longitude']
        
        teleport_distance = 50000 + intensity * 200000
        bearing = random.uniform(0, 360)
        
        lat2, lon2 = self._displace_position(lat1, lon1, bearing, teleport_distance)
        
        df_copy.loc[teleport_idx, 'latitude'] = lat2
        df_copy.loc[teleport_idx, 'longitude'] = lon2
        
        if teleport_idx + 1 < len(df_copy):
            df_copy.loc[teleport_idx + 1, 'latitude'] = lat1
            df_copy.loc[teleport_idx + 1, 'longitude'] = lon1
        
        metadata = {
            'pattern': SpoofingPattern.TELEPORT,
            'teleport_index': teleport_idx,
            'teleport_distance_m': teleport_distance,
            'position_before': (lat1, lon1),
            'position_after': (lat2, lon2)
        }
        
        return df_copy, metadata
    
    def _displace_position(self, lat: float, lon: float, bearing: float, distance: float) -> Tuple[float, float]:
        R = 6371000
        
        lat_rad = np.radians(lat)
        lon_rad = np.radians(lon)
        bearing_rad = np.radians(bearing)
        
        lat2_rad = np.arcsin(np.sin(lat_rad) * np.cos(distance / R) +
                            np.cos(lat_rad) * np.sin(distance / R) * np.cos(bearing_rad))
        
        lon2_rad = lon_rad + np.arctan2(np.sin(bearing_rad) * np.sin(distance / R) * np.cos(lat_rad),
                                       np.cos(distance / R) - np.sin(lat_rad) * np.sin(lat2_rad))
        
        return np.degrees(lat2_rad), np.degrees(lon2_rad)
    
    def generate_training_dataset(self, df: pd.DataFrame, 
                                 num_samples: int = 100,
                                 patterns: Optional[List[str]] = None) -> pd.DataFrame:
        if patterns is None:
            patterns = list(self.patterns.keys())
        
        spoofed_samples = []
        
        for _ in range(num_samples):
            pattern = random.choice(patterns)
            intensity = random.uniform(0.3, 1.0)
            
            spoofed_df, metadata = self.inject_spoofing(df, pattern, intensity)
            
            if 'error' not in metadata:
                spoofed_df['spoofing_pattern'] = pattern
                spoofed_df['spoofing_intensity'] = intensity
                spoofed_samples.append(spoofed_df)
        
        if spoofed_samples:
            combined = pd.concat(spoofed_samples, ignore_index=True)
            return combined
        else:
            return df


class PhysicsViolationDetector:
    def __init__(self):
        self.max_velocity = 340
        self.max_climb_rate = 50
        self.max_descent_rate = -50
        self.max_acceleration = 20
        self.max_turn_rate = 30
    
    def detect_violations(self, df: pd.DataFrame) -> pd.DataFrame:
        df_copy = df.copy()
        df_copy['velocity_violation'] = False
        df_copy['climb_rate_violation'] = False
        df_copy['acceleration_violation'] = False
        df_copy['turn_rate_violation'] = False
        df_copy['position_jump_violation'] = False
        
        if len(df_copy) < 2:
            return df_copy
        
        for i in range(1, len(df_copy)):
            time_delta = (df_copy.iloc[i]['timestamp'] - df_copy.iloc[i-1]['timestamp']).total_seconds()
            
            if time_delta <= 0:
                continue
            
            vel = df_copy.iloc[i]['velocity']
            if vel and vel > self.max_velocity:
                df_copy.loc[i, 'velocity_violation'] = True
            
            v_rate = df_copy.iloc[i]['vertical_rate']
            if v_rate:
                if v_rate > self.max_climb_rate or v_rate < self.max_descent_rate:
                    df_copy.loc[i, 'climb_rate_violation'] = True
            
            prev_vel = df_copy.iloc[i-1]['velocity']
            if prev_vel and vel:
                acceleration = abs(vel - prev_vel) / time_delta
                if acceleration > self.max_acceleration:
                    df_copy.loc[i, 'acceleration_violation'] = True
            
            heading = df_copy.iloc[i]['heading']
            prev_heading = df_copy.iloc[i-1]['heading']
            if heading is not None and prev_heading is not None:
                turn_rate = abs(heading - prev_heading) / time_delta
                if turn_rate > self.max_turn_rate:
                    df_copy.loc[i, 'turn_rate_violation'] = True
            
            lat1 = df_copy.iloc[i-1]['latitude']
            lon1 = df_copy.iloc[i-1]['longitude']
            lat2 = df_copy.iloc[i]['latitude']
            lon2 = df_copy.iloc[i]['longitude']
            
            if all(pd.notna([lat1, lon1, lat2, lon2])):
                distance = haversine_distance(lat1, lon1, lat2, lon2)
                max_distance = vel * time_delta * 1.5 if vel else 1000
                
                if distance > max_distance:
                    df_copy.loc[i, 'position_jump_violation'] = True
        
        df_copy['any_violation'] = df_copy[[
            'velocity_violation', 'climb_rate_violation',
            'acceleration_violation', 'turn_rate_violation',
            'position_jump_violation'
        ]].any(axis=1)
        
        return df_copy
