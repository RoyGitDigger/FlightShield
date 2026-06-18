import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
from datetime import datetime, timedelta
from pyproj import Geod
import math


geod = Geod(ellps='WGS84')


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    r = 6371000
    return r * c


def calculate_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    bearing = math.atan2(x, y)
    bearing = math.degrees(bearing)
    bearing = (bearing + 360) % 360
    return bearing


def calculate_velocity(lat1: float, lon1: float, lat2: float, lon2: float, time_delta: float) -> float:
    distance = haversine_distance(lat1, lon1, lat2, lon2)
    if time_delta > 0:
        return distance / time_delta
    return 0.0


def calculate_vertical_rate(alt1: float, alt2: float, time_delta: float) -> float:
    if time_delta > 0:
        return (alt2 - alt1) / time_delta
    return 0.0


def calculate_turn_rate(heading1: float, heading2: float, time_delta: float) -> float:
    if time_delta > 0:
        diff = heading2 - heading1
        if diff > 180:
            diff -= 360
        elif diff < -180:
            diff += 360
        return diff / time_delta
    return 0.0


def calculate_acceleration(vel1: float, vel2: float, time_delta: float) -> float:
    if time_delta > 0:
        return (vel2 - vel1) / time_delta
    return 0.0


def smooth_data(data: np.ndarray, window_size: int = 5) -> np.ndarray:
    if len(data) < window_size:
        return data
    return np.convolve(data, np.ones(window_size)/window_size, mode='same')


def detect_outliers(data: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    mean = np.mean(data)
    std = np.std(data)
    z_scores = np.abs((data - mean) / std)
    return z_scores > threshold


def interpolate_missing(df: pd.DataFrame, columns: List[str], method: str = 'linear') -> pd.DataFrame:
    df_copy = df.copy()
    for col in columns:
        if col in df_copy.columns:
            df_copy[col] = df_copy[col].interpolate(method=method)
    return df_copy


def resample_data(df: pd.DataFrame, freq: str = '1S') -> pd.DataFrame:
    if 'timestamp' in df.columns:
        df_copy = df.copy()
        df_copy = df_copy.set_index('timestamp')
        df_copy = df_copy.resample(freq).mean()
        df_copy = df_copy.interpolate()
        df_copy = df_copy.reset_index()
        return df_copy
    return df


def calculate_flight_phases(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    altitude = df['altitude'].values
    velocity = df['velocity'].values
    vertical_rate = df['vertical_rate'].values
    
    phases = []
    
    for i in range(len(df)):
        alt = altitude[i]
        vel = velocity[i]
        v_rate = vertical_rate[i]
        
        if alt < 100 and vel < 50:
            phase = 'GROUND'
        elif alt < 1000 and v_rate > 5:
            phase = 'TAKEOFF'
        elif alt < 1000 and v_rate < -5:
            phase = 'LANDING'
        elif alt >= 1000 and abs(v_rate) < 2:
            phase = 'CRUISE'
        elif alt >= 1000 and v_rate > 2:
            phase = 'CLIMB'
        elif alt >= 1000 and v_rate < -2:
            phase = 'DESCENT'
        else:
            phase = 'UNKNOWN'
        
        phases.append(phase)
    
    df['phase'] = phases
    return df


def validate_trajectory(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    errors = []
    
    if 'altitude' in df.columns:
        if (df['altitude'] < 0).any():
            errors.append("Negative altitude detected")
        if (df['altitude'] > 60000).any():
            errors.append("Altitude exceeds maximum flight ceiling")
    
    if 'velocity' in df.columns:
        if (df['velocity'] < 0).any():
            errors.append("Negative velocity detected")
        if (df['velocity'] > 1000).any():
            errors.append("Velocity exceeds maximum aircraft speed")
    
    if 'vertical_rate' in df.columns:
        if abs(df['vertical_rate']).max() > 100:
            errors.append("Vertical rate exceeds physical limits")
    
    if len(df) > 1:
        for i in range(1, len(df)):
            time_delta = (df.iloc[i]['timestamp'] - df.iloc[i-1]['timestamp']).total_seconds()
            if time_delta <= 0:
                errors.append(f"Non-positive time delta at index {i}")
                continue
            
            dist = haversine_distance(
                df.iloc[i-1]['latitude'], df.iloc[i-1]['longitude'],
                df.iloc[i]['latitude'], df.iloc[i]['longitude']
            )
            vel = dist / time_delta
            
            if vel > 1000:
                errors.append(f"Impossibly high velocity at index {i}: {vel} m/s")
    
    return len(errors) == 0, errors
