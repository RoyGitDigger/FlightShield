import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from datetime import datetime
import json
import xml.etree.ElementTree as ET
from core.logger import log
from core.utils import interpolate_missing, resample_data


class FlightDataParser:
    def __init__(self):
        self.supported_formats = ['csv', 'json', 'xml', 'txt', 'log']
    
    def parse_file(self, file_path: Path) -> pd.DataFrame:
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = file_path.suffix.lower().replace('.', '')
        
        if extension == 'csv':
            return self._parse_csv(file_path)
        elif extension == 'json':
            return self._parse_json(file_path)
        elif extension == 'xml':
            return self._parse_xml(file_path)
        elif extension in ['txt', 'log']:
            return self._parse_log(file_path)
        else:
            raise ValueError(f"Unsupported file format: {extension}")
    
    def _parse_csv(self, file_path: Path) -> pd.DataFrame:
        try:
            df = pd.read_csv(file_path)
            log.info(f"Parsed CSV file: {file_path.name}")
            return df
        except Exception as e:
            log.error(f"Error parsing CSV file: {e}")
            raise
    
    def _parse_json(self, file_path: Path) -> pd.DataFrame:
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                df = pd.json_normalize(data)
            else:
                raise ValueError("Invalid JSON structure")
            
            log.info(f"Parsed JSON file: {file_path.name}")
            return df
        except Exception as e:
            log.error(f"Error parsing JSON file: {e}")
            raise
    
    def _parse_xml(self, file_path: Path) -> pd.DataFrame:
        try:
            tree = ET.parse(file_path)
            root = tree.getroot()
            
            data = []
            for child in root:
                row = {}
                for elem in child:
                    row[elem.tag] = elem.text
                data.append(row)
            
            df = pd.DataFrame(data)
            log.info(f"Parsed XML file: {file_path.name}")
            return df
        except Exception as e:
            log.error(f"Error parsing XML file: {e}")
            raise
    
    def _parse_log(self, file_path: Path) -> pd.DataFrame:
        try:
            with open(file_path, 'r') as f:
                lines = f.readlines()
            
            data = []
            for line in lines:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                parts = line.split()
                if len(parts) >= 6:
                    data.append({
                        'timestamp': parts[0],
                        'latitude': float(parts[1]),
                        'longitude': float(parts[2]),
                        'altitude': float(parts[3]),
                        'velocity': float(parts[4]),
                        'heading': float(parts[5])
                    })
            
            df = pd.DataFrame(data)
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            log.info(f"Parsed log file: {file_path.name}")
            return df
        except Exception as e:
            log.error(f"Error parsing log file: {e}")
            raise


class FlightGearParser:
    def __init__(self):
        self.telemetry_fields = {
            'timestamp': 0,
            'latitude': 1,
            'longitude': 2,
            'altitude': 3,
            'pitch': 4,
            'roll': 5,
            'yaw': 6,
            'airspeed': 7,
            'throttle': 8,
            'engine_rpm': 9,
            'fuel_flow': 10
        }
    
    def parse_flightgear_log(self, file_path: Path) -> pd.DataFrame:
        try:
            with open(file_path, 'r') as f:
                lines = f.readlines()
            
            data = []
            for line in lines:
                if line.startswith('#') or not line.strip():
                    continue
                
                parts = line.strip().split(',')
                if len(parts) >= 11:
                    try:
                        row = {
                            'timestamp': datetime.fromisoformat(parts[0]),
                            'latitude': float(parts[1]),
                            'longitude': float(parts[2]),
                            'altitude': float(parts[3]),
                            'pitch': float(parts[4]),
                            'roll': float(parts[5]),
                            'yaw': float(parts[6]),
                            'airspeed': float(parts[7]),
                            'throttle': float(parts[8]),
                            'engine_rpm': float(parts[9]),
                            'fuel_flow': float(parts[10])
                        }
                        data.append(row)
                    except (ValueError, IndexError):
                        continue
            
            df = pd.DataFrame(data)
            log.info(f"Parsed FlightGear log: {file_path.name}")
            return df
        except Exception as e:
            log.error(f"Error parsing FlightGear log: {e}")
            raise


class DataCleaner:
    def __init__(self):
        pass
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df_clean = df.copy()
        
        df_clean = self._remove_duplicates(df_clean)
        df_clean = self._handle_missing_values(df_clean)
        df_clean = self._remove_outliers(df_clean)
        df_clean = self._standardize_timestamps(df_clean)
        df_clean = self._validate_ranges(df_clean)
        
        return df_clean
    
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        initial_count = len(df)
        df_clean = df.drop_duplicates()
        removed = initial_count - len(df_clean)
        
        if removed > 0:
            log.info(f"Removed {removed} duplicate records")
        
        return df_clean
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df_clean = interpolate_missing(df, list(numeric_cols))
        
        return df_clean
    
    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col in ['latitude', 'longitude']:
                continue
            
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            
            outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            
            if outliers > 0:
                log.info(f"Found {outliers} outliers in {col}")
                df[col] = df[col].clip(lower_bound, upper_bound)
        
        return df
    
    def _standardize_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp')
            df = df.reset_index(drop=True)
        
        return df
    
    def _validate_ranges(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'latitude' in df.columns:
            df['latitude'] = df['latitude'].clip(-90, 90)
        
        if 'longitude' in df.columns:
            df['longitude'] = df['longitude'].clip(-180, 180)
        
        if 'altitude' in df.columns:
            df['altitude'] = df['altitude'].clip(lower=0)
        
        if 'pitch' in df.columns:
            df['pitch'] = df['pitch'].clip(-90, 90)
        
        if 'roll' in df.columns:
            df['roll'] = df['roll'].clip(-180, 180)
        
        if 'yaw' in df.columns:
            df['yaw'] = df['yaw'] % 360
        
        if 'velocity' in df.columns:
            df['velocity'] = df['velocity'].clip(lower=0)
        
        return df


class SensorSynchronizer:
    def __init__(self):
        pass
    
    def synchronize_streams(self, df: pd.DataFrame, target_freq: str = '1S') -> pd.DataFrame:
        if 'timestamp' not in df.columns:
            return df
        
        df_sync = df.copy()
        df_sync = df_sync.set_index('timestamp')
        df_sync = df_sync.resample(target_freq).mean()
        df_sync = df_sync.interpolate()
        df_sync = df_sync.reset_index()
        
        return df_sync
    
    def detect_sensor_dropouts(self, df: pd.DataFrame, threshold: float = 5.0) -> Dict:
        if 'timestamp' not in df.columns:
            return {'dropouts': []}
        
        time_diffs = df['timestamp'].diff().dt.total_seconds()
        dropout_indices = time_diffs[time_diffs > threshold].index.tolist()
        
        dropouts = []
        for idx in dropout_indices:
            dropouts.append({
                'index': idx,
                'timestamp': df.iloc[idx]['timestamp'],
                'gap_duration': time_diffs[idx]
            })
        
        return {
            'total_dropouts': len(dropouts),
            'dropouts': dropouts
        }
    
    def align_sensors(self, df: pd.DataFrame, reference_sensor: str = 'timestamp') -> pd.DataFrame:
        if reference_sensor not in df.columns:
            return df
        
        df_aligned = df.copy()
        df_aligned = df_aligned.sort_values(reference_sensor)
        df_aligned = df_aligned.reset_index(drop=True)
        
        return df_aligned


class DataPipeline:
    def __init__(self):
        self.parser = FlightDataParser()
        self.flightgear_parser = FlightGearParser()
        self.cleaner = DataCleaner()
        self.synchronizer = SensorSynchronizer()
    
    def process_file(self, file_path: Path, file_type: str = 'auto') -> pd.DataFrame:
        file_path = Path(file_path)
        
        if file_type == 'auto':
            if 'flightgear' in file_path.name.lower():
                file_type = 'flightgear'
            else:
                file_type = file_path.suffix.lower().replace('.', '')
        
        if file_type == 'flightgear':
            df = self.flightgear_parser.parse_flightgear_log(file_path)
        else:
            df = self.parser.parse_file(file_path)
        
        df = self.cleaner.clean_data(df)
        df = self.synchronizer.synchronize_streams(df)
        
        dropout_info = self.synchronizer.detect_sensor_dropouts(df)
        if dropout_info['total_dropouts'] > 0:
            log.warning(f"Detected {dropout_info['total_dropouts']} sensor dropouts")
        
        return df
    
    def process_multiple_files(self, file_paths: List[Path]) -> pd.DataFrame:
        dataframes = []
        
        for file_path in file_paths:
            try:
                df = self.process_file(file_path)
                df['source_file'] = file_path.name
                dataframes.append(df)
            except Exception as e:
                log.error(f"Error processing {file_path}: {e}")
                continue
        
        if dataframes:
            combined = pd.concat(dataframes, ignore_index=True)
            combined = combined.sort_values('timestamp')
            combined = combined.reset_index(drop=True)
            return combined
        else:
            return pd.DataFrame()
    
    def generate_sample_data(self, duration_minutes: int = 60) -> pd.DataFrame:
        timestamps = pd.date_range(
            start=datetime.now(),
            periods=duration_minutes * 60,
            freq='1S'
        )
        
        n_points = len(timestamps)
        
        lat = 40.0 + np.cumsum(np.random.normal(0, 0.0001, n_points))
        lon = -100.0 + np.cumsum(np.random.normal(0, 0.0001, n_points))
        alt = 10000 + np.cumsum(np.random.normal(0, 10, n_points))
        vel = 250 + np.random.normal(0, 5, n_points)
        heading = np.cumsum(np.random.normal(0, 0.1, n_points)) % 360
        pitch = np.random.normal(0, 2, n_points)
        roll = np.random.normal(0, 3, n_points)
        yaw = np.random.normal(0, 5, n_points)
        airspeed = vel + np.random.normal(0, 2, n_points)
        throttle = np.random.uniform(0.5, 0.9, n_points)
        engine_rpm = 2000 + np.random.normal(0, 50, n_points)
        fuel_flow = 500 + np.random.normal(0, 20, n_points)
        
        df = pd.DataFrame({
            'timestamp': timestamps,
            'latitude': lat,
            'longitude': lon,
            'altitude': alt,
            'velocity': vel,
            'heading': heading,
            'pitch': pitch,
            'roll': roll,
            'yaw': yaw,
            'airspeed': airspeed,
            'throttle': throttle,
            'engine_rpm': engine_rpm,
            'fuel_flow': fuel_flow
        })
        
        df = self.cleaner.clean_data(df)
        
        log.info(f"Generated sample data with {len(df)} points")
        return df
