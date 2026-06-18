import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from scipy import signal
from scipy.stats import skew, kurtosis
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from core.logger import log
from core.utils import (
    haversine_distance, calculate_bearing, calculate_velocity,
    calculate_vertical_rate, calculate_turn_rate, calculate_acceleration,
    smooth_data, calculate_flight_phases
)


class FeatureEngineer:
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = []
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        
        df_copy = df.copy()
        
        df_copy = self._add_temporal_features(df_copy)
        df_copy = self._add_kinematic_features(df_copy)
        df_copy = self._add_statistical_features(df_copy)
        df_copy = self._add_physics_features(df_copy)
        df_copy = self._add_trajectory_features(df_copy)
        df_copy = self._add_frequency_features(df_copy)
        df_copy = self._add_consistency_features(df_copy)
        
        self.feature_names = [col for col in df_copy.columns 
                             if col not in df.columns and col != 'timestamp']
        
        return df_copy
    
    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        if 'timestamp' in df.columns:
            df['time_since_start'] = (df['timestamp'] - df['timestamp'].min()).dt.total_seconds()
        
        return df
    
    def _add_kinematic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df) < 2:
            return df
        
        velocities = []
        vertical_rates = []
        turn_rates = []
        accelerations = []
        
        for i in range(1, len(df)):
            time_delta = (df.iloc[i]['timestamp'] - df.iloc[i-1]['timestamp']).total_seconds()
            
            if time_delta > 0:
                lat1, lon1 = df.iloc[i-1]['latitude'], df.iloc[i-1]['longitude']
                lat2, lon2 = df.iloc[i]['latitude'], df.iloc[i]['longitude']
                
                vel = calculate_velocity(lat1, lon1, lat2, lon2, time_delta)
                velocities.append(vel)
                
                alt1 = df.iloc[i-1]['altitude'] if pd.notna(df.iloc[i-1]['altitude']) else 0
                alt2 = df.iloc[i]['altitude'] if pd.notna(df.iloc[i]['altitude']) else 0
                v_rate = calculate_vertical_rate(alt1, alt2, time_delta)
                vertical_rates.append(v_rate)
                
                heading1 = df.iloc[i-1]['heading'] if pd.notna(df.iloc[i-1]['heading']) else 0
                heading2 = df.iloc[i]['heading'] if pd.notna(df.iloc[i]['heading']) else 0
                t_rate = calculate_turn_rate(heading1, heading2, time_delta)
                turn_rates.append(t_rate)
                
                vel1 = df.iloc[i-1]['velocity'] if pd.notna(df.iloc[i-1]['velocity']) else 0
                vel2 = df.iloc[i]['velocity'] if pd.notna(df.iloc[i]['velocity']) else 0
                acc = calculate_acceleration(vel1, vel2, time_delta)
                accelerations.append(acc)
            else:
                velocities.append(0)
                vertical_rates.append(0)
                turn_rates.append(0)
                accelerations.append(0)
        
        df['velocity_calc'] = [0] + velocities
        df['vertical_rate_calc'] = [0] + vertical_rates
        df['turn_rate'] = [0] + turn_rates
        df['acceleration'] = [0] + accelerations
        
        df['velocity_smooth'] = smooth_data(df['velocity_calc'].values, window_size=5)
        df['vertical_rate_smooth'] = smooth_data(df['vertical_rate_calc'].values, window_size=5)
        
        return df
    
    def _add_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        window_sizes = [5, 10, 20]
        
        for window in window_sizes:
            if 'velocity' in df.columns:
                df[f'velocity_mean_{window}'] = df['velocity'].rolling(window=window, min_periods=1).mean()
                df[f'velocity_std_{window}'] = df['velocity'].rolling(window=window, min_periods=1).std()
                df[f'velocity_max_{window}'] = df['velocity'].rolling(window=window, min_periods=1).max()
                df[f'velocity_min_{window}'] = df['velocity'].rolling(window=window, min_periods=1).min()
            
            if 'altitude' in df.columns:
                df[f'altitude_mean_{window}'] = df['altitude'].rolling(window=window, min_periods=1).mean()
                df[f'altitude_std_{window}'] = df['altitude'].rolling(window=window, min_periods=1).std()
                df[f'altitude_change_{window}'] = df['altitude'].rolling(window=window, min_periods=1).apply(
                    lambda x: x.iloc[-1] - x.iloc[0] if len(x) > 1 else 0
                )
            
            if 'vertical_rate' in df.columns:
                df[f'vertical_rate_mean_{window}'] = df['vertical_rate'].rolling(window=window, min_periods=1).mean()
                df[f'vertical_rate_std_{window}'] = df['vertical_rate'].rolling(window=window, min_periods=1).std()
        
        if 'velocity' in df.columns:
            df['velocity_skew'] = df['velocity'].rolling(window=20, min_periods=5).apply(skew)
            df['velocity_kurtosis'] = df['velocity'].rolling(window=20, min_periods=5).apply(kurtosis)
        
        return df
    
    def _add_physics_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'altitude' in df.columns and 'velocity' in df.columns:
            df['energy_height'] = df['altitude'] + (df['velocity'] ** 2) / (2 * 9.81)
            df['specific_energy'] = df['energy_height'] / 1000
        
        if 'altitude' in df.columns:
            df['altitude_rate_of_change'] = df['altitude'].diff()
            df['altitude_acceleration'] = df['altitude_rate_of_change'].diff()
        
        if 'velocity' in df.columns:
            df['velocity_rate_of_change'] = df['velocity'].diff()
            df['velocity_jerk'] = df['velocity_rate_of_change'].diff()
        
        return df
    
    def _add_trajectory_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df) < 3:
            return df
        
        curvatures = []
        headings = []
        
        for i in range(1, len(df) - 1):
            lat1, lon1 = df.iloc[i-1]['latitude'], df.iloc[i-1]['longitude']
            lat2, lon2 = df.iloc[i]['latitude'], df.iloc[i]['longitude']
            lat3, lon3 = df.iloc[i+1]['latitude'], df.iloc[i+1]['longitude']
            
            heading = calculate_bearing(lat1, lon1, lat2, lon2)
            headings.append(heading)
            
            dist1 = haversine_distance(lat1, lon1, lat2, lon2)
            dist2 = haversine_distance(lat2, lon2, lat3, lon3)
            dist3 = haversine_distance(lat1, lon1, lat3, lon3)
            
            if dist1 > 0 and dist2 > 0 and dist3 > 0:
                s = (dist1 + dist2 + dist3) / 2
                area = max(0, s * (s - dist1) * (s - dist2) * (s - dist3))
                radius = (dist1 * dist2 * dist3) / (4 * np.sqrt(area)) if area > 0 else float('inf')
                curvature = 1 / radius if radius != float('inf') else 0
                curvatures.append(curvature)
            else:
                curvatures.append(0)
        
        df['heading_calc'] = [0] + headings + [0]
        df['curvature'] = [0, 0] + curvatures
        
        df['heading_change'] = df['heading_calc'].diff().abs()
        df['heading_change'] = df['heading_change'].apply(lambda x: min(x, 360 - x))
        
        return df
    
    def _add_frequency_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df) < 10:
            return df
        
        for col in ['velocity', 'altitude', 'vertical_rate']:
            if col in df.columns:
                values = df[col].fillna(0).values
                
                freqs, psd = signal.welch(values, fs=1.0, nperseg=min(len(values), 32))
                
                dominant_freq = freqs[np.argmax(psd)] if len(psd) > 0 else 0
                spectral_centroid = np.sum(freqs * psd) / np.sum(psd) if np.sum(psd) > 0 else 0
                spectral_energy = np.sum(psd)
                
                df[f'{col}_dominant_freq'] = dominant_freq
                df[f'{col}_spectral_centroid'] = spectral_centroid
                df[f'{col}_spectral_energy'] = spectral_energy
        
        return df
    
    def _add_consistency_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'altitude' in df.columns and 'velocity' in df.columns:
            df['altitude_velocity_consistency'] = df.apply(
                lambda row: 1 if (row['altitude'] < 1000 and row['velocity'] < 100) or
                              (row['altitude'] >= 1000 and row['velocity'] >= 100) else 0,
                axis=1
            )
        
        if 'vertical_rate' in df.columns and 'altitude' in df.columns:
            df['climb_descent_consistency'] = df.apply(
                lambda row: 1 if (row['vertical_rate'] > 5 and row['altitude'] < 10000) or
                              (row['vertical_rate'] < -5 and row['altitude'] > 1000) or
                              (abs(row['vertical_rate']) <= 5) else 0,
                axis=1
            )
        
        if 'heading' in df.columns and 'velocity' in df.columns:
            df['turn_velocity_consistency'] = df.apply(
                lambda row: 1 if (abs(row['heading_calc'] - row['heading']) < 30 and row['velocity'] > 50) or
                              (row['velocity'] <= 50) else 0,
                axis=1
            )
        
        return df
    
    def create_sequences(self, df: pd.DataFrame, sequence_length: int = 50, 
                        target_col: str = 'is_spoofed') -> Tuple[np.ndarray, np.ndarray]:
        feature_cols = [col for col in df.columns 
                       if col not in ['timestamp', 'icao24', 'callsign', target_col]]
        
        sequences = []
        targets = []
        
        for i in range(len(df) - sequence_length):
            seq = df[feature_cols].iloc[i:i+sequence_length].values
            target = df[target_col].iloc[i+sequence_length]
            
            sequences.append(seq)
            targets.append(target)
        
        return np.array(sequences), np.array(targets)
    
    def scale_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        feature_cols = [col for col in df.columns 
                       if col not in ['timestamp', 'icao24', 'callsign', 'is_spoofed']]
        
        if fit:
            scaled = self.scaler.fit_transform(df[feature_cols])
        else:
            scaled = self.scaler.transform(df[feature_cols])
        
        df_scaled = df.copy()
        df_scaled[feature_cols] = scaled
        
        return df_scaled
    
    def get_feature_importance(self, model, feature_names: List[str]) -> Dict[str, float]:
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            return dict(zip(feature_names, importances))
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0])
            return dict(zip(feature_names, importances))
        else:
            return {}


class KalmanFilter:
    def __init__(self, process_noise: float = 1.0, measurement_noise: float = 1.0):
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.x = None
        self.P = None
    
    def filter_trajectory(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        
        df_copy = df.copy()
        
        for coord in ['latitude', 'longitude', 'altitude']:
            if coord in df_copy.columns:
                filtered = self._apply_filter(df_copy[coord].values)
                df_copy[f'{coord}_filtered'] = filtered
                df_copy[f'{coord}_residual'] = df_copy[coord] - filtered
        
        return df_copy
    
    def _apply_filter(self, measurements: np.ndarray) -> np.ndarray:
        n = len(measurements)
        
        self.x = np.zeros(2)
        self.P = np.eye(2) * 1000
        
        F = np.array([[1, 1], [0, 1]])
        H = np.array([[1, 0]])
        Q = np.eye(2) * self.process_noise
        R = np.array([[self.measurement_noise]])
        
        filtered = np.zeros(n)
        
        for i in range(n):
            z = measurements[i]
            
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + Q
            
            y = z - H @ self.x
            S = H @ self.P @ H.T + R
            K = self.P @ H.T @ np.linalg.inv(S)
            
            self.x = self.x + K @ y
            self.P = (np.eye(2) - K @ H) @ self.P
            
            filtered[i] = self.x[0]
        
        return filtered


class MultilaterationValidator:
    def __init__(self, num_receivers: int = 4):
        self.num_receivers = num_receivers
        self.receiver_positions = self._generate_receiver_positions()
    
    def _generate_receiver_positions(self) -> np.ndarray:
        positions = []
        for i in range(self.num_receivers):
            angle = 2 * np.pi * i / self.num_receivers
            radius = 100000
            lat = 40.0 + radius * np.cos(angle) / 111000
            lon = -100.0 + radius * np.sin(angle) / (111000 * np.cos(np.radians(40.0)))
            positions.append([lat, lon])
        return np.array(positions)
    
    def validate_position(self, lat: float, lon: float, altitude: float) -> Dict:
        tdoa_errors = []
        geometric_dilution = 0
        
        for i in range(self.num_receivers):
            for j in range(i + 1, self.num_receivers):
                true_distance = haversine_distance(
                    self.receiver_positions[i][0], self.receiver_positions[i][1],
                    lat, lon
                )
                
                measured_distance = true_distance + np.random.normal(0, 100)
                
                error = abs(true_distance - measured_distance)
                tdoa_errors.append(error)
        
        geometric_dilution = np.mean(tdoa_errors) if tdoa_errors else 0
        
        return {
            'tdoa_errors': tdoa_errors,
            'mean_tdoa_error': np.mean(tdoa_errors) if tdoa_errors else 0,
            'geometric_dilution': geometric_dilution,
            'is_valid': geometric_dilution < 500
        }
    
    def validate_trajectory(self, df: pd.DataFrame) -> pd.DataFrame:
        df_copy = df.copy()
        
        tdoa_errors = []
        gdop_values = []
        
        for _, row in df_copy.iterrows():
            validation = self.validate_position(
                row['latitude'], row['longitude'], row['altitude']
            )
            tdoa_errors.append(validation['mean_tdoa_error'])
            gdop_values.append(validation['geometric_dilution'])
        
        df_copy['tdoa_error'] = tdoa_errors
        df_copy['gdop'] = gdop_values
        df_copy['multilateration_valid'] = df_copy['gdop'] < 500
        
        return df_copy
