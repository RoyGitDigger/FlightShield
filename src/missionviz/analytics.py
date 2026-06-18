import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from scipy import stats
from scipy.signal import find_peaks
from sklearn.cluster import KMeans
from core.logger import log
from core.utils import calculate_flight_phases


class PhaseDetector:
    def __init__(self):
        self.phases = ['GROUND', 'TAXI', 'TAKEOFF', 'CLIMB', 'CRUISE', 'DESCENT', 'APPROACH', 'LANDING']
        self.phase_transitions = {}
    
    def detect_phases(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        
        df_copy = df.copy()
        
        df_copy = self._detect_ground_operations(df_copy)
        df_copy = self._detect_takeoff(df_copy)
        df_copy = self._detect_climb(df_copy)
        df_copy = self._detect_cruise(df_copy)
        df_copy = self._detect_descent(df_copy)
        df_copy = self._detect_approach(df_copy)
        df_copy = self._detect_landing(df_copy)
        
        df_copy = self._smooth_phase_transitions(df_copy)
        
        self.phase_transitions = self._extract_phase_transitions(df_copy)
        
        return df_copy
    
    def _detect_ground_operations(self, df: pd.DataFrame) -> pd.DataFrame:
        ground_mask = (df['altitude'] < 50) & (df['velocity'] < 50)
        df.loc[ground_mask, 'phase'] = 'GROUND'
        
        taxi_mask = (df['altitude'] < 50) & (df['velocity'] >= 20) & (df['velocity'] < 50)
        df.loc[taxi_mask, 'phase'] = 'TAXI'
        
        return df
    
    def _detect_takeoff(self, df: pd.DataFrame) -> pd.DataFrame:
        takeoff_mask = (
            (df['altitude'] >= 50) & (df['altitude'] < 1000) &
            (df['vertical_rate'] > 5) &
            (df['velocity'] > 80)
        )
        df.loc[takeoff_mask, 'phase'] = 'TAKEOFF'
        
        return df
    
    def _detect_climb(self, df: pd.DataFrame) -> pd.DataFrame:
        climb_mask = (
            (df['altitude'] >= 1000) &
            (df['vertical_rate'] > 2) &
            (df['phase'].isna() | (df['phase'] == 'CRUISE'))
        )
        df.loc[climb_mask, 'phase'] = 'CLIMB'
        
        return df
    
    def _detect_cruise(self, df: pd.DataFrame) -> pd.DataFrame:
        cruise_mask = (
            (df['altitude'] >= 1000) &
            (abs(df['vertical_rate']) < 2) &
            (df['velocity'] > 150) &
            (df['phase'].isna() | (df['phase'].isin(['CLIMB', 'DESCENT'])))
        )
        df.loc[cruise_mask, 'phase'] = 'CRUISE'
        
        return df
    
    def _detect_descent(self, df: pd.DataFrame) -> pd.DataFrame:
        descent_mask = (
            (df['altitude'] >= 1000) &
            (df['vertical_rate'] < -2) &
            (df['phase'].isna() | (df['phase'] == 'CRUISE'))
        )
        df.loc[descent_mask, 'phase'] = 'DESCENT'
        
        return df
    
    def _detect_approach(self, df: pd.DataFrame) -> pd.DataFrame:
        approach_mask = (
            (df['altitude'] < 3000) & (df['altitude'] >= 1000) &
            (df['vertical_rate'] < -5) &
            (df['phase'].isna() | (df['phase'] == 'DESCENT'))
        )
        df.loc[approach_mask, 'phase'] = 'APPROACH'
        
        return df
    
    def _detect_landing(self, df: pd.DataFrame) -> pd.DataFrame:
        landing_mask = (
            (df['altitude'] < 1000) &
            (df['vertical_rate'] < -5) &
            (df['phase'].isna() | (df['phase'] == 'APPROACH'))
        )
        df.loc[landing_mask, 'phase'] = 'LANDING'
        
        return df
    
    def _smooth_phase_transitions(self, df: pd.DataFrame, min_duration: int = 30) -> pd.DataFrame:
        df_copy = df.copy()
        
        for i in range(len(df_copy)):
            if pd.notna(df_copy.loc[i, 'phase']):
                current_phase = df_copy.loc[i, 'phase']
                
                window_start = max(0, i - min_duration)
                window_end = min(len(df_copy), i + min_duration)
                
                window_phases = df_copy.loc[window_start:window_end, 'phase'].dropna()
                
                if len(window_phases) > min_duration:
                    most_common = window_phases.mode()[0]
                    df_copy.loc[i, 'phase'] = most_common
        
        return df_copy
    
    def _extract_phase_transitions(self, df: pd.DataFrame) -> List[Dict]:
        transitions = []
        
        if 'phase' not in df.columns:
            return transitions
        
        df_sorted = df.sort_values('timestamp').reset_index(drop=True)
        
        for i in range(1, len(df_sorted)):
            prev_phase = df_sorted.loc[i-1, 'phase']
            curr_phase = df_sorted.loc[i, 'phase']
            
            if pd.notna(prev_phase) and pd.notna(curr_phase) and prev_phase != curr_phase:
                transitions.append({
                    'timestamp': df_sorted.loc[i, 'timestamp'],
                    'from_phase': prev_phase,
                    'to_phase': curr_phase,
                    'index': i
                })
        
        return transitions
    
    def get_phase_statistics(self, df: pd.DataFrame) -> Dict:
        if 'phase' not in df.columns:
            return {}
        
        stats = {}
        
        for phase in self.phases:
            phase_data = df[df['phase'] == phase]
            
            if not phase_data.empty:
                duration = (phase_data['timestamp'].max() - phase_data['timestamp'].min()).total_seconds()
                
                stats[phase] = {
                    'duration_seconds': duration,
                    'duration_minutes': duration / 60,
                    'num_points': len(phase_data),
                    'avg_altitude': phase_data['altitude'].mean() if 'altitude' in phase_data.columns else None,
                    'avg_velocity': phase_data['velocity'].mean() if 'velocity' in phase_data.columns else None,
                    'avg_vertical_rate': phase_data['vertical_rate'].mean() if 'vertical_rate' in phase_data.columns else None
                }
        
        return stats


class AnomalyDetector:
    def __init__(self):
        self.threshold_std = 3.0
        self.threshold_percentile = 95.0
    
    def detect_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        
        df_copy = df.copy()
        df_copy['anomaly'] = False
        df_copy['anomaly_type'] = None
        df_copy['anomaly_severity'] = None
        
        numeric_cols = df_copy.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col in ['latitude', 'longitude', 'timestamp']:
                continue
            
            anomalies = self._detect_statistical_anomalies(df_copy[col])
            df_copy.loc[anomalies, 'anomaly'] = True
            df_copy.loc[anomalies, 'anomaly_type'] = df_copy.loc[anomalies, 'anomaly_type'].apply(
                lambda x: f"{x},{col}_statistical" if x else f"{col}_statistical"
            )
        
        if 'engine_rpm' in df_copy.columns:
            engine_anomalies = self._detect_engine_anomalies(df_copy)
            df_copy.loc[engine_anomalies, 'anomaly'] = True
            df_copy.loc[engine_anomalies, 'anomaly_type'] = df_copy.loc[engine_anomalies, 'anomaly_type'].apply(
                lambda x: f"{x},engine" if x else "engine"
            )
        
        if 'altitude' in df_copy.columns and 'velocity' in df_copy.columns:
            performance_anomalies = self._detect_performance_anomalies(df_copy)
            df_copy.loc[performance_anomalies, 'anomaly'] = True
            df_copy.loc[performance_anomalies, 'anomaly_type'] = df_copy.loc[performance_anomalies, 'anomaly_type'].apply(
                lambda x: f"{x},performance" if x else "performance"
            )
        
        df_copy['anomaly_severity'] = df_copy.apply(
            lambda row: self._calculate_severity(row), axis=1
        )
        
        return df_copy
    
    def _detect_statistical_anomalies(self, series: pd.Series) -> pd.Series:
        series_clean = series.dropna()
        
        if len(series_clean) < 10:
            return pd.Series([False] * len(series), index=series.index)
        
        z_scores = np.abs(stats.zscore(series_clean))
        anomalies = z_scores > self.threshold_std
        
        result = pd.Series([False] * len(series), index=series.index)
        result.loc[series_clean.index[anomalies]] = True
        
        return result
    
    def _detect_engine_anomalies(self, df: pd.DataFrame) -> pd.Series:
        anomalies = pd.Series([False] * len(df), index=df.index)
        
        if 'engine_rpm' not in df.columns:
            return anomalies
        
        rpm = df['engine_rpm']
        
        rpm_drop = rpm.diff() < -500
        rpm_spike = rpm.diff() > 500
        rpm_out_of_range = (rpm < 1000) | (rpm > 3000)
        
        anomalies = rpm_drop | rpm_spike | rpm_out_of_range
        
        return anomalies
    
    def _detect_performance_anomalies(self, df: pd.DataFrame) -> pd.Series:
        anomalies = pd.Series([False] * len(df), index=df.index)
        
        if 'altitude' not in df.columns or 'velocity' not in df.columns:
            return anomalies
        
        alt = df['altitude']
        vel = df['velocity']
        
        low_alt_high_vel = (alt < 1000) & (vel > 300)
        high_alt_low_vel = (alt > 10000) & (vel < 150)
        
        anomalies = low_alt_high_vel | high_alt_low_vel
        
        return anomalies
    
    def _calculate_severity(self, row: pd.Series) -> str:
        if not row['anomaly']:
            return None
        
        anomaly_types = str(row['anomaly_type']).split(',') if row['anomaly_type'] else []
        
        if len(anomaly_types) > 2:
            return 'critical'
        elif len(anomaly_types) > 1:
            return 'high'
        elif 'engine' in str(row['anomaly_type']):
            return 'high'
        elif 'performance' in str(row['anomaly_type']):
            return 'medium'
        else:
            return 'low'
    
    def get_anomaly_summary(self, df: pd.DataFrame) -> Dict:
        if 'anomaly' not in df.columns:
            return {}
        
        total_anomalies = df['anomaly'].sum()
        anomaly_percentage = (total_anomalies / len(df)) * 100
        
        severity_counts = df[df['anomaly']]['anomaly_severity'].value_counts().to_dict()
        
        type_counts = {}
        if 'anomaly_type' in df.columns:
            for types in df[df['anomaly']]['anomaly_type']:
                if pd.notna(types):
                    for t in str(types).split(','):
                        type_counts[t] = type_counts.get(t, 0) + 1
        
        return {
            'total_anomalies': int(total_anomalies),
            'anomaly_percentage': anomaly_percentage,
            'severity_distribution': severity_counts,
            'type_distribution': type_counts
        }


class FlightAnalytics:
    def __init__(self):
        self.phase_detector = PhaseDetector()
        self.anomaly_detector = AnomalyDetector()
    
    def analyze_flight(self, df: pd.DataFrame) -> Dict:
        if df.empty:
            return {}
        
        df_with_phases = self.phase_detector.detect_phases(df)
        df_with_anomalies = self.anomaly_detector.detect_anomalies(df_with_phases)
        
        phase_stats = self.phase_detector.get_phase_statistics(df_with_phases)
        anomaly_summary = self.anomaly_detector.get_anomaly_summary(df_with_anomalies)
        
        general_stats = self._calculate_general_statistics(df_with_anomalies)
        
        return {
            'data': df_with_anomalies,
            'phase_statistics': phase_stats,
            'anomaly_summary': anomaly_summary,
            'general_statistics': general_stats,
            'phase_transitions': self.phase_detector.phase_transitions
        }
    
    def _calculate_general_statistics(self, df: pd.DataFrame) -> Dict:
        stats = {
            'flight_duration': (df['timestamp'].max() - df['timestamp'].min()).total_seconds(),
            'total_distance': self._calculate_total_distance(df),
            'max_altitude': df['altitude'].max() if 'altitude' in df.columns else None,
            'avg_altitude': df['altitude'].mean() if 'altitude' in df.columns else None,
            'max_velocity': df['velocity'].max() if 'velocity' in df.columns else None,
            'avg_velocity': df['velocity'].mean() if 'velocity' in df.columns else None,
            'total_points': len(df)
        }
        
        return stats
    
    def _calculate_total_distance(self, df: pd.DataFrame) -> float:
        from core.utils import haversine_distance
        
        if 'latitude' not in df.columns or 'longitude' not in df.columns:
            return 0.0
        
        total_distance = 0.0
        
        for i in range(1, len(df)):
            lat1, lon1 = df.iloc[i-1]['latitude'], df.iloc[i-1]['longitude']
            lat2, lon2 = df.iloc[i]['latitude'], df.iloc[i]['longitude']
            
            if all(pd.notna([lat1, lon1, lat2, lon2])):
                total_distance += haversine_distance(lat1, lon1, lat2, lon2)
        
        return total_distance
    
    def compare_flights(self, flight_data: List[pd.DataFrame]) -> Dict:
        comparisons = []
        
        for i, df in enumerate(flight_data):
            analysis = self.analyze_flight(df)
            comparisons.append({
                'flight_id': i + 1,
                'duration': analysis['general_statistics']['flight_duration'],
                'distance': analysis['general_statistics']['total_distance'],
                'max_altitude': analysis['general_statistics']['max_altitude'],
                'anomaly_count': analysis['anomaly_summary'].get('total_anomalies', 0)
            })
        
        comparison_df = pd.DataFrame(comparisons)
        
        return {
            'comparison_table': comparison_df,
            'statistics': {
                'avg_duration': comparison_df['duration'].mean(),
                'avg_distance': comparison_df['distance'].mean(),
                'avg_max_altitude': comparison_df['max_altitude'].mean(),
                'total_anomalies': comparison_df['anomaly_count'].sum()
            }
        }
    
    def generate_report(self, analysis: Dict) -> str:
        report = []
        
        report.append("=" * 60)
        report.append("FLIGHT ANALYSIS REPORT")
        report.append("=" * 60)
        
        general = analysis['general_statistics']
        report.append(f"\nFlight Duration: {general['flight_duration'] / 60:.2f} minutes")
        report.append(f"Total Distance: {general['total_distance'] / 1000:.2f} km")
        report.append(f"Max Altitude: {general['max_altitude']:.2f} m")
        report.append(f"Avg Altitude: {general['avg_altitude']:.2f} m")
        report.append(f"Max Velocity: {general['max_velocity']:.2f} m/s")
        report.append(f"Avg Velocity: {general['avg_velocity']:.2f} m/s")
        
        report.append("\n" + "-" * 60)
        report.append("PHASE STATISTICS")
        report.append("-" * 60)
        
        for phase, stats in analysis['phase_statistics'].items():
            report.append(f"\n{phase}:")
            report.append(f"  Duration: {stats['duration_minutes']:.2f} minutes")
            report.append(f"  Points: {stats['num_points']}")
            if stats['avg_altitude']:
                report.append(f"  Avg Altitude: {stats['avg_altitude']:.2f} m")
            if stats['avg_velocity']:
                report.append(f"  Avg Velocity: {stats['avg_velocity']:.2f} m/s")
        
        report.append("\n" + "-" * 60)
        report.append("ANOMALY SUMMARY")
        report.append("-" * 60)
        
        anomaly = analysis['anomaly_summary']
        report.append(f"\nTotal Anomalies: {anomaly['total_anomalies']}")
        report.append(f"Anomaly Percentage: {anomaly['anomaly_percentage']:.2f}%")
        
        if anomaly['severity_distribution']:
            report.append("\nSeverity Distribution:")
            for severity, count in anomaly['severity_distribution'].items():
                report.append(f"  {severity}: {count}")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)
