import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from core.logger import log


class TrajectoryVisualizer:
    def __init__(self):
        self.color_scales = {
            'altitude': 'Viridis',
            'velocity': 'Plasma',
            'phase': 'Set3',
            'anomaly': 'RdYlGn'
        }
    
    def plot_3d_trajectory(self, df: pd.DataFrame, color_by: str = 'altitude',
                         show_anomalies: bool = True) -> go.Figure:
        if df.empty or 'latitude' not in df.columns or 'longitude' not in df.columns:
            return go.Figure()
        
        fig = go.Figure()
        
        color_col = color_by if color_by in df.columns else 'altitude'
        
        if show_anomalies and 'anomaly' in df.columns:
            normal_data = df[~df['anomaly']]
            anomaly_data = df[df['anomaly']]
            
            if not normal_data.empty:
                fig.add_trace(go.Scatter3d(
                    x=normal_data['longitude'],
                    y=normal_data['latitude'],
                    z=normal_data['altitude'],
                    mode='lines+markers',
                    marker=dict(
                        size=4,
                        color=normal_data[color_col] if color_col in normal_data.columns else 'blue',
                        colorscale=self.color_scales.get(color_by, 'Viridis'),
                        showscale=True,
                        colorbar=dict(title=color_by.capitalize())
                    ),
                    line=dict(color='blue', width=2),
                    name='Normal Trajectory',
                    hovertemplate='<b>Lat</b>: %{y:.4f}<br>' +
                                 '<b>Lon</b>: %{x:.4f}<br>' +
                                 '<b>Alt</b>: %{z:.1f} m<br>' +
                                 '<extra></extra>'
                ))
            
            if not anomaly_data.empty:
                fig.add_trace(go.Scatter3d(
                    x=anomaly_data['longitude'],
                    y=anomaly_data['latitude'],
                    z=anomaly_data['altitude'],
                    mode='markers',
                    marker=dict(
                        size=8,
                        color='red',
                        symbol='diamond',
                        line=dict(color='darkred', width=2)
                    ),
                    name='Anomalies',
                    hovertemplate='<b>Lat</b>: %{y:.4f}<br>' +
                                 '<b>Lon</b>: %{x:.4f}<br>' +
                                 '<b>Alt</b>: %{z:.1f} m<br>' +
                                 '<b>Anomaly Type</b>: %{customdata}<br>' +
                                 '<extra></extra>',
                    customdata=anomaly_data['anomaly_type'] if 'anomaly_type' in anomaly_data.columns else None
                ))
        else:
            fig.add_trace(go.Scatter3d(
                x=df['longitude'],
                y=df['latitude'],
                z=df['altitude'],
                mode='lines+markers',
                marker=dict(
                    size=4,
                    color=df[color_col] if color_col in df.columns else 'blue',
                    colorscale=self.color_scales.get(color_by, 'Viridis'),
                    showscale=True,
                    colorbar=dict(title=color_by.capitalize())
                ),
                line=dict(color='blue', width=2),
                name='Trajectory',
                hovertemplate='<b>Lat</b>: %{y:.4f}<br>' +
                             '<b>Lon</b>: %{x:.4f}<br>' +
                             '<b>Alt</b>: %{z:.1f} m<br>' +
                             '<extra></extra>'
            ))
        
        fig.update_layout(
            title='3D Flight Trajectory',
            scene=dict(
                xaxis=dict(title='Longitude'),
                yaxis=dict(title='Latitude'),
                zaxis=dict(title='Altitude (m)'),
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=0.8)
                )
            ),
            height=700,
            showlegend=True
        )
        
        return fig
    
    def plot_trajectory_with_attitude(self, df: pd.DataFrame) -> go.Figure:
        if df.empty:
            return go.Figure()
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter3d(
            x=df['longitude'],
            y=df['latitude'],
            z=df['altitude'],
            mode='lines',
            line=dict(color='blue', width=3),
            name='Trajectory'
        ))
        
        if 'pitch' in df.columns and 'roll' in df.columns:
            sample_indices = range(0, len(df), max(1, len(df) // 50))
            
            for idx in sample_indices:
                row = df.iloc[idx]
                
                pitch = row.get('pitch', 0)
                roll = row.get('roll', 0)
                yaw = row.get('heading', 0)
                
                arrow_length = 0.02
                
                dx = arrow_length * np.cos(np.radians(pitch)) * np.cos(np.radians(yaw))
                dy = arrow_length * np.cos(np.radians(pitch)) * np.sin(np.radians(yaw))
                dz = arrow_length * np.sin(np.radians(pitch))
                
                fig.add_trace(go.Scatter3d(
                    x=[row['longitude'], row['longitude'] + dx],
                    y=[row['latitude'], row['latitude'] + dy],
                    z=[row['altitude'], row['altitude'] + dz],
                    mode='lines',
                    line=dict(color='red', width=2),
                    showlegend=False,
                    hoverinfo='skip'
                ))
        
        fig.update_layout(
            title='Flight Trajectory with Attitude Vectors',
            scene=dict(
                xaxis=dict(title='Longitude'),
                yaxis=dict(title='Latitude'),
                zaxis=dict(title='Altitude (m)'),
                camera=dict(eye=dict(x=1.5, y=1.5, z=0.8))
            ),
            height=700
        )
        
        return fig
    
    def plot_phase_timeline(self, df: pd.DataFrame) -> go.Figure:
        if 'phase' not in df.columns or df.empty:
            return go.Figure()
        
        phase_colors = {
            'GROUND': '#636EFA',
            'TAXI': '#EF553B',
            'TAKEOFF': '#00CC96',
            'CLIMB': '#AB63FA',
            'CRUISE': '#FFA15A',
            'DESCENT': '#19D3F3',
            'APPROACH': '#FF6692',
            'LANDING': '#B6E880'
        }
        
        fig = go.Figure()
        
        for phase in df['phase'].unique():
            if pd.isna(phase):
                continue
            
            phase_data = df[df['phase'] == phase]
            
            fig.add_trace(go.Scatter(
                x=phase_data['timestamp'],
                y=[phase] * len(phase_data),
                mode='markers',
                marker=dict(
                    size=8,
                    color=phase_colors.get(phase, '#7F7F7F')
                ),
                name=phase,
                hovertemplate='<b>Phase</b>: %{y}<br>' +
                             '<b>Time</b>: %{x}<br>' +
                             '<extra></extra>'
            ))
        
        fig.update_layout(
            title='Flight Phase Timeline',
            xaxis=dict(title='Time'),
            yaxis=dict(title='Phase'),
            height=400,
            hovermode='closest'
        )
        
        return fig
    
    def plot_anomaly_heatmap(self, df: pd.DataFrame) -> go.Figure:
        if 'anomaly' not in df.columns or df.empty:
            return go.Figure()
        
        anomaly_data = df[df['anomaly']].copy()
        
        if anomaly_data.empty:
            return go.Figure()
        
        anomaly_data['time_bin'] = pd.cut(anomaly_data['timestamp'], bins=20)
        anomaly_data['alt_bin'] = pd.cut(anomaly_data['altitude'], bins=10)
        
        heatmap_data = anomaly_data.groupby(['time_bin', 'alt_bin']).size().unstack(fill_value=0)
        
        fig = go.Figure(data=go.Heatmap(
            z=heatmap_data.values,
            x=[str(interval) for interval in heatmap_data.columns],
            y=[str(interval) for interval in heatmap_data.index],
            colorscale='Reds',
            showscale=True,
            colorbar=dict(title='Anomaly Count')
        ))
        
        fig.update_layout(
            title='Anomaly Heatmap (Time vs Altitude)',
            xaxis=dict(title='Altitude Range'),
            yaxis=dict(title='Time Range'),
            height=500
        )
        
        return fig


class TelemetryVisualizer:
    def __init__(self):
        pass
    
    def plot_telemetry_dashboard(self, df: pd.DataFrame) -> Dict[str, go.Figure]:
        figures = {}
        
        if 'altitude' in df.columns:
            figures['altitude'] = self._plot_time_series(df, 'altitude', 'Altitude (m)')
        
        if 'velocity' in df.columns:
            figures['velocity'] = self._plot_time_series(df, 'velocity', 'Velocity (m/s)')
        
        if 'vertical_rate' in df.columns:
            figures['vertical_rate'] = self._plot_time_series(df, 'vertical_rate', 'Vertical Rate (m/s)')
        
        if 'pitch' in df.columns:
            figures['pitch'] = self._plot_time_series(df, 'pitch', 'Pitch (degrees)')
        
        if 'roll' in df.columns:
            figures['roll'] = self._plot_time_series(df, 'roll', 'Roll (degrees)')
        
        if 'engine_rpm' in df.columns:
            figures['engine_rpm'] = self._plot_time_series(df, 'engine_rpm', 'Engine RPM')
        
        if 'fuel_flow' in df.columns:
            figures['fuel_flow'] = self._plot_time_series(df, 'fuel_flow', 'Fuel Flow')
        
        return figures
    
    def _plot_time_series(self, df: pd.DataFrame, column: str, title: str) -> go.Figure:
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df['timestamp'],
            y=df[column],
            mode='lines',
            name=column,
            line=dict(color='blue', width=2)
        ))
        
        if 'anomaly' in df.columns:
            anomaly_data = df[df['anomaly']]
            if not anomaly_data.empty:
                fig.add_trace(go.Scatter(
                    x=anomaly_data['timestamp'],
                    y=anomaly_data[column],
                    mode='markers',
                    marker=dict(color='red', size=8, symbol='x'),
                    name='Anomalies'
                ))
        
        fig.update_layout(
            title=title,
            xaxis=dict(title='Time'),
            yaxis=dict(title=title),
            hovermode='x unified',
            height=300
        )
        
        return fig
    
    def plot_multi_sensor(self, df: pd.DataFrame, sensors: List[str]) -> go.Figure:
        fig = go.Figure()
        
        for sensor in sensors:
            if sensor in df.columns:
                fig.add_trace(go.Scatter(
                    x=df['timestamp'],
                    y=df[sensor],
                    mode='lines',
                    name=sensor,
                    line=dict(width=2)
                ))
        
        fig.update_layout(
            title='Multi-Sensor Telemetry',
            xaxis=dict(title='Time'),
            yaxis=dict(title='Value'),
            hovermode='x unified',
            height=400
        )
        
        return fig
    
    def plot_correlation_matrix(self, df: pd.DataFrame) -> go.Figure:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        correlation_matrix = df[numeric_cols].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            showscale=True,
            colorbar=dict(title='Correlation')
        ))
        
        fig.update_layout(
            title='Telemetry Correlation Matrix',
            height=600
        )
        
        return fig


class ComparisonVisualizer:
    def __init__(self):
        pass
    
    def compare_trajectories(self, flights: List[pd.DataFrame], 
                           labels: List[str]) -> go.Figure:
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set1
        
        for idx, (flight, label) in enumerate(zip(flights, labels)):
            if flight.empty:
                continue
            
            color = colors[idx % len(colors)]
            
            fig.add_trace(go.Scatter3d(
                x=flight['longitude'],
                y=flight['latitude'],
                z=flight['altitude'],
                mode='lines',
                line=dict(color=color, width=3),
                name=label
            ))
        
        fig.update_layout(
            title='Trajectory Comparison',
            scene=dict(
                xaxis=dict(title='Longitude'),
                yaxis=dict(title='Latitude'),
                zaxis=dict(title='Altitude (m)'),
                camera=dict(eye=dict(x=1.5, y=1.5, z=0.8))
            ),
            height=700
        )
        
        return fig
    
    def compare_phases(self, flight_analyses: List[Dict], 
                      labels: List[str]) -> go.Figure:
        fig = go.Figure()
        
        for analysis, label in zip(flight_analyses, labels):
            phase_stats = analysis.get('phase_statistics', {})
            
            phases = []
            durations = []
            
            for phase, stats in phase_stats.items():
                phases.append(phase)
                durations.append(stats.get('duration_minutes', 0))
            
            fig.add_trace(go.Bar(
                x=phases,
                y=durations,
                name=label
            ))
        
        fig.update_layout(
            title='Phase Duration Comparison',
            xaxis=dict(title='Phase'),
            yaxis=dict(title='Duration (minutes)'),
            barmode='group',
            height=500
        )
        
        return fig
    
    def compare_anomalies(self, flight_analyses: List[Dict],
                         labels: List[str]) -> go.Figure:
        fig = go.Figure()
        
        anomaly_counts = []
        for analysis, label in zip(flight_analyses, labels):
            anomaly_summary = analysis.get('anomaly_summary', {})
            anomaly_counts.append(anomaly_summary.get('total_anomalies', 0))
        
        fig.add_trace(go.Bar(
            x=labels,
            y=anomaly_counts,
            marker=dict(color='red')
        ))
        
        fig.update_layout(
            title='Anomaly Count Comparison',
            xaxis=dict(title='Flight'),
            yaxis=dict(title='Anomaly Count'),
            height=400
        )
        
        return fig


class AnimatedVisualizer:
    def __init__(self):
        pass
    
    def create_trajectory_animation(self, df: pd.DataFrame, 
                                   interval: int = 100) -> go.Figure:
        if df.empty:
            return go.Figure()
        
        frames = []
        
        for i in range(0, len(df), max(1, len(df) // 100)):
            frame_data = df.iloc[:i+1]
            
            frame = go.Frame(
                data=[go.Scatter3d(
                    x=frame_data['longitude'],
                    y=frame_data['latitude'],
                    z=frame_data['altitude'],
                    mode='lines+markers',
                    line=dict(color='blue', width=2),
                    marker=dict(size=4)
                )],
                name=str(i)
            )
            frames.append(frame)
        
        fig = go.Figure(
            data=[go.Scatter3d(
                x=df['longitude'],
                y=df['latitude'],
                z=df['altitude'],
                mode='lines+markers',
                line=dict(color='blue', width=2),
                marker=dict(size=4)
            )],
            frames=frames
        )
        
        fig.update_layout(
            title='Animated Flight Trajectory',
            scene=dict(
                xaxis=dict(title='Longitude'),
                yaxis=dict(title='Latitude'),
                zaxis=dict(title='Altitude (m)'),
                camera=dict(eye=dict(x=1.5, y=1.5, z=0.8))
            ),
            updatemenus=[{
                'buttons': [
                    {
                        'args': [None, {'frame': {'duration': interval, 'redraw': True},
                                       'fromcurrent': True}],
                        'label': 'Play',
                        'method': 'animate'
                    },
                    {
                        'args': [[None], {'frame': {'duration': 0, 'redraw': True},
                                         'mode': 'immediate'}],
                        'label': 'Pause',
                        'method': 'animate'
                    }
                ],
                'direction': 'left',
                'pad': {'r': 10, 't': 87},
                'showactive': False,
                'type': 'buttons',
                'x': 0.1,
                'xanchor': 'right',
                'y': 0,
                'yanchor': 'top'
            }],
            sliders=[{
                'pad': {'b': 10, 't': 50},
                'len': 0.9,
                'x': 0.1,
                'y': 0,
                'steps': [
                    {
                        'args': [[f.name], {'frame': {'duration': 0, 'redraw': True},
                                          'mode': 'immediate'}],
                        'label': f.name,
                        'method': 'animate'
                    }
                    for f in frames
                ]
            }],
            height=700
        )
        
        return fig
