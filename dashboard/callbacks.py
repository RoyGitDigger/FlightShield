import dash
from dash import Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from datetime import datetime
import json

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.missionviz.data_ingestion import DataPipeline
from src.missionviz.analytics import FlightAnalytics
from src.missionviz.visualization import TrajectoryVisualizer, TelemetryVisualizer
from src.flightshield.spoofing_engine import SyntheticSpoofingEngine
from src.flightshield.features import FeatureEngineer
from src.flightshield.models import SpoofingDetector
from core.logger import log

from dashboard.app import app


@app.callback(
    [Output('flight-data', 'data'),
     Output('loading-overlay', 'style')],
    [Input('upload-data', 'contents'),
     Input('generate-sample', 'n_clicks')],
    [State('upload-data', 'filename')]
)
def handle_data_upload(contents, n_clicks, filename):
    ctx = callback_context
    
    if not ctx.triggered:
        return None, {'display': 'none'}
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    if button_id == 'generate-sample' and n_clicks > 0:
        pipeline = DataPipeline()
        df = pipeline.generate_sample_data(duration_minutes=60)
        
        return df.to_json(date_format='iso'), {'display': 'none'}
    
    if button_id == 'upload-data' and contents:
        try:
            pipeline = DataPipeline()
            df = pipeline.process_file(Path(filename))
            
            return df.to_json(date_format='iso'), {'display': 'none'}
        except Exception as e:
            log.error(f"Error processing uploaded file: {e}")
            return None, {'display': 'none'}
    
    return None, {'display': 'none'}


@app.callback(
    [Output('analysis-output', 'children'),
     Output('analysis-results', 'data')],
    [Input('analyze-flight', 'n_clicks')],
    [State('flight-data', 'data')]
)
def analyze_flight_data(n_clicks, flight_data_json):
    if n_clicks == 0 or flight_data_json is None:
        raise dash.exceptions.PreventUpdate
    
    try:
        df = pd.read_json(flight_data_json)
        
        analytics = FlightAnalytics()
        analysis = analytics.analyze_flight(df)
        
        report = analytics.generate_report(analysis)
        
        visualizer = TrajectoryVisualizer()
        trajectory_fig = visualizer.plot_3d_trajectory(analysis['data'])
        
        telemetry_viz = TelemetryVisualizer()
        telemetry_figs = telemetry_viz.plot_telemetry_dashboard(analysis['data'])
        
        phase_fig = visualizer.plot_phase_timeline(analysis['data'])
        
        output_children = [
            html.Div([
                html.H5('Analysis Report', style={'marginBottom': '15px', 'fontWeight': '600'}),
                html.Pre(report, style={
                    'background': 'rgba(0,0,0,0.3)',
                    'padding': '20px',
                    'borderRadius': '8px',
                    'fontSize': '0.9rem',
                    'color': '#a0aec0',
                    'whiteSpace': 'pre-wrap',
                    'overflowX': 'auto'
                })
            ], style={'marginBottom': '30px'}),
            
            html.Div([
                html.H5('3D Trajectory', style={'marginBottom': '15px', 'fontWeight': '600'}),
                dcc.Graph(figure=trajectory_fig, style={'height': '500px'})
            ], style={'marginBottom': '30px'}),
            
            html.Div([
                html.H5('Phase Timeline', style={'marginBottom': '15px', 'fontWeight': '600'}),
                dcc.Graph(figure=phase_fig, style={'height': '400px'})
            ], style={'marginBottom': '30px'}),
            
            html.H5('Telemetry Data', style={'marginBottom': '15px', 'fontWeight': '600'}),
            dbc.Row([
                dbc.Col([
                    dcc.Graph(figure=telemetry_figs.get('altitude'), style={'height': '300px'})
                ], width=6),
                dbc.Col([
                    dcc.Graph(figure=telemetry_figs.get('velocity'), style={'height': '300px'})
                ], width=6)
            ], style={'marginBottom': '20px'}),
            dbc.Row([
                dbc.Col([
                    dcc.Graph(figure=telemetry_figs.get('pitch'), style={'height': '300px'})
                ], width=6),
                dbc.Col([
                    dcc.Graph(figure=telemetry_figs.get('roll'), style={'height': '300px'})
                ], width=6)
            ])
        ]
        
        return output_children, json.dumps({
            'phase_statistics': analysis['phase_statistics'],
            'anomaly_summary': analysis['anomaly_summary'],
            'general_statistics': analysis['general_statistics']
        }, default=str)
        
    except Exception as e:
        log.error(f"Error analyzing flight data: {e}")
        return html.Div([
            dbc.Alert(f"Error analyzing data: {str(e)}", color="danger")
        ]), None


@app.callback(
    Output('spoofing-detection', 'figure'),
    [Input('inject-spoofing', 'n_clicks')],
    [State('flight-data', 'data'),
     State('spoofing-pattern', 'value'),
     State('spoofing-intensity', 'value')]
)
def inject_and_detect_spoofing(n_clicks, flight_data_json, pattern, intensity):
    if n_clicks == 0 or flight_data_json is None:
        raise dash.exceptions.PreventUpdate
    
    try:
        df = pd.read_json(flight_data_json)
        
        spoofing_engine = SyntheticSpoofingEngine()
        spoofed_df, metadata = spoofing_engine.inject_spoofing(df, pattern, intensity)
        
        feature_engineer = FeatureEngineer()
        features_df = feature_engineer.extract_features(spoofed_df)
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter3d(
            x=df['longitude'],
            y=df['latitude'],
            z=df['altitude'],
            mode='lines',
            line=dict(color='blue', width=3),
            name='Original Trajectory'
        ))
        
        fig.add_trace(go.Scatter3d(
            x=spoofed_df['longitude'],
            y=spoofed_df['latitude'],
            z=spoofed_df['altitude'],
            mode='lines',
            line=dict(color='red', width=3, dash='dash'),
            name='Spoofed Trajectory'
        ))
        
        if 'error' not in metadata:
            fig.add_annotation(
                text=f"Pattern: {pattern}<br>Intensity: {intensity}<br>{metadata}",
                xref="paper", yref="paper",
                x=0.02, y=0.98,
                showarrow=False,
                font=dict(size=12, color="white"),
                bgcolor="rgba(0,0,0,0.7)",
                bordercolor="red",
                borderwidth=2
            )
        
        fig.update_layout(
            title=f'Spoofing Detection - {pattern.replace("_", " ").title()}',
            scene=dict(
                xaxis=dict(title='Longitude'),
                yaxis=dict(title='Latitude'),
                zaxis=dict(title='Altitude (m)'),
                camera=dict(eye=dict(x=1.5, y=1.5, z=0.8))
            ),
            height=400,
            showlegend=True
        )
        
        return fig
        
    except Exception as e:
        log.error(f"Error in spoofing detection: {e}")
        return go.Figure()


@app.callback(
    Output('3d-trajectory', 'figure'),
    [Input('color-by', 'value'),
     Input('show-anomalies', 'value')],
    [State('flight-data', 'data')]
)
def update_3d_trajectory(color_by, show_anomalies, flight_data_json):
    if flight_data_json is None:
        raise dash.exceptions.PreventUpdate
    
    try:
        df = pd.read_json(flight_data_json)
        
        visualizer = TrajectoryVisualizer()
        fig = visualizer.plot_3d_trajectory(df, color_by=color_by, show_anomalies=show_anomalies)
        
        return fig
        
    except Exception as e:
        log.error(f"Error updating 3D trajectory: {e}")
        return go.Figure()


@app.callback(
    [Output('active-flights-count', 'children'),
     Output('anomaly-count', 'children'),
     Output('data-points-count', 'children')],
    [Input('live-map', 'figure')]
)
def update_stats(_):
    import random
    
    active_flights = random.randint(1200, 1300)
    anomalies = random.randint(15, 35)
    data_points = f"{random.randint(800, 900)}K"
    
    return str(active_flights), str(anomalies), data_points
