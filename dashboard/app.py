import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.flightshield.data_collector import OpenSkyCollector, FlightDataProcessor
from src.flightshield.spoofing_engine import SyntheticSpoofingEngine, PhysicsViolationDetector
from src.flightshield.features import FeatureEngineer
from src.flightshield.models import SpoofingDetector
from src.missionviz.data_ingestion import DataPipeline
from src.missionviz.analytics import FlightAnalytics
from src.missionviz.visualization import TrajectoryVisualizer, TelemetryVisualizer
from src.missionviz.data_integrity import DataIntegrityManager
from core.logger import log
from config.settings import settings

app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        'https://cdnjs.cloudflare.com/ajax/libs/animate.css/4.1.1/animate.min.css',
        'https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap'
    ],
    suppress_callback_exceptions=True,
    title='FlightShield - Aviation Analytics Platform'
)

server = app.server

app.index_string = '''
<!DOCTYPE html>
<html>
<head>
    {%metas%}
    <title>{%title%}</title>
    {%favicon%}
    {%css%}
    <style>
        body {
            font-family: 'Inter', sans-serif;
            background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 100%);
            color: #ffffff;
        }
        .glass-card {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 16px;
            padding: 20px;
            margin-bottom: 20px;
            transition: all 0.3s ease;
        }
        .glass-card:hover {
            background: rgba(255, 255, 255, 0.08);
            border-color: rgba(255, 255, 255, 0.2);
            transform: translateY(-2px);
        }
        .stat-card {
            text-align: center;
            padding: 25px;
            border-radius: 12px;
            background: linear-gradient(135deg, rgba(66, 153, 225, 0.2) 0%, rgba(66, 153, 225, 0.1) 100%);
            border: 1px solid rgba(66, 153, 225, 0.3);
        }
        .stat-value {
            font-size: 2.5rem;
            font-weight: 700;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        .stat-label {
            font-size: 0.9rem;
            color: #a0aec0;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .nav-link {
            color: #a0aec0;
            padding: 12px 20px;
            border-radius: 8px;
            transition: all 0.3s ease;
            cursor: pointer;
        }
        .nav-link:hover, .nav-link.active {
            background: rgba(66, 153, 225, 0.2);
            color: #ffffff;
        }
        .btn-custom {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border: none;
            border-radius: 8px;
            padding: 10px 24px;
            color: white;
            font-weight: 500;
            transition: all 0.3s ease;
        }
        .btn-custom:hover {
            transform: scale(1.05);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.3);
        }
        .loading-overlay {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(15, 15, 35, 0.9);
            display: flex;
            justify-content: center;
            align-items: center;
            z-index: 9999;
        }
        .pulse {
            animation: pulse 2s infinite;
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
        .fade-in {
            animation: fadeIn 0.5s ease-in;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .graph-container {
            border-radius: 12px;
            overflow: hidden;
        }
        .graph-container .js-plotly-plot {
            background: rgba(255, 255, 255, 0.02) !important;
        }
        ::-webkit-scrollbar {
            width: 8px;
        }
        ::-webkit-scrollbar-track {
            background: rgba(255, 255, 255, 0.05);
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(66, 153, 225, 0.5);
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(66, 153, 225, 0.7);
        }
    </style>
</head>
<body>
    {%app_entry%}
    <footer>
        {%config%}
        {%scripts%}
        {%renderer%}
    </footer>
</body>
</html>
'''

app.layout = dbc.Container([
    dcc.Location(id='url', refresh=False),
    
    dcc.Store(id='session-data'),
    dcc.Store(id='flight-data'),
    dcc.Store(id='analysis-results'),
    
    html.Div(id='loading-overlay', style={'display': 'none'}, children=[
        html.Div([
            html.H2('Processing...', className='pulse'),
            html.P('Please wait while we analyze the data')
        ], style={'textAlign': 'center'})
    ]),
    
    dbc.Row([
        dbc.Col([
            html.Div([
                html.H1('FlightShield', style={
                    'fontSize': '2.5rem',
                    'fontWeight': '700',
                    'background': 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
                    '-webkit-background-clip': 'text',
                    '-webkit-text-fill-color': 'transparent',
                    'marginBottom': '5px'
                }),
                html.P('Aviation Analytics & Security Platform', style={
                    'color': '#a0aec0',
                    'fontSize': '1rem'
                })
            ], style={'marginBottom': '30px'})
        ], width=12)
    ]),
    
    dbc.Row([
        dbc.Col([
            html.Div([
                html.Div([
                    html.Div([
                        html.I(className='fas fa-radar', style={'fontSize': '1.5rem', 'marginRight': '10px'}),
                        html.Span('Live Monitor', style={'fontWeight': '500'})
                    ], className='nav-link active', id='nav-monitor'),
                    html.Div([
                        html.I(className='fas fa-chart-line', style={'fontSize': '1.5rem', 'marginRight': '10px'}),
                        html.Span('Analytics', style={'fontWeight': '500'})
                    ], className='nav-link', id='nav-analytics'),
                    html.Div([
                        html.I(className='fas fa-shield-alt', style={'fontSize': '1.5rem', 'marginRight': '10px'}),
                        html.Span('Security', style={'fontWeight': '500'})
                    ], className='nav-link', id='nav-security'),
                    html.Div([
                        html.I(className='fas fa-cube', style={'fontSize': '1.5rem', 'marginRight': '10px'}),
                        html.Span('3D View', style={'fontWeight': '500'})
                    ], className='nav-link', id='nav-3d'),
                ], style={'display': 'flex', 'gap': '10px', 'marginBottom': '30px'})
            ])
        ], width=12)
    ]),
    
    html.Div(id='page-content'),
    
], fluid=True, style={'padding': '30px', 'maxWidth': '1400px'})


def render_monitor_page():
    return dbc.Row([
        dbc.Col([
            html.Div([
                dbc.Row([
                    dbc.Col([
                        html.Div([
                            html.H3('Active Flights', className='stat-label'),
                            html.H2('1,247', className='stat-value', id='active-flights-count')
                        ], className='stat-card')
                    ], width=3),
                    dbc.Col([
                        html.Div([
                            html.H3('Anomalies Detected', className='stat-label'),
                            html.H2('23', className='stat-value', id='anomaly-count', style={
                                'background': 'linear-gradient(135deg, #f56565 0%, #c53030 100%)',
                                '-webkit-background-clip': 'text',
                                '-webkit-text-fill-color': 'transparent'
                            })
                        ], className='stat-card', style={
                            'background': 'linear-gradient(135deg, rgba(245, 101, 101, 0.2) 0%, rgba(245, 101, 101, 0.1) 100%)',
                            'borderColor': 'rgba(245, 101, 101, 0.3)'
                        })
                    ], width=3),
                    dbc.Col([
                        html.Div([
                            html.H3('Data Points', className='stat-label'),
                            html.H2('847K', className='stat-value', id='data-points-count')
                        ], className='stat-card')
                    ], width=3),
                    dbc.Col([
                        html.Div([
                            html.H3('System Status', className='stat-label'),
                            html.H2('Online', className='stat-value', style={
                                'background': 'linear-gradient(135deg, #48bb78 0%, #2f855a 100%)',
                                '-webkit-background-clip': 'text',
                                '-webkit-text-fill-color': 'transparent'
                            })
                        ], className='stat-card', style={
                            'background': 'linear-gradient(135deg, rgba(72, 187, 120, 0.2) 0%, rgba(72, 187, 120, 0.1) 100%)',
                            'borderColor': 'rgba(72, 187, 120, 0.3)'
                        })
                    ], width=3)
                ], style={'marginBottom': '30px'})
            ])
        ], width=12),
        
        dbc.Col([
            html.Div([
                html.H4('Live Flight Map', style={'marginBottom': '20px', 'fontWeight': '600'}),
                dcc.Graph(
                    id='live-map',
                    style={'height': '400px'},
                    config={'displayModeBar': False, 'responsive': True}
                )
            ], className='glass-card')
        ], width=8),
        
        dbc.Col([
            html.Div([
                html.H4('Recent Alerts', style={'marginBottom': '20px', 'fontWeight': '600'}),
                html.Div(id='alert-feed', children=[
                    html.Div([
                        html.Div([
                            html.Span('Position Jump Detected', style={'fontWeight': '600', 'color': '#f56565'}),
                            html.Span('2 min ago', style={'color': '#a0aec0', 'fontSize': '0.85rem'})
                        ], style={'display': 'flex', 'justifyContent': 'space-between', 'marginBottom': '5px'}),
                        html.P('UAL457 - Unusual trajectory deviation over sector 7', style={'color': '#a0aec0', 'fontSize': '0.9rem'})
                    ], style={'padding': '15px', 'borderBottom': '1px solid rgba(255,255,255,0.1)', 'marginBottom': '10px'}),
                    html.Div([
                        html.Div([
                            html.Span('Velocity Spike', style={'fontWeight': '600', 'color': '#ed8936'}),
                            html.Span('5 min ago', style={'color': '#a0aec0', 'fontSize': '0.85rem'})
                        ], style={'display': 'flex', 'justifyContent': 'space-between', 'marginBottom': '5px'}),
                        html.P('DAL892 - Exceeded normal velocity envelope', style={'color': '#a0aec0', 'fontSize': '0.9rem'})
                    ], style={'padding': '15px', 'borderBottom': '1px solid rgba(255,255,255,0.1)', 'marginBottom': '10px'}),
                    html.Div([
                        html.Div([
                            html.Span('Altitude Anomaly', style={'fontWeight': '600', 'color': '#ed8936'}),
                            html.Span('8 min ago', style={'color': '#a0aec0', 'fontSize': '0.85rem'})
                        ], style={'display': 'flex', 'justifyContent': 'space-between', 'marginBottom': '5px'}),
                        html.P('AAL123 - Rapid altitude change detected', style={'color': '#a0aec0', 'fontSize': '0.9rem'})
                    ], style={'padding': '15px'})
                ], style={'maxHeight': '400px', 'overflowY': 'auto'})
            ], className='glass-card')
        ], width=4)
    ])


def render_analytics_page():
    return dbc.Row([
        dbc.Col([
            html.Div([
                html.H4('Upload Flight Data', style={'marginBottom': '20px', 'fontWeight': '600'}),
                dcc.Upload(
                    id='upload-data',
                    children=html.Div([
                        html.I(className='fas fa-cloud-upload-alt', style={'fontSize': '3rem', 'marginBottom': '15px'}),
                        html.P('Drag and drop or click to upload', style={'color': '#a0aec0'}),
                        html.P('Supported formats: CSV, JSON, XML', style={'color': '#718096', 'fontSize': '0.85rem'})
                    ], style={
                        'textAlign': 'center',
                        'padding': '40px',
                        'border': '2px dashed rgba(66, 153, 225, 0.5)',
                        'borderRadius': '12px',
                        'cursor': 'pointer',
                        'transition': 'all 0.3s ease'
                    }),
                    style={'marginBottom': '20px'}
                ),
                html.Div([
                    html.Button('Generate Sample Data', id='generate-sample', className='btn-custom', n_clicks=0),
                    html.Button('Analyze Flight', id='analyze-flight', className='btn-custom', n_clicks=0, style={'marginLeft': '10px'})
                ], style={'textAlign': 'center'})
            ], className='glass-card')
        ], width=12),
        
        dbc.Col([
            html.Div([
                html.H4('Flight Analysis Results', style={'marginBottom': '20px', 'fontWeight': '600'}),
                html.Div(id='analysis-output', children=[
                    html.P('Upload flight data to begin analysis', style={'color': '#a0aec0', 'textAlign': 'center', 'padding': '40px'})
                ])
            ], className='glass-card')
        ], width=12)
    ])


def render_security_page():
    return dbc.Row([
        dbc.Col([
            html.Div([
                html.H4('Spoofing Detection', style={'marginBottom': '20px', 'fontWeight': '600'}),
                html.Div([
                    html.Label('Select Attack Pattern:', style={'color': '#a0aec0', 'marginRight': '10px'}),
                    dcc.Dropdown(
                        id='spoofing-pattern',
                        options=[
                            {'label': 'Position Jump', 'value': 'position_jump'},
                            {'label': 'Velocity Spike', 'value': 'velocity_spike'},
                            {'label': 'Altitude Anomaly', 'value': 'altitude_anomaly'},
                            {'label': 'Trajectory Deviation', 'value': 'trajectory_deviation'},
                            {'label': 'Ghost Aircraft', 'value': 'ghost_aircraft'},
                            {'label': 'Meander', 'value': 'meander'},
                            {'label': 'Teleport', 'value': 'teleport'}
                        ],
                        value='position_jump',
                        style={'color': '#000000', 'backgroundColor': 'rgba(255,255,255,0.1)'}
                    )
                ], style={'marginBottom': '20px'}),
                html.Div([
                    html.Label('Intensity:', style={'color': '#a0aec0', 'marginRight': '10px'}),
                    dcc.Slider(
                        id='spoofing-intensity',
                        min=0.1,
                        max=1.0,
                        step=0.1,
                        value=0.5,
                        marks={i: str(i) for i in [0.1, 0.3, 0.5, 0.7, 1.0]},
                        style={'color': '#ffffff'}
                    )
                ], style={'marginBottom': '20px'}),
                html.Button('Inject Spoofing', id='inject-spoofing', className='btn-custom', n_clicks=0)
            ], className='glass-card')
        ], width=4),
        
        dbc.Col([
            html.Div([
                html.H4('Detection Results', style={'marginBottom': '20px', 'fontWeight': '600'}),
                dcc.Graph(id='spoofing-detection', style={'height': '400px'})
            ], className='glass-card')
        ], width=8)
    ])


def render_3d_page():
    return dbc.Row([
        dbc.Col([
            html.Div([
                html.H4('3D Trajectory Visualization', style={'marginBottom': '20px', 'fontWeight': '600'}),
                html.Div([
                    html.Label('Color By:', style={'color': '#a0aec0', 'marginRight': '10px'}),
                    dcc.Dropdown(
                        id='color-by',
                        options=[
                            {'label': 'Altitude', 'value': 'altitude'},
                            {'label': 'Velocity', 'value': 'velocity'},
                            {'label': 'Phase', 'value': 'phase'},
                            {'label': 'Anomaly', 'value': 'anomaly'}
                        ],
                        value='altitude',
                        style={'color': '#000000', 'backgroundColor': 'rgba(255,255,255,0.1)'}
                    )
                ], style={'marginBottom': '20px'}),
                html.Div([
                    dbc.Checkbox(
                        id='show-anomalies',
                        value=True,
                        label='Show Anomalies',
                        style={'color': '#a0aec0'}
                    )
                ], style={'marginBottom': '20px'}),
                dcc.Graph(id='3d-trajectory', style={'height': '600px'})
            ], className='glass-card')
        ], width=12)
    ])


@app.callback(
    Output('page-content', 'children'),
    [Input('url', 'pathname')]
)
def display_page(pathname):
    if pathname == '/analytics':
        return render_analytics_page()
    elif pathname == '/security':
        return render_security_page()
    elif pathname == '/3d':
        return render_3d_page()
    else:
        return render_monitor_page()


@app.callback(
    [Output('url', 'pathname'),
     Output('nav-monitor', 'className'),
     Output('nav-analytics', 'className'),
     Output('nav-security', 'className'),
     Output('nav-3d', 'className')],
    [Input('nav-monitor', 'n_clicks'),
     Input('nav-analytics', 'n_clicks'),
     Input('nav-security', 'n_clicks'),
     Input('nav-3d', 'n_clicks')],
    [State('url', 'pathname')]
)
def navigate_to_page(monitor_clicks, analytics_clicks, security_clicks, td_clicks, current_path):
    ctx = callback_context
    
    if not ctx.triggered:
        return current_path, 'nav-link active', 'nav-link', 'nav-link', 'nav-link'
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    if button_id == 'nav-monitor':
        return '/monitor', 'nav-link active', 'nav-link', 'nav-link', 'nav-link'
    elif button_id == 'nav-analytics':
        return '/analytics', 'nav-link', 'nav-link active', 'nav-link', 'nav-link'
    elif button_id == 'nav-security':
        return '/security', 'nav-link', 'nav-link', 'nav-link active', 'nav-link'
    elif button_id == 'nav-3d':
        return '/3d', 'nav-link', 'nav-link', 'nav-link', 'nav-link active'
    
    return current_path, 'nav-link active', 'nav-link', 'nav-link', 'nav-link'


@app.callback(
    Output('live-map', 'figure'),
    [Input('active-flights-count', 'children')]
)
def update_live_map(_):
    fig = go.Figure()
    
    lats = np.random.uniform(30, 50, 50)
    lons = np.random.uniform(-120, -80, 50)
    
    fig.add_trace(go.Scattergeo(
        lat=lats,
        lon=lons,
        mode='markers',
        marker=dict(
            size=8,
            color='rgba(66, 153, 225, 0.8)',
            line=dict(color='rgba(255, 255, 255, 0.5)', width=1)
        ),
        hovertemplate='<b>Flight</b>: %{text}<br><extra></extra>',
        text=[f'FL{i:03d}' for i in range(50)]
    ))
    
    fig.update_geos(
        showland=True,
        landcolor='rgba(30, 30, 50, 1)',
        showocean=True,
        oceancolor='rgba(15, 15, 35, 1)',
        showcountries=True,
        countrycolor='rgba(66, 153, 225, 0.3)',
        projection_type='orthographic',
        center=dict(lat=40, lon=-100)
    )
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=0, b=0),
        height=400
    )
    
    return fig


if __name__ == '__main__':
    app.run(debug=settings.DEBUG, host=settings.VISUALIZATION_HOST, port=settings.VISUALIZATION_PORT)
