import sys
import argparse
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from core.database import init_db
from core.logger import log
from config.settings import settings


def run_dashboard():
    from dashboard.app import app
    
    log.info(f"Starting FlightShield Dashboard on {settings.VISUALIZATION_HOST}:{settings.VISUALIZATION_PORT}")
    app.run(debug=settings.DEBUG, host=settings.VISUALIZATION_HOST, port=settings.VISUALIZATION_PORT)


def run_realtime_monitor():
    import asyncio
    from src.flightshield.realtime_monitor import RealTimeMonitor
    
    monitor = RealTimeMonitor(update_interval=10)
    
    try:
        asyncio.run(monitor.start())
    except KeyboardInterrupt:
        monitor.stop()


def train_models():
    from src.missionviz.data_ingestion import DataPipeline
    from src.flightshield.spoofing_engine import SyntheticSpoofingEngine
    from src.flightshield.features import FeatureEngineer
    from src.flightshield.models import SpoofingDetector
    
    log.info("Generating training data...")
    pipeline = DataPipeline()
    df = pipeline.generate_sample_data(duration_minutes=120)
    
    log.info("Injecting synthetic spoofing patterns...")
    spoofing_engine = SyntheticSpoofingEngine()
    spoofed_df = spoofing_engine.generate_training_dataset(df, num_samples=200)
    
    log.info("Extracting features...")
    feature_engineer = FeatureEngineer()
    features_df = feature_engineer.extract_features(spoofed_df)
    
    log.info("Training models...")
    detector = SpoofingDetector()
    
    feature_cols = [col for col in features_df.columns 
                   if col not in ['timestamp', 'icao24', 'callsign', 'is_spoofed', 'spoofing_pattern', 'spoofing_intensity']]
    
    X = features_df[feature_cols].fillna(0).values
    y = features_df['is_spoofed'].fillna(0).values
    
    iso_metrics = detector.train_isolation_forest(X, feature_cols)
    log.info(f"Isolation Forest metrics: {iso_metrics}")
    
    sequences, labels = feature_engineer.create_sequences(features_df, sequence_length=50)
    if len(sequences) > 0:
        lstm_metrics = detector.train_lstm(sequences, labels, input_size=len(feature_cols), epochs=30)
        log.info(f"LSTM metrics: {lstm_metrics}")
    
    log.info("Saving models...")
    detector.save_models(settings.MODELS_DIR)
    
    log.info("Model training completed successfully")


def analyze_flight(file_path: str):
    from src.missionviz.data_ingestion import DataPipeline
    from src.missionviz.analytics import FlightAnalytics
    from src.missionviz.visualization import TrajectoryVisualizer
    from src.missionviz.data_integrity import DataIntegrityManager
    
    log.info(f"Analyzing flight data from {file_path}")
    
    pipeline = DataPipeline()
    df = pipeline.process_file(Path(file_path))
    
    analytics = FlightAnalytics()
    analysis = analytics.analyze_flight(df)
    
    report = analytics.generate_report(analysis)
    print(report)
    
    integrity_manager = DataIntegrityManager()
    df_with_chain = integrity_manager.create_hash_chain(df)
    integrity_report = integrity_manager.get_integrity_report(df_with_chain)
    
    log.info(f"Data integrity: {'VALID' if integrity_report['is_valid'] else 'INVALID'}")
    log.info(f"Tampered records: {integrity_report['tampered_records']}")


def main():
    parser = argparse.ArgumentParser(description='FlightShield - Aviation Analytics & Security Platform')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    subparsers.add_parser('dashboard', help='Launch the web dashboard')
    subparsers.add_parser('monitor', help='Start real-time monitoring')
    subparsers.add_parser('train', help='Train ML models')
    
    analyze_parser = subparsers.add_parser('analyze', help='Analyze flight data')
    analyze_parser.add_argument('file', help='Path to flight data file')
    
    init_parser = subparsers.add_parser('init', help='Initialize database')
    
    args = parser.parse_args()
    
    if args.command == 'dashboard':
        run_dashboard()
    elif args.command == 'monitor':
        run_realtime_monitor()
    elif args.command == 'train':
        train_models()
    elif args.command == 'analyze':
        analyze_flight(args.file)
    elif args.command == 'init':
        init_db()
        log.info("Database initialized successfully")
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
