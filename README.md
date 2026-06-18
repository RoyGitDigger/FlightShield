# FlightShield

Aviation Analytics and Security Platform for ADS-B Spoofing Detection and Flight Data Analysis

## Abstract

FlightShield is a modular aviation analytics framework designed for ADS-B signal integrity verification and flight test data analysis. The system implements dual-pipeline architecture: FlightShield for real-time ADS-B spoofing detection using ensemble machine learning, and MissionViz for comprehensive flight test data analytics with cryptographic data provenance. The platform provides real-time monitoring, 3D trajectory visualization, and anomaly detection capabilities for aviation security applications.

## Architecture

### System Components

**FlightShield Module**
- OpenSky Network API integration for real-time ADS-B data acquisition
- Synthetic spoofing pattern generation for ML model training and validation
- Feature engineering pipeline with kinematic, statistical, and physics-based feature extraction
- Ensemble ML detection: Isolation Forest (unsupervised) and LSTM with attention mechanism (sequence-based)
- Kalman filter residual analysis and multilateration validation
- WebSocket-based real-time data streaming and alert system

**MissionViz Module**
- Multi-format data ingestion supporting CSV, JSON, XML, and FlightGear simulator logs
- Automated flight phase detection using state machine logic
- Telemetry anomaly detection with statistical thresholding
- Hash-chain based data integrity verification with SHA-256
- Digital signature support for audit trail validation
- 3D trajectory visualization with Plotly and attitude vector rendering

**Dashboard Interface**
- Dash-based web application with Bootstrap styling
- Real-time flight monitoring with geospatial mapping
- Interactive 3D trajectory visualization with configurable color-coding
- Phase timeline and anomaly heatmap visualization
- Security testing interface for spoofing pattern injection

## Technical Specifications

### ML Model Configuration

**Isolation Forest**
- Contamination parameter: 0.1 (configurable)
- Number of estimators: 200
- Max samples: auto
- Random state: 42 for reproducibility
- Feature space: kinematic derivatives, statistical moments, physics constraints

**LSTM Detector**
- Architecture: 2-layer LSTM with attention mechanism
- Sequence length: 50 timesteps
- Hidden dimension: 128 units
- Dropout rate: 0.2
- Optimizer: Adam with learning rate 0.001
- Loss function: Binary cross-entropy
- Batch size: 32

### Feature Engineering Pipeline

**Kinematic Features**
- Velocity derivatives (acceleration, jerk)
- Vertical rate derivatives
- Heading change rate
- Ground speed variance
- Altitude rate of change

**Statistical Features**
- Rolling window statistics (mean, std, skew, kurtosis)
- Z-score anomalies
- Interquartile range outliers
- Moving average deviations

**Physics-Based Features**
- Kinematic consistency checks
- Energy conservation validation
- Flight envelope violations
- Turn rate vs. bank angle correlation

**Trajectory Features**
- Curvature and path deviation
- Waypoint proximity analysis
- Flight plan adherence metrics
- Trajectory smoothness indices

### Data Integrity Mechanism

**Hash-Chain Provenance**
- SHA-256 hashing for each telemetry record
- Sequential hash chaining for tamper detection
- Merkle tree structure for efficient verification
- Audit log with cryptographic signatures

**Tampering Detection**
- Hash validation against stored chain
- Digital signature verification using RSA-2048
- Timestamp-based integrity checks
- Anomaly flagging for inconsistent records

## Installation

### Prerequisites

- Python 3.9 or higher
- pip package manager
- SQLite3 (bundled with Python)
- OpenSky Network API credentials (optional for extended features)

### Setup Procedure

```bash
# Clone repository
git clone https://github.com/yourusername/FlightShield.git
cd FlightShield

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Initialize database schema
python main.py init
```

### Configuration

Create `.env` file in project root:

```env
OPENSKY_API_URL=https://opensky-network.org/api
OPENSKY_USERNAME=
OPENSKY_PASSWORD=
DATABASE_URL=sqlite:///flightshield.db
VISUALIZATION_PORT=8050
VISUALIZATION_HOST=0.0.0.0
DEBUG=False
LOG_LEVEL=INFO
```

## Usage

### Command Line Interface

```bash
# Launch web dashboard
python main.py dashboard

# Start real-time monitoring service
python main.py monitor

# Train ML models with synthetic data
python main.py train

# Analyze flight data file
python main.py analyze path/to/flight_data.csv

# Initialize database
python main.py init
```

### API Usage

**Data Collection**
```python
from src.flightshield.data_collector import OpenSkyCollector

collector = OpenSkyCollector()
result = collector.get_states(bbox=(min_lat, max_lat, min_lon, max_lon))
```

**Feature Extraction**
```python
from src.flightshield.features import FeatureEngineer

engineer = FeatureEngineer()
features_df = engineer.extract_features(flight_df)
```

**Anomaly Detection**
```python
from src.flightshield.models import SpoofingDetector

detector = SpoofingDetector()
detector.load_models('models/')
predictions = detector.predict_isolation_forest(features)
```

**Data Integrity Verification**
```python
from src.missionviz.data_integrity import DataIntegrityManager

manager = DataIntegrityManager()
df_with_chain = manager.create_hash_chain(flight_df)
is_valid = manager.verify_hash_chain(df_with_chain)
```

## Performance Characteristics

- Real-time processing latency: <100ms per record
- Concurrent flight track capacity: 1000+
- WebSocket throughput: 1000+ messages/second
- Dashboard response time: <500ms
- ML inference latency: <50ms per record
- Database query time: <10ms for typical queries

## Security Considerations

**ADS-B Spoofing Patterns**
- Position Jump: Instantaneous coordinate displacement
- Velocity Spike: Kinematic envelope violation
- Altitude Anomaly: Vertical rate inconsistency
- Trajectory Deviation: Course manipulation
- Ghost Aircraft: Duplicate transponder signals
- Meander: Sinusoidal path injection
- Teleport: Signal disappearance/reappearance

**Data Integrity**
- Cryptographic hash chaining prevents post-mission tampering
- Digital signatures authenticate data provenance
- Audit logging provides non-repudiation
- Hash verification detects unauthorized modifications

## License

MIT License - See LICENSE file for details

## Contributing

See CONTRIBUTING.md for contribution guidelines and code standards.

## Citation

```bibtex
@software{flightshield,
  title={FlightShield: Aviation Analytics and Security Platform},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/FlightShield}
}
```
