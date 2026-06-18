from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, Boolean, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
from config.settings import settings
import hashlib

Base = declarative_base()


class FlightRecord(Base):
    __tablename__ = 'flight_records'
    
    id = Column(Integer, primary_key=True)
    icao24 = Column(String(24), index=True)
    callsign = Column(String(16), index=True)
    timestamp = Column(DateTime, index=True)
    latitude = Column(Float)
    longitude = Column(Float)
    altitude = Column(Float)
    velocity = Column(Float)
    heading = Column(Float)
    vertical_rate = Column(Float)
    on_ground = Column(Boolean)
    data_hash = Column(String(64))
    previous_hash = Column(String(64))
    is_spoofed = Column(Boolean, default=False)
    anomaly_score = Column(Float)
    
    telemetry = relationship("TelemetryData", back_populates="flight", cascade="all, delete-orphan")
    anomalies = relationship("AnomalyRecord", back_populates="flight", cascade="all, delete-orphan")


class TelemetryData(Base):
    __tablename__ = 'telemetry_data'
    
    id = Column(Integer, primary_key=True)
    flight_id = Column(Integer, ForeignKey('flight_records.id'))
    timestamp = Column(DateTime, index=True)
    pitch = Column(Float)
    roll = Column(Float)
    yaw = Column(Float)
    airspeed = Column(Float)
    throttle = Column(Float)
    engine_rpm = Column(Float)
    fuel_flow = Column(Float)
    data_hash = Column(String(64))
    
    flight = relationship("FlightRecord", back_populates="telemetry")


class AnomalyRecord(Base):
    __tablename__ = 'anomaly_records'
    
    id = Column(Integer, primary_key=True)
    flight_id = Column(Integer, ForeignKey('flight_records.id'))
    timestamp = Column(DateTime, index=True)
    anomaly_type = Column(String(50))
    severity = Column(String(20))
    description = Column(Text)
    confidence = Column(Float)
    
    flight = relationship("FlightRecord", back_populates="anomalies")


class ModelMetrics(Base):
    __tablename__ = 'model_metrics'
    
    id = Column(Integer, primary_key=True)
    model_name = Column(String(100), index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)
    auc_roc = Column(Float)
    training_samples = Column(Integer)
    parameters = Column(Text)


engine = create_engine(settings.DATABASE_URL, echo=settings.DEBUG)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def compute_hash(data: dict, previous_hash: str = None) -> str:
    hash_string = str(data) + (previous_hash or "")
    return hashlib.sha256(hash_string.encode()).hexdigest()
