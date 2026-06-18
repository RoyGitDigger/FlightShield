from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
from pathlib import Path


class Settings(BaseSettings):
    PROJECT_NAME: str = "FlightShield"
    VERSION: str = "1.0.0"
    
    BASE_DIR: Path = Field(default=Path(__file__).parent.parent)
    DATA_DIR: Path = Field(default=Path(__file__).parent.parent / "data")
    RAW_DATA_DIR: Path = Field(default=Path(__file__).parent.parent / "data" / "raw")
    PROCESSED_DATA_DIR: Path = Field(default=Path(__file__).parent.parent / "data" / "processed")
    MODELS_DIR: Path = Field(default=Path(__file__).parent.parent / "models")
    
    OPENSKY_API_URL: str = "https://opensky-network.org/api"
    OPENSKY_USERNAME: Optional[str] = None
    OPENSKY_PASSWORD: Optional[str] = None
    
    DATABASE_URL: str = "sqlite:///flightshield.db"
    
    ML_MODEL_PATH: Path = Field(default=Path(__file__).parent.parent / "models")
    ISOLATION_FOREST_CONTAMINATION: float = 0.1
    LSTM_SEQUENCE_LENGTH: int = 50
    LSTM_HIDDEN_SIZE: int = 128
    LSTM_NUM_LAYERS: int = 2
    LSTM_DROPOUT: float = 0.2
    
    VISUALIZATION_PORT: int = 8050
    VISUALIZATION_HOST: str = "0.0.0.0"
    DEBUG: bool = False
    
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "flightshield.log"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
