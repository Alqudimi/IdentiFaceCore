"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Configuration module for IdentiFaceCore system.
This module handles all centralized configuration settings.
"""

import os
from typing import Literal
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Central configuration class for IdentiFaceCore system."""
    
    # Application identity
    APP_NAME: str = "IdentiFaceCore"
    APP_VERSION: str = "1.1.0"
    APP_AUTHOR: str = "Abdulaziz Mohammed Alqudimi"
    APP_AUTHOR_EMAIL: str = "abodx1234freey@gmail.com"
    APP_ORGANIZATION: str = "Alqudimi Technology"
    
    # Face Recognition Library Selection
    # "Auto" picks the best available library at runtime:
    #   InsightFace -> DeepFace -> HaarFace (always available, offline)
    FACE_RECOGNITION_LIBRARY: str = os.getenv(
        "FACE_RECOGNITION_LIBRARY", "Auto"
    )
    
    # Storage backend: "milvus" (production) or "local" (zero-setup SQLite)
    VECTOR_STORE_BACKEND: str = os.getenv("VECTOR_STORE_BACKEND", "auto")
    
    # Milvus Configuration
    MILVUS_HOST: str = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT: int = int(os.getenv("MILVUS_PORT", "19530"))
    MILVUS_COLLECTION_NAME: str = os.getenv("MILVUS_COLLECTION_NAME", "face_embeddings")
    
    # Local store configuration (used when VECTOR_STORE_BACKEND=local)
    LOCAL_DB_PATH: str = os.getenv("LOCAL_DB_PATH", "data/identifacecore.db")
    
    # Embedding Configuration
    EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "512"))
    SIMILARITY_METRIC: Literal["cosine", "euclidean"] = os.getenv(
        "SIMILARITY_METRIC", "cosine"
    )
    RECOGNITION_THRESHOLD: float = float(os.getenv("RECOGNITION_THRESHOLD", "0.6"))
    
    # Face Detection Configuration
    FACE_DETECTOR: Literal["MTCNN", "RetinaFace"] = os.getenv("FACE_DETECTOR", "MTCNN")
    MIN_FACE_SIZE: int = int(os.getenv("MIN_FACE_SIZE", "40"))
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.9"))
    
    # Flask Configuration
    FLASK_HOST: str = os.getenv("FLASK_HOST", "0.0.0.0")
    FLASK_PORT: int = int(os.getenv("FLASK_PORT", "5000"))
    FLASK_DEBUG: bool = os.getenv("FLASK_DEBUG", "False").lower() == "true"
    
    # Security Configuration
    # API_KEY: when set, all endpoints except /health require the key
    # (X-API-Key header or Authorization: Bearer <key>). Empty = auth off.
    API_KEY: str = os.getenv("API_KEY", "")
    RATE_LIMIT_REQUESTS: int = int(os.getenv("RATE_LIMIT_REQUESTS", "100"))
    RATE_LIMIT_WINDOW: int = int(os.getenv("RATE_LIMIT_WINDOW", "60"))
    # Maximum accepted base64 image payload size in bytes (10 MB default)
    MAX_IMAGE_PAYLOAD_BYTES: int = int(os.getenv("MAX_IMAGE_PAYLOAD_BYTES", str(10 * 1024 * 1024)))
    
    # Logging Configuration
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.getenv("LOG_FILE", "logs/identifacecore.log")
    
    @classmethod
    def validate_config(cls) -> bool:
        """Validate configuration settings."""
        valid_libraries = ["InsightFace", "DeepFace", "Auto", "HaarFace"]
        if cls.FACE_RECOGNITION_LIBRARY not in valid_libraries:
            raise ValueError(f"Invalid FACE_RECOGNITION_LIBRARY: {cls.FACE_RECOGNITION_LIBRARY}. Must be one of {valid_libraries}")
        
        valid_backends = ["milvus", "local", "auto"]
        if cls.VECTOR_STORE_BACKEND not in valid_backends:
            raise ValueError(f"Invalid VECTOR_STORE_BACKEND: {cls.VECTOR_STORE_BACKEND}. Must be one of {valid_backends}")
        
        if cls.SIMILARITY_METRIC not in ["cosine", "euclidean"]:
            raise ValueError(f"Invalid SIMILARITY_METRIC: {cls.SIMILARITY_METRIC}")
        
        if cls.FACE_DETECTOR not in ["MTCNN", "RetinaFace"]:
            raise ValueError(f"Invalid FACE_DETECTOR: {cls.FACE_DETECTOR}")
        
        if not (0.0 <= cls.RECOGNITION_THRESHOLD <= 1.0):
            raise ValueError(f"RECOGNITION_THRESHOLD must be between 0.0 and 1.0: {cls.RECOGNITION_THRESHOLD}")
        
        if not (0.0 <= cls.CONFIDENCE_THRESHOLD <= 1.0):
            raise ValueError(f"CONFIDENCE_THRESHOLD must be between 0.0 and 1.0: {cls.CONFIDENCE_THRESHOLD}")
        
        if cls.EMBEDDING_DIMENSION <= 0:
            raise ValueError(f"EMBEDDING_DIMENSION must be positive: {cls.EMBEDDING_DIMENSION}")
        
        if cls.RATE_LIMIT_REQUESTS <= 0 or cls.RATE_LIMIT_WINDOW <= 0:
            raise ValueError("RATE_LIMIT_REQUESTS and RATE_LIMIT_WINDOW must be positive")
        
        return True

# Validate configuration on import
Config.validate_config()
