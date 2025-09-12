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
    
    # Face Recognition Library Selection
    FACE_RECOGNITION_LIBRARY: Literal["InsightFace", "DeepFace"] = os.getenv(
        "FACE_RECOGNITION_LIBRARY", "InsightFace"
    )
    
    # Milvus Configuration
    MILVUS_HOST: str = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT: int = int(os.getenv("MILVUS_PORT", "19530"))
    MILVUS_COLLECTION_NAME: str = os.getenv("MILVUS_COLLECTION_NAME", "face_embeddings")
    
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
    
    # Logging Configuration
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.getenv("LOG_FILE", "logs/identifacecore.log")
    
    @classmethod
    def validate_config(cls) -> bool:
        """Validate configuration settings."""
        if cls.FACE_RECOGNITION_LIBRARY not in ["InsightFace", "DeepFace"]:
            raise ValueError(f"Invalid FACE_RECOGNITION_LIBRARY: {cls.FACE_RECOGNITION_LIBRARY}")
        
        if cls.SIMILARITY_METRIC not in ["cosine", "euclidean"]:
            raise ValueError(f"Invalid SIMILARITY_METRIC: {cls.SIMILARITY_METRIC}")
        
        if cls.FACE_DETECTOR not in ["MTCNN", "RetinaFace"]:
            raise ValueError(f"Invalid FACE_DETECTOR: {cls.FACE_DETECTOR}")
        
        if not (0.0 <= cls.RECOGNITION_THRESHOLD <= 1.0):
            raise ValueError(f"RECOGNITION_THRESHOLD must be between 0.0 and 1.0: {cls.RECOGNITION_THRESHOLD}")
        
        return True

# Validate configuration on import
Config.validate_config()

