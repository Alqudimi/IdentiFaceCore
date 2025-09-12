"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Data models for IdentiFaceCore system.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import uuid
from datetime import datetime

class FaceEmbedding(BaseModel):
    """Model for face embedding data."""
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique identifier for the embedding")
    vector: List[float] = Field(..., description="Face embedding vector")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation timestamp")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

class FaceRegistrationRequest(BaseModel):
    """Model for face registration request."""
    
    image_data: str = Field(..., description="Base64 encoded image data")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata")

class FaceRegistrationResponse(BaseModel):
    """Model for face registration response."""
    
    success: bool = Field(..., description="Registration success status")
    embedding_id: Optional[str] = Field(default=None, description="Generated embedding ID")
    message: str = Field(..., description="Response message")

class FaceRecognitionRequest(BaseModel):
    """Model for face recognition request."""
    
    image_data: str = Field(..., description="Base64 encoded image data")
    top_k: int = Field(default=5, description="Number of top matches to return")

class FaceMatch(BaseModel):
    """Model for a single face match result."""
    
    embedding_id: str = Field(..., description="Matched embedding ID")
    similarity_score: float = Field(..., description="Similarity score")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Associated metadata")

class FaceRecognitionResponse(BaseModel):
    """Model for face recognition response."""
    
    success: bool = Field(..., description="Recognition success status")
    matches: List[FaceMatch] = Field(default=[], description="List of face matches")
    message: str = Field(..., description="Response message")

class HealthResponse(BaseModel):
    """Model for health check response."""
    
    status: str = Field(..., description="System status")
    timestamp: datetime = Field(default_factory=datetime.now, description="Health check timestamp")
    version: str = Field(default="1.0.0", description="System version")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

