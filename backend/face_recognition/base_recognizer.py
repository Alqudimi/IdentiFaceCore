"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Base abstract class for face recognition implementations.
This provides a unified interface for different face recognition libraries.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Dict, Any
import numpy as np

class BaseFaceRecognizer(ABC):
    """Abstract base class for face recognition implementations."""
    
    def __init__(self):
        """Initialize the face recognizer."""
        self.model_loaded = False
        self.embedding_dimension = 512  # Default dimension
    
    @abstractmethod
    def load_model(self) -> bool:
        """
        Load the face recognition model.
        
        Returns:
            bool: True if model loaded successfully, False otherwise.
        """
        pass
    
    @abstractmethod
    def get_embedding(self, face_image: np.ndarray) -> Optional[List[float]]:
        """
        Extract face embedding from a preprocessed face image.
        
        Args:
            face_image: Preprocessed and aligned face image as numpy array.
            
        Returns:
            List[float]: Face embedding vector, or None if extraction failed.
        """
        pass
    
    @abstractmethod
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in an image.
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            List[Tuple[int, int, int, int]]: List of bounding boxes (x, y, w, h).
        """
        pass
    
    @abstractmethod
    def align_face(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """
        Align and crop face from image using bounding box.
        
        Args:
            image: Input image as numpy array.
            bbox: Bounding box coordinates (x, y, w, h).
            
        Returns:
            np.ndarray: Aligned face image, or None if alignment failed.
        """
        pass
    
    def get_landmarks(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[Dict[str, Any]]:
        """
        Extract facial landmarks for a given bounding box.
        
        Args:
            image: Input image as numpy array.
            bbox: Bounding box coordinates (x, y, w, h).
            
        Returns:
            Optional[Dict[str, Any]]: Facial landmarks, or None if not supported/failed.
        """
        return None
    
    def preprocess_face(self, face_image: np.ndarray) -> np.ndarray:
        """
        Preprocess face image for embedding extraction.
        
        Args:
            face_image: Face image as numpy array.
            
        Returns:
            np.ndarray: Preprocessed face image.
        """
        # Default preprocessing: normalize to [0, 1] and resize
        if face_image.dtype != np.float32:
            face_image = face_image.astype(np.float32) / 255.0
        
        return face_image
    
    def is_model_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model_loaded
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this recognizer."""
        return self.embedding_dimension
    
    def process_image(self, image: np.ndarray) -> List[List[float]]:
        """
        Complete pipeline: detect faces, align, and extract embeddings.
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            List[List[float]]: List of face embeddings found in the image.
        """
        if not self.is_model_loaded():
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        embeddings = []
        
        # Detect faces
        faces = self.detect_faces(image)
        
        for bbox in faces:
            # Align face
            aligned_face = self.align_face(image, bbox)
            
            if aligned_face is not None:
                # Preprocess
                preprocessed_face = self.preprocess_face(aligned_face)
                
                # Extract embedding
                embedding = self.get_embedding(preprocessed_face)
                
                if embedding is not None:
                    embeddings.append(embedding)
        
        return embeddings

