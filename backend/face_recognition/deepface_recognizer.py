"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

DeepFace implementation for face recognition.
Supports multiple models including FaceNet, ArcFace, and others.
"""

import numpy as np
from typing import List, Optional, Tuple
import cv2
import logging

try:
    from deepface import DeepFace
    from deepface.detectors import FaceDetector
    from deepface.commons import functions
except ImportError:
    DeepFace = None

from .base_recognizer import BaseFaceRecognizer

logger = logging.getLogger("IdentiFaceCore.DeepFace")

class DeepFaceRecognizer(BaseFaceRecognizer):
    """DeepFace implementation for face recognition."""
    
    def __init__(self, model_name: str = 'ArcFace', detector_backend: str = 'mtcnn'):
        """
        Initialize DeepFace recognizer.
        
        Args:
            model_name: DeepFace model name (ArcFace, Facenet, VGG-Face, etc.).
            detector_backend: Face detector backend (mtcnn, opencv, retinaface, etc.).
        """
        super().__init__()
        
        if DeepFace is None:
            raise ImportError("DeepFace library not installed. Please install with: pip install deepface")
        
        self.model_name = model_name
        self.detector_backend = detector_backend
        
        # Set embedding dimensions based on model
        self.embedding_dimensions = {
            'VGG-Face': 2622,
            'Facenet': 128,
            'Facenet512': 512,
            'OpenFace': 128,
            'DeepFace': 4096,
            'DeepID': 160,
            'ArcFace': 512,
            'Dlib': 128,
            'SFace': 128
        }
        
        self.embedding_dimension = self.embedding_dimensions.get(model_name, 512)
        
    def load_model(self) -> bool:
        """Load DeepFace model."""
        try:
            logger.info(f"Loading DeepFace model: {self.model_name}")
            
            # Pre-load the model by running a dummy prediction
            dummy_image = np.zeros((224, 224, 3), dtype=np.uint8)
            
            # This will download and load the model
            _ = DeepFace.represent(
                img_path=dummy_image,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=False
            )
            
            self.model_loaded = True
            logger.info("DeepFace model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load DeepFace model: {str(e)}")
            self.model_loaded = False
            return False
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces using DeepFace detector.
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            List[Tuple[int, int, int, int]]: List of bounding boxes (x, y, w, h).
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            # Use DeepFace's face detection
            face_objs = DeepFace.extract_faces(
                img_path=image,
                detector_backend=self.detector_backend,
                enforce_detection=False,
                align=False
            )
            
            # Get face regions
            detected_faces = FaceDetector.detect_faces(
                detector_backend=self.detector_backend,
                img=image,
                align=False
            )
            
            bboxes = []
            for face_region in detected_faces:
                x = int(face_region['x'])
                y = int(face_region['y'])
                w = int(face_region['w'])
                h = int(face_region['h'])
                bboxes.append((x, y, w, h))
            
            return bboxes
            
        except Exception as e:
            logger.error(f"Face detection failed: {str(e)}")
            return []
    
    def align_face(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """
        Align face using DeepFace alignment.
        
        Args:
            image: Input image as numpy array.
            bbox: Bounding box coordinates (x, y, w, h).
            
        Returns:
            np.ndarray: Aligned face image, or None if alignment failed.
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            x, y, w, h = bbox
            
            # Extract face region
            face_region = image[y:y+h, x:x+w]
            
            # Use DeepFace's alignment
            aligned_faces = DeepFace.extract_faces(
                img_path=face_region,
                detector_backend=self.detector_backend,
                enforce_detection=False,
                align=True,
                target_size=(224, 224)  # Standard size for most models
            )
            
            if len(aligned_faces) > 0:
                aligned_face = aligned_faces[0]
                # Convert back to uint8 format
                aligned_face = (aligned_face * 255).astype(np.uint8)
                return aligned_face
            
            return None
            
        except Exception as e:
            logger.error(f"Face alignment failed: {str(e)}")
            return None
    
    def get_embedding(self, face_image: np.ndarray) -> Optional[List[float]]:
        """
        Extract face embedding using DeepFace model.
        
        Args:
            face_image: Preprocessed and aligned face image.
            
        Returns:
            List[float]: Face embedding, or None if extraction failed.
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            # Get embedding using DeepFace
            embedding_objs = DeepFace.represent(
                img_path=face_image,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=False
            )
            
            if len(embedding_objs) > 0:
                embedding = embedding_objs[0]['embedding']
                
                # Normalize embedding (L2 normalization)
                embedding = np.array(embedding)
                embedding = embedding / np.linalg.norm(embedding)
                
                return embedding.tolist()
            
            return None
            
        except Exception as e:
            logger.error(f"Embedding extraction failed: {str(e)}")
            return None
    
    def process_image(self, image: np.ndarray) -> List[List[float]]:
        """
        Complete pipeline optimized for DeepFace.
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            List[List[float]]: List of face embeddings found in the image.
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            # Use DeepFace's optimized pipeline
            embedding_objs = DeepFace.represent(
                img_path=image,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=False
            )
            
            embeddings = []
            for embedding_obj in embedding_objs:
                embedding = np.array(embedding_obj['embedding'])
                # Normalize embedding
                embedding = embedding / np.linalg.norm(embedding)
                embeddings.append(embedding.tolist())
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Image processing failed: {str(e)}")
            return []

