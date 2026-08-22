"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

InsightFace implementation for face recognition.
Uses ArcFace model for high-accuracy face embeddings.
"""

import numpy as np
from typing import List, Optional, Tuple, Dict, Any
import cv2
import logging

try:
    import insightface
    from insightface.app import FaceAnalysis
    from insightface.data import get_image as ins_get_image
except ImportError:
    insightface = None

from .base_recognizer import BaseFaceRecognizer

logger = logging.getLogger("IdentiFaceCore.InsightFace")

class InsightFaceRecognizer(BaseFaceRecognizer):
    """InsightFace implementation for face recognition."""
    
    def __init__(self, model_name: str = 'buffalo_l', providers: List[str] = None):
        """
        Initialize InsightFace recognizer.
        
        Args:
            model_name: InsightFace model name (default: buffalo_l for ArcFace).
            providers: ONNX providers for inference (default: ['CPUExecutionProvider']).
        """
        super().__init__()
        
        if insightface is None:
            raise ImportError("InsightFace library not installed. Please install with: pip install insightface")
        
        self.model_name = model_name
        self.providers = providers or ['CPUExecutionProvider']
        self.app = None
        self.embedding_dimension = 512  # ArcFace produces 512-dimensional embeddings
        
    def load_model(self) -> bool:
        """Load InsightFace model."""
        try:
            logger.info(f"Loading InsightFace model: {self.model_name}")
            
            # Initialize FaceAnalysis
            self.app = FaceAnalysis(
                name=self.model_name,
                providers=self.providers
            )
            
            # Prepare model with input size
            self.app.prepare(ctx_id=0, det_size=(640, 640))
            
            self.model_loaded = True
            logger.info("InsightFace model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load InsightFace model: {str(e)}")
            self.model_loaded = False
            return False
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces using InsightFace detector.
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            List[Tuple[int, int, int, int]]: List of bounding boxes (x, y, w, h).
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            # Get faces from InsightFace
            faces = self.app.get(image)
            
            bboxes = []
            for face in faces:
                bbox = face.bbox.astype(int)
                x, y, x2, y2 = bbox
                w = x2 - x
                h = y2 - y
                bboxes.append((x, y, w, h))
            
            return bboxes
            
        except Exception as e:
            logger.error(f"Face detection failed: {str(e)}")
            return []
    
    def align_face(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """
        Align face using InsightFace landmarks.
        
        Args:
            image: Input image as numpy array.
            bbox: Bounding box coordinates (x, y, w, h).
            
        Returns:
            np.ndarray: Aligned face image, or None if alignment failed.
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            # Get faces with landmarks
            faces = self.app.get(image)
            
            # Find the face that matches the bounding box
            x, y, w, h = bbox
            target_bbox = [x, y, x + w, y + h]
            
            best_face = None
            min_distance = float('inf')
            
            for face in faces:
                face_bbox = face.bbox.astype(int)
                # Calculate IoU or distance to find matching face
                distance = np.sum(np.abs(face_bbox - target_bbox))
                if distance < min_distance:
                    min_distance = distance
                    best_face = face
            if best_face is not None:
                # Use InsightFace's built-in alignment (112x112)
                from insightface.utils import face_align
                aligned_face = face_align.norm_crop(image, landmark=best_face.kps, image_size=112)
                return aligned_face
            return None
            
        except Exception as e:
            logger.error(f"Face alignment failed: {str(e)}")
            return None
    
    def get_landmarks(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[Dict[str, Any]]:
        """Extract landmarks using InsightFace."""
        if not self.model_loaded:
            return None
        try:
            faces = self.app.get(image)
            x, y, w, h = bbox
            target_bbox = [x, y, x + w, y + h]
            best_face = None
            min_distance = float('inf')
            for face in faces:
                face_bbox = face.bbox.astype(int)
                distance = np.sum(np.abs(face_bbox - target_bbox))
                if distance < min_distance:
                    min_distance = distance
                    best_face = face
            
            if best_face is not None:
                return {
                    "kps": best_face.kps.tolist(),
                    "landmark_3d_68": best_face.landmark_3d_68.tolist() if hasattr(best_face, 'landmark_3d_68') else None,
                    "pose": best_face.pose.tolist() if hasattr(best_face, 'pose') else None
                }
            return None
        except Exception as e:
            logger.error(f"Landmark extraction failed: {str(e)}")
            return None

    def get_embedding(self, face_image: np.ndarray) -> Optional[List[float]]:
        """
        Extract face embedding using InsightFace ArcFace model.
        
        Args:
            face_image: Preprocessed and aligned face image.
            
        Returns:
            List[float]: 512-dimensional face embedding, or None if extraction failed.
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            # Ensure image is in correct format
            if face_image.dtype == np.float32:
                face_image = (face_image * 255).astype(np.uint8)
            
            # Get faces and extract embedding
            faces = self.app.get(face_image)
            
            if len(faces) > 0:
                # Use the first detected face
                embedding = faces[0].embedding
                
                # Normalize embedding (L2 normalization)
                embedding = embedding / np.linalg.norm(embedding)
                
                return embedding.tolist()
            
            return None
            
        except Exception as e:
            logger.error(f"Embedding extraction failed: {str(e)}")
            return None
    
    def process_image(self, image: np.ndarray) -> List[List[float]]:
        """
        Complete pipeline optimized for InsightFace.
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            List[List[float]]: List of face embeddings found in the image.
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        try:
            # Use InsightFace's optimized pipeline
            faces = self.app.get(image)
            
            embeddings = []
            for face in faces:
                # Extract normalized embedding
                embedding = face.embedding
                embedding = embedding / np.linalg.norm(embedding)
                embeddings.append(embedding.tolist())
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Image processing failed: {str(e)}")
            return []

