"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

RetinaFace detector implementation.
Single-Shot Multi-Level Face Localisation for high-accuracy face detection.
"""

import numpy as np
from typing import List, Tuple, Optional
import cv2
import logging

try:
    from retinaface import RetinaFace
except ImportError:
    RetinaFace = None

logger = logging.getLogger("IdentiFaceCore.RetinaFace")

class RetinaFaceDetector:
    """RetinaFace detector for high-accuracy face detection and landmark extraction."""
    
    def __init__(self, confidence_threshold: float = 0.9, model_name: str = 'retinaface'):
        """
        Initialize RetinaFace detector.
        
        Args:
            confidence_threshold: Minimum confidence threshold for face detection.
            model_name: RetinaFace model name.
        """
        if RetinaFace is None:
            raise ImportError("RetinaFace library not installed. Please install with: pip install retina-face")
        
        self.confidence_threshold = confidence_threshold
        self.model_name = model_name
        self.loaded = False
        
    def load_model(self) -> bool:
        """
        Load RetinaFace model.
        
        Returns:
            bool: True if model loaded successfully, False otherwise.
        """
        try:
            logger.info("Loading RetinaFace model")
            
            # RetinaFace loads model automatically on first use
            # We'll test it with a dummy image to ensure it's working
            dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
            _ = RetinaFace.detect_faces(dummy_image)
            
            self.loaded = True
            logger.info("RetinaFace model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load RetinaFace model: {str(e)}")
            self.loaded = False
            return False
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in image using RetinaFace.
        
        Args:
            image: Input image as numpy array (BGR format).
            
        Returns:
            List[Tuple[int, int, int, int]]: List of bounding boxes (x, y, w, h).
        """
        if not self.loaded:
            raise RuntimeError("RetinaFace model not loaded")
        
        try:
            # RetinaFace expects RGB format
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            faces = RetinaFace.detect_faces(rgb_image)
            
            bboxes = []
            
            if isinstance(faces, dict):
                for face_key, face_data in faces.items():
                    confidence = face_data.get('score', 0.0)
                    
                    if confidence >= self.confidence_threshold:
                        facial_area = face_data['facial_area']
                        x1, y1, x2, y2 = facial_area
                        
                        # Convert to (x, y, w, h) format
                        x = int(x1)
                        y = int(y1)
                        w = int(x2 - x1)
                        h = int(y2 - y1)
                        
                        # Ensure coordinates are within image bounds
                        x = max(0, x)
                        y = max(0, y)
                        w = min(w, image.shape[1] - x)
                        h = min(h, image.shape[0] - y)
                        
                        bboxes.append((x, y, w, h))
            
            return bboxes
            
        except Exception as e:
            logger.error(f"Face detection failed: {str(e)}")
            return []
    
    def detect_faces_with_landmarks(self, image: np.ndarray) -> List[dict]:
        """
        Detect faces with landmarks using RetinaFace.
        
        Args:
            image: Input image as numpy array (BGR format).
            
        Returns:
            List[dict]: List of detection results with bboxes, landmarks, and confidence.
        """
        if not self.loaded:
            raise RuntimeError("RetinaFace model not loaded")
        
        try:
            # RetinaFace expects RGB format
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            faces = RetinaFace.detect_faces(rgb_image)
            
            detections = []
            
            if isinstance(faces, dict):
                for face_key, face_data in faces.items():
                    confidence = face_data.get('score', 0.0)
                    
                    if confidence >= self.confidence_threshold:
                        facial_area = face_data['facial_area']
                        landmarks = face_data['landmarks']
                        
                        x1, y1, x2, y2 = facial_area
                        
                        # Convert to (x, y, w, h) format
                        x = int(x1)
                        y = int(y1)
                        w = int(x2 - x1)
                        h = int(y2 - y1)
                        
                        # Ensure coordinates are within image bounds
                        x = max(0, x)
                        y = max(0, y)
                        w = min(w, image.shape[1] - x)
                        h = min(h, image.shape[0] - y)
                        
                        # Convert landmarks to MTCNN-like format for consistency
                        landmarks_dict = {
                            'left_eye': landmarks['left_eye'],
                            'right_eye': landmarks['right_eye'],
                            'nose': landmarks['nose'],
                            'mouth_left': landmarks['mouth_left'],
                            'mouth_right': landmarks['mouth_right']
                        }
                        
                        detection = {
                            'bbox': (x, y, w, h),
                            'landmarks': landmarks_dict,
                            'confidence': confidence
                        }
                        
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            logger.error(f"Face detection with landmarks failed: {str(e)}")
            return []
    
    def align_face(self, image: np.ndarray, landmarks: dict, 
                   target_size: Tuple[int, int] = (112, 112)) -> Optional[np.ndarray]:
        """
        Align face using landmarks from RetinaFace.
        
        Args:
            image: Input image as numpy array.
            landmarks: Facial landmarks dictionary from RetinaFace.
            target_size: Target size for aligned face.
            
        Returns:
            np.ndarray: Aligned face image, or None if alignment failed.
        """
        try:
            # Extract eye coordinates
            left_eye = landmarks['left_eye']
            right_eye = landmarks['right_eye']
            
            # Calculate angle between eyes
            dy = right_eye[1] - left_eye[1]
            dx = right_eye[0] - left_eye[0]
            angle = np.degrees(np.arctan2(dy, dx))
            
            # Calculate center point between eyes
            center_x = (left_eye[0] + right_eye[0]) // 2
            center_y = (left_eye[1] + right_eye[1]) // 2
            
            # Get rotation matrix
            rotation_matrix = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)
            
            # Apply rotation
            rotated = cv2.warpAffine(image, rotation_matrix, (image.shape[1], image.shape[0]))
            
            # Calculate new eye positions after rotation
            eye_center = np.array([center_x, center_y, 1])
            new_center = rotation_matrix.dot(eye_center)
            
            # Calculate crop region based on eye distance
            eye_distance = np.sqrt((right_eye[0] - left_eye[0])**2 + (right_eye[1] - left_eye[1])**2)
            crop_size = int(eye_distance * 2.5)  # Adjust multiplier as needed
            
            x1 = max(0, int(new_center[0] - crop_size // 2))
            y1 = max(0, int(new_center[1] - crop_size // 2))
            x2 = min(rotated.shape[1], x1 + crop_size)
            y2 = min(rotated.shape[0], y1 + crop_size)
            
            # Crop face
            cropped = rotated[y1:y2, x1:x2]
            
            # Resize to target size
            aligned = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)
            
            return aligned
            
        except Exception as e:
            logger.error(f"Face alignment failed: {str(e)}")
            return None
    
    def is_loaded(self) -> bool:
        """Check if RetinaFace model is loaded."""
        return self.loaded

