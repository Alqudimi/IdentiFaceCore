"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

MTCNN face detector implementation.
Multi-task Cascaded Convolutional Networks for face detection and alignment.
"""

import numpy as np
from typing import List, Tuple, Optional
import cv2
import logging

try:
    from mtcnn import MTCNN
except ImportError:
    MTCNN = None

logger = logging.getLogger("IdentiFaceCore.MTCNN")

class MTCNNDetector:
    """MTCNN face detector for face detection and landmark extraction."""
    
    def __init__(self, min_face_size: int = 40, scale_factor: float = 0.709, 
                 steps_threshold: List[float] = None):
        """
        Initialize MTCNN detector.
        
        Args:
            min_face_size: Minimum face size to detect.
            scale_factor: Scale factor for image pyramid.
            steps_threshold: Thresholds for the three stages [P-Net, R-Net, O-Net].
        """
        if MTCNN is None:
            raise ImportError("MTCNN library not installed. Please install with: pip install mtcnn")
        
        self.min_face_size = min_face_size
        self.scale_factor = scale_factor
        self.steps_threshold = steps_threshold or [0.6, 0.7, 0.7]
        self.detector = None
        self.loaded = False
        
    def load_model(self) -> bool:
        """
        Load MTCNN model.
        
        Returns:
            bool: True if model loaded successfully, False otherwise.
        """
        try:
            logger.info("Loading MTCNN model")
            
            self.detector = MTCNN(
                min_face_size=self.min_face_size,
                scale_factor=self.scale_factor,
                steps_threshold=self.steps_threshold
            )
            
            self.loaded = True
            logger.info("MTCNN model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load MTCNN model: {str(e)}")
            self.loaded = False
            return False
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in image using MTCNN.
        
        Args:
            image: Input image as numpy array (BGR format).
            
        Returns:
            List[Tuple[int, int, int, int]]: List of bounding boxes (x, y, w, h).
        """
        if not self.loaded:
            raise RuntimeError("MTCNN model not loaded")
        
        try:
            # Convert BGR to RGB for MTCNN
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            results = self.detector.detect_faces(rgb_image)
            
            bboxes = []
            for result in results:
                if result['confidence'] >= self.steps_threshold[2]:  # Use O-Net threshold
                    bbox = result['box']
                    x, y, w, h = bbox
                    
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
        Detect faces with landmarks using MTCNN.
        
        Args:
            image: Input image as numpy array (BGR format).
            
        Returns:
            List[dict]: List of detection results with bboxes, landmarks, and confidence.
        """
        if not self.loaded:
            raise RuntimeError("MTCNN model not loaded")
        
        try:
            # Convert BGR to RGB for MTCNN
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            results = self.detector.detect_faces(rgb_image)
            
            detections = []
            for result in results:
                if result['confidence'] >= self.steps_threshold[2]:  # Use O-Net threshold
                    bbox = result['box']
                    landmarks = result['keypoints']
                    confidence = result['confidence']
                    
                    x, y, w, h = bbox
                    
                    # Ensure coordinates are within image bounds
                    x = max(0, x)
                    y = max(0, y)
                    w = min(w, image.shape[1] - x)
                    h = min(h, image.shape[0] - y)
                    
                    detection = {
                        'bbox': (x, y, w, h),
                        'landmarks': landmarks,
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
        Align face using landmarks from MTCNN.
        
        Args:
            image: Input image as numpy array.
            landmarks: Facial landmarks dictionary from MTCNN.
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
            
            # Calculate crop region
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
        """Check if MTCNN model is loaded."""
        return self.loaded

