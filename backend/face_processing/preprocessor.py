"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Face preprocessing utilities for IdentiFaceCore.
Handles face detection, alignment, and preprocessing pipeline.
"""

import numpy as np
from typing import List, Tuple, Optional, Union
import cv2
import logging
from .mtcnn_detector import MTCNNDetector
from .retinaface_detector import RetinaFaceDetector

logger = logging.getLogger("IdentiFaceCore.Preprocessor")

class FacePreprocessor:
    """Face preprocessing pipeline for IdentiFaceCore."""
    
    def __init__(self, detector_type: str = "MTCNN", 
                 min_face_size: int = 40, 
                 confidence_threshold: float = 0.9):
        """
        Initialize face preprocessor.
        
        Args:
            detector_type: Type of face detector ("MTCNN" or "RetinaFace").
            min_face_size: Minimum face size to detect.
            confidence_threshold: Minimum confidence threshold for detection.
        """
        self.detector_type = detector_type
        self.min_face_size = min_face_size
        self.confidence_threshold = confidence_threshold
        self.detector = None
        self.loaded = False
        
    def load_detector(self) -> bool:
        """
        Load the specified face detector.
        
        Returns:
            bool: True if detector loaded successfully, False otherwise.
        """
        try:
            logger.info(f"Loading {self.detector_type} detector")
            
            if self.detector_type == "MTCNN":
                self.detector = MTCNNDetector(
                    min_face_size=self.min_face_size,
                    steps_threshold=[0.6, 0.7, self.confidence_threshold]
                )
            elif self.detector_type == "RetinaFace":
                self.detector = RetinaFaceDetector(
                    confidence_threshold=self.confidence_threshold
                )
            else:
                raise ValueError(f"Unsupported detector type: {self.detector_type}")
            
            # Load the detector model
            success = self.detector.load_model()
            
            if success:
                self.loaded = True
                logger.info(f"{self.detector_type} detector loaded successfully")
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to load {self.detector_type} detector: {str(e)}")
            self.loaded = False
            return False
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in image.
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            List[Tuple[int, int, int, int]]: List of bounding boxes (x, y, w, h).
        """
        if not self.loaded:
            raise RuntimeError("Detector not loaded")
        
        return self.detector.detect_faces(image)
    
    def detect_faces_with_landmarks(self, image: np.ndarray) -> List[dict]:
        """
        Detect faces with landmarks.
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            List[dict]: List of detection results with bboxes, landmarks, and confidence.
        """
        if not self.loaded:
            raise RuntimeError("Detector not loaded")
        
        return self.detector.detect_faces_with_landmarks(image)
    
    def align_face(self, image: np.ndarray, landmarks: dict, 
                   target_size: Tuple[int, int] = (112, 112)) -> Optional[np.ndarray]:
        """
        Align face using landmarks.
        
        Args:
            image: Input image as numpy array.
            landmarks: Facial landmarks dictionary.
            target_size: Target size for aligned face.
            
        Returns:
            np.ndarray: Aligned face image, or None if alignment failed.
        """
        if not self.loaded:
            raise RuntimeError("Detector not loaded")
        
        return self.detector.align_face(image, landmarks, target_size)
    
    def crop_face(self, image: np.ndarray, bbox: Tuple[int, int, int, int], 
                  padding: float = 0.2, target_size: Tuple[int, int] = (112, 112)) -> Optional[np.ndarray]:
        """
        Crop face from image using bounding box.
        
        Args:
            image: Input image as numpy array.
            bbox: Bounding box coordinates (x, y, w, h).
            padding: Padding factor around the face.
            target_size: Target size for cropped face.
            
        Returns:
            np.ndarray: Cropped face image, or None if cropping failed.
        """
        try:
            x, y, w, h = bbox
            
            # Add padding
            pad_w = int(w * padding)
            pad_h = int(h * padding)
            
            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(image.shape[1], x + w + pad_w)
            y2 = min(image.shape[0], y + h + pad_h)
            
            # Crop face
            cropped = image[y1:y2, x1:x2]
            
            # Resize to target size
            if cropped.size > 0:
                resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)
                return resized
            
            return None
            
        except Exception as e:
            logger.error(f"Face cropping failed: {str(e)}")
            return None
    
    def preprocess_face(self, face_image: np.ndarray, normalize: bool = True) -> np.ndarray:
        """
        Preprocess face image for embedding extraction.
        
        Args:
            face_image: Face image as numpy array.
            normalize: Whether to normalize pixel values to [0, 1].
            
        Returns:
            np.ndarray: Preprocessed face image.
        """
        try:
            # Convert to RGB if BGR
            if len(face_image.shape) == 3 and face_image.shape[2] == 3:
                # Assume BGR format from OpenCV
                face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            
            # Normalize pixel values if requested
            if normalize and face_image.dtype != np.float32:
                face_image = face_image.astype(np.float32) / 255.0
            
            return face_image
            
        except Exception as e:
            logger.error(f"Face preprocessing failed: {str(e)}")
            return face_image
    
    def process_image_pipeline(self, image: np.ndarray, 
                              use_alignment: bool = True,
                              target_size: Tuple[int, int] = (112, 112)) -> List[np.ndarray]:
        """
        Complete face processing pipeline.
        
        Args:
            image: Input image as numpy array.
            use_alignment: Whether to use landmark-based alignment.
            target_size: Target size for processed faces.
            
        Returns:
            List[np.ndarray]: List of processed face images.
        """
        if not self.loaded:
            raise RuntimeError("Detector not loaded")
        
        try:
            processed_faces = []
            
            if use_alignment:
                # Detect faces with landmarks
                detections = self.detect_faces_with_landmarks(image)
                
                for detection in detections:
                    landmarks = detection['landmarks']
                    
                    # Align face using landmarks
                    aligned_face = self.align_face(image, landmarks, target_size)
                    
                    if aligned_face is not None:
                        # Preprocess aligned face
                        preprocessed = self.preprocess_face(aligned_face)
                        processed_faces.append(preprocessed)
            
            else:
                # Simple detection and cropping
                bboxes = self.detect_faces(image)
                
                for bbox in bboxes:
                    # Crop face
                    cropped_face = self.crop_face(image, bbox, target_size=target_size)
                    
                    if cropped_face is not None:
                        # Preprocess cropped face
                        preprocessed = self.preprocess_face(cropped_face)
                        processed_faces.append(preprocessed)
            
            return processed_faces
            
        except Exception as e:
            logger.error(f"Face processing pipeline failed: {str(e)}")
            return []
    
    def is_loaded(self) -> bool:
        """Check if detector is loaded."""
        return self.loaded
    
    def get_detector_type(self) -> str:
        """Get the type of detector being used."""
        return self.detector_type

