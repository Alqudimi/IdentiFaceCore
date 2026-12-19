"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Utility functions for IdentiFaceCore system.
"""

import base64
import numpy as np
from PIL import Image
import io
import cv2
from typing import List, Tuple
import logging
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

def setup_logging(log_level: str = "INFO", log_file: str = None) -> logging.Logger:
    """Setup logging configuration.

    Idempotent: re-invocation replaces handlers instead of duplicating them
    (fixes double log lines when called from both run.py and app.py).
    """
    logger = logging.getLogger("IdentiFaceCore")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # Remove any previously installed handlers (prevents duplicates)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler if specified
    if log_file:
        import os
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

def base64_to_image(base64_string: str) -> np.ndarray:
    """Convert base64 string to OpenCV image array."""
    try:
        # Remove data URL prefix if present
        if base64_string.startswith('data:image'):
            base64_string = base64_string.split(',')[1]
        
        # Decode base64
        image_data = base64.b64decode(base64_string)
        
        # Convert to PIL Image
        pil_image = Image.open(io.BytesIO(image_data))
        
        # Convert to RGB if necessary
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        # Convert to OpenCV format (BGR)
        opencv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        return opencv_image
    
    except Exception as e:
        raise ValueError(f"Failed to decode base64 image: {str(e)}")

def image_to_base64(image: np.ndarray) -> str:
    """Convert OpenCV image array to base64 string."""
    try:
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(rgb_image)
        
        # Convert to base64
        buffer = io.BytesIO()
        pil_image.save(buffer, format='JPEG')
        image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        return image_base64
    
    except Exception as e:
        raise ValueError(f"Failed to encode image to base64: {str(e)}")

def calculate_cosine_similarity(vector1: List[float], vector2: List[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    try:
        v1 = np.array(vector1).reshape(1, -1)
        v2 = np.array(vector2).reshape(1, -1)
        
        similarity = cosine_similarity(v1, v2)[0][0]
        return float(similarity)
    
    except Exception as e:
        raise ValueError(f"Failed to calculate cosine similarity: {str(e)}")

def calculate_euclidean_distance(vector1: List[float], vector2: List[float]) -> float:
    """Calculate Euclidean distance between two vectors."""
    try:
        v1 = np.array(vector1).reshape(1, -1)
        v2 = np.array(vector2).reshape(1, -1)
        
        distance = euclidean_distances(v1, v2)[0][0]
        return float(distance)
    
    except Exception as e:
        raise ValueError(f"Failed to calculate Euclidean distance: {str(e)}")

def normalize_vector(vector: List[float]) -> List[float]:
    """Normalize a vector to unit length."""
    try:
        v = np.array(vector)
        norm = np.linalg.norm(v)
        
        if norm == 0:
            return vector
        
        normalized = v / norm
        return normalized.tolist()
    
    except Exception as e:
        raise ValueError(f"Failed to normalize vector: {str(e)}")

def validate_image_format(image: np.ndarray) -> bool:
    """Validate if image is in correct format."""
    if not isinstance(image, np.ndarray):
        return False
    
    if len(image.shape) != 3:
        return False
    
    if image.shape[2] != 3:
        return False
    
    return True

def resize_image(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Resize image to target size."""
    try:
        resized = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        return resized
    
    except Exception as e:
        raise ValueError(f"Failed to resize image: {str(e)}")

def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Basic image preprocessing."""
    try:
        # Convert to RGB if BGR
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Assume BGR format from OpenCV
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Normalize pixel values to [0, 1]
        normalized = image.astype(np.float32) / 255.0
        
        return normalized
    
    except Exception as e:
        raise ValueError(f"Failed to preprocess image: {str(e)}")

