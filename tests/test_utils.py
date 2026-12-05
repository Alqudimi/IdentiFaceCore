"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Tests for utility functions.
"""

import unittest
import numpy as np
import base64
import io
from PIL import Image
import os
import sys

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from utils import (
    base64_to_image, image_to_base64, calculate_cosine_similarity,
    calculate_euclidean_distance, normalize_vector, validate_image_format,
    resize_image, preprocess_image
)

class TestUtils(unittest.TestCase):
    """Test cases for utility functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a test image
        self.test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        # Create test vectors
        self.vector1 = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.vector2 = [2.0, 4.0, 6.0, 8.0, 10.0]
        self.vector3 = [1.0, 0.0, 0.0, 0.0, 0.0]
    
    def test_image_base64_conversion(self):
        """Test image to base64 and back conversion."""
        # Convert image to base64
        base64_str = image_to_base64(self.test_image)
        self.assertIsInstance(base64_str, str)
        self.assertGreater(len(base64_str), 0)
        
        # Convert back to image
        converted_image = base64_to_image(base64_str)
        self.assertIsInstance(converted_image, np.ndarray)
        self.assertEqual(len(converted_image.shape), 3)
        self.assertEqual(converted_image.shape[2], 3)
    
    def test_base64_with_data_url_prefix(self):
        """Test base64 conversion with data URL prefix."""
        base64_str = image_to_base64(self.test_image)
        data_url = f"data:image/jpeg;base64,{base64_str}"
        
        # Should handle data URL prefix
        converted_image = base64_to_image(data_url)
        self.assertIsInstance(converted_image, np.ndarray)
    
    def test_cosine_similarity(self):
        """Test cosine similarity calculation."""
        # Test identical vectors
        similarity = calculate_cosine_similarity(self.vector1, self.vector1)
        self.assertAlmostEqual(similarity, 1.0, places=5)
        
        # Test proportional vectors
        similarity = calculate_cosine_similarity(self.vector1, self.vector2)
        self.assertAlmostEqual(similarity, 1.0, places=5)
        
        # Test orthogonal vectors
        orthogonal_vector = [0.0, 1.0, 0.0, -1.0, 0.0]
        similarity = calculate_cosine_similarity(self.vector3, orthogonal_vector)
        self.assertAlmostEqual(similarity, 0.0, places=5)
    
    def test_euclidean_distance(self):
        """Test Euclidean distance calculation."""
        # Test identical vectors
        distance = calculate_euclidean_distance(self.vector1, self.vector1)
        self.assertAlmostEqual(distance, 0.0, places=5)
        
        # Test known distance
        distance = calculate_euclidean_distance([0, 0], [3, 4])
        self.assertAlmostEqual(distance, 5.0, places=5)
    
    def test_normalize_vector(self):
        """Test vector normalization."""
        normalized = normalize_vector(self.vector1)
        
        # Check that normalized vector has unit length
        norm = np.linalg.norm(normalized)
        self.assertAlmostEqual(norm, 1.0, places=5)
        
        # Test zero vector
        zero_vector = [0.0, 0.0, 0.0]
        normalized_zero = normalize_vector(zero_vector)
        self.assertEqual(normalized_zero, zero_vector)
    
    def test_validate_image_format(self):
        """Test image format validation."""
        # Valid image
        self.assertTrue(validate_image_format(self.test_image))
        
        # Invalid formats
        self.assertFalse(validate_image_format(np.array([1, 2, 3])))  # 1D
        self.assertFalse(validate_image_format(np.random.rand(100, 100)))  # 2D
        self.assertFalse(validate_image_format(np.random.rand(100, 100, 4)))  # 4 channels
        self.assertFalse(validate_image_format("not an array"))  # Not numpy array
    
    def test_resize_image(self):
        """Test image resizing."""
        target_size = (50, 75)
        resized = resize_image(self.test_image, target_size)
        
        self.assertEqual(resized.shape[:2], (75, 50))  # Height, Width
        self.assertEqual(resized.shape[2], 3)  # Channels
    
    def test_preprocess_image(self):
        """Test image preprocessing."""
        preprocessed = preprocess_image(self.test_image)
        
        # Should be normalized to [0, 1]
        self.assertGreaterEqual(preprocessed.min(), 0.0)
        self.assertLessEqual(preprocessed.max(), 1.0)
        self.assertEqual(preprocessed.dtype, np.float32)
    
    def test_invalid_base64(self):
        """Test handling of invalid base64 data."""
        with self.assertRaises(ValueError):
            base64_to_image("invalid_base64_string")
    
    def test_empty_vectors(self):
        """Test handling of empty vectors."""
        # New implementation returns 0.0 or 0.0 instead of raising ValueError for empty vectors
        self.assertEqual(calculate_cosine_similarity([], []), 0.0)
        self.assertEqual(calculate_euclidean_distance([], []), 0.0)

if __name__ == '__main__':
    unittest.main()

