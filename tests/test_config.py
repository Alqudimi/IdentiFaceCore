"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Tests for configuration module.
"""

import unittest
import os
import sys

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from config import Config

class TestConfig(unittest.TestCase):
    """Test cases for configuration module."""
    
    def test_config_validation(self):
        """Test configuration validation."""
        # Should not raise exception with valid config
        self.assertTrue(Config.validate_config())
    
    def test_face_recognition_library_options(self):
        """Test face recognition library options."""
        valid_libraries = ["InsightFace", "DeepFace", "Auto", "HaarFace"]
        self.assertIn(Config.FACE_RECOGNITION_LIBRARY, valid_libraries)
    
    def test_similarity_metric_options(self):
        """Test similarity metric options."""
        valid_metrics = ["cosine", "euclidean"]
        self.assertIn(Config.SIMILARITY_METRIC, valid_metrics)
    
    def test_face_detector_options(self):
        """Test face detector options."""
        valid_detectors = ["MTCNN", "RetinaFace"]
        self.assertIn(Config.FACE_DETECTOR, valid_detectors)
    
    def test_threshold_range(self):
        """Test recognition threshold range."""
        self.assertGreaterEqual(Config.RECOGNITION_THRESHOLD, 0.0)
        self.assertLessEqual(Config.RECOGNITION_THRESHOLD, 1.0)
    
    def test_embedding_dimension(self):
        """Test embedding dimension."""
        self.assertGreater(Config.EMBEDDING_DIMENSION, 0)
        self.assertIn(Config.EMBEDDING_DIMENSION, [128, 256, 512, 1024, 2048, 4096])
    
    def test_milvus_configuration(self):
        """Test Milvus configuration."""
        self.assertIsInstance(Config.MILVUS_HOST, str)
        self.assertGreater(Config.MILVUS_PORT, 0)
        self.assertLess(Config.MILVUS_PORT, 65536)
        self.assertIsInstance(Config.MILVUS_COLLECTION_NAME, str)
        self.assertGreater(len(Config.MILVUS_COLLECTION_NAME), 0)
    
    def test_flask_configuration(self):
        """Test Flask configuration."""
        self.assertIsInstance(Config.FLASK_HOST, str)
        self.assertGreater(Config.FLASK_PORT, 0)
        self.assertLess(Config.FLASK_PORT, 65536)
        self.assertIsInstance(Config.FLASK_DEBUG, bool)

if __name__ == '__main__':
    unittest.main()

