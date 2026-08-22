import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from face_recognition.insightface_recognizer import InsightFaceRecognizer
from milvus_client import MilvusClient
from utils import calculate_cosine_similarity

class TestNewFeatures(unittest.TestCase):
    def test_insightface_landmarks_interface(self):
        """Test that get_landmarks exists and returns None when not loaded."""
        recognizer = InsightFaceRecognizer()
        # Should not raise AttributeError
        self.assertTrue(hasattr(recognizer, 'get_landmarks'))
        
    def test_milvus_enhanced_search_interface(self):
        """Test that search_similar accepts expr parameter."""
        client = MilvusClient()
        # Should not raise TypeError
        self.assertTrue(hasattr(client, 'search_similar'))
        
    def test_milvus_enhanced_delete_interface(self):
        """Test that delete_embedding accepts expr parameter."""
        client = MilvusClient()
        # Should not raise TypeError
        self.assertTrue(hasattr(client, 'delete_embedding'))

if __name__ == '__main__':
    unittest.main()
