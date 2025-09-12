"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Integration tests for IdentiFaceCore system.
"""

import unittest
import numpy as np
import base64
import io
from PIL import Image
import os
import sys
import time

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from utils import image_to_base64

class TestSystemIntegration(unittest.TestCase):
    """Integration test cases for the complete system."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures for the class."""
        # Create test images
        cls.test_image1 = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        cls.test_image2 = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Convert to base64
        cls.test_image1_b64 = image_to_base64(cls.test_image1)
        cls.test_image2_b64 = image_to_base64(cls.test_image2)
    
    def test_config_loading(self):
        """Test that configuration loads correctly."""
        try:
            from config import Config
            self.assertTrue(Config.validate_config())
        except Exception as e:
            self.fail(f"Configuration loading failed: {str(e)}")
    
    def test_face_recognizer_loading(self):
        """Test face recognizer loading."""
        try:
            from config import Config
            from face_recognition import InsightFaceRecognizer, DeepFaceRecognizer
            
            if Config.FACE_RECOGNITION_LIBRARY == "InsightFace":
                recognizer = InsightFaceRecognizer()
            else:
                recognizer = DeepFaceRecognizer()
            
            # Note: We don't actually load the model in tests to avoid dependencies
            self.assertIsNotNone(recognizer)
            
        except ImportError:
            self.skipTest("Face recognition libraries not available in test environment")
        except Exception as e:
            self.fail(f"Face recognizer initialization failed: {str(e)}")
    
    def test_face_preprocessor_loading(self):
        """Test face preprocessor loading."""
        try:
            from config import Config
            from face_processing import FacePreprocessor
            
            preprocessor = FacePreprocessor(
                detector_type=Config.FACE_DETECTOR,
                min_face_size=Config.MIN_FACE_SIZE,
                confidence_threshold=Config.CONFIDENCE_THRESHOLD
            )
            
            # Note: We don't actually load the detector in tests to avoid dependencies
            self.assertIsNotNone(preprocessor)
            
        except ImportError:
            self.skipTest("Face detection libraries not available in test environment")
        except Exception as e:
            self.fail(f"Face preprocessor initialization failed: {str(e)}")
    
    def test_milvus_client_initialization(self):
        """Test Milvus client initialization."""
        try:
            from config import Config
            from milvus_client import MilvusClient
            
            client = MilvusClient(
                host=Config.MILVUS_HOST,
                port=Config.MILVUS_PORT,
                collection_name=Config.MILVUS_COLLECTION_NAME,
                embedding_dimension=Config.EMBEDDING_DIMENSION
            )
            
            self.assertIsNotNone(client)
            self.assertEqual(client.host, Config.MILVUS_HOST)
            self.assertEqual(client.port, Config.MILVUS_PORT)
            
        except Exception as e:
            self.fail(f"Milvus client initialization failed: {str(e)}")
    
    def test_system_manager_initialization(self):
        """Test system manager initialization."""
        try:
            from system_manager import SystemManager
            
            manager = SystemManager()
            self.assertIsNotNone(manager)
            self.assertFalse(manager.initialized)
            
        except Exception as e:
            self.fail(f"System manager initialization failed: {str(e)}")
    
    def test_threshold_tuner_initialization(self):
        """Test threshold tuner initialization."""
        try:
            from threshold_tuning import ThresholdTuner
            from config import Config
            
            tuner = ThresholdTuner(similarity_metric=Config.SIMILARITY_METRIC)
            self.assertIsNotNone(tuner)
            self.assertEqual(tuner.similarity_metric, Config.SIMILARITY_METRIC)
            
        except Exception as e:
            self.fail(f"Threshold tuner initialization failed: {str(e)}")
    
    def test_evaluation_metrics_initialization(self):
        """Test evaluation metrics initialization."""
        try:
            from evaluation_metrics import EvaluationMetrics
            from config import Config
            
            evaluator = EvaluationMetrics(
                similarity_metric=Config.SIMILARITY_METRIC,
                threshold=Config.RECOGNITION_THRESHOLD
            )
            
            self.assertIsNotNone(evaluator)
            self.assertEqual(evaluator.similarity_metric, Config.SIMILARITY_METRIC)
            self.assertEqual(evaluator.threshold, Config.RECOGNITION_THRESHOLD)
            
        except Exception as e:
            self.fail(f"Evaluation metrics initialization failed: {str(e)}")
    
    def test_flask_app_creation(self):
        """Test Flask app creation."""
        try:
            # Import without running the app
            import app
            self.assertIsNotNone(app.app)
            
        except Exception as e:
            self.fail(f"Flask app creation failed: {str(e)}")
    
    def test_data_models_integration(self):
        """Test data models work together."""
        try:
            from models import (
                FaceEmbedding, FaceRegistrationRequest, FaceRegistrationResponse,
                FaceRecognitionRequest, FaceMatch
            )
            
            # Test registration flow
            reg_request = FaceRegistrationRequest(
                image_data=self.test_image1_b64,
                metadata={"test": "data"}
            )
            
            embedding = FaceEmbedding(
                vector=np.random.rand(512).tolist(),
                metadata=reg_request.metadata
            )
            
            reg_response = FaceRegistrationResponse(
                success=True,
                embedding_id=embedding.id,
                message="Success"
            )
            
            # Test recognition flow
            rec_request = FaceRecognitionRequest(
                image_data=self.test_image2_b64,
                top_k=5
            )
            
            match = FaceMatch(
                embedding_id=embedding.id,
                similarity_score=0.95,
                metadata=embedding.metadata
            )
            
            self.assertIsNotNone(reg_request)
            self.assertIsNotNone(embedding)
            self.assertIsNotNone(reg_response)
            self.assertIsNotNone(rec_request)
            self.assertIsNotNone(match)
            
        except Exception as e:
            self.fail(f"Data models integration failed: {str(e)}")
    
    def test_utility_functions_integration(self):
        """Test utility functions work together."""
        try:
            from utils import (
                base64_to_image, image_to_base64, calculate_cosine_similarity,
                normalize_vector, preprocess_image
            )
            
            # Test image processing pipeline
            image = base64_to_image(self.test_image1_b64)
            processed = preprocess_image(image)
            back_to_b64 = image_to_base64(image)
            
            # Test vector operations
            vector1 = np.random.rand(512).tolist()
            vector2 = np.random.rand(512).tolist()
            
            normalized1 = normalize_vector(vector1)
            similarity = calculate_cosine_similarity(normalized1, vector2)
            
            self.assertIsNotNone(image)
            self.assertIsNotNone(processed)
            self.assertIsNotNone(back_to_b64)
            self.assertIsNotNone(normalized1)
            self.assertIsInstance(similarity, float)
            
        except Exception as e:
            self.fail(f"Utility functions integration failed: {str(e)}")
    
    def test_performance_baseline(self):
        """Test basic performance baseline."""
        try:
            from utils import calculate_cosine_similarity, calculate_euclidean_distance
            
            # Generate test vectors
            vector1 = np.random.rand(512).tolist()
            vector2 = np.random.rand(512).tolist()
            
            # Test cosine similarity performance
            start_time = time.time()
            for _ in range(1000):
                similarity = calculate_cosine_similarity(vector1, vector2)
            cosine_time = time.time() - start_time
            
            # Test euclidean distance performance
            start_time = time.time()
            for _ in range(1000):
                distance = calculate_euclidean_distance(vector1, vector2)
            euclidean_time = time.time() - start_time
            
            # Performance should be reasonable (less than 1 second for 1000 operations)
            self.assertLess(cosine_time, 1.0)
            self.assertLess(euclidean_time, 1.0)
            
        except Exception as e:
            self.fail(f"Performance baseline test failed: {str(e)}")

if __name__ == '__main__':
    unittest.main()

