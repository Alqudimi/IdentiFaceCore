"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Tests for data models.
"""

import unittest
import json
from datetime import datetime
import os
import sys

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from models import (
    FaceEmbedding, FaceRegistrationRequest, FaceRegistrationResponse,
    FaceRecognitionRequest, FaceRecognitionResponse, FaceMatch, HealthResponse
)

class TestModels(unittest.TestCase):
    """Test cases for data models."""
    
    def test_face_embedding_model(self):
        """Test FaceEmbedding model."""
        # Test with minimal data
        embedding = FaceEmbedding(vector=[1.0, 2.0, 3.0])
        
        self.assertIsInstance(embedding.id, str)
        self.assertEqual(embedding.vector, [1.0, 2.0, 3.0])
        self.assertIsNone(embedding.metadata)
        self.assertIsInstance(embedding.created_at, datetime)
        
        # Test with full data
        metadata = {"user_id": "123", "name": "John Doe"}
        embedding_full = FaceEmbedding(
            vector=[1.0, 2.0, 3.0],
            metadata=metadata
        )
        
        self.assertEqual(embedding_full.metadata, metadata)
    
    def test_face_embedding_serialization(self):
        """Test FaceEmbedding JSON serialization."""
        embedding = FaceEmbedding(vector=[1.0, 2.0, 3.0])
        
        # Should be serializable to JSON
        json_data = embedding.model_dump_json()
        self.assertIsInstance(json_data, str)
        
        # Should be deserializable
        parsed_data = json.loads(json_data)
        self.assertIn("id", parsed_data)
        self.assertIn("vector", parsed_data)
        self.assertIn("created_at", parsed_data)
    
    def test_face_registration_request(self):
        """Test FaceRegistrationRequest model."""
        request = FaceRegistrationRequest(
            image_data="base64_encoded_image",
            metadata={"user_id": "123"}
        )
        
        self.assertEqual(request.image_data, "base64_encoded_image")
        self.assertEqual(request.metadata, {"user_id": "123"})
        
        # Test without metadata
        request_minimal = FaceRegistrationRequest(image_data="base64_encoded_image")
        self.assertIsNone(request_minimal.metadata)
    
    def test_face_registration_response(self):
        """Test FaceRegistrationResponse model."""
        response = FaceRegistrationResponse(
            success=True,
            embedding_id="test_id",
            message="Success"
        )
        
        self.assertTrue(response.success)
        self.assertEqual(response.embedding_id, "test_id")
        self.assertEqual(response.message, "Success")
        
        # Test failure response
        failure_response = FaceRegistrationResponse(
            success=False,
            message="Failed"
        )
        
        self.assertFalse(failure_response.success)
        self.assertIsNone(failure_response.embedding_id)
    
    def test_face_recognition_request(self):
        """Test FaceRecognitionRequest model."""
        request = FaceRecognitionRequest(
            image_data="base64_encoded_image",
            top_k=10
        )
        
        self.assertEqual(request.image_data, "base64_encoded_image")
        self.assertEqual(request.top_k, 10)
        
        # Test default top_k
        request_default = FaceRecognitionRequest(image_data="base64_encoded_image")
        self.assertEqual(request_default.top_k, 5)
    
    def test_face_match(self):
        """Test FaceMatch model."""
        match = FaceMatch(
            embedding_id="test_id",
            similarity_score=0.95,
            metadata={"user_id": "123"}
        )
        
        self.assertEqual(match.embedding_id, "test_id")
        self.assertEqual(match.similarity_score, 0.95)
        self.assertEqual(match.metadata, {"user_id": "123"})
    
    def test_face_recognition_response(self):
        """Test FaceRecognitionResponse model."""
        matches = [
            FaceMatch(embedding_id="id1", similarity_score=0.95),
            FaceMatch(embedding_id="id2", similarity_score=0.85)
        ]
        
        response = FaceRecognitionResponse(
            success=True,
            matches=matches,
            message="Found 2 matches"
        )
        
        self.assertTrue(response.success)
        self.assertEqual(len(response.matches), 2)
        self.assertEqual(response.message, "Found 2 matches")
        
        # Test empty matches
        empty_response = FaceRecognitionResponse(
            success=True,
            message="No matches found"
        )
        
        self.assertEqual(len(empty_response.matches), 0)
    
    def test_health_response(self):
        """Test HealthResponse model."""
        response = HealthResponse(status="healthy")
        
        self.assertEqual(response.status, "healthy")
        self.assertIsInstance(response.timestamp, datetime)
        self.assertEqual(response.version, "1.0.0")
    
    def test_model_validation(self):
        """Test model validation."""
        # Test invalid data types
        with self.assertRaises(Exception):
            FaceEmbedding(vector="not_a_list")
        
        with self.assertRaises(Exception):
            FaceMatch(embedding_id=123, similarity_score="not_a_number")
    
    def test_model_dict_conversion(self):
        """Test model to dictionary conversion."""
        embedding = FaceEmbedding(vector=[1.0, 2.0, 3.0])
        embedding_dict = embedding.model_dump()
        
        self.assertIsInstance(embedding_dict, dict)
        self.assertIn("id", embedding_dict)
        self.assertIn("vector", embedding_dict)
        self.assertIn("created_at", embedding_dict)
        
        # Test that datetime is properly serialized
        self.assertIsInstance(embedding_dict["created_at"], datetime)

if __name__ == '__main__':
    unittest.main()

