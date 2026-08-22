"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Flask application for IdentiFaceCore face recognition system.
Provides RESTful API for face registration, recognition, and management.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
import traceback
from typing import Dict, Any, List
import uuid
from datetime import datetime

# Import IdentiFaceCore modules
from config import Config
from models import (
    FaceRegistrationRequest, FaceRegistrationResponse,
    FaceRecognitionRequest, FaceRecognitionResponse,
    FaceMatch, HealthResponse
)
from utils import setup_logging, base64_to_image, calculate_cosine_similarity, calculate_euclidean_distance
from milvus_client import MilvusClient
from face_recognition import InsightFaceRecognizer, DeepFaceRecognizer
from face_processing import FacePreprocessor

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Setup logging
logger = setup_logging(Config.LOG_LEVEL, Config.LOG_FILE)

# Global variables for system components
face_recognizer = None
face_preprocessor = None
milvus_client = None
system_initialized = False

def initialize_system() -> bool:
    """
    Initialize all system components.
    
    Returns:
        bool: True if initialization successful, False otherwise.
    """
    global face_recognizer, face_preprocessor, milvus_client, system_initialized
    
    try:
        logger.info("Initializing IdentiFaceCore system...")
        
        # Initialize face recognizer based on configuration
        logger.info(f"Loading face recognition library: {Config.FACE_RECOGNITION_LIBRARY}")
        
        if Config.FACE_RECOGNITION_LIBRARY == "InsightFace":
            face_recognizer = InsightFaceRecognizer()
        elif Config.FACE_RECOGNITION_LIBRARY == "DeepFace":
            face_recognizer = DeepFaceRecognizer()
        else:
            raise ValueError(f"Unsupported face recognition library: {Config.FACE_RECOGNITION_LIBRARY}")
        
        # Load face recognition model
        if not face_recognizer.load_model():
            raise RuntimeError("Failed to load face recognition model")
        
        # Initialize face preprocessor
        logger.info(f"Loading face detector: {Config.FACE_DETECTOR}")
        face_preprocessor = FacePreprocessor(
            detector_type=Config.FACE_DETECTOR,
            min_face_size=Config.MIN_FACE_SIZE,
            confidence_threshold=Config.CONFIDENCE_THRESHOLD
        )
        
        # Load face detector
        if not face_preprocessor.load_detector():
            raise RuntimeError("Failed to load face detector")
        
        # Initialize Milvus client
        logger.info("Connecting to Milvus database...")
        milvus_client = MilvusClient(
            host=Config.MILVUS_HOST,
            port=Config.MILVUS_PORT,
            collection_name=Config.MILVUS_COLLECTION_NAME,
            embedding_dimension=Config.EMBEDDING_DIMENSION
        )
        
        # Connect to Milvus
        if not milvus_client.connect():
            raise RuntimeError("Failed to connect to Milvus")
        
        # Create collection if it doesn't exist
        if not milvus_client.create_collection():
            raise RuntimeError("Failed to create Milvus collection")
        
        # Load collection into memory
        if not milvus_client.load_collection():
            raise RuntimeError("Failed to load Milvus collection")
        
        system_initialized = True
        logger.info("IdentiFaceCore system initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"System initialization failed: {str(e)}")
        logger.error(traceback.format_exc())
        system_initialized = False
        return False

def extract_face_embeddings(image_data: str) -> List[List[float]]:
    """
    Extract face embeddings from base64 image data.
    
    Args:
        image_data: Base64 encoded image data.
        
    Returns:
        List[List[float]]: List of face embeddings.
    """
    try:
        # Convert base64 to image
        image = base64_to_image(image_data)
        
        # Process image to extract embeddings
        embeddings = face_recognizer.process_image(image)
        
        return embeddings
        
    except Exception as e:
        logger.error(f"Failed to extract face embeddings: {str(e)}")
        return []

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    try:
        # Check system initialization status
        status = "healthy" if system_initialized else "unhealthy"
        
        # Get Milvus stats if available
        milvus_stats = {}
        if milvus_client and system_initialized:
            milvus_stats = milvus_client.get_collection_stats()
        
        response = HealthResponse(
            status=status,
            timestamp=datetime.now(),
            version="1.0.0"
        )
        
        response_data = response.dict()
        response_data.update(milvus_stats)
        
        return jsonify(response_data), 200
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/face/register', methods=['POST'])
def register_face():
    """Register a new face embedding."""
    try:
        if not system_initialized:
            return jsonify({"success": False, "message": "System not initialized"}), 503
        
        # Parse request
        request_data = request.get_json()
        face_request = FaceRegistrationRequest(**request_data)
        
        # Extract face embeddings
        embeddings = extract_face_embeddings(face_request.image_data)
        
        if not embeddings:
            return jsonify({
                "success": False,
                "message": "No faces detected in the image"
            }), 400
        
        if len(embeddings) > 1:
            return jsonify({
                "success": False,
                "message": "Multiple faces detected. Please provide an image with a single face."
            }), 400
        
        # Use the first (and only) embedding
        embedding = embeddings[0]
        
        # Generate unique ID
        embedding_id = str(uuid.uuid4())
        
        # Store in Milvus
        success = milvus_client.insert_embedding(
            embedding_id=embedding_id,
            embedding=embedding,
            metadata=face_request.metadata
        )
        
        if success:
            response = FaceRegistrationResponse(
                success=True,
                embedding_id=embedding_id,
                message="Face registered successfully"
            )
            logger.info(f"Face registered with ID: {embedding_id}")
            return jsonify(response.dict()), 201
        else:
            return jsonify({
                "success": False,
                "message": "Failed to store face embedding"
            }), 500
            
    except Exception as e:
        logger.error(f"Face registration failed: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({
            "success": False,
            "message": f"Registration failed: {str(e)}"
        }), 500

@app.route('/face/recognize', methods=['POST'])
def recognize_face():
    """Recognize faces in an image."""
    try:
        if not system_initialized:
            return jsonify({"success": False, "message": "System not initialized"}), 503
        
        # Parse request
        request_data = request.get_json()
        face_request = FaceRecognitionRequest(**request_data)
        
        # Extract face embeddings
        embeddings = extract_face_embeddings(face_request.image_data)
        
        if not embeddings:
            return jsonify({
                "success": False,
                "message": "No faces detected in the image",
                "matches": []
            }), 200
        
        all_matches = []
        
        # Search for each detected face
        for embedding in embeddings:
            # Search in Milvus
            matches = milvus_client.search_similar(
                query_embedding=embedding,
                top_k=face_request.top_k,
                similarity_threshold=Config.RECOGNITION_THRESHOLD
            )
            
            # Convert to FaceMatch objects
            face_matches = []
            for embedding_id, similarity, metadata in matches:
                face_match = FaceMatch(
                    embedding_id=embedding_id,
                    similarity_score=similarity,
                    metadata=metadata
                )
                face_matches.append(face_match)
            
            all_matches.extend(face_matches)
        
        # Sort by similarity score (descending)
        all_matches.sort(key=lambda x: x.similarity_score, reverse=True)
        
        # Limit to top_k results
        all_matches = all_matches[:face_request.top_k]
        
        response = FaceRecognitionResponse(
            success=True,
            matches=all_matches,
            message=f"Found {len(all_matches)} matches"
        )
        
        logger.info(f"Face recognition completed. Found {len(all_matches)} matches.")
        return jsonify(response.dict()), 200
        
    except Exception as e:
        logger.error(f"Face recognition failed: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({
            "success": False,
            "message": f"Recognition failed: {str(e)}",
            "matches": []
        }), 500

@app.route('/face/delete', methods=['DELETE'])
def delete_faces():
    """Delete face embeddings by ID or filter expression."""
    try:
        if not system_initialized:
            return jsonify({"success": False, "message": "System not initialized"}), 503
        
        request_data = request.get_json() or {}
        embedding_id = request_data.get('embedding_id')
        expr = request_data.get('filter_expr')
        
        if not embedding_id and not expr:
            return jsonify({"success": False, "message": "Provide embedding_id or filter_expr"}), 400
            
        # Delete from Milvus
        success = milvus_client.delete_embedding(embedding_id=embedding_id, expr=expr)
        
        if success:
            logger.info(f"Deletion successful. ID: {embedding_id}, Expr: {expr}")
            return jsonify({
                "success": True,
                "message": "Deletion successful"
            }), 200
        else:
            return jsonify({
                "success": False,
                "message": "Failed to delete"
            }), 500
            
    except Exception as e:
        logger.error(f"Face deletion failed: {str(e)}")
        return jsonify({
            "success": False,
            "message": f"Deletion failed: {str(e)}"
        }), 500

@app.route('/face/delete/<embedding_id>', methods=['DELETE'])
def delete_face(embedding_id: str):
    """Delete a single face embedding by ID."""
    try:
        if not system_initialized:
            return jsonify({"success": False, "message": "System not initialized"}), 503
        
        # Delete from Milvus
        success = milvus_client.delete_embedding(embedding_id=embedding_id)
        
        if success:
            logger.info(f"Face embedding deleted: {embedding_id}")
            return jsonify({
                "success": True,
                "message": "Face embedding deleted successfully"
            }), 200
        else:
            return jsonify({
                "success": False,
                "message": "Failed to delete face embedding"
            }), 500
            
    except Exception as e:
        logger.error(f"Face deletion failed: {str(e)}")
        return jsonify({
            "success": False,
            "message": f"Deletion failed: {str(e)}"
        }), 500

@app.route('/system/stats', methods=['GET'])
def get_system_stats():
    """Get system statistics."""
    try:
        if not system_initialized:
            return jsonify({"error": "System not initialized"}), 503
        
        stats = {
            "system_status": "running",
            "face_recognition_library": Config.FACE_RECOGNITION_LIBRARY,
            "face_detector": Config.FACE_DETECTOR,
            "embedding_dimension": Config.EMBEDDING_DIMENSION,
            "similarity_metric": Config.SIMILARITY_METRIC,
            "recognition_threshold": Config.RECOGNITION_THRESHOLD
        }
        
        # Add Milvus stats
        if milvus_client:
            milvus_stats = milvus_client.get_collection_stats()
            stats.update(milvus_stats)
        
        return jsonify(stats), 200
        
    except Exception as e:
        logger.error(f"Failed to get system stats: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({
        "error": "Endpoint not found",
        "message": "The requested endpoint does not exist"
    }), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({
        "error": "Internal server error",
        "message": "An unexpected error occurred"
    }), 500

if __name__ == '__main__':
    # Initialize system on startup
    if initialize_system():
        logger.info(f"Starting IdentiFaceCore server on {Config.FLASK_HOST}:{Config.FLASK_PORT}")
        app.run(
            host=Config.FLASK_HOST,
            port=Config.FLASK_PORT,
            debug=Config.FLASK_DEBUG
        )
    else:
        logger.error("Failed to initialize system. Exiting.")
        exit(1)

