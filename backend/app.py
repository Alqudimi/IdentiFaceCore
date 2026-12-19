"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Flask application for IdentiFaceCore face recognition system.
Provides RESTful API for face registration, recognition, and management
with API-key authentication, rate limiting, and pluggable storage
backends (Milvus or local SQLite).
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
from local_vector_store import LocalVectorStore
from face_recognition import InsightFaceRecognizer, DeepFaceRecognizer
from face_recognition.local_recognizers import HaarFaceRecognizer
from face_processing import FacePreprocessor
from security import SecurityMiddleware

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Setup logging
logger = setup_logging(Config.LOG_LEVEL, Config.LOG_FILE)

# Global variables for system components
face_recognizer = None
face_preprocessor = None
vector_store = None
system_initialized = False
security_middleware = None

# Storage backend actually in use ("milvus" | "local")
active_backend = None

# Recognizer library actually in use
active_library = None


def _select_recognizer(library_name: str):
    """Instantiate the best available recognizer.

    Auto mode resolves in order: InsightFace -> DeepFace -> HaarFace.
    Returns (recognizer_instance, resolved_library_name) or raises.
    """
    if library_name == "InsightFace":
        return InsightFaceRecognizer(), "InsightFace"
    if library_name == "DeepFace":
        return DeepFaceRecognizer(), "DeepFace"
    if library_name == "HaarFace":
        return HaarFaceRecognizer(), "HaarFace"
    if library_name == "Auto":
        # Try each library in order of accuracy; fall back to the offline one.
        for candidate in ("InsightFace", "DeepFace", "HaarFace"):
            try:
                recognizer = _select_recognizer(candidate)[0]
                if recognizer.load_model():
                    return recognizer, candidate
                logger.warning(
                    f"{candidate} failed to load model; trying next")
            except Exception as exc:
                logger.warning(f"{candidate} unavailable: {exc}")
        raise RuntimeError(
            "No face recognition library could be initialized")
    raise ValueError(
        f"Unsupported face recognition library: {library_name}")


def _init_vector_store():
    """Create and connect the configured storage backend.

    Auto mode tries Milvus first and falls back to the local SQLite store,
    so the system is always usable, even without external services.
    """
    if Config.VECTOR_STORE_BACKEND == "local":
        store = LocalVectorStore(
            db_path=Config.LOCAL_DB_PATH,
            embedding_dimension=Config.EMBEDDING_DIMENSION,
            similarity_metric=Config.SIMILARITY_METRIC)
        if not store.connect():
            raise RuntimeError("Failed to connect to local vector store")
        return store, "local"

    if Config.VECTOR_STORE_BACKEND == "milvus":
        store = MilvusClient(
            host=Config.MILVUS_HOST,
            port=Config.MILVUS_PORT,
            collection_name=Config.MILVUS_COLLECTION_NAME,
            embedding_dimension=Config.EMBEDDING_DIMENSION)
        if not store.connect():
            raise RuntimeError("Failed to connect to Milvus")
        if not store.create_collection():
            raise RuntimeError("Failed to create Milvus collection")
        if not store.load_collection():
            raise RuntimeError("Failed to load Milvus collection")
        return store, "milvus"

    # auto: prefer Milvus, gracefully degrade to local
    try:
        return _init_vector_store_by_backend("milvus")
    except Exception as exc:
        logger.warning(
            f"Milvus unavailable ({exc}); falling back to local store")
        return _init_vector_store_by_backend("local")


def _init_vector_store_by_backend(backend: str):
    """Connect a single named backend (used by auto fallback)."""
    if backend == "milvus":
        store = MilvusClient(
            host=Config.MILVUS_HOST,
            port=Config.MILVUS_PORT,
            collection_name=Config.MILVUS_COLLECTION_NAME,
            embedding_dimension=Config.EMBEDDING_DIMENSION)
        if not store.connect():
            raise RuntimeError("Failed to connect to Milvus")
        if not store.create_collection():
            raise RuntimeError("Failed to create Milvus collection")
        if not store.load_collection():
            raise RuntimeError("Failed to load Milvus collection")
        return store, "milvus"

    store = LocalVectorStore(
        db_path=Config.LOCAL_DB_PATH,
        embedding_dimension=Config.EMBEDDING_DIMENSION,
        similarity_metric=Config.SIMILARITY_METRIC)
    if not store.connect():
        raise RuntimeError("Failed to connect to local vector store")
    return store, "local"


def initialize_system() -> bool:
    """
    Initialize all system components.

    Returns:
        bool: True if initialization successful, False otherwise.
    """
    global face_recognizer, face_preprocessor, vector_store, \
        system_initialized, security_middleware, active_backend, active_library

    try:
        logger.info("Initializing IdentiFaceCore system...")

        # Initialize face recognizer based on configuration
        logger.info(f"Loading face recognition library: {Config.FACE_RECOGNITION_LIBRARY}")
        face_recognizer, active_library = _select_recognizer(
            Config.FACE_RECOGNITION_LIBRARY)

        if not face_recognizer.load_model():
            raise RuntimeError("Failed to load face recognition model")

        # Initialize face preprocessor (skip for HaarFace: it has a built-in detector)
        if active_library != "HaarFace":
            logger.info(f"Loading face detector: {Config.FACE_DETECTOR}")
            face_preprocessor = FacePreprocessor(
                detector_type=Config.FACE_DETECTOR,
                min_face_size=Config.MIN_FACE_SIZE,
                confidence_threshold=Config.CONFIDENCE_THRESHOLD
            )
            if not face_preprocessor.load_detector():
                raise RuntimeError("Failed to load face detector")
        else:
            face_preprocessor = None

        # Initialize vector store
        logger.info(f"Connecting to vector store backend: {Config.VECTOR_STORE_BACKEND}")
        vector_store, active_backend = _init_vector_store()
        logger.info(f"Using vector store backend: {active_backend}")

        # Attach security middleware (API key + rate limiting)
        security_middleware = SecurityMiddleware(
            app,
            api_key=Config.API_KEY or None,
            rate_limit=Config.RATE_LIMIT_REQUESTS,
            rate_window=Config.RATE_LIMIT_WINDOW,
        )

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

        # Get vector store stats if available
        store_stats = {}
        if vector_store and system_initialized:
            store_stats = vector_store.get_collection_stats()

        response = HealthResponse(
            status=status,
            timestamp=datetime.now(),
            version=Config.APP_VERSION
        )

        response_data = response.model_dump()
        response_data.update(store_stats)
        response_data["backend"] = active_backend
        response_data["recognizer"] = active_library

        return jsonify(response_data), 200

    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return jsonify({"status": "error", "message": "Health check failed"}), 500


@app.route('/face/register', methods=['POST'])
def register_face():
    """Register a new face embedding."""
    try:
        if not system_initialized:
            return jsonify({"success": False, "message": "System not initialized"}), 503

        # Reject oversized payloads before parsing
        payload_size = request.content_length or 0
        if payload_size > Config.MAX_IMAGE_PAYLOAD_BYTES * 2:
            return jsonify({
                "success": False,
                "message": "Payload too large"
            }), 413

        # Parse request
        request_data = request.get_json(silent=True)
        if not request_data:
            return jsonify({
                "success": False,
                "message": "Invalid or missing JSON body"
            }), 400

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

        # Store in vector store
        success = vector_store.insert_embedding(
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
            return jsonify(response.model_dump()), 201
        else:
            return jsonify({
                "success": False,
                "message": "Failed to store face embedding"
            }), 500

    except ValueError as e:
        # Validation errors (bad base64, bad request shape) - safe to echo
        return jsonify({
            "success": False,
            "message": str(e)
        }), 400
    except Exception as e:
        logger.error(f"Face registration failed: {str(e)}")
        logger.error(traceback.format_exc())
        # Never leak internal details to clients
        return jsonify({
            "success": False,
            "message": "Registration failed due to an internal error"
        }), 500


@app.route('/face/recognize', methods=['POST'])
def recognize_face():
    """Recognize faces in an image."""
    try:
        if not system_initialized:
            return jsonify({"success": False, "message": "System not initialized"}), 503

        # Reject oversized payloads before parsing
        payload_size = request.content_length or 0
        if payload_size > Config.MAX_IMAGE_PAYLOAD_BYTES * 2:
            return jsonify({
                "success": False,
                "message": "Payload too large"
            }), 413

        # Parse request
        request_data = request.get_json(silent=True)
        if not request_data:
            return jsonify({
                "success": False,
                "message": "Invalid or missing JSON body"
            }), 400

        face_request = FaceRecognitionRequest(**request_data)

        # Extract face embeddings
        embeddings = extract_face_embeddings(face_request.image_data)

        if not embeddings:
            return jsonify({
                "success": True,
                "message": "No faces detected in the image",
                "matches": []
            }), 200

        all_matches = []

        # Search for each detected face
        for embedding in embeddings:
            # Search in vector store
            matches = vector_store.search_similar(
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
        return jsonify(response.model_dump()), 200

    except ValueError as e:
        return jsonify({
            "success": False,
            "message": str(e),
            "matches": []
        }), 400
    except Exception as e:
        logger.error(f"Face recognition failed: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({
            "success": False,
            "message": "Recognition failed due to an internal error",
            "matches": []
        }), 500


@app.route('/face/delete/<embedding_id>', methods=['DELETE'])
def delete_face(embedding_id: str):
    """Delete a face embedding."""
    try:
        if not system_initialized:
            return jsonify({"success": False, "message": "System not initialized"}), 503

        # Delete from vector store
        success = vector_store.delete_embedding(embedding_id)

        if success:
            logger.info(f"Face embedding deleted: {embedding_id}")
            return jsonify({
                "success": True,
                "message": "Face embedding deleted successfully"
            }), 200
        else:
            return jsonify({
                "success": False,
                "message": "Embedding not found or deletion failed"
            }), 404

    except Exception as e:
        logger.error(f"Face deletion failed: {str(e)}")
        return jsonify({
            "success": False,
            "message": "Deletion failed due to an internal error"
        }), 500


@app.route('/face/<embedding_id>', methods=['GET'])
def get_face(embedding_id: str):
    """Get a single face embedding record by ID."""
    try:
        if not system_initialized:
            return jsonify({"success": False, "message": "System not initialized"}), 503

        result = vector_store.get_embedding(embedding_id)
        if result is None:
            return jsonify({
                "success": False,
                "message": "Embedding not found"
            }), 404

        embedding, metadata = result
        return jsonify({
            "success": True,
            "embedding_id": embedding_id,
            "embedding": embedding,
            "metadata": metadata
        }), 200

    except AttributeError:
        # Milvus backend does not implement get_embedding
        return jsonify({
            "success": False,
            "message": "Operation not supported by the active backend"
        }), 501
    except Exception as e:
        logger.error(f"Failed to get embedding: {str(e)}")
        return jsonify({
            "success": False,
            "message": "Failed to fetch embedding"
        }), 500


@app.route('/face/count', methods=['GET'])
def count_faces():
    """Return the number of registered face embeddings."""
    try:
        if not system_initialized:
            return jsonify({"success": False, "message": "System not initialized"}), 503

        total = vector_store.count()
        return jsonify({
            "success": True,
            "count": total
        }), 200

    except AttributeError:
        return jsonify({
            "success": False,
            "message": "Operation not supported by the active backend"
        }), 501
    except Exception as e:
        logger.error(f"Failed to count embeddings: {str(e)}")
        return jsonify({"success": False, "message": "Failed to count"}), 500


@app.route('/face/list', methods=['GET'])
def list_faces():
    """List registered face embeddings (id + metadata), paginated."""
    try:
        if not system_initialized:
            return jsonify({"success": False, "message": "System not initialized"}), 503

        limit = min(int(request.args.get('limit', 50)), 200)
        offset = max(int(request.args.get('offset', 0)), 0)

        items = vector_store.list_embeddings(limit=limit, offset=offset)
        total = vector_store.count()

        return jsonify({
            "success": True,
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": items
        }), 200

    except AttributeError:
        return jsonify({
            "success": False,
            "message": "Operation not supported by the active backend"
        }), 501
    except Exception as e:
        logger.error(f"Failed to list embeddings: {str(e)}")
        return jsonify({"success": False, "message": "Failed to list"}), 500


@app.route('/system/stats', methods=['GET'])
def get_system_stats():
    """Get system statistics."""
    try:
        if not system_initialized:
            return jsonify({"error": "System not initialized"}), 503

        stats = {
            "system_status": "running",
            "version": Config.APP_VERSION,
            "face_recognition_library": active_library,
            "configured_library": Config.FACE_RECOGNITION_LIBRARY,
            "face_detector": "HaarCascade (built-in)"
                if active_library == "HaarFace" else Config.FACE_DETECTOR,
            "storage_backend": active_backend,
            "embedding_dimension": Config.EMBEDDING_DIMENSION,
            "similarity_metric": Config.SIMILARITY_METRIC,
            "recognition_threshold": Config.RECOGNITION_THRESHOLD,
            "authentication_enabled": bool(Config.API_KEY),
            "rate_limit": f"{Config.RATE_LIMIT_REQUESTS}/{Config.RATE_LIMIT_WINDOW}s"
        }

        # Add vector store stats
        if vector_store:
            store_stats = vector_store.get_collection_stats()
            stats.update(store_stats)

        return jsonify(stats), 200

    except Exception as e:
        logger.error(f"Failed to get system stats: {str(e)}")
        return jsonify({"error": "Failed to get system stats"}), 500


@app.route('/system/config', methods=['GET'])
def get_system_config():
    """Get the current runtime configuration (secrets redacted)."""
    try:
        return jsonify({
            "success": True,
            "config": {
                "app_name": Config.APP_NAME,
                "version": Config.APP_VERSION,
                "face_recognition_library": Config.FACE_RECOGNITION_LIBRARY,
                "vector_store_backend": Config.VECTOR_STORE_BACKEND,
                "milvus_host": Config.MILVUS_HOST,
                "milvus_port": Config.MILVUS_PORT,
                "milvus_collection_name": Config.MILVUS_COLLECTION_NAME,
                "local_db_path": Config.LOCAL_DB_PATH,
                "embedding_dimension": Config.EMBEDDING_DIMENSION,
                "similarity_metric": Config.SIMILARITY_METRIC,
                "recognition_threshold": Config.RECOGNITION_THRESHOLD,
                "face_detector": Config.FACE_DETECTOR,
                "min_face_size": Config.MIN_FACE_SIZE,
                "confidence_threshold": Config.CONFIDENCE_THRESHOLD,
                "flask_host": Config.FLASK_HOST,
                "flask_port": Config.FLASK_PORT,
                "rate_limit_requests": Config.RATE_LIMIT_REQUESTS,
                "rate_limit_window": Config.RATE_LIMIT_WINDOW,
                "max_image_payload_bytes": Config.MAX_IMAGE_PAYLOAD_BYTES,
                "api_key_configured": bool(Config.API_KEY),
            }
        }), 200
    except Exception as e:
        logger.error(f"Failed to get config: {str(e)}")
        return jsonify({"success": False, "message": "Failed"}), 500


@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Prometheus-style plain-text metrics endpoint."""
    try:
        if not system_initialized:
            return "system_initialized 0", 503, {"Content-Type": "text/plain"}

        total = vector_store.count() if vector_store else 0
        lines = [
            "# HELP identifacecore_registered_faces Total registered face embeddings",
            "# TYPE identifacecore_registered_faces gauge",
            f"identifacecore_registered_faces {total}",
            "# HELP identifacecore_system_initialized Whether the system is initialized",
            "# TYPE identifacecore_system_initialized gauge",
            "identifacecore_system_initialized 1",
        ]
        return "\n".join(lines), 200, {"Content-Type": "text/plain; charset=utf-8"}
    except Exception as e:
        logger.error(f"Failed to get metrics: {str(e)}")
        return "identifacecore_system_initialized 0", 500, {"Content-Type": "text/plain"}


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({
        "error": "Endpoint not found",
        "message": "The requested endpoint does not exist"
    }), 404


@app.errorhandler(405)
def method_not_allowed(error):
    """Handle 405 errors."""
    return jsonify({
        "error": "Method not allowed",
        "message": "The HTTP method is not allowed for this endpoint"
    }), 405


@app.errorhandler(413)
def payload_too_large(error):
    """Handle 413 errors."""
    return jsonify({
        "error": "Payload too large",
        "message": "The request payload exceeds the allowed size"
    }), 413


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
