"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

System manager for IdentiFaceCore.
Handles dynamic switching between face recognition libraries and system
coordination, with pluggable storage backends (Milvus or local SQLite).
"""

import logging
from typing import Optional, Dict, Any, List
from config import Config
from face_recognition import InsightFaceRecognizer, DeepFaceRecognizer, BaseFaceRecognizer
from face_recognition.local_recognizers import HaarFaceRecognizer
from face_processing import FacePreprocessor
from milvus_client import MilvusClient
from local_vector_store import LocalVectorStore
from utils import setup_logging

logger = logging.getLogger("IdentiFaceCore.SystemManager")

# Candidate libraries in Auto mode, ordered by accuracy.
LIBRARY_ORDER = ["InsightFace", "DeepFace", "HaarFace"]


class SystemManager:
    """Central system manager for IdentiFaceCore."""

    def __init__(self):
        """Initialize system manager."""
        self.face_recognizer: Optional[BaseFaceRecognizer] = None
        self.face_preprocessor: Optional[FacePreprocessor] = None
        self.vector_store: Optional[Any] = None
        self.initialized = False
        self.current_library = None
        self.current_detector = None
        self.current_backend = None

    # ------------------------------------------------------------------ #
    # Initialization
    # ------------------------------------------------------------------ #
    def initialize(self) -> bool:
        """
        Initialize all system components.

        Returns:
            bool: True if initialization successful, False otherwise.
        """
        try:
            logger.info("Initializing IdentiFaceCore system...")

            if not self._initialize_face_recognizer():
                return False

            if not self._initialize_face_preprocessor():
                return False

            if not self._initialize_vector_store():
                return False

            self.initialized = True
            logger.info("IdentiFaceCore system initialized successfully")
            return True

        except Exception as e:
            logger.error(f"System initialization failed: {str(e)}")
            self.initialized = False
            return False

    def _make_recognizer(self, library_name: str):
        """Instantiate a recognizer by library name (no model load)."""
        if library_name == "InsightFace":
            return InsightFaceRecognizer()
        if library_name == "DeepFace":
            return DeepFaceRecognizer()
        if library_name == "HaarFace":
            return HaarFaceRecognizer()
        raise ValueError(
            f"Unsupported face recognition library: {library_name}")

    def _initialize_face_recognizer(self) -> bool:
        """Initialize face recognizer based on configuration."""
        try:
            requested = Config.FACE_RECOGNITION_LIBRARY
            logger.info(f"Loading face recognition library: {requested}")

            if requested == "Auto":
                # Try libraries in accuracy order; fall back gracefully.
                for candidate in LIBRARY_ORDER:
                    try:
                        recognizer = self._make_recognizer(candidate)
                        if recognizer.load_model():
                            self.face_recognizer = recognizer
                            self.current_library = candidate
                            logger.info(f"Auto mode selected: {candidate}")
                            return True
                        logger.warning(
                            f"{candidate} failed to load; trying next")
                    except Exception as exc:
                        logger.warning(f"{candidate} unavailable: {exc}")
                raise RuntimeError(
                    "No face recognition library could be initialized")
            else:
                recognizer = self._make_recognizer(requested)
                if not recognizer.load_model():
                    raise RuntimeError("Failed to load face recognition model")
                self.face_recognizer = recognizer
                self.current_library = requested

            logger.info(f"Face recognizer loaded: {self.current_library}")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize face recognizer: {str(e)}")
            return False

    def _initialize_face_preprocessor(self) -> bool:
        """Initialize face preprocessor based on configuration."""
        try:
            # HaarFace has a built-in detector; skip the external one.
            if self.current_library == "HaarFace":
                self.face_preprocessor = None
                self.current_detector = "HaarCascade (built-in)"
                logger.info(
                    "Using HaarFace built-in detector (no external detector)")
                return True

            logger.info(f"Loading face detector: {Config.FACE_DETECTOR}")

            self.face_preprocessor = FacePreprocessor(
                detector_type=Config.FACE_DETECTOR,
                min_face_size=Config.MIN_FACE_SIZE,
                confidence_threshold=Config.CONFIDENCE_THRESHOLD
            )

            if not self.face_preprocessor.load_detector():
                raise RuntimeError("Failed to load face detector")

            self.current_detector = Config.FACE_DETECTOR
            logger.info(f"Face detector loaded: {self.current_detector}")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize face preprocessor: {str(e)}")
            return False

    def _initialize_vector_store(self) -> bool:
        """Initialize the configured vector store backend."""
        try:
            backend = Config.VECTOR_STORE_BACKEND
            logger.info(f"Connecting to vector store backend: {backend}")

            if backend == "milvus":
                self.vector_store = self._connect_milvus()
                self.current_backend = "milvus"
                return True

            if backend == "local":
                self.vector_store = self._connect_local()
                self.current_backend = "local"
                logger.info("Using local SQLite vector store")
                return True

            # auto: prefer Milvus, fall back to local when unreachable
            try:
                self.vector_store = self._connect_milvus()
                self.current_backend = "milvus"
                logger.info("Auto mode: using Milvus backend")
                return True
            except Exception as exc:
                logger.warning(
                    f"Milvus unavailable ({exc}); falling back to local store")
                self.vector_store = self._connect_local()
                self.current_backend = "local"
                logger.info("Using local SQLite vector store")
                return True

        except Exception as e:
            logger.error(f"Failed to initialize vector store: {str(e)}")
            return False

    def _connect_milvus(self) -> MilvusClient:
        """Create, connect and prepare a Milvus client or raise."""
        client = MilvusClient(
            host=Config.MILVUS_HOST,
            port=Config.MILVUS_PORT,
            collection_name=Config.MILVUS_COLLECTION_NAME,
            embedding_dimension=Config.EMBEDDING_DIMENSION
        )
        if not client.connect():
            raise RuntimeError("Failed to connect to Milvus")
        if not client.create_collection():
            raise RuntimeError("Failed to create Milvus collection")
        if not client.load_collection():
            raise RuntimeError("Failed to load Milvus collection")
        return client

    def _connect_local(self) -> LocalVectorStore:
        """Create and connect a local SQLite store or raise."""
        client = LocalVectorStore(
            db_path=Config.LOCAL_DB_PATH,
            embedding_dimension=Config.EMBEDDING_DIMENSION,
            similarity_metric=Config.SIMILARITY_METRIC
        )
        if not client.connect():
            raise RuntimeError("Failed to connect to local vector store")
        return client

    # ------------------------------------------------------------------ #
    # Dynamic switching
    # ------------------------------------------------------------------ #
    def switch_face_recognizer(self, library_name: str) -> bool:
        """
        Dynamically switch face recognition library.

        Args:
            library_name: Name of the library to switch to
                ("InsightFace", "DeepFace" or "HaarFace").

        Returns:
            bool: True if switch successful, False otherwise.
        """
        try:
            if library_name == self.current_library:
                logger.info(f"Already using {library_name}")
                return True

            logger.info(f"Switching face recognition library to: {library_name}")

            # Create and load the new recognizer BEFORE replacing the old
            # one, so a failed switch never leaves the system without a model.
            new_recognizer = self._make_recognizer(library_name)
            if not new_recognizer.load_model():
                raise RuntimeError("Failed to load new face recognition model")

            self.face_recognizer = new_recognizer
            self.current_library = library_name

            # Reload preprocessor when moving to/from HaarFace
            if library_name == "HaarFace":
                self.face_preprocessor = None
                self.current_detector = "HaarCascade (built-in)"
            else:
                self._initialize_face_preprocessor()

            logger.info(f"Successfully switched to {library_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to switch face recognizer: {str(e)}")
            return False

    def switch_face_detector(self, detector_name: str) -> bool:
        """
        Dynamically switch face detector.

        Args:
            detector_name: Name of the detector to switch to
                ("MTCNN" or "RetinaFace").

        Returns:
            bool: True if switch successful, False otherwise.
        """
        try:
            if self.current_library == "HaarFace":
                logger.warning(
                    "HaarFace uses its built-in detector; "
                    "switch ignored. Switch library first.")
                return False

            if detector_name == self.current_detector:
                logger.info(f"Already using {detector_name}")
                return True

            logger.info(f"Switching face detector to: {detector_name}")

            new_preprocessor = FacePreprocessor(
                detector_type=detector_name,
                min_face_size=Config.MIN_FACE_SIZE,
                confidence_threshold=Config.CONFIDENCE_THRESHOLD
            )

            if not new_preprocessor.load_detector():
                raise RuntimeError("Failed to load new face detector")

            self.face_preprocessor = new_preprocessor
            self.current_detector = detector_name

            logger.info(f"Successfully switched to {detector_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to switch face detector: {str(e)}")
            return False

    # ------------------------------------------------------------------ #
    # Status and operations
    # ------------------------------------------------------------------ #
    def get_system_status(self) -> Dict[str, Any]:
        """
        Get current system status.

        Returns:
            Dict[str, Any]: System status information.
        """
        status = {
            "initialized": self.initialized,
            "current_library": self.current_library,
            "current_detector": self.current_detector,
            "storage_backend": self.current_backend,
            "embedding_dimension": Config.EMBEDDING_DIMENSION,
            "similarity_metric": Config.SIMILARITY_METRIC,
            "recognition_threshold": Config.RECOGNITION_THRESHOLD
        }

        if self.face_recognizer:
            status["face_recognizer_loaded"] = self.face_recognizer.is_model_loaded()

        if self.face_preprocessor:
            status["face_detector_loaded"] = self.face_preprocessor.is_loaded()

        if self.vector_store:
            status["vector_store_connected"] = getattr(
                self.vector_store, "connected", True)
            store_stats = self.vector_store.get_collection_stats()
            status.update(store_stats)

        return status

    def extract_embeddings(self, image_data: str) -> List[List[float]]:
        """
        Extract face embeddings from image data.

        Args:
            image_data: Base64 encoded image data.

        Returns:
            List[List[float]]: List of face embeddings.
        """
        if not self.initialized:
            raise RuntimeError("System not initialized")

        from utils import base64_to_image

        image = base64_to_image(image_data)
        return self.face_recognizer.process_image(image)

    def register_face(self, image_data: str, metadata: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """
        Register a face embedding.

        Returns:
            str: Embedding ID if successful, None otherwise.
        """
        if not self.initialized:
            raise RuntimeError("System not initialized")

        import uuid

        embeddings = self.extract_embeddings(image_data)

        if not embeddings:
            return None

        if len(embeddings) > 1:
            raise ValueError("Multiple faces detected. Please provide an image with a single face.")

        embedding = embeddings[0]
        embedding_id = str(uuid.uuid4())

        success = self.vector_store.insert_embedding(
            embedding_id=embedding_id,
            embedding=embedding,
            metadata=metadata
        )

        return embedding_id if success else None

    def recognize_faces(self, image_data: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Recognize faces in image.

        Returns:
            List[Dict[str, Any]]: List of face matches.
        """
        if not self.initialized:
            raise RuntimeError("System not initialized")

        embeddings = self.extract_embeddings(image_data)

        if not embeddings:
            return []

        all_matches = []

        for embedding in embeddings:
            matches = self.vector_store.search_similar(
                query_embedding=embedding,
                top_k=top_k,
                similarity_threshold=Config.RECOGNITION_THRESHOLD
            )

            for embedding_id, similarity, metadata in matches:
                match = {
                    "embedding_id": embedding_id,
                    "similarity_score": similarity,
                    "metadata": metadata
                }
                all_matches.append(match)

        all_matches.sort(key=lambda x: x["similarity_score"], reverse=True)
        return all_matches[:top_k]

    def delete_face(self, embedding_id: str) -> bool:
        """
        Delete a face embedding.

        Returns:
            bool: True if deletion successful, False otherwise.
        """
        if not self.initialized:
            raise RuntimeError("System not initialized")

        return self.vector_store.delete_embedding(embedding_id)

    def shutdown(self):
        """Shutdown system and cleanup resources."""
        try:
            logger.info("Shutting down IdentiFaceCore system...")

            if self.vector_store:
                self.vector_store.disconnect()

            self.initialized = False
            logger.info("System shutdown completed")

        except Exception as e:
            logger.error(f"Error during system shutdown: {str(e)}")

# Global system manager instance
system_manager = SystemManager()
