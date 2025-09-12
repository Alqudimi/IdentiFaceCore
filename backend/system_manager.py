"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

System manager for IdentiFaceCore.
Handles dynamic switching between face recognition libraries and system coordination.
"""

import logging
from typing import Optional, Dict, Any, List
from config import Config
from face_recognition import InsightFaceRecognizer, DeepFaceRecognizer, BaseFaceRecognizer
from face_processing import FacePreprocessor
from milvus_client import MilvusClient
from utils import setup_logging

logger = logging.getLogger("IdentiFaceCore.SystemManager")

class SystemManager:
    """Central system manager for IdentiFaceCore."""
    
    def __init__(self):
        """Initialize system manager."""
        self.face_recognizer: Optional[BaseFaceRecognizer] = None
        self.face_preprocessor: Optional[FacePreprocessor] = None
        self.milvus_client: Optional[MilvusClient] = None
        self.initialized = False
        self.current_library = None
        self.current_detector = None
        
    def initialize(self) -> bool:
        """
        Initialize all system components.
        
        Returns:
            bool: True if initialization successful, False otherwise.
        """
        try:
            logger.info("Initializing IdentiFaceCore system...")
            
            # Initialize face recognizer
            if not self._initialize_face_recognizer():
                return False
            
            # Initialize face preprocessor
            if not self._initialize_face_preprocessor():
                return False
            
            # Initialize Milvus client
            if not self._initialize_milvus():
                return False
            
            self.initialized = True
            logger.info("IdentiFaceCore system initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"System initialization failed: {str(e)}")
            self.initialized = False
            return False
    
    def _initialize_face_recognizer(self) -> bool:
        """Initialize face recognizer based on configuration."""
        try:
            logger.info(f"Loading face recognition library: {Config.FACE_RECOGNITION_LIBRARY}")
            
            if Config.FACE_RECOGNITION_LIBRARY == "InsightFace":
                self.face_recognizer = InsightFaceRecognizer()
            elif Config.FACE_RECOGNITION_LIBRARY == "DeepFace":
                self.face_recognizer = DeepFaceRecognizer()
            else:
                raise ValueError(f"Unsupported face recognition library: {Config.FACE_RECOGNITION_LIBRARY}")
            
            # Load model
            if not self.face_recognizer.load_model():
                raise RuntimeError("Failed to load face recognition model")
            
            self.current_library = Config.FACE_RECOGNITION_LIBRARY
            logger.info(f"Face recognizer loaded: {self.current_library}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize face recognizer: {str(e)}")
            return False
    
    def _initialize_face_preprocessor(self) -> bool:
        """Initialize face preprocessor based on configuration."""
        try:
            logger.info(f"Loading face detector: {Config.FACE_DETECTOR}")
            
            self.face_preprocessor = FacePreprocessor(
                detector_type=Config.FACE_DETECTOR,
                min_face_size=Config.MIN_FACE_SIZE,
                confidence_threshold=Config.CONFIDENCE_THRESHOLD
            )
            
            # Load detector
            if not self.face_preprocessor.load_detector():
                raise RuntimeError("Failed to load face detector")
            
            self.current_detector = Config.FACE_DETECTOR
            logger.info(f"Face detector loaded: {self.current_detector}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize face preprocessor: {str(e)}")
            return False
    
    def _initialize_milvus(self) -> bool:
        """Initialize Milvus client."""
        try:
            logger.info("Connecting to Milvus database...")
            
            self.milvus_client = MilvusClient(
                host=Config.MILVUS_HOST,
                port=Config.MILVUS_PORT,
                collection_name=Config.MILVUS_COLLECTION_NAME,
                embedding_dimension=Config.EMBEDDING_DIMENSION
            )
            
            # Connect to Milvus
            if not self.milvus_client.connect():
                raise RuntimeError("Failed to connect to Milvus")
            
            # Create collection if it doesn't exist
            if not self.milvus_client.create_collection():
                raise RuntimeError("Failed to create Milvus collection")
            
            # Load collection into memory
            if not self.milvus_client.load_collection():
                raise RuntimeError("Failed to load Milvus collection")
            
            logger.info("Milvus client initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize Milvus client: {str(e)}")
            return False
    
    def switch_face_recognizer(self, library_name: str) -> bool:
        """
        Dynamically switch face recognition library.
        
        Args:
            library_name: Name of the library to switch to ("InsightFace" or "DeepFace").
            
        Returns:
            bool: True if switch successful, False otherwise.
        """
        try:
            if library_name == self.current_library:
                logger.info(f"Already using {library_name}")
                return True
            
            logger.info(f"Switching face recognition library to: {library_name}")
            
            # Create new recognizer
            if library_name == "InsightFace":
                new_recognizer = InsightFaceRecognizer()
            elif library_name == "DeepFace":
                new_recognizer = DeepFaceRecognizer()
            else:
                raise ValueError(f"Unsupported face recognition library: {library_name}")
            
            # Load new model
            if not new_recognizer.load_model():
                raise RuntimeError("Failed to load new face recognition model")
            
            # Switch to new recognizer
            self.face_recognizer = new_recognizer
            self.current_library = library_name
            
            logger.info(f"Successfully switched to {library_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to switch face recognizer: {str(e)}")
            return False
    
    def switch_face_detector(self, detector_name: str) -> bool:
        """
        Dynamically switch face detector.
        
        Args:
            detector_name: Name of the detector to switch to ("MTCNN" or "RetinaFace").
            
        Returns:
            bool: True if switch successful, False otherwise.
        """
        try:
            if detector_name == self.current_detector:
                logger.info(f"Already using {detector_name}")
                return True
            
            logger.info(f"Switching face detector to: {detector_name}")
            
            # Create new preprocessor
            new_preprocessor = FacePreprocessor(
                detector_type=detector_name,
                min_face_size=Config.MIN_FACE_SIZE,
                confidence_threshold=Config.CONFIDENCE_THRESHOLD
            )
            
            # Load new detector
            if not new_preprocessor.load_detector():
                raise RuntimeError("Failed to load new face detector")
            
            # Switch to new preprocessor
            self.face_preprocessor = new_preprocessor
            self.current_detector = detector_name
            
            logger.info(f"Successfully switched to {detector_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to switch face detector: {str(e)}")
            return False
    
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
            "embedding_dimension": Config.EMBEDDING_DIMENSION,
            "similarity_metric": Config.SIMILARITY_METRIC,
            "recognition_threshold": Config.RECOGNITION_THRESHOLD
        }
        
        # Add component status
        if self.face_recognizer:
            status["face_recognizer_loaded"] = self.face_recognizer.is_model_loaded()
        
        if self.face_preprocessor:
            status["face_detector_loaded"] = self.face_preprocessor.is_loaded()
        
        if self.milvus_client:
            status["milvus_connected"] = self.milvus_client.connected
            milvus_stats = self.milvus_client.get_collection_stats()
            status.update(milvus_stats)
        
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
        
        # Convert base64 to image
        image = base64_to_image(image_data)
        
        # Extract embeddings using current recognizer
        embeddings = self.face_recognizer.process_image(image)
        
        return embeddings
    
    def register_face(self, image_data: str, metadata: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """
        Register a face embedding.
        
        Args:
            image_data: Base64 encoded image data.
            metadata: Optional metadata dictionary.
            
        Returns:
            str: Embedding ID if successful, None otherwise.
        """
        if not self.initialized:
            raise RuntimeError("System not initialized")
        
        import uuid
        
        # Extract embeddings
        embeddings = self.extract_embeddings(image_data)
        
        if not embeddings:
            return None
        
        if len(embeddings) > 1:
            raise ValueError("Multiple faces detected. Please provide an image with a single face.")
        
        # Use the first (and only) embedding
        embedding = embeddings[0]
        
        # Generate unique ID
        embedding_id = str(uuid.uuid4())
        
        # Store in Milvus
        success = self.milvus_client.insert_embedding(
            embedding_id=embedding_id,
            embedding=embedding,
            metadata=metadata
        )
        
        return embedding_id if success else None
    
    def recognize_faces(self, image_data: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Recognize faces in image.
        
        Args:
            image_data: Base64 encoded image data.
            top_k: Number of top matches to return.
            
        Returns:
            List[Dict[str, Any]]: List of face matches.
        """
        if not self.initialized:
            raise RuntimeError("System not initialized")
        
        # Extract embeddings
        embeddings = self.extract_embeddings(image_data)
        
        if not embeddings:
            return []
        
        all_matches = []
        
        # Search for each detected face
        for embedding in embeddings:
            matches = self.milvus_client.search_similar(
                query_embedding=embedding,
                top_k=top_k,
                similarity_threshold=Config.RECOGNITION_THRESHOLD
            )
            
            # Convert to dictionary format
            for embedding_id, similarity, metadata in matches:
                match = {
                    "embedding_id": embedding_id,
                    "similarity_score": similarity,
                    "metadata": metadata
                }
                all_matches.append(match)
        
        # Sort by similarity score (descending)
        all_matches.sort(key=lambda x: x["similarity_score"], reverse=True)
        
        # Limit to top_k results
        return all_matches[:top_k]
    
    def delete_face(self, embedding_id: str) -> bool:
        """
        Delete a face embedding.
        
        Args:
            embedding_id: Unique identifier of the embedding to delete.
            
        Returns:
            bool: True if deletion successful, False otherwise.
        """
        if not self.initialized:
            raise RuntimeError("System not initialized")
        
        return self.milvus_client.delete_embedding(embedding_id)
    
    def shutdown(self):
        """Shutdown system and cleanup resources."""
        try:
            logger.info("Shutting down IdentiFaceCore system...")
            
            if self.milvus_client:
                self.milvus_client.disconnect()
            
            self.initialized = False
            logger.info("System shutdown completed")
            
        except Exception as e:
            logger.error(f"Error during system shutdown: {str(e)}")

# Global system manager instance
system_manager = SystemManager()

