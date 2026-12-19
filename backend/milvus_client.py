"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Milvus client for vector database operations.
Handles face embedding storage, indexing, and similarity search.
"""

from typing import List, Dict, Any, Optional, Tuple
import logging
from pymilvus import (
    connections, Collection, CollectionSchema, FieldSchema, DataType,
    utility, Index
)
import json

logger = logging.getLogger("IdentiFaceCore.Milvus")

class MilvusClient:
    """Client for interacting with Milvus vector database."""
    
    def __init__(self, host: str = "localhost", port: int = 19530, 
                 collection_name: str = "face_embeddings", 
                 embedding_dimension: int = 512):
        """
        Initialize Milvus client.
        
        Args:
            host: Milvus server host.
            port: Milvus server port.
            collection_name: Name of the collection to store embeddings.
            embedding_dimension: Dimension of face embeddings.
        """
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.embedding_dimension = embedding_dimension
        self.collection = None
        self.connected = False
        
    def connect(self) -> bool:
        """
        Connect to Milvus server.
        
        Returns:
            bool: True if connection successful, False otherwise.
        """
        try:
            logger.info(f"Connecting to Milvus at {self.host}:{self.port}")
            
            # Connect to Milvus
            connections.connect(
                alias="default",
                host=self.host,
                port=self.port
            )
            
            self.connected = True
            logger.info("Connected to Milvus successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {str(e)}")
            self.connected = False
            return False
    
    def create_collection(self, index_type: str = "HNSW") -> bool:
        """
        Create collection with appropriate schema and index.
        
        Args:
            index_type: Type of index to create (HNSW, IVF_FLAT, etc.).
            
        Returns:
            bool: True if collection created successfully, False otherwise.
        """
        try:
            if not self.connected:
                raise RuntimeError("Not connected to Milvus")
            
            # Check if collection already exists
            if utility.has_collection(self.collection_name):
                logger.info(f"Collection {self.collection_name} already exists")
                self.collection = Collection(self.collection_name)
                return True
            
            logger.info(f"Creating collection: {self.collection_name}")
            
            # Define schema
            fields = [
                FieldSchema(
                    name="id",
                    dtype=DataType.VARCHAR,
                    max_length=64,
                    is_primary=True,
                    description="Unique identifier for face embedding"
                ),
                FieldSchema(
                    name="embedding",
                    dtype=DataType.FLOAT_VECTOR,
                    dim=self.embedding_dimension,
                    description="Face embedding vector"
                ),
                FieldSchema(
                    name="metadata",
                    dtype=DataType.VARCHAR,
                    max_length=1024,
                    description="JSON metadata associated with the face"
                )
            ]
            
            schema = CollectionSchema(
                fields=fields,
                description="Face embeddings collection for IdentiFaceCore"
            )
            
            # Create collection
            self.collection = Collection(
                name=self.collection_name,
                schema=schema
            )
            
            # Create index
            self._create_index(index_type)
            
            logger.info(f"Collection {self.collection_name} created successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create collection: {str(e)}")
            return False
    
    def _create_index(self, index_type: str = "HNSW") -> bool:
        """
        Create index on embedding field.
        
        Args:
            index_type: Type of index to create.
            
        Returns:
            bool: True if index created successfully, False otherwise.
        """
        try:
            logger.info(f"Creating {index_type} index on embedding field")
            
            # Index parameters based on type
            if index_type == "HNSW":
                index_params = {
                    "metric_type": "COSINE",
                    "index_type": "HNSW",
                    "params": {
                        "M": 16,
                        "efConstruction": 200
                    }
                }
            elif index_type == "IVF_FLAT":
                index_params = {
                    "metric_type": "COSINE",
                    "index_type": "IVF_FLAT",
                    "params": {
                        "nlist": 1024
                    }
                }
            elif index_type == "FLAT":
                index_params = {
                    "metric_type": "COSINE",
                    "index_type": "FLAT",
                    "params": {}
                }
            else:
                raise ValueError(f"Unsupported index type: {index_type}")
            
            # Create index
            self.collection.create_index(
                field_name="embedding",
                index_params=index_params
            )
            
            logger.info(f"{index_type} index created successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create index: {str(e)}")
            return False
    
    def load_collection(self) -> bool:
        """
        Load collection into memory for search operations.
        
        Returns:
            bool: True if collection loaded successfully, False otherwise.
        """
        try:
            if self.collection is None:
                self.collection = Collection(self.collection_name)
            
            self.collection.load()
            logger.info(f"Collection {self.collection_name} loaded into memory")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load collection: {str(e)}")
            return False
    
    def insert_embedding(self, embedding_id: str, embedding: List[float], 
                        metadata: Optional[Dict[str, Any]] = None) -> bool:
        """
        Insert a face embedding into the collection.
        
        Args:
            embedding_id: Unique identifier for the embedding.
            embedding: Face embedding vector.
            metadata: Optional metadata dictionary.
            
        Returns:
            bool: True if insertion successful, False otherwise.
        """
        try:
            if self.collection is None:
                raise RuntimeError("Collection not initialized")
            
            # Prepare metadata as JSON string
            metadata_json = json.dumps(metadata) if metadata else "{}"
            
            # Prepare data
            data = [
                [embedding_id],
                [embedding],
                [metadata_json]
            ]
            
            # Insert data
            mr = self.collection.insert(data)
            
            # Flush to ensure data is written
            self.collection.flush()
            
            logger.debug(f"Inserted embedding {embedding_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to insert embedding: {str(e)}")
            return False
    
    def search_similar(self, query_embedding: List[float], top_k: int = 5,
                      similarity_threshold: float = 0.6) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Search for similar face embeddings.
        
        Args:
            query_embedding: Query embedding vector.
            top_k: Number of top similar embeddings to return.
            similarity_threshold: Minimum similarity threshold.
            
        Returns:
            List[Tuple[str, float, Dict[str, Any]]]: List of (id, similarity, metadata) tuples.
        """
        try:
            if self.collection is None:
                raise RuntimeError("Collection not initialized")
            
            # Search parameters
            search_params = {
                "metric_type": "COSINE",
                "params": {
                    "ef": 64  # For HNSW index
                }
            }
            
            # Perform search
            results = self.collection.search(
                data=[query_embedding],
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                output_fields=["metadata"]
            )
            
            # Process results
            matches = []
            for hits in results:
                for hit in hits:
                    similarity = float(hit.score)
                    
                    # Apply similarity threshold
                    if similarity >= similarity_threshold:
                        embedding_id = hit.id
                        metadata_json = hit.entity.get("metadata", "{}")
                        
                        try:
                            metadata = json.loads(metadata_json)
                        except json.JSONDecodeError:
                            metadata = {}
                        
                        matches.append((embedding_id, similarity, metadata))
            
            return matches
            
        except Exception as e:
            logger.error(f"Failed to search similar embeddings: {str(e)}")
            return []
    
    def delete_embedding(self, embedding_id: str) -> bool:
        """
        Delete a face embedding from the collection.
        
        Args:
            embedding_id: Unique identifier of the embedding to delete.
            
        Returns:
            bool: True if deletion successful, False otherwise.
        """
        try:
            if self.collection is None:
                raise RuntimeError("Collection not initialized")
            
            # Delete by ID
            expr = f'id == "{embedding_id}"'
            self.collection.delete(expr)
            
            # Flush to ensure deletion is applied
            self.collection.flush()
            
            logger.debug(f"Deleted embedding {embedding_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete embedding: {str(e)}")
            return False
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get collection statistics.

        Returns:
            Dict[str, Any]: Collection statistics.
        """
        try:
            if self.collection is None:
                return {}

            stats = self.collection.num_entities

            return {
                "total_embeddings": stats,
                "collection_name": self.collection_name,
                "embedding_dimension": self.embedding_dimension,
                "backend": "milvus"
            }

        except Exception as e:
            logger.error(f"Failed to get collection stats: {str(e)}")
            return {}

    def get_embedding(self, embedding_id: str) -> Optional[Tuple[List[float], Dict[str, Any]]]:
        """
        Fetch one embedding with its metadata by ID.

        Args:
            embedding_id: Unique identifier of the embedding.

        Returns:
            Optional[Tuple[List[float], Dict[str, Any]]]: (vector, metadata)
            or None when the id does not exist.
        """
        try:
            if self.collection is None:
                raise RuntimeError("Collection not initialized")

            results = self.collection.query(
                expr=f'id == "{embedding_id}"',
                output_fields=["embedding", "metadata"],
            )

            if not results:
                return None

            row = results[0]
            try:
                metadata = json.loads(row.get("metadata", "{}"))
            except json.JSONDecodeError:
                metadata = {}
            return list(row.get("embedding", [])), metadata

        except Exception as e:
            logger.error(f"Failed to get embedding {embedding_id}: {str(e)}")
            return None

    def list_embeddings(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """
        List stored embeddings (id + metadata) ordered by id.

        Args:
            limit: Maximum number of rows to return.
            offset: Number of rows to skip.

        Returns:
            List[Dict[str, Any]]: Embedding records for administration UIs.
        """
        try:
            if self.collection is None:
                raise RuntimeError("Collection not initialized")

            results = self.collection.query(
                expr='id != ""',
                output_fields=["metadata"],
                limit=limit,
                offset=offset,
            )

            items = []
            for row in results:
                try:
                    metadata = json.loads(row.get("metadata", "{}"))
                except json.JSONDecodeError:
                    metadata = {}
                items.append({
                    "embedding_id": row.get("id", ""),
                    "metadata": metadata,
                })
            return items

        except Exception as e:
            logger.error(f"Failed to list embeddings: {str(e)}")
            return []

    def count(self) -> int:
        """
        Count stored embeddings.

        Returns:
            int: Total number of embeddings in the collection.
        """
        try:
            return int(self.get_collection_stats().get("total_embeddings", 0))
        except Exception as e:
            logger.error(f"Failed to count embeddings: {str(e)}")
            return 0
    
    def disconnect(self):
        """Disconnect from Milvus server."""
        try:
            if self.connected:
                connections.disconnect("default")
                self.connected = False
                logger.info("Disconnected from Milvus")
        except Exception as e:
            logger.error(f"Error during disconnect: {str(e)}")

