"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Abstract vector store interface for IdentiFaceCore.
Defines the unified contract for all embedding storage backends
(Milvus, SQLite/NumPy local backend, or in-memory).
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple


class BaseVectorStore(ABC):
    """Abstract base class for embedding storage backends.

    Every backend must implement insert, search, delete, count and stats so the
    rest of the system (API server, SystemManager, benchmarks) is fully
    independent of the storage technology in use.
    """

    backend_name: str = "base"

    @abstractmethod
    def initialize(self) -> bool:
        """Prepare the backend (connect, create schema/collection/table).

        Returns:
            bool: True when the backend is ready for operations.
        """
        raise NotImplementedError

    @abstractmethod
    def insert_embedding(self, embedding_id: str, embedding: List[float],
                         metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Store one embedding with its identifier and metadata."""
        raise NotImplementedError

    @abstractmethod
    def search_similar(self, query_embedding: List[float], top_k: int = 5,
                       similarity_threshold: float = 0.6
                       ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Return up to top_k (id, similarity, metadata) tuples whose similarity
        is greater than or equal to similarity_threshold, best match first."""
        raise NotImplementedError

    @abstractmethod
    def delete_embedding(self, embedding_id: str) -> bool:
        """Delete a single embedding by its unique identifier."""
        raise NotImplementedError

    @abstractmethod
    def get_embedding(self, embedding_id: str
                      ) -> Optional[Tuple[List[float], Dict[str, Any]]]:
        """Fetch one embedding and its metadata, or None when not found."""
        raise NotImplementedError

    @abstractmethod
    def list_embeddings(self, limit: int = 100, offset: int = 0
                        ) -> List[Dict[str, Any]]:
        """List stored embeddings (id + metadata) for administration UIs."""
        raise NotImplementedError

    @abstractmethod
    def count(self) -> int:
        """Return the total number of stored embeddings."""
        raise NotImplementedError

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Return backend-specific statistics as a dictionary."""
        raise NotImplementedError

    @abstractmethod
    def shutdown(self) -> None:
        """Release resources held by the backend."""
        raise NotImplementedError
