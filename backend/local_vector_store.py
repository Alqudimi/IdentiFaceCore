"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Local vector store backend for IdentiFaceCore.
Stores face embeddings in SQLite while keeping the vectors themselves in a
NumPy matrix for fast cosine/euclidean similarity search — zero external
services required (no Milvus server, no Docker).
"""

import json
import logging
import os
import sqlite3
import threading
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

logger = logging.getLogger("IdentiFaceCore.LocalStore")


class LocalVectorStore:
    """SQLite + NumPy vector store with the same contract as MilvusClient.

    Design notes:
    - Embeddings are persisted in SQLite (id, metadata, vector blob) so data
      survives restarts, while an in-memory float32 matrix enables vectorized
      similarity search without any external dependency.
    - A re-entrant lock guards the connection: SQLite connections are not safe
      to share across threads without serialization.
    - COSINE similarity is used with normalized embeddings; Euclidean distance
      support is provided for the euclidean metric configuration.
    """

    backend_name = "local"

    def __init__(self, db_path: str = "data/identifacecore.db",
                 embedding_dimension: int = 512,
                 similarity_metric: str = "cosine"):
        self.db_path = db_path
        self.embedding_dimension = embedding_dimension
        self.similarity_metric = similarity_metric
        self.connected = False
        self.collection = None  # kept for API-compat with MilvusClient
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._ids: List[str] = []
        self._matrix = np.zeros((0, embedding_dimension), dtype=np.float32)

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def connect(self) -> bool:
        """Open (or create) the SQLite database and load cached vectors."""
        try:
            directory = os.path.dirname(self.db_path)
            if directory:
                os.makedirs(directory, exist_ok=True)

            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._create_table()
            self._reload_matrix()
            self.connected = True
            logger.info(f"Connected to local vector store at {self.db_path} "
                        f"({len(self._ids)} embeddings)")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to local store: {e}")
            self.connected = False
            return False

    def _create_table(self) -> None:
        with self._lock:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS face_embeddings (
                    id TEXT PRIMARY KEY,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    vector BLOB NOT NULL,
                    created_at TEXT NOT NULL
                        DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                )
            """)
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_created_at "
                "ON face_embeddings(created_at)")
            self._conn.commit()

    def _reload_matrix(self) -> None:
        """Load all vectors from SQLite into the in-memory matrix."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, vector FROM face_embeddings").fetchall()
            ids: List[str] = []
            vectors: List[np.ndarray] = []
            for row_id, blob in rows:
                vector = np.frombuffer(blob, dtype=np.float32)
                if vector.size != self.embedding_dimension:
                    logger.warning(
                        f"Skipping embedding {row_id}: dimension mismatch "
                        f"({vector.size} != {self.embedding_dimension})")
                    continue
                ids.append(row_id)
                vectors.append(vector)
            if vectors:
                self._matrix = np.vstack(vectors).astype(np.float32)
            else:
                self._matrix = np.zeros(
                    (0, self.embedding_dimension), dtype=np.float32)
            self._ids = ids

    # Compatibility aliases (mirrors MilvusClient method names)
    def create_collection(self, index_type: str = "HNSW") -> bool:
        return True  # table already created in connect()

    def load_collection(self) -> bool:
        return self.connected

    # ------------------------------------------------------------------ #
    # Core operations
    # ------------------------------------------------------------------ #
    def insert_embedding(self, embedding_id: str, embedding: List[float],
                         metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Insert one embedding. Rejects duplicated identifiers."""
        try:
            vector = np.asarray(embedding, dtype=np.float32).ravel()
            if vector.size != self.embedding_dimension:
                logger.error(
                    f"Embedding dimension mismatch: {vector.size} != "
                    f"{self.embedding_dimension}")
                return False

            metadata_json = json.dumps(metadata or {})

            with self._lock:
                self._conn.execute(
                    "INSERT INTO face_embeddings (id, metadata, vector) "
                    "VALUES (?, ?, ?)",
                    (embedding_id, metadata_json, vector.tobytes()))
                self._conn.commit()

                self._matrix = np.vstack(
                    [self._matrix, vector.reshape(1, -1)])
                self._ids.append(embedding_id)
            return True
        except sqlite3.IntegrityError:
            logger.warning(f"Duplicate embedding id: {embedding_id}")
            return False
        except Exception as e:
            logger.error(f"Failed to insert embedding: {e}")
            return False

    def search_similar(self, query_embedding: List[float], top_k: int = 5,
                       similarity_threshold: float = 0.6
                       ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Vectorized similarity search over the in-memory matrix."""
        try:
            with self._lock:
                if self._matrix.shape[0] == 0:
                    return []
                query = np.asarray(
                    query_embedding, dtype=np.float32).ravel()

                if self.similarity_metric == "euclidean":
                    distances = np.linalg.norm(
                        self._matrix - query, axis=1)
                    similarities = 1.0 / (1.0 + distances)
                else:  # cosine
                    norms = np.linalg.norm(self._matrix, axis=1) * \
                        np.linalg.norm(query)
                    norms[norms == 0] = 1e-12
                    similarities = (self._matrix @ query) / norms

                order = np.argsort(similarities)[::-1][:top_k]
                matches = []
                for idx in order:
                    score = float(similarities[idx])
                    if score < similarity_threshold:
                        continue
                    embedding_id = self._ids[idx]
                    row = self._conn.execute(
                        "SELECT metadata FROM face_embeddings WHERE id = ?",
                        (embedding_id,)).fetchone()
                    metadata = {}
                    if row and row[0]:
                        try:
                            metadata = json.loads(row[0])
                        except json.JSONDecodeError:
                            metadata = {}
                    matches.append((embedding_id, score, metadata))
                return matches
        except Exception as e:
            logger.error(f"Failed to search similar embeddings: {e}")
            return []

    def delete_embedding(self, embedding_id: str) -> bool:
        """Delete one embedding and rebuild the in-memory matrix index."""
        try:
            with self._lock:
                cursor = self._conn.execute(
                    "DELETE FROM face_embeddings WHERE id = ?",
                    (embedding_id,))
                self._conn.commit()
                if cursor.rowcount == 0:
                    logger.warning(f"Embedding not found: {embedding_id}")
                    return False
                self._reload_matrix()
                return True
        except Exception as e:
            logger.error(f"Failed to delete embedding: {e}")
            return False

    def get_embedding(self, embedding_id: str
                      ) -> Optional[Tuple[List[float], Dict[str, Any]]]:
        """Fetch one embedding with its metadata."""
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT vector, metadata FROM face_embeddings "
                    "WHERE id = ?", (embedding_id,)).fetchone()
            if row is None:
                return None
            vector = np.frombuffer(row[0], dtype=np.float32).tolist()
            try:
                metadata = json.loads(row[1]) if row[1] else {}
            except json.JSONDecodeError:
                metadata = {}
            return vector, metadata
        except Exception as e:
            logger.error(f"Failed to get embedding {embedding_id}: {e}")
            return None

    def list_embeddings(self, limit: int = 100, offset: int = 0
                        ) -> List[Dict[str, Any]]:
        """List embeddings with metadata and creation timestamps."""
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT id, metadata, created_at FROM face_embeddings "
                    "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset)).fetchall()
            results = []
            for row_id, metadata_json, created_at in rows:
                try:
                    metadata = json.loads(metadata_json) if metadata_json else {}
                except json.JSONDecodeError:
                    metadata = {}
                results.append({
                    "embedding_id": row_id,
                    "metadata": metadata,
                    "created_at": created_at,
                })
            return results
        except Exception as e:
            logger.error(f"Failed to list embeddings: {e}")
            return []

    def count(self) -> int:
        """Total number of stored embeddings."""
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM face_embeddings").fetchone()
                return int(row[0]) if row else 0
        except Exception as e:
            logger.error(f"Failed to count embeddings: {e}")
            return 0

    def get_collection_stats(self) -> Dict[str, Any]:
        """Statistics exposed on /health and /system/stats."""
        return {
            "total_embeddings": self.count(),
            "collection_name": os.path.basename(self.db_path),
            "embedding_dimension": self.embedding_dimension,
            "backend": self.backend_name,
            "similarity_metric": self.similarity_metric,
        }

    # Alias expected by existing code (SystemManager, tests)
    get_stats = get_collection_stats

    def disconnect(self) -> None:
        """Close the SQLite connection."""
        try:
            with self._lock:
                if self._conn is not None:
                    self._conn.close()
                    self._conn = None
                self.connected = False
                logger.info("Disconnected from local vector store")
        except Exception as e:
            logger.error(f"Error during disconnect: {e}")

    def shutdown(self) -> None:
        self.disconnect()
