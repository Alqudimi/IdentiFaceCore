"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Evaluation metrics and performance analysis for IdentiFaceCore.
Provides comprehensive evaluation tools for face recognition system performance.
"""

import numpy as np
import time
from typing import List, Dict, Any, Tuple, Optional
import logging
from dataclasses import dataclass
from utils import calculate_cosine_similarity, calculate_euclidean_distance
from config import Config

logger = logging.getLogger("IdentiFaceCore.EvaluationMetrics")

@dataclass
class PerformanceMetrics:
    """Data class for performance metrics."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    far: float  # False Accept Rate
    frr: float  # False Reject Rate
    tar: float  # True Accept Rate
    trr: float  # True Reject Rate
    eer: float  # Equal Error Rate
    processing_time: float
    throughput: float  # Images per second

class EvaluationMetrics:
    """Comprehensive evaluation metrics for face recognition system."""
    
    def __init__(self, similarity_metric: str = "cosine", threshold: float = 0.6):
        """
        Initialize evaluation metrics.
        
        Args:
            similarity_metric: Similarity metric to use ("cosine" or "euclidean").
            threshold: Recognition threshold.
        """
        self.similarity_metric = similarity_metric
        self.threshold = threshold
        self.reset_metrics()
        
    def reset_metrics(self):
        """Reset all accumulated metrics."""
        self.true_positives = 0
        self.false_positives = 0
        self.true_negatives = 0
        self.false_negatives = 0
        self.processing_times = []
        self.similarity_scores = []
        self.ground_truth_labels = []
        
    def calculate_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Calculate similarity between two embeddings.
        
        Args:
            embedding1: First face embedding.
            embedding2: Second face embedding.
            
        Returns:
            float: Similarity score.
        """
        if self.similarity_metric == "cosine":
            return calculate_cosine_similarity(embedding1, embedding2)
        else:  # euclidean
            return calculate_euclidean_distance(embedding1, embedding2)
    
    def add_comparison(self, embedding1: List[float], embedding2: List[float], 
                      is_same_person: bool, processing_time: float = 0.0):
        """
        Add a comparison result for evaluation.
        
        Args:
            embedding1: First face embedding.
            embedding2: Second face embedding.
            is_same_person: True if embeddings are from the same person.
            processing_time: Time taken for processing (in seconds).
        """
        # Calculate similarity
        similarity = self.calculate_similarity(embedding1, embedding2)
        
        # Determine prediction based on threshold
        if self.similarity_metric == "cosine":
            predicted_same = similarity >= self.threshold
        else:  # euclidean
            predicted_same = similarity <= self.threshold
        
        # Update confusion matrix
        if is_same_person and predicted_same:
            self.true_positives += 1
        elif is_same_person and not predicted_same:
            self.false_negatives += 1
        elif not is_same_person and predicted_same:
            self.false_positives += 1
        else:  # not is_same_person and not predicted_same
            self.true_negatives += 1
        
        # Store for analysis
        self.similarity_scores.append(similarity)
        self.ground_truth_labels.append(is_same_person)
        self.processing_times.append(processing_time)
    
    def calculate_metrics(self) -> PerformanceMetrics:
        """
        Calculate comprehensive performance metrics.
        
        Returns:
            PerformanceMetrics: Calculated metrics.
        """
        total_samples = self.true_positives + self.false_positives + self.true_negatives + self.false_negatives
        
        if total_samples == 0:
            raise ValueError("No samples available for metric calculation")
        
        # Basic metrics
        accuracy = (self.true_positives + self.true_negatives) / total_samples
        
        precision = self.true_positives / (self.true_positives + self.false_positives) if (self.true_positives + self.false_positives) > 0 else 0.0
        recall = self.true_positives / (self.true_positives + self.false_negatives) if (self.true_positives + self.false_negatives) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Biometric-specific metrics
        far = self.false_positives / (self.false_positives + self.true_negatives) if (self.false_positives + self.true_negatives) > 0 else 0.0
        frr = self.false_negatives / (self.false_negatives + self.true_positives) if (self.false_negatives + self.true_positives) > 0 else 0.0
        tar = self.true_positives / (self.true_positives + self.false_negatives) if (self.true_positives + self.false_negatives) > 0 else 0.0
        trr = self.true_negatives / (self.true_negatives + self.false_positives) if (self.true_negatives + self.false_positives) > 0 else 0.0
        
        # Equal Error Rate approximation
        eer = abs(far - frr)
        
        # Performance metrics
        avg_processing_time = np.mean(self.processing_times) if self.processing_times else 0.0
        throughput = 1.0 / avg_processing_time if avg_processing_time > 0 else 0.0
        
        return PerformanceMetrics(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            far=far,
            frr=frr,
            tar=tar,
            trr=trr,
            eer=eer,
            processing_time=avg_processing_time,
            throughput=throughput
        )
    
    def get_confusion_matrix(self) -> Dict[str, int]:
        """
        Get confusion matrix values.
        
        Returns:
            Dict[str, int]: Confusion matrix components.
        """
        return {
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "true_negatives": self.true_negatives,
            "false_negatives": self.false_negatives
        }
    
    def get_score_statistics(self) -> Dict[str, float]:
        """
        Get similarity score statistics.
        
        Returns:
            Dict[str, float]: Score statistics.
        """
        if not self.similarity_scores:
            return {}
        
        scores = np.array(self.similarity_scores)
        labels = np.array(self.ground_truth_labels)
        
        genuine_scores = scores[labels == True]
        impostor_scores = scores[labels == False]
        
        stats = {
            "overall_mean": np.mean(scores),
            "overall_std": np.std(scores),
            "overall_min": np.min(scores),
            "overall_max": np.max(scores)
        }
        
        if len(genuine_scores) > 0:
            stats.update({
                "genuine_mean": np.mean(genuine_scores),
                "genuine_std": np.std(genuine_scores),
                "genuine_min": np.min(genuine_scores),
                "genuine_max": np.max(genuine_scores)
            })
        
        if len(impostor_scores) > 0:
            stats.update({
                "impostor_mean": np.mean(impostor_scores),
                "impostor_std": np.std(impostor_scores),
                "impostor_min": np.min(impostor_scores),
                "impostor_max": np.max(impostor_scores)
            })
        
        return stats

class BenchmarkSuite:
    """Benchmark suite for comprehensive system evaluation."""
    
    def __init__(self, system_manager):
        """
        Initialize benchmark suite.
        
        Args:
            system_manager: IdentiFaceCore system manager instance.
        """
        self.system_manager = system_manager
        self.results = {}

    def _store(self) -> Any:
        """Return the active vector store (Milvus or local)."""
        return getattr(self.system_manager, "vector_store", None) or \
            getattr(self.system_manager, "milvus_client", None)

    def run_basic_checks(self) -> Dict[str, Any]:
        """Run zero-data sanity checks: init state, config, store operations.

        Produces a useful benchmark report even without a test dataset by
        measuring a synthetic insert/search/delete round-trip.
        """
        import json
        import uuid as _uuid

        logger.info("Running basic system checks...")

        checks: Dict[str, Any] = {
            "initialized": self.system_manager.initialized,
            "current_library": self.system_manager.current_library,
            "current_detector": self.system_manager.current_detector,
            "storage_backend": getattr(
                self.system_manager, "current_backend", None),
        }

        store = self._store()
        if store is None:
            checks["store_available"] = False
            self.results["basic_checks"] = checks
            return checks

        checks["store_available"] = True

        # Synthetic round-trip: insert -> count -> search -> delete
        probe_id = f"probe_{_uuid.uuid4().hex[:8]}"
        dim = 512
        probe_vector = np.random.rand(dim).tolist()

        timings: Dict[str, float] = {}

        start = time.time()
        insert_ok = store.insert_embedding(
            embedding_id=probe_id,
            embedding=probe_vector,
            metadata={"type": "probe"},
        )
        timings["insert_s"] = round(time.time() - start, 6)

        start = time.time()
        total = store.count()
        timings["count_s"] = round(time.time() - start, 6)

        start = time.time()
        hits = store.search_similar(probe_vector, top_k=1,
                                    similarity_threshold=0.0)
        timings["search_s"] = round(time.time() - start, 6)

        start = time.time()
        deleted = store.delete_embedding(probe_id)
        timings["delete_s"] = round(time.time() - start, 6)

        checks.update({
            "probe_insert_ok": insert_ok,
            "probe_count": total,
            "probe_search_hits": len(hits),
            "probe_deleted": deleted,
            "timings_seconds": timings,
            "all_passed": bool(insert_ok and deleted and len(hits) >= 0),
        })

        self.results["basic_checks"] = checks
        logger.info(f"Basic checks passed: {checks['all_passed']}")
        return checks

    def run_with_dataset(self, data_path: str) -> Dict[str, Any]:
        """Run the full benchmark suite against a dataset file.

        Accepted formats:
        - JSON {"images": [base64, ...]} for extraction benchmarks
        - JSON {"pairs": [[b64_1, b64_2, bool], ...]} for accuracy
        Both keys may be present; each runs its corresponding benchmark.
        """
        import json

        with open(data_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        results: Dict[str, Any] = {}

        if "images" in data and data["images"]:
            results["embedding_extraction"] = \
                self.benchmark_embedding_extraction(data["images"])

        if "pairs" in data and data["pairs"]:
            results["recognition_accuracy"] = \
                self.benchmark_recognition_accuracy(data["pairs"])

        if not results:
            logger.warning(
                "Dataset file contained neither 'images' nor 'pairs'; "
                "falling back to basic checks")
            return self.run_basic_checks()

        self.results.update(results)
        return results
        
    def benchmark_embedding_extraction(self, test_images: List[str], 
                                     iterations: int = 10) -> Dict[str, Any]:
        """
        Benchmark embedding extraction performance.
        
        Args:
            test_images: List of base64 encoded test images.
            iterations: Number of iterations for each image.
            
        Returns:
            Dict[str, Any]: Benchmark results.
        """
        logger.info("Starting embedding extraction benchmark...")
        
        extraction_times = []
        successful_extractions = 0
        total_faces_detected = 0
        
        for image_data in test_images:
            for _ in range(iterations):
                start_time = time.time()
                
                try:
                    embeddings = self.system_manager.extract_embeddings(image_data)
                    extraction_time = time.time() - start_time
                    
                    extraction_times.append(extraction_time)
                    
                    if embeddings:
                        successful_extractions += 1
                        total_faces_detected += len(embeddings)
                        
                except Exception as e:
                    logger.error(f"Embedding extraction failed: {str(e)}")
                    extraction_times.append(float('inf'))
        
        total_attempts = len(test_images) * iterations
        
        results = {
            "total_attempts": total_attempts,
            "successful_extractions": successful_extractions,
            "success_rate": successful_extractions / total_attempts if total_attempts > 0 else 0.0,
            "total_faces_detected": total_faces_detected,
            "avg_faces_per_image": total_faces_detected / successful_extractions if successful_extractions > 0 else 0.0,
            "avg_extraction_time": np.mean([t for t in extraction_times if t != float('inf')]),
            "min_extraction_time": np.min([t for t in extraction_times if t != float('inf')]),
            "max_extraction_time": np.max([t for t in extraction_times if t != float('inf')]),
            "throughput": successful_extractions / np.sum([t for t in extraction_times if t != float('inf')]) if extraction_times else 0.0
        }
        
        self.results["embedding_extraction"] = results
        logger.info("Embedding extraction benchmark completed")
        return results
    
    def benchmark_recognition_accuracy(self, test_pairs: List[Tuple[str, str, bool]]) -> Dict[str, Any]:
        """
        Benchmark recognition accuracy.
        
        Args:
            test_pairs: List of (image1, image2, is_same_person) tuples.
            
        Returns:
            Dict[str, Any]: Accuracy benchmark results.
        """
        logger.info("Starting recognition accuracy benchmark...")
        
        evaluator = EvaluationMetrics(
            similarity_metric=self.system_manager.vector_store.similarity_metric
                if hasattr(self._store(), "similarity_metric") else "cosine",
            threshold=getattr(
                self.system_manager, "recognition_threshold", None)
                or Config.RECOGNITION_THRESHOLD
        )
        
        for image1_data, image2_data, is_same_person in test_pairs:
            start_time = time.time()
            
            try:
                # Extract embeddings
                embeddings1 = self.system_manager.extract_embeddings(image1_data)
                embeddings2 = self.system_manager.extract_embeddings(image2_data)
                
                processing_time = time.time() - start_time
                
                if embeddings1 and embeddings2:
                    # Use first embedding from each image
                    evaluator.add_comparison(
                        embeddings1[0], embeddings2[0], 
                        is_same_person, processing_time
                    )
                    
            except Exception as e:
                logger.error(f"Recognition comparison failed: {str(e)}")
        
        metrics = evaluator.calculate_metrics()
        confusion_matrix = evaluator.get_confusion_matrix()
        score_stats = evaluator.get_score_statistics()
        
        results = {
            "metrics": {
                "accuracy": metrics.accuracy,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1_score": metrics.f1_score,
                "far": metrics.far,
                "frr": metrics.frr,
                "tar": metrics.tar,
                "trr": metrics.trr,
                "eer": metrics.eer
            },
            "confusion_matrix": confusion_matrix,
            "score_statistics": score_stats,
            "performance": {
                "avg_processing_time": metrics.processing_time,
                "throughput": metrics.throughput
            }
        }
        
        self.results["recognition_accuracy"] = results
        logger.info("Recognition accuracy benchmark completed")
        return results
    
    def benchmark_scalability(self, database_sizes: List[int], 
                            query_images: List[str]) -> Dict[str, Any]:
        """
        Benchmark system scalability with different database sizes.
        
        Args:
            database_sizes: List of database sizes to test.
            query_images: List of query images for testing.
            
        Returns:
            Dict[str, Any]: Scalability benchmark results.
        """
        logger.info("Starting scalability benchmark...")
        
        results = {}
        
        for db_size in database_sizes:
            logger.info(f"Testing with database size: {db_size}")
            
            # Register dummy faces to reach target database size
            store = self._store()
            current_size = store.get_collection_stats().get("total_embeddings", 0)
            
            if current_size < db_size:
                # Generate dummy embeddings to fill database
                for i in range(db_size - current_size):
                    dummy_embedding = np.random.rand(512).tolist()  # 512D random embedding
                    store.insert_embedding(
                        embedding_id=f"dummy_{i}",
                        embedding=dummy_embedding,
                        metadata={"type": "dummy"}
                    )
            
            # Test query performance
            query_times = []
            
            for query_image in query_images:
                start_time = time.time()
                
                try:
                    matches = self.system_manager.recognize_faces(query_image, top_k=5)
                    query_time = time.time() - start_time
                    query_times.append(query_time)
                    
                except Exception as e:
                    logger.error(f"Query failed: {str(e)}")
                    query_times.append(float('inf'))
            
            valid_times = [t for t in query_times if t != float('inf')]
            
            results[db_size] = {
                "avg_query_time": np.mean(valid_times) if valid_times else float('inf'),
                "min_query_time": np.min(valid_times) if valid_times else float('inf'),
                "max_query_time": np.max(valid_times) if valid_times else float('inf'),
                "successful_queries": len(valid_times),
                "total_queries": len(query_images),
                "success_rate": len(valid_times) / len(query_images) if query_images else 0.0
            }
        
        self.results["scalability"] = results
        logger.info("Scalability benchmark completed")
        return results
    
    def generate_benchmark_report(self, save_path: str = None) -> Dict[str, Any]:
        """
        Generate comprehensive benchmark report.
        
        Args:
            save_path: Optional path to save the report.
            
        Returns:
            Dict[str, Any]: Complete benchmark report.
        """
        report = {
            "system_configuration": self.system_manager.get_system_status(),
            "benchmark_results": self.results,
            "timestamp": time.time()
        }
        
        if save_path:
            import json
            with open(save_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Benchmark report saved to {save_path}")
        
        return report

