"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Threshold tuning utilities for IdentiFaceCore.
Implements ROC and DET curve analysis for optimal threshold selection.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Any
import logging
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from utils import calculate_cosine_similarity, calculate_euclidean_distance

logger = logging.getLogger("IdentiFaceCore.ThresholdTuning")

class ThresholdTuner:
    """Threshold tuning utilities for face recognition system."""
    
    def __init__(self, similarity_metric: str = "cosine"):
        """
        Initialize threshold tuner.
        
        Args:
            similarity_metric: Similarity metric to use ("cosine" or "euclidean").
        """
        self.similarity_metric = similarity_metric
        self.genuine_scores = []
        self.impostor_scores = []
        
    def add_genuine_pair(self, embedding1: List[float], embedding2: List[float]):
        """
        Add a genuine pair (same person) for threshold analysis.
        
        Args:
            embedding1: First face embedding.
            embedding2: Second face embedding.
        """
        if self.similarity_metric == "cosine":
            score = calculate_cosine_similarity(embedding1, embedding2)
        else:  # euclidean
            score = calculate_euclidean_distance(embedding1, embedding2)
        
        self.genuine_scores.append(score)
    
    def add_impostor_pair(self, embedding1: List[float], embedding2: List[float]):
        """
        Add an impostor pair (different persons) for threshold analysis.
        
        Args:
            embedding1: First face embedding.
            embedding2: Second face embedding.
        """
        if self.similarity_metric == "cosine":
            score = calculate_cosine_similarity(embedding1, embedding2)
        else:  # euclidean
            score = calculate_euclidean_distance(embedding1, embedding2)
        
        self.impostor_scores.append(score)
    
    def calculate_metrics(self, threshold: float) -> Dict[str, float]:
        """
        Calculate performance metrics at a given threshold.
        
        Args:
            threshold: Threshold value to evaluate.
            
        Returns:
            Dict[str, float]: Performance metrics.
        """
        if not self.genuine_scores or not self.impostor_scores:
            raise ValueError("No genuine or impostor scores available")
        
        genuine_scores = np.array(self.genuine_scores)
        impostor_scores = np.array(self.impostor_scores)
        
        if self.similarity_metric == "cosine":
            # For cosine similarity, higher scores indicate better match
            genuine_accepts = np.sum(genuine_scores >= threshold)
            genuine_rejects = len(genuine_scores) - genuine_accepts
            impostor_accepts = np.sum(impostor_scores >= threshold)
            impostor_rejects = len(impostor_scores) - impostor_accepts
        else:  # euclidean
            # For euclidean distance, lower scores indicate better match
            genuine_accepts = np.sum(genuine_scores <= threshold)
            genuine_rejects = len(genuine_scores) - genuine_accepts
            impostor_accepts = np.sum(impostor_scores <= threshold)
            impostor_rejects = len(impostor_scores) - impostor_accepts
        
        # Calculate rates
        far = impostor_accepts / len(impostor_scores) if len(impostor_scores) > 0 else 0.0  # False Accept Rate
        frr = genuine_rejects / len(genuine_scores) if len(genuine_scores) > 0 else 0.0    # False Reject Rate
        tar = genuine_accepts / len(genuine_scores) if len(genuine_scores) > 0 else 0.0   # True Accept Rate
        trr = impostor_rejects / len(impostor_scores) if len(impostor_scores) > 0 else 0.0 # True Reject Rate
        
        # Calculate derived metrics
        accuracy = (genuine_accepts + impostor_rejects) / (len(genuine_scores) + len(impostor_scores))
        precision = genuine_accepts / (genuine_accepts + impostor_accepts) if (genuine_accepts + impostor_accepts) > 0 else 0.0
        recall = tar
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "threshold": threshold,
            "far": far,
            "frr": frr,
            "tar": tar,
            "trr": trr,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "eer": abs(far - frr)  # Equal Error Rate approximation
        }
    
    def find_optimal_threshold(self, criterion: str = "eer") -> Tuple[float, Dict[str, float]]:
        """
        Find optimal threshold based on specified criterion.
        
        Args:
            criterion: Optimization criterion ("eer", "accuracy", "f1_score").
            
        Returns:
            Tuple[float, Dict[str, float]]: Optimal threshold and its metrics.
        """
        if not self.genuine_scores or not self.impostor_scores:
            raise ValueError("No genuine or impostor scores available")
        
        # Generate threshold range
        all_scores = self.genuine_scores + self.impostor_scores
        min_score = min(all_scores)
        max_score = max(all_scores)
        
        # Create threshold candidates
        thresholds = np.linspace(min_score, max_score, 1000)
        
        best_threshold = None
        best_metrics = None
        best_value = float('inf') if criterion == "eer" else float('-inf')
        
        for threshold in thresholds:
            metrics = self.calculate_metrics(threshold)
            
            if criterion == "eer":
                # Minimize Equal Error Rate
                if metrics["eer"] < best_value:
                    best_value = metrics["eer"]
                    best_threshold = threshold
                    best_metrics = metrics
            elif criterion == "accuracy":
                # Maximize accuracy
                if metrics["accuracy"] > best_value:
                    best_value = metrics["accuracy"]
                    best_threshold = threshold
                    best_metrics = metrics
            elif criterion == "f1_score":
                # Maximize F1 score
                if metrics["f1_score"] > best_value:
                    best_value = metrics["f1_score"]
                    best_threshold = threshold
                    best_metrics = metrics
        
        return best_threshold, best_metrics
    
    def generate_roc_curve(self, save_path: str = None) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Generate ROC curve for the current dataset.
        
        Args:
            save_path: Optional path to save the ROC curve plot.
            
        Returns:
            Tuple[np.ndarray, np.ndarray, float]: FPR, TPR, and AUC values.
        """
        if not self.genuine_scores or not self.impostor_scores:
            raise ValueError("No genuine or impostor scores available")
        
        # Prepare labels and scores
        genuine_labels = np.ones(len(self.genuine_scores))
        impostor_labels = np.zeros(len(self.impostor_scores))
        
        y_true = np.concatenate([genuine_labels, impostor_labels])
        
        if self.similarity_metric == "cosine":
            # For cosine similarity, higher scores are better
            y_scores = np.concatenate([self.genuine_scores, self.impostor_scores])
        else:  # euclidean
            # For euclidean distance, lower scores are better, so negate them
            y_scores = np.concatenate([-np.array(self.genuine_scores), -np.array(self.impostor_scores)])
        
        # Calculate ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        # Plot ROC curve if save path is provided
        if save_path:
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random classifier')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic (ROC) Curve')
            plt.legend(loc="lower right")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"ROC curve saved to {save_path}")
        
        return fpr, tpr, roc_auc
    
    def generate_det_curve(self, save_path: str = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate DET (Detection Error Tradeoff) curve.
        
        Args:
            save_path: Optional path to save the DET curve plot.
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: FAR and FRR values.
        """
        if not self.genuine_scores or not self.impostor_scores:
            raise ValueError("No genuine or impostor scores available")
        
        # Generate threshold range
        all_scores = self.genuine_scores + self.impostor_scores
        min_score = min(all_scores)
        max_score = max(all_scores)
        thresholds = np.linspace(min_score, max_score, 1000)
        
        far_values = []
        frr_values = []
        
        for threshold in thresholds:
            metrics = self.calculate_metrics(threshold)
            far_values.append(metrics["far"])
            frr_values.append(metrics["frr"])
        
        far_values = np.array(far_values)
        frr_values = np.array(frr_values)
        
        # Plot DET curve if save path is provided
        if save_path:
            plt.figure(figsize=(8, 6))
            plt.loglog(far_values, frr_values, color='blue', lw=2, label='DET curve')
            plt.xlabel('False Accept Rate (FAR)')
            plt.ylabel('False Reject Rate (FRR)')
            plt.title('Detection Error Tradeoff (DET) Curve')
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"DET curve saved to {save_path}")
        
        return far_values, frr_values
    
    def generate_threshold_analysis_report(self, save_path: str = None) -> Dict[str, Any]:
        """
        Generate comprehensive threshold analysis report.
        
        Args:
            save_path: Optional path to save the report.
            
        Returns:
            Dict[str, Any]: Analysis report.
        """
        if not self.genuine_scores or not self.impostor_scores:
            raise ValueError("No genuine or impostor scores available")
        
        # Find optimal thresholds for different criteria
        eer_threshold, eer_metrics = self.find_optimal_threshold("eer")
        acc_threshold, acc_metrics = self.find_optimal_threshold("accuracy")
        f1_threshold, f1_metrics = self.find_optimal_threshold("f1_score")
        
        # Generate ROC curve
        fpr, tpr, roc_auc = self.generate_roc_curve()
        
        # Calculate statistics
        genuine_stats = {
            "mean": np.mean(self.genuine_scores),
            "std": np.std(self.genuine_scores),
            "min": np.min(self.genuine_scores),
            "max": np.max(self.genuine_scores),
            "count": len(self.genuine_scores)
        }
        
        impostor_stats = {
            "mean": np.mean(self.impostor_scores),
            "std": np.std(self.impostor_scores),
            "min": np.min(self.impostor_scores),
            "max": np.max(self.impostor_scores),
            "count": len(self.impostor_scores)
        }
        
        report = {
            "similarity_metric": self.similarity_metric,
            "genuine_statistics": genuine_stats,
            "impostor_statistics": impostor_stats,
            "roc_auc": roc_auc,
            "optimal_thresholds": {
                "eer_based": {
                    "threshold": eer_threshold,
                    "metrics": eer_metrics
                },
                "accuracy_based": {
                    "threshold": acc_threshold,
                    "metrics": acc_metrics
                },
                "f1_based": {
                    "threshold": f1_threshold,
                    "metrics": f1_metrics
                }
            }
        }
        
        # Save report if path is provided
        if save_path:
            import json
            with open(save_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Threshold analysis report saved to {save_path}")
        
        return report
    
    def clear_data(self):
        """Clear all stored genuine and impostor scores."""
        self.genuine_scores.clear()
        self.impostor_scores.clear()
        logger.info("Threshold tuner data cleared")

