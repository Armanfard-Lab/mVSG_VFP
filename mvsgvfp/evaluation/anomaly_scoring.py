"""
Anomaly scoring for mVSG-VFP.

Implements the anomaly scoring procedure from Section 3.5:

1. S_rec(x) = ||G(x, A) - x||     — standard reconstruction error
2. S_gen(x) = (1/K) Σ_k ||G(M_k(x), A) - x||  — generative masking score
3. Block-level aggregation: a Block is anomalous if any Segment is anomalous
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import precision_score, recall_score, f1_score


class AnomalyScorer:
    """
    Compute anomaly scores for test data using a trained mVSG-VFP model.
    """

    def __init__(self, model, adj_matrix, num_sensors, device="cpu"):
        """
        Args:
            model: Trained MVSGVFP model.
            adj_matrix: Adjacency matrix (K, K) as np.ndarray or tensor.
            num_sensors: Number of sensors K.
            device: Torch device.
        """
        self.model = model.to(device)
        self.model.eval()
        self.adj_matrix = (
            torch.FloatTensor(adj_matrix).to(device)
            if not isinstance(adj_matrix, torch.Tensor)
            else adj_matrix.to(device)
        )
        self.num_sensors = num_sensors
        self.device = device

    @torch.no_grad()
    def compute_reconstruction_score(self, segments):
        """
        Compute S_rec(x) = ||G(x, A) - features||  per sample.

        Args:
            segments: np.ndarray or tensor (N, L, K).

        Returns:
            scores: np.ndarray (N,) — per-segment reconstruction error.
        """
        if isinstance(segments, np.ndarray):
            segments = torch.FloatTensor(segments)
        segments = segments.to(self.device)

        features, x_hat = self.model.get_reconstruction(
            segments, self.adj_matrix
        )
        # Mean error over sensors and feature dimensions
        error = torch.abs(features - x_hat).mean(dim=(1, 2))
        return error.cpu().numpy()

    @torch.no_grad()
    def compute_generative_score(self, segments):
        """
        Compute S_gen(x) = (1/K) Σ_k ||G(M_k(x), A) - features|| per sample.

        Masks each sensor one at a time and averages reconstruction errors.

        Args:
            segments: np.ndarray or tensor (N, L, K).

        Returns:
            scores: np.ndarray (N,) — per-segment generative score.
            per_sensor_scores: np.ndarray (N, K) — per-sensor scores for
                               anomalous sensor identification.
        """
        if isinstance(segments, np.ndarray):
            segments = torch.FloatTensor(segments)
        segments = segments.to(self.device)

        # Get unmasked features
        features, _ = self.model.get_reconstruction(
            segments, self.adj_matrix
        )

        per_sensor_scores = []
        for k in range(self.num_sensors):
            _, x_hat_masked = self.model.get_reconstruction(
                segments, self.adj_matrix, mask_sensor=k
            )
            error_k = torch.abs(features - x_hat_masked).mean(dim=2)  # (N, K)
            per_sensor_scores.append(error_k)

        # Stack: (K, N, K_sensors) → mean over masking dimension
        per_sensor_scores = torch.stack(per_sensor_scores, dim=0)  # (K, N, K)
        # Average over masked sensors → (N, K)
        per_sensor_avg = per_sensor_scores.mean(dim=0)
        # Total generative score → (N,)
        gen_scores = per_sensor_avg.mean(dim=1)

        return gen_scores.cpu().numpy(), per_sensor_avg.cpu().numpy()

    def compute_anomaly_scores(self, segments, alpha=0.5):
        """
        Compute combined anomaly score.

        Args:
            segments: np.ndarray (N, L, K).
            alpha: Weight for combining S_rec and S_gen.

        Returns:
            scores: np.ndarray (N,) — combined anomaly scores.
            rec_scores: np.ndarray (N,) — reconstruction scores.
            gen_scores: np.ndarray (N,) — generative scores.
            per_sensor_scores: np.ndarray (N, K) — per-sensor scores.
        """
        rec_scores = self.compute_reconstruction_score(segments)
        gen_scores, per_sensor_scores = self.compute_generative_score(segments)

        # Normalize scores to [0, 1] range for combination
        rec_norm = self._normalize_scores(rec_scores)
        gen_norm = self._normalize_scores(gen_scores)

        scores = alpha * rec_norm + (1 - alpha) * gen_norm
        return scores, rec_scores, gen_scores, per_sensor_scores

    @staticmethod
    def _normalize_scores(scores):
        """Min-max normalize scores to [0, 1]."""
        smin, smax = scores.min(), scores.max()
        if smax - smin < 1e-8:
            return np.zeros_like(scores)
        return (scores - smin) / (smax - smin)

    @staticmethod
    def aggregate_to_block_level(scores, block_ids, labels=None):
        """
        Aggregate segment-level scores to Block level.

        A Block is flagged as anomalous if any of its Segments exceeds
        the threshold (as described in Section 3.5).

        Args:
            scores: np.ndarray (N,) — segment-level anomaly scores.
            block_ids: np.ndarray (N,) — Block IDs.
            labels: Optional np.ndarray (N,) — ground-truth labels.

        Returns:
            block_scores: dict {block_id: max_score}.
            block_labels: dict {block_id: max_label} (if labels provided).
        """
        unique_blocks = np.unique(block_ids)
        block_scores = {}
        block_labels = {}

        for bid in unique_blocks:
            mask = block_ids == bid
            block_scores[bid] = float(scores[mask].max())
            if labels is not None:
                block_labels[bid] = float(labels[mask].max())

        return block_scores, block_labels

    @staticmethod
    def find_best_threshold(scores, labels):
        """
        Find the threshold that maximizes F1 score.

        Args:
            scores: np.ndarray of anomaly scores.
            labels: np.ndarray of binary ground-truth labels.

        Returns:
            best_threshold: Optimal threshold value.
            best_f1: F1 score at optimal threshold.
        """
        thresholds = np.linspace(scores.min(), scores.max(), 200)
        best_f1 = 0.0
        best_threshold = thresholds[0]

        for t in thresholds:
            preds = (scores > t).astype(int)
            if preds.sum() == 0 or preds.sum() == len(preds):
                continue
            f1 = f1_score(labels, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = t

        return best_threshold, best_f1

    @staticmethod
    def evaluate(scores, labels, threshold):
        """
        Evaluate anomaly detection performance.

        Args:
            scores: np.ndarray of anomaly scores.
            labels: np.ndarray of binary ground-truth labels.
            threshold: Decision threshold.

        Returns:
            Dict with precision, recall, f1.
        """
        preds = (scores > threshold).astype(int)
        return {
            "precision": precision_score(labels, preds, zero_division=0),
            "recall": recall_score(labels, preds, zero_division=0),
            "f1": f1_score(labels, preds, zero_division=0),
        }
