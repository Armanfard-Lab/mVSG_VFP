"""
mVSG-VFP: Multivariate Time-Series Anomaly Detection with Temporal
Self-Supervision and Graphs for Vehicle Failure Prediction.

Hojjati, H., Sadeghi, M., & Armanfard, N.
"""

__version__ = "1.0.0"

from mvsgvfp.models.mvsgvfp import MVSGVFP
from mvsgvfp.training.trainer import Trainer
from mvsgvfp.evaluation.anomaly_scoring import AnomalyScorer

__all__ = ["MVSGVFP", "Trainer", "AnomalyScorer"]
