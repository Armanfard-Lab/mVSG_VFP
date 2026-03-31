"""
Reconstruction loss for the Graph Autoencoder.

Implements Equation 8 from the paper:

    L_rec = (1/N) Σ_{n=1}^{N} (1/K) Σ_{i=1}^{K} ||v_hat_i^(n) - v_i^(n)||
"""

import torch
import torch.nn as nn


class ReconstructionLoss(nn.Module):
    """
    Per-node mean L1 (or L2) reconstruction loss between original
    and reconstructed feature embeddings.
    """

    def __init__(self, norm="l1"):
        """
        Args:
            norm: "l1" for L1 norm or "l2" for L2 norm.
        """
        super().__init__()
        self.norm = norm

    def forward(self, original, reconstructed):
        """
        Compute mean reconstruction error.

        Args:
            original: Original features (batch_size, num_sensors, feat_dim).
            reconstructed: Reconstructed features (batch_size, num_sensors, feat_dim).

        Returns:
            Scalar loss value.
        """
        if self.norm == "l1":
            error = torch.abs(original - reconstructed)
        else:
            error = torch.sqrt((original - reconstructed) ** 2 + 1e-8)

        # Mean over feature dim, sensors, and batch: Eq. 8
        return error.mean()
