"""
Projection head for contrastive learning.

Maps the concatenated latent embeddings of all sensors to a normalized
representation vector z, as described in Section 3.4:

    z = f(h_hat_1 ⊕ h_hat_2 ⊕ ... ⊕ h_hat_K)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """
    MLP projection head that maps concatenated latent node embeddings
    to a lower-dimensional normalized representation for contrastive loss.
    """

    def __init__(self, input_dim, hidden_dim=128, output_dim=64):
        """
        Args:
            input_dim: Dimension of the concatenated latent embeddings
                       (latent_dim * num_sensors).
            hidden_dim: Hidden layer dimension.
            output_dim: Output representation dimension.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        """
        Args:
            x: Concatenated latent embeddings (batch_size, input_dim).

        Returns:
            L2-normalized representation vectors (batch_size, output_dim).
        """
        z = self.net(x)
        return F.normalize(z, dim=1)
