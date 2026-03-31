"""
mVSG-VFP: Full model combining all components.

Architecture overview (Figure 1 in paper):
1. TCN feature extractor: per-sensor time series → feature vectors
2. Graph Autoencoder (GAT): encode features → latent → reconstruct
3. Projection head: concatenated latent → contrastive representation z
4. Generative masking: stochastically mask sensor features, reconstruct

Loss: L_total = λ · L_rec + (1 - λ) · L_con
"""

import torch
import torch.nn as nn
from torch_geometric.utils import dense_to_sparse

from mvsgvfp.models.feature_extractor import TCNFeatureExtractor
from mvsgvfp.models.graph_autoencoder import GraphAutoencoder
from mvsgvfp.models.projection_head import ProjectionHead


class MVSGVFP(nn.Module):
    """
    mVSG-VFP model for multivariate time-series anomaly detection.

    Processes multivariate time-series segments through:
    1. Per-sensor TCN feature extraction
    2. GAT-based graph autoencoder with MI-based adjacency
    3. Projection head for temporal contrastive learning
    4. Generative masking for sensor-level anomaly detection
    """

    def __init__(self, num_sensors, feature_extractor_cfg, graph_ae_cfg,
                 projection_head_cfg):
        """
        Args:
            num_sensors: Number of sensors (K).
            feature_extractor_cfg: Dict with keys:
                num_channels, kernel_size, dropout, output_dim.
            graph_ae_cfg: Dict with keys:
                encoder_hidden_dims, latent_dim, decoder_hidden_dims,
                num_heads, gat_dropout.
            projection_head_cfg: Dict with keys:
                hidden_dim, output_dim.
        """
        super().__init__()
        self.num_sensors = num_sensors
        feat_dim = feature_extractor_cfg["output_dim"]
        latent_dim = graph_ae_cfg["latent_dim"]

        # Per-sensor feature extractor: R(x_i) → v_i
        self.feature_extractor = TCNFeatureExtractor(
            num_channels=feature_extractor_cfg["num_channels"],
            kernel_size=feature_extractor_cfg["kernel_size"],
            dropout=feature_extractor_cfg["dropout"],
            output_dim=feat_dim,
        )

        # Graph autoencoder: G(v, A) = GNN_d(GNN_e(v, A), A)
        self.graph_ae = GraphAutoencoder(
            feature_dim=feat_dim,
            encoder_hidden_dims=graph_ae_cfg["encoder_hidden_dims"],
            latent_dim=latent_dim,
            decoder_hidden_dims=graph_ae_cfg["decoder_hidden_dims"],
            num_heads=graph_ae_cfg["num_heads"],
            dropout=graph_ae_cfg["gat_dropout"],
        )

        # Projection head: f(h_1 ⊕ h_2 ⊕ ... ⊕ h_K) → z
        proj_input_dim = latent_dim * num_sensors
        self.projection_head = ProjectionHead(
            input_dim=proj_input_dim,
            hidden_dim=projection_head_cfg["hidden_dim"],
            output_dim=projection_head_cfg["output_dim"],
        )

    def extract_features(self, x):
        """
        Extract per-sensor feature vectors from raw time series.

        Args:
            x: Raw segment (batch_size, seq_len, num_sensors).

        Returns:
            Node features (batch_size * num_sensors, feat_dim).
        """
        batch_size, seq_len, K = x.shape
        features = []
        for k in range(K):
            # Per-sensor extraction: (batch, seq_len) → (batch, feat_dim)
            v_k = self.feature_extractor(x[:, :, k])
            features.append(v_k)
        # Stack: (batch, K, feat_dim) then reshape for graph processing
        features = torch.stack(features, dim=1)  # (B, K, F)
        return features

    def _build_batch_edge_index(self, adj_matrix, batch_size, device):
        """
        Build batched edge_index from adjacency matrix.

        Creates graph connectivity for a batch of graphs, where each
        sample has its own copy of the sensor graph.

        Args:
            adj_matrix: Adjacency matrix (num_sensors, num_sensors).
            batch_size: Number of samples in the batch.
            device: Torch device.

        Returns:
            edge_index: (2, num_edges_total) for the full batch.
        """
        edge_index_single, _ = dense_to_sparse(adj_matrix)
        # Replicate for each sample in the batch
        offsets = torch.arange(batch_size, device=device) * self.num_sensors
        offsets = offsets.unsqueeze(1).unsqueeze(0)  # (1, B, 1)
        edge_index_single = edge_index_single.unsqueeze(1)  # (2, 1, E)
        batch_edges = (edge_index_single + offsets).reshape(2, -1)
        return batch_edges

    def forward(self, x, adj_matrix, mask_sensor=None):
        """
        Full forward pass.

        Args:
            x: Raw segment (batch_size, seq_len, num_sensors).
            adj_matrix: Adjacency matrix (num_sensors, num_sensors).
            mask_sensor: Optional int — index of the sensor to mask for
                         the generative task. If None, no masking.

        Returns:
            Dict with keys:
                "x_hat": Reconstructed features (batch, K, feat_dim).
                "features": Original features (batch, K, feat_dim).
                "latent": Latent representations (batch, K, latent_dim).
                "z": Contrastive projections (batch, proj_dim).
        """
        batch_size = x.shape[0]
        device = x.device

        # Step 1: Extract per-sensor features
        features = self.extract_features(x)  # (B, K, F)

        # Step 2: Apply generative masking if specified
        if mask_sensor is not None:
            features = features.clone()
            features[:, mask_sensor, :] = 0.0

        # Step 3: Reshape for graph processing: (B*K, F)
        node_features = features.reshape(-1, features.shape[-1])

        # Step 4: Build batch edge index
        edge_index = self._build_batch_edge_index(
            adj_matrix, batch_size, device
        )

        # Step 5: Graph autoencoder forward pass
        x_hat, latent = self.graph_ae(node_features, edge_index)

        # Step 6: Reshape back to (B, K, dim)
        feat_dim = features.shape[-1]
        latent_dim = latent.shape[-1]
        x_hat = x_hat.reshape(batch_size, self.num_sensors, feat_dim)
        latent = latent.reshape(batch_size, self.num_sensors, latent_dim)
        features = features.reshape(batch_size, self.num_sensors, feat_dim)

        # Step 7: Projection head for contrastive learning
        # Concatenate latent embeddings: h_1 ⊕ h_2 ⊕ ... ⊕ h_K
        latent_concat = latent.reshape(batch_size, -1)  # (B, K*latent_dim)
        z = self.projection_head(latent_concat)

        return {
            "x_hat": x_hat,
            "features": features,
            "latent": latent,
            "z": z,
        }

    def get_reconstruction(self, x, adj_matrix, mask_sensor=None):
        """
        Get reconstruction for anomaly scoring (no projection head).

        Args:
            x: Raw segment (batch_size, seq_len, num_sensors).
            adj_matrix: Adjacency matrix (num_sensors, num_sensors).
            mask_sensor: Optional sensor index to mask.

        Returns:
            Tuple (original_features, reconstructed_features), each
            of shape (batch_size, num_sensors, feat_dim).
        """
        result = self.forward(x, adj_matrix, mask_sensor=mask_sensor)
        return result["features"], result["x_hat"]
