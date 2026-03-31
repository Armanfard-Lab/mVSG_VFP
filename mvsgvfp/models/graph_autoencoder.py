"""
Graph Autoencoder with GAT layers.

Implements the encoder GNN_e and decoder GNN_d described in Section 3.2.
The encoder maps per-sensor feature vectors to a lower-dimensional latent
representation, and the decoder reconstructs the original features.

    v_hat_i = G(v_i, A) = GNN_d(GNN_e(v_i, A), A)
"""

import torch
import torch.nn as nn
from torch_geometric.nn import GATConv


class GATEncoder(nn.Module):
    """
    GAT-based encoder (GNN_e).

    Maps node features v_i to latent representations h_hat_i through
    stacked GAT layers.
    """

    def __init__(self, input_dim, hidden_dims, latent_dim, num_heads=4,
                 dropout=0.2):
        """
        Args:
            input_dim: Dimension of input node features.
            hidden_dims: List of hidden layer dimensions.
            latent_dim: Dimension of the bottleneck (h).
            num_heads: Number of attention heads per GAT layer.
            dropout: Dropout rate.
        """
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        dims = [input_dim] + list(hidden_dims) + [latent_dim]
        # Track actual output dimension (accounting for multi-head concat)
        actual_in = input_dim
        for i in range(len(dims) - 1):
            is_last = (i == len(dims) - 2)
            heads = 1 if is_last else num_heads
            self.layers.append(GATConv(
                actual_in, dims[i + 1], heads=heads,
                dropout=dropout, concat=not is_last,
            ))
            if not is_last:
                actual_out = dims[i + 1] * heads
                self.norms.append(nn.LayerNorm(actual_out))
                actual_in = actual_out
            else:
                actual_in = dims[i + 1]

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x, edge_index):
        """
        Args:
            x: Node features (num_nodes_total, input_dim).
            edge_index: Graph connectivity (2, num_edges).

        Returns:
            Latent node representations (num_nodes_total, latent_dim).
        """
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.norms):
                x = self.norms[i](x)
                x = self.activation(x)
                x = self.dropout(x)
        return x


class GATDecoder(nn.Module):
    """
    GAT-based decoder (GNN_d).

    Reconstructs node features from the latent representation.
    """

    def __init__(self, latent_dim, hidden_dims, output_dim, num_heads=4,
                 dropout=0.2):
        """
        Args:
            latent_dim: Dimension of the latent representation.
            hidden_dims: List of hidden layer dimensions.
            output_dim: Dimension of the output (reconstructed features).
            num_heads: Number of attention heads per GAT layer.
            dropout: Dropout rate.
        """
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        dims = [latent_dim] + list(hidden_dims) + [output_dim]
        actual_in = latent_dim
        for i in range(len(dims) - 1):
            is_last = (i == len(dims) - 2)
            heads = 1 if is_last else num_heads
            self.layers.append(GATConv(
                actual_in, dims[i + 1], heads=heads,
                dropout=dropout, concat=not is_last,
            ))
            if not is_last:
                actual_out = dims[i + 1] * heads
                self.norms.append(nn.LayerNorm(actual_out))
                actual_in = actual_out
            else:
                actual_in = dims[i + 1]

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x, edge_index):
        """
        Args:
            x: Latent node features (num_nodes_total, latent_dim).
            edge_index: Graph connectivity (2, num_edges).

        Returns:
            Reconstructed node features (num_nodes_total, output_dim).
        """
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.norms):
                x = self.norms[i](x)
                x = self.activation(x)
                x = self.dropout(x)
        return x


class GraphAutoencoder(nn.Module):
    """
    Full Graph Autoencoder: v_hat = GNN_d(GNN_e(v, A), A)

    Combines encoder and decoder with support for the generative masking
    task described in Section 3.3. When a mask is applied, one sensor's
    features are zeroed out, and the model reconstructs all features
    including the masked one.
    """

    def __init__(self, feature_dim, encoder_hidden_dims, latent_dim,
                 decoder_hidden_dims, num_heads=4, dropout=0.2):
        """
        Args:
            feature_dim: Dimension of input/output node features.
            encoder_hidden_dims: Hidden dims for encoder.
            latent_dim: Bottleneck dimension (h=6 in paper).
            decoder_hidden_dims: Hidden dims for decoder.
            num_heads: Number of GAT attention heads.
            dropout: Dropout rate.
        """
        super().__init__()
        self.encoder = GATEncoder(
            feature_dim, encoder_hidden_dims, latent_dim,
            num_heads=num_heads, dropout=dropout,
        )
        self.decoder = GATDecoder(
            latent_dim, decoder_hidden_dims, feature_dim,
            num_heads=num_heads, dropout=dropout,
        )

    def encode(self, x, edge_index):
        """Encode node features to latent space."""
        return self.encoder(x, edge_index)

    def decode(self, z, edge_index):
        """Decode latent representations to reconstruct features."""
        return self.decoder(z, edge_index)

    def forward(self, x, edge_index):
        """
        Full forward pass: encode then decode.

        Args:
            x: Node features (num_nodes_total, feature_dim).
            edge_index: Graph connectivity (2, num_edges).

        Returns:
            Tuple of (reconstructed features, latent representations).
        """
        z = self.encode(x, edge_index)
        x_hat = self.decode(z, edge_index)
        return x_hat, z
