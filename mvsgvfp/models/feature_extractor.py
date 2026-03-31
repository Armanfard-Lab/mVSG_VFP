"""
TCN-based feature extractor for per-sensor time-series embedding.

Extracts a fixed-length feature vector v_i = R(x_i) from each sensor's
normalized time-series segment, as described in Section 3.1 of the paper.
"""

import torch
import torch.nn as nn
from torch.nn.utils import weight_norm


class TemporalBlock(nn.Module):
    """Single causal convolutional block with residual connection."""

    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation,
                 padding, dropout=0.2):
        super().__init__()
        self.conv1 = weight_norm(nn.Conv1d(
            n_inputs, n_outputs, kernel_size,
            stride=stride, padding=0, dilation=dilation,
        ))
        self.pad1 = nn.ConstantPad1d((padding, 0), 0)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(
            n_outputs, n_outputs, kernel_size,
            stride=stride, padding=0, dilation=dilation,
        ))
        self.pad2 = nn.ConstantPad1d((padding, 0), 0)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.pad1, self.conv1, self.relu1, self.dropout1,
            self.pad2, self.conv2, self.relu2, self.dropout2,
        )
        self.downsample = (
            nn.Conv1d(n_inputs, n_outputs, 1)
            if n_inputs != n_outputs else None
        )
        self.relu = nn.ReLU()
        self._init_weights()

    def _init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    """Stack of dilated causal convolution blocks."""

    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super().__init__()
        layers = []
        for i, out_ch in enumerate(num_channels):
            dilation = 2 ** i
            in_ch = num_inputs if i == 0 else num_channels[i - 1]
            padding = (kernel_size - 1) * dilation
            layers.append(TemporalBlock(
                in_ch, out_ch, kernel_size,
                stride=1, dilation=dilation,
                padding=padding, dropout=dropout,
            ))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class TCNFeatureExtractor(nn.Module):
    """
    Per-sensor TCN feature extractor.

    Takes a single sensor's time series of shape (batch, seq_len) and
    produces a feature vector of shape (batch, output_dim).

    This implements the function R(.) from Section 3.1 of the paper.
    """

    def __init__(self, num_channels, kernel_size=3, dropout=0.2,
                 output_dim=64):
        """
        Args:
            num_channels: List of channel sizes for each TCN level.
            kernel_size: Convolution kernel size.
            dropout: Dropout rate.
            output_dim: Dimension of the output feature vector.
        """
        super().__init__()
        self.tcn = TemporalConvNet(
            num_inputs=1,  # single sensor channel
            num_channels=num_channels,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_channels[-1], output_dim)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch, seq_len) — single sensor time series.

        Returns:
            Feature vector of shape (batch, output_dim).
        """
        # TCN expects (batch, channels, seq_len)
        out = self.tcn(x.unsqueeze(1))
        # Take last timestep output
        out = out[:, :, -1]
        return self.fc(self.dropout(out))
