"""
Graph construction via Mutual Information.

Builds the adjacency matrix A for the sensor graph as described
in Section 3.2:

    A_ij = 1  if MI(x_i, x_j) > T
    A_ij = 0  otherwise

where MI is the mutual information between sensors i and j,
estimated by digitizing the time series into bins.
"""

import numpy as np
from sklearn.metrics import mutual_info_score


def estimate_mutual_information(x, y, num_bins=20):
    """
    Estimate mutual information between two 1D arrays by discretization.

    Args:
        x: np.ndarray of shape (n,).
        y: np.ndarray of shape (n,).
        num_bins: Number of bins for discretization.

    Returns:
        Estimated MI value (float).
    """
    if x.max() - x.min() < 1e-12:
        x_binned = np.zeros_like(x, dtype=int)
    else:
        x_binned = np.digitize(x, np.linspace(x.min(), x.max(), num_bins))

    if y.max() - y.min() < 1e-12:
        y_binned = np.zeros_like(y, dtype=int)
    else:
        y_binned = np.digitize(y, np.linspace(y.min(), y.max(), num_bins))

    return mutual_info_score(x_binned, y_binned)


def build_adjacency_matrix(sensor_data, threshold=0.1, num_bins=20):
    """
    Build the binary adjacency matrix based on pairwise mutual information.

    Args:
        sensor_data: np.ndarray of shape (num_timesteps, num_sensors).
                     Raw or normalized sensor readings.
        threshold: T — connectivity threshold. An edge exists between
                   sensors i and j if MI(i,j) > T.
        num_bins: Number of bins for MI estimation.

    Returns:
        adj_matrix: np.ndarray of shape (num_sensors, num_sensors),
                    binary adjacency matrix with self-loops.
        mi_matrix: np.ndarray of shape (num_sensors, num_sensors),
                   pairwise MI values.
    """
    num_sensors = sensor_data.shape[1]
    mi_matrix = np.zeros((num_sensors, num_sensors))

    for i in range(num_sensors):
        for j in range(i, num_sensors):
            if i == j:
                mi_matrix[i, j] = np.inf  # self-loop always included
            else:
                mi = estimate_mutual_information(
                    sensor_data[:, i], sensor_data[:, j],
                    num_bins=num_bins,
                )
                mi_matrix[i, j] = mi
                mi_matrix[j, i] = mi

    # Threshold to get binary adjacency
    adj_matrix = (mi_matrix > threshold).astype(np.float32)
    # Ensure self-loops
    np.fill_diagonal(adj_matrix, 1.0)

    return adj_matrix, mi_matrix
