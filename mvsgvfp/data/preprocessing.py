"""
Data preprocessing utilities.

Implements the data preprocessing pipeline from Section 3.1:
1. Sliding window segmentation of Blocks into fixed-length Segments
2. MinMax normalization: x_tilde = (x - min(X_train)) / (max(X_train) - min(X_train))
3. NaN interpolation
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def interpolate_nans(data):
    """Replace NaN values with linear interpolation."""
    flat = data.ravel()
    mask = np.isnan(flat)
    if mask.any():
        valid_indices = np.flatnonzero(~mask)
        if len(valid_indices) == 0:
            flat[:] = 0.0
        else:
            flat[mask] = np.interp(
                np.flatnonzero(mask),
                valid_indices,
                flat[~mask],
            )
    return flat.reshape(data.shape)


def fit_scaler(train_data):
    """
    Fit a MinMax scaler on training data.

    Args:
        train_data: np.ndarray of shape (num_timesteps, num_sensors).

    Returns:
        Fitted MinMaxScaler instance.
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_data)
    return scaler


def normalize(data, scaler):
    """
    Normalize data using a fitted scaler.

    Args:
        data: np.ndarray of shape (num_timesteps, num_sensors).
        scaler: Fitted MinMaxScaler.

    Returns:
        Normalized data array.
    """
    return scaler.transform(data)


def create_segments(sensor_data, block_ids, labels, window_size=300,
                    stride=30):
    """
    Segment time series into fixed-length windows, respecting Block boundaries.

    Only creates a segment if all data points within the window belong to
    the same Block (trip).

    Args:
        sensor_data: np.ndarray of shape (num_timesteps, num_sensors).
        block_ids: np.ndarray of shape (num_timesteps,) with Block IDs.
        labels: np.ndarray of shape (num_timesteps,) with binary labels.
        window_size: L — length of each segment (default: 300 = 5 min).
        stride: m — stride length (default: 30).

    Returns:
        segments: np.ndarray of shape (N, window_size, num_sensors).
        segment_block_ids: np.ndarray of shape (N,) — Block ID per segment.
        segment_labels: np.ndarray of shape (N,) — 1 if any point in the
                        segment is anomalous, 0 otherwise.
    """
    num_timesteps = sensor_data.shape[0]
    segments = []
    seg_block_ids = []
    seg_labels = []

    for start in range(0, num_timesteps - window_size + 1, stride):
        end = start + window_size
        # Only include segment if it belongs to a single Block
        if block_ids[start] == block_ids[end - 1]:
            segments.append(sensor_data[start:end])
            seg_block_ids.append(block_ids[start])
            # Segment is anomalous if any point within is anomalous
            seg_labels.append(1 if np.any(labels[start:end] > 0) else 0)

    return (
        np.array(segments, dtype=np.float32),
        np.array(seg_block_ids),
        np.array(seg_labels, dtype=np.float32),
    )


def preprocess_data(df, scaler=None, window_size=300, stride=30):
    """
    Full preprocessing pipeline.

    Args:
        df: pd.DataFrame with columns: block_id, label, sensor_0, ..., sensor_{K-1}.
            Optionally includes 'timestamp' (will be dropped).
        scaler: Pre-fitted scaler. If None, fits on the provided data.
        window_size: Segment length L.
        stride: Stride length m.

    Returns:
        segments: np.ndarray (N, L, K).
        block_ids: np.ndarray (N,).
        labels: np.ndarray (N,).
        scaler: Fitted MinMaxScaler (for use on test data).
    """
    df = df.copy()
    if "timestamp" in df.columns:
        df = df.drop(columns=["timestamp"])

    block_ids = df["block_id"].values
    labels = df["label"].values
    sensor_cols = [c for c in df.columns if c not in ("block_id", "label")]
    sensor_data = df[sensor_cols].values.astype(np.float32)

    # Interpolate NaNs
    sensor_data = interpolate_nans(sensor_data)

    # Normalize
    if scaler is None:
        scaler = fit_scaler(sensor_data)
    sensor_data = normalize(sensor_data, scaler)

    # Segment
    segments, seg_block_ids, seg_labels = create_segments(
        sensor_data, block_ids, labels,
        window_size=window_size, stride=stride,
    )

    return segments, seg_block_ids, seg_labels, scaler
