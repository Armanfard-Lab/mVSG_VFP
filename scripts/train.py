"""
Training script for mVSG-VFP.

Usage:
    python scripts/train.py --config configs/default.yaml --data_dir data/synthetic --vehicle vehicle_1
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mvsgvfp.utils.utils import load_config, set_seed, get_device
from mvsgvfp.data.preprocessing import preprocess_data
from mvsgvfp.data.graph_construction import build_adjacency_matrix
from mvsgvfp.data.dataset import VehicleDataset
from mvsgvfp.models.mvsgvfp import MVSGVFP
from mvsgvfp.training.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="Train mVSG-VFP model.")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--data_dir", type=str, required=True,
        help="Directory containing vehicle CSV files.",
    )
    parser.add_argument(
        "--vehicle", type=str, required=True,
        help="Vehicle name (CSV filename without extension).",
    )
    parser.add_argument(
        "--checkpoint_dir", type=str, default=None,
        help="Override checkpoint directory.",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    set_seed(config["training"]["seed"])
    device = get_device(config["device"])
    print(f"Using device: {device}")

    if args.checkpoint_dir:
        config["logging"]["checkpoint_dir"] = args.checkpoint_dir

    # Load data
    data_path = os.path.join(args.data_dir, f"{args.vehicle}.csv")
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)

    # Split into train (normal only) and test
    normal_mask = df["label"] == 0
    train_df = df[normal_mask].reset_index(drop=True)
    test_df = df.reset_index(drop=True)

    print(f"Training samples: {len(train_df)} | Total samples: {len(test_df)}")

    # Preprocess
    window_size = config["data"]["window_size"]
    stride = config["data"]["stride"]

    train_segments, train_block_ids, train_labels, scaler = preprocess_data(
        train_df, window_size=window_size, stride=stride,
    )
    print(f"Training segments: {train_segments.shape[0]}")

    # Build adjacency matrix from training data
    sensor_cols = [c for c in train_df.columns if c.startswith("sensor_")]
    train_sensor_data = scaler.transform(
        train_df[sensor_cols].values.astype(np.float32)
    )
    adj_matrix, mi_matrix = build_adjacency_matrix(
        train_sensor_data,
        threshold=config["graph"]["mi_threshold"],
        num_bins=config["graph"]["num_bins"],
    )
    num_edges = int(adj_matrix.sum() - adj_matrix.shape[0])
    print(
        f"Adjacency matrix: {adj_matrix.shape[0]} nodes, "
        f"{num_edges} edges (excl. self-loops)"
    )

    # Save adjacency matrix and scaler for evaluation
    ckpt_dir = config["logging"]["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    np.save(os.path.join(ckpt_dir, "adj_matrix.npy"), adj_matrix)

    import pickle
    with open(os.path.join(ckpt_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    # Create dataset
    train_dataset = VehicleDataset(
        train_segments, train_block_ids, train_labels,
    )

    # Initialize model
    model = MVSGVFP(
        num_sensors=config["data"]["num_sensors"],
        feature_extractor_cfg=config["feature_extractor"],
        graph_ae_cfg=config["graph_autoencoder"],
        projection_head_cfg=config["projection_head"],
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Train
    trainer = Trainer(model, adj_matrix, config, device=device)
    print("\nStarting training...")
    history = trainer.train(train_dataset)

    print(f"\nTraining complete. Checkpoints saved to {ckpt_dir}/")
    print(f"Final loss: {history[-1]['loss']:.4f}")


if __name__ == "__main__":
    main()
