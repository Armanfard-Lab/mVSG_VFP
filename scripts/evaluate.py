"""
Evaluation script for mVSG-VFP.

Computes anomaly scores on test data and reports metrics.

Usage:
    python scripts/evaluate.py --config configs/default.yaml --data_dir data/synthetic --vehicle vehicle_1 --checkpoint_dir checkpoints
"""

import argparse
import os
import sys
import pickle
import pandas as pd
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mvsgvfp.utils.utils import load_config, set_seed, get_device, load_checkpoint
from mvsgvfp.data.preprocessing import preprocess_data
from mvsgvfp.data.dataset import VehicleDataset
from mvsgvfp.models.mvsgvfp import MVSGVFP
from mvsgvfp.evaluation.anomaly_scoring import AnomalyScorer


def main():
    parser = argparse.ArgumentParser(description="Evaluate mVSG-VFP model.")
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
        "--checkpoint_dir", type=str, default="checkpoints",
        help="Directory containing model checkpoint and artifacts.",
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="Anomaly threshold. If None, finds optimal on test data.",
    )
    parser.add_argument(
        "--block_level", action="store_true", default=True,
        help="Evaluate at block level (default: True).",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    set_seed(config["training"]["seed"])
    device = get_device(config["device"])

    # Load saved artifacts
    adj_matrix = np.load(os.path.join(args.checkpoint_dir, "adj_matrix.npy"))
    with open(os.path.join(args.checkpoint_dir, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)

    # Load test data
    data_path = os.path.join(args.data_dir, f"{args.vehicle}.csv")
    print(f"Loading test data from {data_path}...")
    df = pd.read_csv(data_path)

    window_size = config["data"]["window_size"]
    stride = config["data"]["stride"]

    test_segments, test_block_ids, test_labels, _ = preprocess_data(
        df, scaler=scaler, window_size=window_size, stride=stride,
    )
    print(f"Test segments: {test_segments.shape[0]}")
    print(
        f"  Normal: {int((test_labels == 0).sum())} | "
        f"Anomalous: {int((test_labels == 1).sum())}"
    )

    # Load model
    model = MVSGVFP(
        num_sensors=config["data"]["num_sensors"],
        feature_extractor_cfg=config["feature_extractor"],
        graph_ae_cfg=config["graph_autoencoder"],
        projection_head_cfg=config["projection_head"],
    )

    ckpt_path = os.path.join(args.checkpoint_dir, "best_model.pt")
    load_checkpoint(model, None, ckpt_path, device=str(device))
    print(f"Loaded checkpoint from {ckpt_path}")

    # Compute anomaly scores
    scorer = AnomalyScorer(
        model, adj_matrix, config["data"]["num_sensors"], device=device,
    )

    print("\nComputing anomaly scores...")
    scores, rec_scores, gen_scores, per_sensor_scores = (
        scorer.compute_anomaly_scores(test_segments)
    )

    # Segment-level evaluation
    if args.threshold is None:
        threshold, _ = AnomalyScorer.find_best_threshold(scores, test_labels)
        print(f"Optimal threshold (segment-level): {threshold:.4f}")
    else:
        threshold = args.threshold

    seg_metrics = AnomalyScorer.evaluate(scores, test_labels, threshold)
    print("\n--- Segment-Level Results ---")
    print(f"  Precision: {seg_metrics['precision']:.4f}")
    print(f"  Recall:    {seg_metrics['recall']:.4f}")
    print(f"  F1 Score:  {seg_metrics['f1']:.4f}")

    # Block-level evaluation
    if args.block_level:
        block_scores, block_labels = AnomalyScorer.aggregate_to_block_level(
            scores, test_block_ids, test_labels,
        )
        block_score_arr = np.array(list(block_scores.values()))
        block_label_arr = np.array(list(block_labels.values()))

        block_threshold, _ = AnomalyScorer.find_best_threshold(
            block_score_arr, block_label_arr,
        )
        block_metrics = AnomalyScorer.evaluate(
            block_score_arr, block_label_arr, block_threshold,
        )
        print("\n--- Block-Level Results ---")
        print(f"  Precision: {block_metrics['precision']:.4f}")
        print(f"  Recall:    {block_metrics['recall']:.4f}")
        print(f"  F1 Score:  {block_metrics['f1']:.4f}")

    # Per-sensor analysis
    print("\n--- Per-Sensor Average Scores ---")
    for k in range(per_sensor_scores.shape[1]):
        print(f"  Sensor {k}: {per_sensor_scores[:, k].mean():.4f}")


if __name__ == "__main__":
    main()
