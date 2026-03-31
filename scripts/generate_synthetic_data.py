"""
Generate synthetic vehicle sensor data for testing and demonstration.

Creates data with similar structure to real vehicle data:
- Multiple vehicles, each with multiple trips (Blocks)
- Multivariate time series from K sensors
- Normal data with consistent inter-sensor correlations
- Anomalous data with injected correlation-breaking patterns

NOTE: This is purely synthetic and contains no information from the
original confidential dataset.
"""

import argparse
import os
import numpy as np
import pandas as pd


def generate_normal_block(num_sensors, block_length, noise_level=0.05):
    """Generate a normal data block with correlated sensor readings."""
    t = np.linspace(0, block_length / 60, block_length)

    # Base signals (engine-like patterns)
    base_signals = []
    for k in range(num_sensors):
        freq = 0.01 + 0.005 * k
        phase = np.random.uniform(0, 2 * np.pi)
        amplitude = 0.3 + 0.1 * np.random.randn()
        signal = (
            amplitude * np.sin(2 * np.pi * freq * t + phase)
            + 0.5
            + noise_level * np.random.randn(block_length)
        )
        base_signals.append(signal)

    # Add inter-sensor correlations (sensors share some underlying factors)
    latent = np.random.randn(3, block_length) * 0.1
    mixing = np.random.randn(num_sensors, 3) * 0.2
    correlated_component = mixing @ latent

    data = np.array(base_signals) + correlated_component
    return data.T  # (block_length, num_sensors)


def generate_anomalous_block(num_sensors, block_length, noise_level=0.05,
                             anomaly_type="drift"):
    """Generate an anomalous data block with injected patterns."""
    data = generate_normal_block(num_sensors, block_length, noise_level)

    # Inject anomaly into a random subset of the block
    anomaly_start = np.random.randint(0, block_length // 2)
    anomaly_end = min(
        anomaly_start + np.random.randint(block_length // 4, block_length // 2),
        block_length,
    )
    affected_sensors = np.random.choice(
        num_sensors,
        size=max(1, np.random.randint(1, max(2, num_sensors // 3))),
        replace=False,
    )

    if anomaly_type == "drift":
        for s in affected_sensors:
            drift = np.linspace(0, 0.5, anomaly_end - anomaly_start)
            data[anomaly_start:anomaly_end, s] += drift
    elif anomaly_type == "spike":
        for s in affected_sensors:
            spike_positions = np.random.choice(
                range(anomaly_start, anomaly_end),
                size=max(1, (anomaly_end - anomaly_start) // 10),
                replace=False,
            )
            data[spike_positions, s] += np.random.uniform(0.5, 1.5,
                                                           size=len(spike_positions))
    elif anomaly_type == "correlation_break":
        for s in affected_sensors:
            data[anomaly_start:anomaly_end, s] = (
                np.random.randn(anomaly_end - anomaly_start) * 0.3 + 0.5
            )

    return data


def generate_synthetic_dataset(num_vehicles=5, num_sensors=13,
                               blocks_per_vehicle=20,
                               normal_ratio=0.7, seed=42):
    """
    Generate a full synthetic dataset.

    Args:
        num_vehicles: Number of vehicles.
        num_sensors: Number of sensors (K=13 in paper).
        blocks_per_vehicle: Number of trips per vehicle.
        normal_ratio: Fraction of blocks that are normal.
        seed: Random seed.

    Returns:
        Dict mapping vehicle_id → pd.DataFrame.
    """
    np.random.seed(seed)
    datasets = {}

    for vehicle_id in range(1, num_vehicles + 1):
        all_data = []
        timestamp = 0
        block_id = 0

        for _ in range(blocks_per_vehicle):
            block_length = np.random.randint(600, 3000)  # 10-50 minutes
            is_normal = np.random.rand() < normal_ratio

            if is_normal:
                block_data = generate_normal_block(
                    num_sensors, block_length
                )
                labels = np.zeros(block_length)
            else:
                anomaly_type = np.random.choice(
                    ["drift", "spike", "correlation_break"]
                )
                block_data = generate_anomalous_block(
                    num_sensors, block_length,
                    anomaly_type=anomaly_type,
                )
                labels = np.ones(block_length)

            timestamps = np.arange(timestamp, timestamp + block_length)
            block_ids = np.full(block_length, block_id)

            block_df = pd.DataFrame(
                block_data,
                columns=[f"sensor_{i}" for i in range(num_sensors)],
            )
            block_df["timestamp"] = timestamps
            block_df["block_id"] = block_ids
            block_df["label"] = labels.astype(int)

            all_data.append(block_df)
            timestamp += block_length + np.random.randint(300, 1800)
            block_id += 1

        vehicle_df = pd.concat(all_data, ignore_index=True)
        col_order = (
            ["timestamp", "block_id", "label"]
            + [f"sensor_{i}" for i in range(num_sensors)]
        )
        datasets[f"vehicle_{vehicle_id}"] = vehicle_df[col_order]

    return datasets


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic vehicle sensor data for mVSG-VFP."
    )
    parser.add_argument(
        "--output_dir", type=str, default="data/synthetic",
        help="Output directory for synthetic data files.",
    )
    parser.add_argument(
        "--num_vehicles", type=int, default=5,
        help="Number of vehicles to generate.",
    )
    parser.add_argument(
        "--num_sensors", type=int, default=13,
        help="Number of sensors per vehicle.",
    )
    parser.add_argument(
        "--blocks_per_vehicle", type=int, default=20,
        help="Number of trips (Blocks) per vehicle.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Generating synthetic data for {args.num_vehicles} vehicles...")
    datasets = generate_synthetic_dataset(
        num_vehicles=args.num_vehicles,
        num_sensors=args.num_sensors,
        blocks_per_vehicle=args.blocks_per_vehicle,
        seed=args.seed,
    )

    for name, df in datasets.items():
        path = os.path.join(args.output_dir, f"{name}.csv")
        df.to_csv(path, index=False)
        n_blocks = df["block_id"].nunique()
        n_anomalous = df.groupby("block_id")["label"].max().sum()
        print(
            f"  {name}: {len(df)} timesteps, {n_blocks} blocks "
            f"({int(n_anomalous)} anomalous)"
        )

    print(f"\nSynthetic data saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
