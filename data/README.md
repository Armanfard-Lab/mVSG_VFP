# Data Directory

This directory is a placeholder for the dataset used by mVSG-VFP.

## Expected Format

The input data should be a CSV file with the following columns:

| Column      | Description                                              |
|-------------|----------------------------------------------------------|
| `timestamp` | Timestamp of the recording (can be any format)           |
| `block_id`  | Integer ID identifying the vehicle trip (Block)          |
| `label`     | Binary label: 0 = normal, 1 = anomalous                 |
| `sensor_0` ... `sensor_{K-1}` | Sensor readings (K sensors total) |

## Synthetic Data

To generate synthetic data for testing, run:

```bash
python scripts/generate_synthetic_data.py --output_dir data/synthetic
```

This will create synthetic multivariate time-series data with simulated normal and anomalous patterns, along with block structure mimicking real vehicle trip recordings.

## Notes

- The original dataset used in the paper is confidential and cannot be shared.
- The synthetic data generator creates data with similar statistical properties for code validation purposes only.
- Place your own data files in this directory following the format above.
