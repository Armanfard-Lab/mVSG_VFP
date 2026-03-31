# mVSG-VFP

**Multivariate Time-Series Anomaly Detection with Temporal Self-Supervision and Graphs: Application to Vehicle Failure Prediction**

<p align="center">
  <img src="assets/mVSGVFP.webp" alt="mVSG-VFP Architecture" width="700"/>
</p>

## Overview

mVSG-VFP is a novel framework for detecting anomalies in multivariate time-series data from vehicle sensors. It combines **graph neural networks**, **temporal contrastive learning**, and **generative self-supervision** to predict vehicle failures before they occur.

### Key Features

- **Graph-based Autoencoder**: Models inter-sensor relationships using Graph Attention Networks (GAT) with a mutual-information-based adjacency matrix.
- **Temporal Contrastive Learning**: Captures long-term dependencies by pulling together time-series segments from the same vehicle trip (Block) in the latent space.
- **Generative Masking**: Stochastically masks individual sensor features during training, enabling sensor-level anomaly detection and improved generalization.
- **Block-level Scoring**: Aggregates segment-level anomaly scores to the trip level for robust failure prediction.

## Installation

### Requirements

- Python ≥ 3.8
- PyTorch ≥ 1.12
- PyTorch Geometric ≥ 2.3

### Setup

```bash
# Clone the repository
git clone https://github.com/HadiHojjati/mVSGVFP.git
cd mVSGVFP

# Install dependencies
pip install -r requirements.txt

# Or install as a package
pip install -e .
```

## Quick Start

### 1. Generate Synthetic Data

The original dataset is confidential. Use the synthetic data generator for testing:

```bash
python scripts/generate_synthetic_data.py --output_dir data/synthetic
```

### 2. Train the Model

```bash
python scripts/train.py \
    --config configs/default.yaml \
    --data_dir data/synthetic \
    --vehicle vehicle_1
```

### 3. Evaluate

```bash
python scripts/evaluate.py \
    --config configs/default.yaml \
    --data_dir data/synthetic \
    --vehicle vehicle_1 \
    --checkpoint_dir checkpoints
```

## Method

### Architecture

The model processes multivariate time-series data through the following pipeline:

1. **Segmentation**: A sliding window of size $L$ with stride $m$ partitions each Block (vehicle trip) into fixed-length Segments.

2. **Feature Extraction**: A Temporal Convolutional Network (TCN) extracts a feature vector $v_i = R(\tilde{x}_i)$ from each sensor's time-series segment.

3. **Graph Construction**: The adjacency matrix $\mathcal{A}$ is built using mutual information (MI) between sensors:

$$\mathcal{A}_{ij} = \begin{cases} 1 & \text{if } \text{MI}(x_i, x_j) > T \\ 0 & \text{otherwise} \end{cases}$$

4. **Graph Autoencoder**: Stacked GAT layers encode and reconstruct sensor features:

$$\hat{v}_i = G(v_i, \mathcal{A}) = \text{GNN}_d(\text{GNN}_e(v_i, \mathcal{A}), \mathcal{A})$$

5. **Temporal Contrastive Learning**: A SupCON loss pulls segments from the same Block closer in latent space:

$$\mathcal{L}_\text{con} = \sum_{i \in I} \frac{-1}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp(z_i \cdot z_p / \tau)}{\sum_{a \in A(i)} \exp(z_i \cdot z_a / \tau)}$$

6. **Generative Masking**: During training, sensor features are stochastically masked ($\zeta$ fraction of the batch), and the model reconstructs the missing data.

7. **Loss Function**:

$$\mathcal{L}_\text{total} = \lambda \cdot \mathcal{L}_\text{rec} + (1 - \lambda) \cdot \mathcal{L}_\text{con}$$

### Anomaly Scoring

During inference, anomaly scores combine reconstruction and generative errors:

- **Reconstruction score**: $S_\text{rec}(x) = \|G(x, \mathcal{A}) - x\|$
- **Generative score**: $S_\text{gen}(x) = \frac{1}{K} \sum_k \|G(M_k(x), \mathcal{A}) - x\|$

A Block is flagged as anomalous if any of its Segments exceeds the threshold.

## Data Format

Input CSV files should contain the following columns:

| Column | Description |
|--------|-------------|
| `timestamp` | Recording timestamp |
| `block_id` | Integer trip (Block) identifier |
| `label` | Binary label (0 = normal, 1 = anomalous) |
| `sensor_0` ... `sensor_{K-1}` | Sensor readings |

## Configuration

All hyperparameters are in `configs/default.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `window_size` (L) | 300 | Segment length (5 min at 1s sampling) |
| `stride` (m) | 30 | Sliding window stride |
| `lambda_weight` (λ) | 0.8 | Reconstruction vs. contrastive loss weight |
| `temperature` (τ) | 0.07 | Contrastive loss temperature |
| `zeta` (ζ) | 0.25 | Fraction of batch for generative masking |
| `latent_dim` (h) | 6 | Graph autoencoder bottleneck size |
| `learning_rate` (η) | 0.01 | Initial learning rate |

## Project Structure

```
mVSGVFP/
├── configs/default.yaml          # Hyperparameter configuration
├── data/                         # Data directory (placeholder)
├── mvsgvfp/                      # Main package
│   ├── models/
│   │   ├── feature_extractor.py  # TCN-based per-sensor feature extraction
│   │   ├── graph_autoencoder.py  # GAT encoder + decoder
│   │   ├── projection_head.py    # Contrastive projection head
│   │   └── mvsgvfp.py            # Full model
│   ├── losses/
│   │   ├── supcon.py             # Supervised contrastive loss
│   │   └── reconstruction.py     # Reconstruction loss
│   ├── data/
│   │   ├── dataset.py            # Dataset with Block-aware sampling
│   │   ├── preprocessing.py      # Windowing, normalization
│   │   └── graph_construction.py # MI-based adjacency matrix
│   ├── training/trainer.py       # Training loop
│   ├── evaluation/anomaly_scoring.py  # Anomaly scoring
│   └── utils/utils.py            # Utilities
├── scripts/
│   ├── train.py                  # Training entry point
│   ├── evaluate.py               # Evaluation entry point
│   └── generate_synthetic_data.py # Synthetic data generator
└── tests/test_model.py           # Unit and integration tests
```

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{hojjati2024mvsgvfp,
  title={Multivariate Time-Series Anomaly Detection with Temporal Self-Supervision and Graphs: Application to Vehicle Failure Prediction},
  author={Hojjati, Hadi and Sadeghi, Mohammadreza and Armanfard, Narges},
  booktitle={Proceedings of the European Conference on Machine Learning and Principles and Practice of Knowledge Discovery in Databases (ECML-PKDD)},
  year={2024}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgements

We thank Ken Sills, CTO and Co-Founder of Preteckt Inc., and his team for their support. This research was funded by FRQNT, NSERC, and Scale AI.
