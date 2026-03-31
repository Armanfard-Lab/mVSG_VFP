"""
End-to-end tests for mVSG-VFP using synthetic data.
"""

import os
import sys
import pytest
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mvsgvfp.models.feature_extractor import TCNFeatureExtractor
from mvsgvfp.models.graph_autoencoder import GraphAutoencoder
from mvsgvfp.models.projection_head import ProjectionHead
from mvsgvfp.models.mvsgvfp import MVSGVFP
from mvsgvfp.losses.supcon import SupConLoss
from mvsgvfp.losses.reconstruction import ReconstructionLoss
from mvsgvfp.data.preprocessing import create_segments, preprocess_data
from mvsgvfp.data.graph_construction import build_adjacency_matrix
from mvsgvfp.data.dataset import VehicleDataset
from mvsgvfp.evaluation.anomaly_scoring import AnomalyScorer


NUM_SENSORS = 5
SEQ_LEN = 100
BATCH_SIZE = 4
FEAT_DIM = 16
LATENT_DIM = 4


def _make_config():
    return {
        "data": {"window_size": SEQ_LEN, "stride": 20, "num_sensors": NUM_SENSORS},
        "feature_extractor": {
            "num_channels": [8, 8],
            "kernel_size": 3,
            "dropout": 0.1,
            "output_dim": FEAT_DIM,
        },
        "graph_autoencoder": {
            "encoder_hidden_dims": [12],
            "latent_dim": LATENT_DIM,
            "decoder_hidden_dims": [12],
            "num_heads": 2,
            "gat_dropout": 0.1,
        },
        "projection_head": {"hidden_dim": 16, "output_dim": 8},
        "loss": {"lambda_weight": 0.8, "temperature": 0.07, "zeta": 0.25},
        "training": {
            "epochs": 2,
            "batch_size": BATCH_SIZE,
            "learning_rate": 0.01,
            "weight_decay": 1e-5,
            "lr_scheduler": {"type": "step", "step_size": 1, "gamma": 0.9},
            "seed": 42,
        },
        "logging": {"log_interval": 1, "checkpoint_dir": "/tmp/mvsgvfp_test"},
        "device": "cpu",
    }


class TestFeatureExtractor:
    def test_output_shape(self):
        model = TCNFeatureExtractor(
            num_channels=[8, 8], kernel_size=3, dropout=0.1, output_dim=FEAT_DIM
        )
        x = torch.randn(BATCH_SIZE, SEQ_LEN)
        out = model(x)
        assert out.shape == (BATCH_SIZE, FEAT_DIM)


class TestGraphAutoencoder:
    def test_forward(self):
        from torch_geometric.utils import dense_to_sparse

        model = GraphAutoencoder(
            feature_dim=FEAT_DIM,
            encoder_hidden_dims=[12],
            latent_dim=LATENT_DIM,
            decoder_hidden_dims=[12],
            num_heads=2,
            dropout=0.1,
        )
        adj = torch.ones(NUM_SENSORS, NUM_SENSORS)
        edge_index, _ = dense_to_sparse(adj)
        x = torch.randn(NUM_SENSORS, FEAT_DIM)
        x_hat, z = model(x, edge_index)
        assert x_hat.shape == (NUM_SENSORS, FEAT_DIM)
        assert z.shape == (NUM_SENSORS, LATENT_DIM)


class TestProjectionHead:
    def test_normalization(self):
        head = ProjectionHead(input_dim=20, hidden_dim=16, output_dim=8)
        x = torch.randn(BATCH_SIZE, 20)
        z = head(x)
        norms = torch.norm(z, dim=1)
        assert torch.allclose(norms, torch.ones(BATCH_SIZE), atol=1e-5)


class TestSupConLoss:
    def test_same_block(self):
        loss_fn = SupConLoss(temperature=0.07)
        features = torch.randn(6, 8)
        features = torch.nn.functional.normalize(features, dim=1)
        block_ids = torch.tensor([0, 0, 0, 1, 1, 1])
        loss = loss_fn(features, block_ids)
        assert loss.item() > 0


class TestReconstructionLoss:
    def test_zero_loss(self):
        loss_fn = ReconstructionLoss(norm="l1")
        x = torch.randn(BATCH_SIZE, NUM_SENSORS, FEAT_DIM)
        loss = loss_fn(x, x)
        assert abs(loss.item()) < 1e-6


class TestPreprocessing:
    def test_create_segments(self):
        data = np.random.randn(500, NUM_SENSORS).astype(np.float32)
        block_ids = np.concatenate([np.zeros(250), np.ones(250)])
        labels = np.zeros(500)
        segs, bids, slabels = create_segments(
            data, block_ids, labels, window_size=100, stride=20
        )
        assert segs.shape[1] == 100
        assert segs.shape[2] == NUM_SENSORS
        assert len(bids) == len(slabels)


class TestGraphConstruction:
    def test_adjacency(self):
        data = np.random.randn(1000, NUM_SENSORS).astype(np.float32)
        adj, mi = build_adjacency_matrix(data, threshold=0.01, num_bins=10)
        assert adj.shape == (NUM_SENSORS, NUM_SENSORS)
        # Self-loops
        assert all(adj[i, i] == 1.0 for i in range(NUM_SENSORS))
        # Symmetric
        assert np.allclose(adj, adj.T)


class TestMVSGVFP:
    def test_forward(self):
        config = _make_config()
        model = MVSGVFP(
            num_sensors=NUM_SENSORS,
            feature_extractor_cfg=config["feature_extractor"],
            graph_ae_cfg=config["graph_autoencoder"],
            projection_head_cfg=config["projection_head"],
        )
        x = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_SENSORS)
        adj = torch.ones(NUM_SENSORS, NUM_SENSORS)
        out = model(x, adj)
        assert out["x_hat"].shape == (BATCH_SIZE, NUM_SENSORS, FEAT_DIM)
        assert out["z"].shape[0] == BATCH_SIZE

    def test_masked_forward(self):
        config = _make_config()
        model = MVSGVFP(
            num_sensors=NUM_SENSORS,
            feature_extractor_cfg=config["feature_extractor"],
            graph_ae_cfg=config["graph_autoencoder"],
            projection_head_cfg=config["projection_head"],
        )
        x = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_SENSORS)
        adj = torch.ones(NUM_SENSORS, NUM_SENSORS)
        out = model(x, adj, mask_sensor=0)
        assert out["x_hat"].shape == (BATCH_SIZE, NUM_SENSORS, FEAT_DIM)


class TestEndToEnd:
    def test_training_loop(self):
        """Test that training runs without errors for 2 epochs."""
        config = _make_config()

        # Generate small synthetic data
        np.random.seed(42)
        data = np.random.randn(600, NUM_SENSORS).astype(np.float32)
        block_ids = np.concatenate([np.full(200, i) for i in range(3)])
        labels = np.zeros(600)

        segs, bids, slabels = create_segments(
            data, block_ids, labels,
            window_size=SEQ_LEN, stride=20,
        )
        adj = np.ones((NUM_SENSORS, NUM_SENSORS), dtype=np.float32)
        dataset = VehicleDataset(segs, bids, slabels)

        model = MVSGVFP(
            num_sensors=NUM_SENSORS,
            feature_extractor_cfg=config["feature_extractor"],
            graph_ae_cfg=config["graph_autoencoder"],
            projection_head_cfg=config["projection_head"],
        )

        from mvsgvfp.training.trainer import Trainer
        trainer = Trainer(model, adj, config, device="cpu")
        history = trainer.train(dataset)

        assert len(history) == 2
        assert all("loss" in h for h in history)

    def test_anomaly_scoring(self):
        """Test anomaly scoring pipeline."""
        config = _make_config()

        model = MVSGVFP(
            num_sensors=NUM_SENSORS,
            feature_extractor_cfg=config["feature_extractor"],
            graph_ae_cfg=config["graph_autoencoder"],
            projection_head_cfg=config["projection_head"],
        )
        adj = np.ones((NUM_SENSORS, NUM_SENSORS), dtype=np.float32)
        scorer = AnomalyScorer(model, adj, NUM_SENSORS, device="cpu")

        segments = np.random.randn(10, SEQ_LEN, NUM_SENSORS).astype(np.float32)
        scores, rec, gen, per_sensor = scorer.compute_anomaly_scores(segments)
        assert scores.shape == (10,)
        assert per_sensor.shape == (10, NUM_SENSORS)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
