"""
Trainer for the mVSG-VFP model.

Implements the full training loop including:
1. Reconstruction loss (Eq. 8): L_rec
2. Temporal contrastive loss (Eq. 10): L_con with Block-ID pairing
3. Generative masking (Section 3.3): mask ζ portion of batch
4. Combined loss (Eq. 11): L_total = λ · L_rec + (1 - λ) · L_con
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from mvsgvfp.losses.supcon import SupConLoss
from mvsgvfp.losses.reconstruction import ReconstructionLoss
from mvsgvfp.utils.utils import save_checkpoint


class Trainer:
    """
    Training loop for mVSG-VFP.

    Handles the combined reconstruction + contrastive training with
    generative masking applied to a fraction ζ of each mini-batch.
    """

    def __init__(self, model, adj_matrix, config, device="cpu"):
        """
        Args:
            model: MVSGVFP model instance.
            adj_matrix: np.ndarray adjacency matrix (K, K).
            config: Configuration dictionary.
            device: Torch device.
        """
        self.model = model.to(device)
        self.adj_matrix = torch.FloatTensor(adj_matrix).to(device)
        self.config = config
        self.device = device

        # Loss functions
        self.rec_loss_fn = ReconstructionLoss(norm="l1")
        self.con_loss_fn = SupConLoss(
            temperature=config["loss"]["temperature"]
        )

        # Hyperparameters
        self.lambda_weight = config["loss"]["lambda_weight"]
        self.zeta = config["loss"]["zeta"]
        self.num_sensors = config["data"]["num_sensors"]

        # Optimizer
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["training"]["learning_rate"],
            weight_decay=config["training"]["weight_decay"],
        )

        # LR Scheduler
        sched_cfg = config["training"]["lr_scheduler"]
        if sched_cfg["type"] == "step":
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=sched_cfg["step_size"],
                gamma=sched_cfg["gamma"],
            )
        else:
            self.scheduler = None

    def _train_epoch(self, dataloader):
        """Train for one epoch."""
        self.model.train()
        total_rec_loss = 0.0
        total_con_loss = 0.0
        total_gen_loss = 0.0
        total_loss = 0.0
        num_batches = 0

        for batch in dataloader:
            segments = batch["segment"].to(self.device)
            partner_segments = batch["partner_segment"].to(self.device)
            block_ids = batch["block_id"].to(self.device)
            partner_block_ids = batch["partner_block_id"].to(self.device)
            batch_size = segments.shape[0]

            self.optimizer.zero_grad()

            # === Standard forward pass (reconstruction + contrastive) ===
            out = self.model(segments, self.adj_matrix)
            partner_out = self.model(partner_segments, self.adj_matrix)

            # Reconstruction loss (Eq. 8)
            rec_loss = self.rec_loss_fn(out["features"], out["x_hat"])

            # Contrastive loss (Eq. 10)
            # Build augmented batch: [original; partners]
            z_combined = torch.cat([out["z"], partner_out["z"]], dim=0)
            block_ids_combined = torch.cat(
                [block_ids, partner_block_ids], dim=0
            )
            con_loss = self.con_loss_fn(z_combined, block_ids_combined)

            # === Generative masking (Section 3.3) ===
            gen_loss = torch.tensor(0.0, device=self.device)
            num_masked = max(1, int(self.zeta * batch_size))
            masked_indices = np.random.choice(
                batch_size, num_masked, replace=False
            )
            masked_segments = segments[masked_indices]

            # Mask one random sensor per masked sample
            mask_sensor = np.random.randint(0, self.num_sensors)
            gen_out = self.model(
                masked_segments, self.adj_matrix,
                mask_sensor=mask_sensor,
            )

            # Unmasked features for comparison
            with torch.no_grad():
                unmasked_out = self.model(masked_segments, self.adj_matrix)

            gen_loss = self.rec_loss_fn(
                unmasked_out["features"], gen_out["x_hat"]
            )

            # === Combined loss (Eq. 11) ===
            loss = (
                self.lambda_weight * (rec_loss + gen_loss)
                + (1 - self.lambda_weight) * con_loss
            )

            loss.backward()
            self.optimizer.step()

            total_rec_loss += rec_loss.item()
            total_con_loss += con_loss.item()
            total_gen_loss += gen_loss.item()
            total_loss += loss.item()
            num_batches += 1

        return {
            "loss": total_loss / max(num_batches, 1),
            "rec_loss": total_rec_loss / max(num_batches, 1),
            "con_loss": total_con_loss / max(num_batches, 1),
            "gen_loss": total_gen_loss / max(num_batches, 1),
        }

    def train(self, train_dataset, val_dataset=None):
        """
        Full training procedure.

        Args:
            train_dataset: VehicleDataset for training.
            val_dataset: Optional VehicleDataset for validation.

        Returns:
            Training history (list of dicts per epoch).
        """
        batch_size = self.config["training"]["batch_size"]
        if len(train_dataset) < batch_size:
            raise ValueError(
                f"Training dataset ({len(train_dataset)} samples) is smaller "
                f"than batch size ({batch_size}). Reduce batch_size or add "
                f"more data."
            )

        dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=True,
        )

        epochs = self.config["training"]["epochs"]
        log_interval = self.config["logging"]["log_interval"]
        ckpt_dir = self.config["logging"]["checkpoint_dir"]
        history = []

        best_loss = float("inf")

        for epoch in range(1, epochs + 1):
            metrics = self._train_epoch(dataloader)
            history.append(metrics)

            if self.scheduler is not None:
                self.scheduler.step()

            if epoch % log_interval == 0 or epoch == 1:
                print(
                    f"Epoch [{epoch}/{epochs}] "
                    f"Loss: {metrics['loss']:.4f} | "
                    f"Rec: {metrics['rec_loss']:.4f} | "
                    f"Con: {metrics['con_loss']:.4f} | "
                    f"Gen: {metrics['gen_loss']:.4f}"
                )

            # Save best checkpoint
            if metrics["loss"] < best_loss:
                best_loss = metrics["loss"]
                save_checkpoint(
                    self.model, self.optimizer, epoch, best_loss,
                    os.path.join(ckpt_dir, "best_model.pt"),
                )

        # Save final checkpoint
        save_checkpoint(
            self.model, self.optimizer, epochs, metrics["loss"],
            os.path.join(ckpt_dir, "final_model.pt"),
        )

        return history
