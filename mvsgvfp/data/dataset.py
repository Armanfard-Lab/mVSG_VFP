"""
PyTorch Dataset and Block-aware sampler for mVSG-VFP.

The dataset handles the temporal contrastive sampling described in
Section 3.4: for each segment x_i with Block ID b_i, we sample
another segment x_bar_i from the same Block.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from collections import defaultdict


class VehicleDataset(Dataset):
    """
    Dataset for vehicle sensor segments with Block-aware positive pairing.

    For each segment, provides:
    - The segment itself
    - A positive partner (another segment from the same Block)
    - The Block ID
    - The label (for evaluation only; not used during training)
    """

    def __init__(self, segments, block_ids, labels=None):
        """
        Args:
            segments: np.ndarray of shape (N, L, K) — preprocessed segments.
            block_ids: np.ndarray of shape (N,) — Block ID for each segment.
            labels: np.ndarray of shape (N,) — optional anomaly labels.
        """
        self.segments = torch.FloatTensor(segments)
        self.block_ids = torch.LongTensor(block_ids)
        self.labels = (
            torch.FloatTensor(labels) if labels is not None
            else torch.zeros(len(segments))
        )

        # Build block-to-indices mapping for positive sampling
        self.block_to_indices = defaultdict(list)
        for idx, bid in enumerate(block_ids):
            self.block_to_indices[int(bid)].append(idx)

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        segment = self.segments[idx]
        block_id = self.block_ids[idx]
        label = self.labels[idx]

        # Sample a positive partner from the same Block
        same_block_indices = self.block_to_indices[int(block_id)]
        candidates = [i for i in same_block_indices if i != idx]
        if len(candidates) > 0:
            partner_idx = candidates[
                np.random.randint(len(candidates))
            ]
        else:
            # Fallback: use self if only one segment in Block
            partner_idx = idx

        partner_segment = self.segments[partner_idx]
        partner_block_id = self.block_ids[partner_idx]

        return {
            "segment": segment,
            "partner_segment": partner_segment,
            "block_id": block_id,
            "partner_block_id": partner_block_id,
            "label": label,
        }


class BlockAwareSampler(Sampler):
    """
    Weighted random sampler that handles class imbalance.

    Oversamples the minority class (anomalous segments) during training
    to ensure balanced batches, as done in the old codebase.
    """

    def __init__(self, labels, replacement=True):
        """
        Args:
            labels: np.ndarray or torch.Tensor of segment labels.
            replacement: Whether to sample with replacement.
        """
        super().__init__()
        if isinstance(labels, torch.Tensor):
            labels = labels.numpy()
        labels = labels.astype(int)

        unique, counts = np.unique(labels, return_counts=True)
        total = counts.sum()
        class_weights = {cls: total / cnt for cls, cnt in zip(unique, counts)}
        self.weights = torch.DoubleTensor(
            [class_weights[int(l)] for l in labels]
        )
        self.num_samples = len(labels)
        self.replacement = replacement

    def __iter__(self):
        return iter(torch.multinomial(
            self.weights, self.num_samples, replacement=self.replacement,
        ).tolist())

    def __len__(self):
        return self.num_samples
