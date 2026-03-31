"""
Supervised Contrastive Loss (SupCON) for temporal contrastive learning.

Implements the SupCON loss from Khosla et al. (2020), adapted for
the temporal contrastive task in Section 3.4 of the paper:

    L_con = Σ_{i∈I} (-1/|P(i)|) Σ_{p∈P(i)} log(exp(z_i·z_p/τ) / Σ_{a∈A(i)} exp(z_i·z_a/τ))

where P(i) is the set of segments sharing the same Block ID as sample i.
"""

import torch
import torch.nn as nn


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss.

    Pulls together representations of segments from the same Block while
    pushing apart representations from different Blocks.
    """

    def __init__(self, temperature=0.07):
        """
        Args:
            temperature: τ — controls the strength of repulsion/attraction.
        """
        super().__init__()
        self.temperature = temperature

    def forward(self, features, block_ids):
        """
        Compute the SupCON loss.

        Args:
            features: L2-normalized representation vectors of shape
                      (2N, proj_dim) — the augmented batch where the
                      first N are the original samples and the next N
                      are their same-Block partners.
            block_ids: Block IDs of shape (2N,) indicating which Block
                       each sample belongs to.

        Returns:
            Scalar loss value.
        """
        device = features.device
        batch_size = features.shape[0]

        # Build positive mask: P(i) = {j : block_id[j] == block_id[i], j ≠ i}
        block_ids = block_ids.contiguous().view(-1, 1)
        mask = torch.eq(block_ids, block_ids.T).float().to(device)

        # Compute similarity logits: z_i · z_a / τ
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature,
        )

        # Numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # Mask out self-contrast (diagonal)
        logits_mask = torch.ones_like(mask) - torch.eye(
            batch_size, device=device
        )
        mask = mask * logits_mask

        # Compute log-softmax over negatives + positives
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)

        # Mean log-likelihood over positives
        # Guard against cases with no positives
        mask_sum = mask.sum(1)
        mask_sum = torch.clamp(mask_sum, min=1.0)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_sum

        # Loss
        loss = -mean_log_prob_pos.mean()
        return loss
