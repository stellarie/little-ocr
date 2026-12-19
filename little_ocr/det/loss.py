"""Loss functions for little-det text detector."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DetLoss(nn.Module):
    """Multi-task detection loss: OHEM+Dice for mask/kernel and masked cosine for orientation."""

    def __init__(
        self,
        neg_pos_ratio: float = 3.0,
        min_neg: int = 64,
        mask_weight: float = 1.0,
        kernel_weight: float = 1.0,
        orient_weight: float = 1.0,
        unit_reg_weight: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.neg_pos_ratio = float(neg_pos_ratio)
        self.min_neg = int(min_neg)
        self.mask_weight = float(mask_weight)
        self.kernel_weight = float(kernel_weight)
        self.orient_weight = float(orient_weight)
        self.unit_reg_weight = float(unit_reg_weight)
        self.eps = float(eps)

    def _ohem_bce_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """BCEWithLogits with per-sample hard-negative mining."""
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        batch_size = logits.shape[0]
        losses: list[torch.Tensor] = []

        for b in range(batch_size):
            bce_b = bce[b]
            pos_mask = target[b] > 0.15
            neg_mask = ~pos_mask

            n_pos = int(pos_mask.sum().item())
            n_neg_avail = int(neg_mask.sum().item())
            n_neg_keep = min(
                n_neg_avail,
                max(self.min_neg, int(round(self.neg_pos_ratio * n_pos))),
            )

            pos_loss = bce_b[pos_mask].sum() if n_pos > 0 else bce_b.sum() * 0.0
            if n_neg_keep > 0:
                neg_losses = bce_b[neg_mask]
                topk_neg, _ = torch.topk(neg_losses, k=n_neg_keep, largest=True, sorted=False)
                neg_loss = topk_neg.sum()
            else:
                neg_loss = bce_b.sum() * 0.0

            denom = float(max(1, n_pos + n_neg_keep))
            losses.append((pos_loss + neg_loss) / denom)

        return torch.stack(losses).mean()

    def _soft_dice_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Per-sample soft Dice loss."""
        probs = torch.sigmoid(logits).flatten(1)
        tgt = target.flatten(1)
        inter = (probs * tgt).sum(dim=1)
        denom = probs.sum(dim=1) + tgt.sum(dim=1)
        dice = (2.0 * inter + self.eps) / (denom + self.eps)
        return (1.0 - dice).mean()

    @staticmethod
    def _squeeze_hw(t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 4 and t.shape[1] == 1:
            return t[:, 0]
        return t

    def forward(
        self,
        pred: torch.Tensor,
        text_mask: torch.Tensor,
        line_kernel: torch.Tensor,
        cos_2theta: torch.Tensor,
        sin_2theta: torch.Tensor,
        orient_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total loss and per-head scalar metrics."""
        text_mask = self._squeeze_hw(text_mask).to(dtype=pred.dtype)
        line_kernel = self._squeeze_hw(line_kernel).to(dtype=pred.dtype)
        cos_2theta = self._squeeze_hw(cos_2theta).to(dtype=pred.dtype)
        sin_2theta = self._squeeze_hw(sin_2theta).to(dtype=pred.dtype)
        orient_mask = self._squeeze_hw(orient_mask).to(dtype=pred.dtype)

        mask_logits = pred[:, 0]
        kernel_logits = pred[:, 1]
        u = pred[:, 2]
        v = pred[:, 3]

        loss_mask = self._ohem_bce_loss(mask_logits, text_mask) + self._soft_dice_loss(
            mask_logits, text_mask
        )
        loss_kernel = self._ohem_bce_loss(kernel_logits, line_kernel) + self._soft_dice_loss(
            kernel_logits, line_kernel
        )

        norm_sq = u * u + v * v
        norm = torch.sqrt(norm_sq + self.eps)
        u_hat = u / norm
        v_hat = v / norm

        cos_loss = 1.0 - (u_hat * cos_2theta + v_hat * sin_2theta)
        unit_reg = self.unit_reg_weight * ((norm_sq - 1.0) ** 2)

        valid = (orient_mask > 0.5).to(dtype=pred.dtype)
        valid_count = valid.sum()
        if float(valid_count.item()) > 0.0:
            loss_orient = ((cos_loss + unit_reg) * valid).sum() / valid_count
        else:
            loss_orient = (u.sum() + v.sum()) * 0.0

        total_loss = (
            self.mask_weight * loss_mask
            + self.kernel_weight * loss_kernel
            + self.orient_weight * loss_orient
        )
        metrics = {
            "loss_mask": float(loss_mask.detach().item()),
            "loss_kernel": float(loss_kernel.detach().item()),
            "loss_orient": float(loss_orient.detach().item()),
        }
        return total_loss, metrics
