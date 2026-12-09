#!/usr/bin/python3
# coding: utf-8
"""
Stable Coupling-suppressed Boundary Mining Loss (Stable-CBML)

This file is designed to replace the original edgeSCE_loss directly.
The default behavior keeps the original edge-weighted BCE + hard mining as the main loss,
and only adds a weak directional gap suppression term for clustered infrared small targets.

Usage in training code:
    from loss.cbml_stable_loss import edgeSCE_loss
    loss = edgeSCE_loss(pred, target, edge)

Input:
    pred   : logits before sigmoid, shape [B, 1, H, W]
    target : binary mask, shape [B, 1, H, W] or [B, H, W]
    edge   : edge map, shape [B, 1, H, W] or [B, H, W]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CBMLoss(nn.Module):
    """
    Stable-CBML for clustered infrared small target detection.

    Difference from the previous CBGML version:
        1. The original edge-weighted BCE + top-50% hard mining is preserved as the main term.
        2. The large-kernel morphological closing gap map is removed.
           It can over-generate gap regions for sparse dot-like masks and suppress true target responses.
        3. A weak directional gap map is used instead.
           A background pixel is regarded as a coupling-prone gap only when target pixels exist
           on two opposite directions within a small radius.
        4. The gap term uses a margin penalty, which only suppresses high foreground probability
           in gap regions and avoids over-penalizing uncertain boundary pixels.
        5. Dice loss is removed by default because extremely sparse infrared targets may make it unstable.

    Args:
        edge_weight: weight for edge pixels. The original loss uses 4.0.
        hard_ratio: hard mining ratio. The original loss uses 0.5.
        gap_radius: search radius for directional inter-target gap mining.
        gap_weight: additional BCE weight for directional gap pixels. Keep it small.
        gap_loss_weight: weight of the margin-based gap suppression term. Keep it small.
        gap_margin: only probabilities larger than this value are penalized in gap regions.
        use_directional_gap: whether to enable the proposed weak coupling suppression.
        per_image_mining: False keeps the original global-batch median mining behavior.
        eps: numerical stability term.
    """

    def __init__(
        self,
        edge_weight=4.0,
        hard_ratio=0.5,
        gap_radius=4,
        gap_weight=0.5,
        gap_loss_weight=0.05,
        gap_margin=0.35,
        use_directional_gap=True,
        per_image_mining=False,
        eps=1e-6,
    ):
        super().__init__()
        if not (0.0 < hard_ratio <= 1.0):
            raise ValueError("hard_ratio should be in (0, 1].")
        if gap_radius < 1:
            raise ValueError("gap_radius should be >= 1.")

        self.edge_weight = float(edge_weight)
        self.hard_ratio = float(hard_ratio)
        self.gap_radius = int(gap_radius)
        self.gap_weight = float(gap_weight)
        self.gap_loss_weight = float(gap_loss_weight)
        self.gap_margin = float(gap_margin)
        self.use_directional_gap = bool(use_directional_gap)
        self.per_image_mining = bool(per_image_mining)
        self.eps = float(eps)

    @staticmethod
    def _to_4d(x):
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 3:
            x = x.unsqueeze(1)
        return x

    def _prepare_target(self, target, ref_size):
        target = self._to_4d(target).float()
        if target.shape[-2:] != ref_size:
            target = F.interpolate(target, size=ref_size, mode="nearest")
        if target.numel() > 0 and target.max() > 1:
            target = target / target.max().clamp_min(self.eps)
        return (target > 0.5).float()

    def _prepare_edge_weight(self, edge, target, ref_size):
        """Build the same 1/edge_weight map as the original loss."""
        if edge is None:
            # Fallback: generate a narrow boundary band from target.
            dilated = F.max_pool2d(target, kernel_size=3, stride=1, padding=1)
            eroded = 1.0 - F.max_pool2d(1.0 - target, kernel_size=3, stride=1, padding=1)
            edge = (dilated - eroded).clamp(0, 1)
        else:
            edge = self._to_4d(edge).float()
            if edge.shape[-2:] != ref_size:
                edge = F.interpolate(edge, size=ref_size, mode="nearest")
            if edge.numel() > 0 and edge.max() > 1:
                edge = edge / edge.max().clamp_min(self.eps)

        edge_weight_map = torch.ones_like(target)
        edge_weight_map = torch.where(edge > 0, edge_weight_map.new_full((), self.edge_weight), edge_weight_map)
        return edge_weight_map

    @staticmethod
    def _shift_left_context(x, d):
        # output[:, :, :, j] = x[:, :, :, j-d], if valid
        return F.pad(x[:, :, :, :-d], (d, 0, 0, 0))

    @staticmethod
    def _shift_right_context(x, d):
        # output[:, :, :, j] = x[:, :, :, j+d], if valid
        return F.pad(x[:, :, :, d:], (0, d, 0, 0))

    @staticmethod
    def _shift_up_context(x, d):
        # output[:, :, i, :] = x[:, :, i-d, :], if valid
        return F.pad(x[:, :, :-d, :], (0, 0, d, 0))

    @staticmethod
    def _shift_down_context(x, d):
        # output[:, :, i, :] = x[:, :, i+d, :], if valid
        return F.pad(x[:, :, d:, :], (0, 0, 0, d))

    def _directional_gap_map(self, target):
        """
        Generate a conservative inter-target gap map.

        A background pixel is selected only when positive target pixels are found on
        two opposite directions within gap_radius. This is safer than morphological closing
        for sparse dot-like masks.
        """
        left = torch.zeros_like(target)
        right = torch.zeros_like(target)
        up = torch.zeros_like(target)
        down = torch.zeros_like(target)

        for d in range(1, self.gap_radius + 1):
            left = torch.maximum(left, self._shift_left_context(target, d))
            right = torch.maximum(right, self._shift_right_context(target, d))
            up = torch.maximum(up, self._shift_up_context(target, d))
            down = torch.maximum(down, self._shift_down_context(target, d))

        horizontal_gap = left * right
        vertical_gap = up * down
        gap = ((horizontal_gap + vertical_gap) > 0).float()
        gap = gap * (1.0 - target)
        return gap.detach()

    def _hard_mining(self, loss_map):
        if self.per_image_mining:
            b = loss_map.shape[0]
            loss_flat = loss_map.reshape(b, -1)
            k = max(1, int(self.hard_ratio * loss_flat.shape[1]))
            hard_loss, _ = torch.topk(loss_flat, k=k, dim=1, largest=True, sorted=False)
            return hard_loss.mean()

        # Keep the same global-batch mining behavior as the original implementation.
        loss_flat = loss_map.contiguous().view(-1)
        sorted_loss, _ = loss_flat.sort()
        idx = min(int(self.hard_ratio * loss_flat.numel()), loss_flat.numel() - 1)
        threshold = sorted_loss[idx]
        return loss_flat[loss_flat >= threshold].mean()

    def forward(self, pred, target, edge=None, return_maps=False):
        pred = self._to_4d(pred).float()
        ref_size = pred.shape[-2:]
        target = self._prepare_target(target, ref_size)

        edge_weight_map = self._prepare_edge_weight(edge, target, ref_size)

        # Main term: original edge-weighted BCE.
        bce_map = F.binary_cross_entropy_with_logits(pred, target, reduction="none")

        if self.use_directional_gap and self.gap_weight > 0:
            gap_map = self._directional_gap_map(target)
        else:
            gap_map = torch.zeros_like(target)

        # Keep gap weighting weak to avoid shrinking tiny targets.
        weight_map = edge_weight_map + self.gap_weight * gap_map
        weighted_bce = bce_map * weight_map
        loss_main = self._hard_mining(weighted_bce)

        # Weak margin-based gap suppression: only high foreground probability in gap is punished.
        if self.use_directional_gap and self.gap_loss_weight > 0:
            prob = torch.sigmoid(pred)
            gap_penalty = gap_map * F.relu(prob - self.gap_margin).pow(2)
            gap_den = gap_map.sum().clamp_min(1.0)
            loss_gap = gap_penalty.sum() / gap_den
        else:
            loss_gap = pred.new_tensor(0.0)

        loss = loss_main + self.gap_loss_weight * loss_gap

        if return_maps:
            return loss, {
                "loss_main": loss_main.detach(),
                "loss_gap": loss_gap.detach(),
                "gap_map": gap_map.detach(),
                "edge_weight_map": edge_weight_map.detach(),
                "weight_map": weight_map.detach(),
            }
        return loss


# Recommended default for direct replacement.
_default_loss = CBMLoss(
    edge_weight=4.0,
    hard_ratio=0.5,
    gap_radius=4,
    gap_weight=0.5,
    gap_loss_weight=0.05,
    gap_margin=0.35,
    use_directional_gap=True,
    per_image_mining=False,
)


def edgeSCE_loss(pred, target, edge=None):
    """
    Backward-compatible API.
    Directly replace the original edgeSCE_loss with this function.
    """
    return _default_loss.to(pred.device)(pred, target, edge)


if __name__ == "__main__":
    pred = torch.randn(2, 1, 256, 256)
    target = torch.zeros(2, 1, 256, 256)
    target[:, :, 80:83, 80:83] = 1
    target[:, :, 80:83, 88:91] = 1
    edge = target.clone()

    criterion = CBMLoss()
    loss, maps = criterion(pred, target, edge, return_maps=True)
    print("loss:", float(loss))
    print("gap pixels:", int(maps["gap_map"].sum()))
