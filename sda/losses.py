"""Pairwise matching and Semantic Difference Alignment losses."""

import torch
from torch import Tensor
from torch.nn import functional as F


def sigmoid_matching_loss(v0: Tensor, v1: Tensor, t0: Tensor, t1: Tensor,
                          alpha: Tensor, beta: Tensor) -> Tensor:
    """L_pair over N = 2B image-text pairs (paper Eq. 7)."""
    v = torch.cat((v0, v1), dim=0)
    t = torch.cat((t0, t1), dim=0)
    N = v.shape[0]
    s = alpha * (v @ t.T) + beta
    y = 2 * torch.eye(N, device=v.device, dtype=s.dtype) - 1
    return -F.logsigmoid(y * s).mean()


def clip_matching_loss(v0: Tensor, v1: Tensor, t0: Tensor, t1: Tensor,
                       alpha: Tensor) -> Tensor:
    """Optional symmetric InfoNCE matching for CLIP backbones."""
    v = torch.cat((v0, v1), dim=0)
    t = torch.cat((t0, t1), dim=0)
    s = alpha * (v @ t.T)
    y = torch.arange(v.shape[0], device=v.device)
    return 0.5 * (F.cross_entropy(s, y) + F.cross_entropy(s.T, y))


def difference_alignment_loss(v0: Tensor, v1: Tensor, t0: Tensor, t1: Tensor,
                              m: float = 0.2) -> tuple[Tensor, Tensor]:
    """L_dir and L_margin, averaged as in paper Eqs. 3–4."""
    B = v0.shape[0]
    if B == 0:
        raise ValueError("SDA loss requires at least one variant group.")
    delta_v = F.normalize(v1 - v0, dim=-1)
    delta_t = F.normalize(t1 - t0, dim=-1)
    D = delta_v @ delta_t.T
    D_ii = D.diagonal()
    L_dir = (1 - D_ii).mean()
    if B == 1:
        return L_dir, D.new_zeros(())
    violations = m - D_ii.unsqueeze(1) + D
    diagonal = torch.eye(B, device=D.device, dtype=torch.bool)
    L_margin = F.relu(violations.masked_fill(diagonal, 0)).sum() / (B * (B - 1))
    return L_dir, L_margin


def total_loss(v0: Tensor, v1: Tensor, t0: Tensor, t1: Tensor,
               alpha: Tensor, beta: Tensor, lambda_dir: float = 1.0,
               lambda_margin: float = 0.5, m: float = 0.2,
               loss_type: str = "siglip") -> tuple[Tensor, dict]:
    """L = L_pair + L_SDA for normalized encoder embeddings."""
    if loss_type == "siglip":
        L_pair = sigmoid_matching_loss(v0, v1, t0, t1, alpha, beta)
    elif loss_type == "clip":
        L_pair = clip_matching_loss(v0, v1, t0, t1, alpha)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")
    L_dir, L_margin = difference_alignment_loss(v0, v1, t0, t1, m)
    L_SDA = lambda_dir * L_dir + lambda_margin * L_margin
    L = L_pair + L_SDA
    metrics = {
        "loss_type": loss_type,
        "loss": L.item(),
        "L_pair": L_pair.item(),
        "L_dir": L_dir.item(),
        "L_margin": L_margin.item(),
        "L_SDA": L_SDA.item(),
    }
    return L, metrics
