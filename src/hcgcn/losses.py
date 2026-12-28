"""Loss functions for HC-GCN matching Section 4 of El Badaoui et al. (2026).

Equations referenced from MDPI AI 2026, 7(8), 276 (DOI: 10.3390/ai7080276):
    - Eq. (8)-(10): Degree-attenuated dual-view InfoNCE contrastive loss.
    - Eq. (11)-(13): Huber Covariance Whitening regularization.
    - Eq. (14): Temperature-scaled Softplus BPR ranking loss.
    - Eq. (15): Sigmoidal warmup schedule for covariance regularization.
    - Eq. (16): L2 regularization on initial raw embeddings.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def sigmoid_warmup(step: int | float, warmup_steps: float = 1500.0) -> float:
    """Compute the sigmoidal warmup weight ``w(t)`` from Eq. (15).

    .. math::
        w(t) = \\frac{1}{1 + \\exp\\bigl(-10 \\cdot (t / T_w - 0.5)\\bigr)}

    Returns ``1.0`` when ``warmup_steps <= 0`` or ``step > warmup_steps``.
    """
    if warmup_steps <= 0 or step > warmup_steps:
        return 1.0
    return 1.0 / (1.0 + math.exp(-10.0 * (step / warmup_steps - 0.5)))


def huber_covariance_whitening(z: torch.Tensor, delta: float = 1e-3) -> torch.Tensor:
    """Compute the Huber Covariance Whitening penalty ``L_cov(Z)`` (Eqs. 11-13).

    Row-normalizes ``z``, centers across the batch dimension, scales by
    ``1 / sqrt(max(N - 1, 1))`` for FP16 stability, forms the ``d x d`` empirical
    covariance matrix, and sums the Huber loss over all off-diagonal entries:

    .. math::
        H_\\delta(x) = \\begin{cases}
            \\frac{1}{2} x^2 / \\delta & |x| \\le \\delta \\\\
            |x| - \\frac{1}{2} \\delta & |x| > \\delta
        \\end{cases}
    """
    if z.ndim != 2:
        raise ValueError(f"Expected 2-D embedding batch [N, d], got shape {tuple(z.shape)}.")
    if delta <= 0:
        raise ValueError(f"Huber threshold delta must be positive, got {delta}.")

    batch_size, dim = z.shape
    z_norm = F.normalize(z, p=2, dim=1)
    z_centered = z_norm - z_norm.mean(dim=0, keepdim=True)
    scale = 1.0 / math.sqrt(max(batch_size - 1, 1))
    z_scaled = z_centered * scale
    cov = torch.mm(z_scaled.t(), z_scaled)

    off_diag_mask = ~torch.eye(dim, dtype=torch.bool, device=z.device)
    off_diag = cov[off_diag_mask]
    return F.smooth_l1_loss(off_diag, torch.zeros_like(off_diag), beta=delta, reduction="sum")


def softplus_bpr_loss(
    u_emb: torch.Tensor,
    pos_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    temperature: float | None = 0.15,
) -> torch.Tensor:
    """Compute Softplus BPR ranking loss (Eq. 14).

    When ``temperature`` is provided, logits are scaled by ``1 / temperature`` per Eq. (14).
    Pass ``temperature=None`` for unscaled Softplus BPR (Colab notebook parity).
    """
    pos_scores = (u_emb * pos_emb).sum(dim=1)
    neg_scores = (u_emb * neg_emb).sum(dim=1)
    diff = neg_scores - pos_scores
    if temperature is not None:
        if temperature <= 0:
            raise ValueError(f"BPR temperature must be positive, got {temperature}.")
        diff = diff / temperature
    return F.softplus(diff).mean()


def degree_attenuated_infonce(
    u_emb: torch.Tensor,
    pos_emb: torch.Tensor,
    u_2hop: torch.Tensor,
    i_2hop: torch.Tensor,
    log_user_deg: torch.Tensor,
    log_item_deg: torch.Tensor,
    tau: float = 0.15,
    gamma: float = 1.5,
    alpha_gravity: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute symmetric degree-attenuated InfoNCE losses ``(L_cl^u, L_cl^i)`` (Eqs. 8-9).

    The 2-hop semantic anchor vectors are detached and attenuated by both the
    temperature multiplier ``gamma`` and popularity gravity ``alpha_gravity * log(d + 1)``.
    """
    if tau <= 0 or gamma <= 0:
        raise ValueError("tau and gamma must be strictly positive.")

    u_n = F.normalize(u_emb, p=2, dim=1)
    p_n = F.normalize(pos_emb, p=2, dim=1)

    # User-side view (Eqs. 8-9)
    pos_logits_u = (u_n * p_n).sum(dim=1, keepdim=True) / tau
    sem_anchor_i = F.normalize(i_2hop, p=2, dim=1).detach()
    sem_logits_u = (u_n * sem_anchor_i).sum(dim=1, keepdim=True) / (tau * gamma)
    sem_logits_u = sem_logits_u - (alpha_gravity * log_item_deg).unsqueeze(1)
    ttl_logits_u = torch.matmul(u_n, p_n.t()) / tau

    log_ttl_u = torch.logsumexp(torch.cat([ttl_logits_u, sem_logits_u], dim=1), dim=1)
    log_pos_u = torch.logsumexp(torch.cat([pos_logits_u, sem_logits_u], dim=1), dim=1)
    loss_cl_u = (log_ttl_u - log_pos_u).mean()

    # Symmetric item-side view (Eq. 10)
    pos_logits_i = (p_n * u_n).sum(dim=1, keepdim=True) / tau
    sem_anchor_u = F.normalize(u_2hop, p=2, dim=1).detach()
    sem_logits_i = (p_n * sem_anchor_u).sum(dim=1, keepdim=True) / (tau * gamma)
    sem_logits_i = sem_logits_i - (alpha_gravity * log_user_deg).unsqueeze(1)
    ttl_logits_i = torch.matmul(p_n, u_n.t()) / tau

    log_ttl_i = torch.logsumexp(torch.cat([ttl_logits_i, sem_logits_i], dim=1), dim=1)
    log_pos_i = torch.logsumexp(torch.cat([pos_logits_i, sem_logits_i], dim=1), dim=1)
    loss_cl_i = (log_ttl_i - log_pos_i).mean()

    return loss_cl_u, loss_cl_i


def embedding_l2_reg(
    u0: torch.Tensor,
    p0: torch.Tensor,
    n0: torch.Tensor,
) -> torch.Tensor:
    """Compute batch-normalized L2 regularization ``L_reg`` on raw embeddings (Eq. 16)."""
    batch_size = max(u0.size(0), 1)
    return 0.5 * (u0.pow(2).sum() + p0.pow(2).sum() + n0.pow(2).sum()) / batch_size
