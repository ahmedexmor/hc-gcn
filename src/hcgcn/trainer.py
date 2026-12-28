"""Deterministic seeded training and evaluation loop for HC-GCN."""

from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np
import torch

from hcgcn.config import HCGCNConfig
from hcgcn.data import BipartiteDataset
from hcgcn.graph_utils import build_bipartite_adjacency
from hcgcn.metrics import evaluate_ranking
from hcgcn.model import HCGCN


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve ``"auto"`` to CUDA if available, otherwise CPU."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def negative_sampling(
    users: np.ndarray,
    num_items: int,
    train_items_by_user: dict[int, set[int]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample one unobserved negative item per user interaction."""
    neg = rng.integers(0, num_items, size=users.shape[0], dtype=np.int64)
    for idx, uid in enumerate(users.tolist()):
        seen = train_items_by_user.get(uid)
        if not seen or len(seen) >= num_items:
            continue
        candidate = int(neg[idx])
        while candidate in seen:
            candidate = int(rng.integers(0, num_items))
        neg[idx] = candidate
    return neg


def train_hcgcn(
    dataset: BipartiteDataset,
    config: HCGCNConfig,
) -> tuple[HCGCN, dict[str, Any]]:
    """Train HC-GCN on ``dataset`` according to ``config`` and return best model + history."""
    config.validate()
    set_seed(config.training.seed)
    rng = np.random.default_rng(config.training.seed)
    device = resolve_device(config.training.device)

    adj_sparse = build_bipartite_adjacency(
        dataset.train_u,
        dataset.train_i,
        dataset.num_users,
        dataset.num_items,
        norm=config.model.adj_norm,
        device=device,
    )
    ckg_dict = dataset.build_ckg_dict(device=device, seed=config.training.seed)

    model = HCGCN(
        num_users=dataset.num_users,
        num_items=dataset.num_items,
        embedding_dim=config.model.embedding_dim,
        num_layers=config.model.num_layers,
        num_entities=dataset.num_entities,
        num_relations=dataset.num_relations,
        fusion_mode=config.model.fusion_mode,
        tau=config.loss.tau,
        bpr_temperature=config.loss.bpr_temperature,
        gamma=config.loss.gamma,
        alpha_gravity=config.loss.alpha_gravity,
        lambda_cl=config.loss.lambda_cl,
        lambda_cov=config.loss.lambda_cov,
        delta=config.loss.delta,
        warmup_steps=config.loss.warmup_steps,
        user_degrees=dataset.user_degrees(device=device),
        item_degrees=dataset.item_degrees(device=device),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.lr)
    train_u = dataset.train_u
    train_i = dataset.train_i
    num_train = train_u.shape[0]
    batch_size = min(config.training.batch_size, num_train)

    best_recall = -1.0
    best_metrics = {"recall": 0.0, "ndcg": 0.0, "hit_rate": 0.0}
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, config.training.epochs + 1):
        model.train()
        perm = rng.permutation(num_train)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, num_train, batch_size):
            batch_idx = perm[start : start + batch_size]
            bu_np = train_u[batch_idx]
            bp_np = train_i[batch_idx]
            bn_np = negative_sampling(
                bu_np, dataset.num_items, dataset.train_items_by_user, rng
            )

            bu = torch.from_numpy(bu_np).long().to(device)
            bp = torch.from_numpy(bp_np).long().to(device)
            bn = torch.from_numpy(bn_np).long().to(device)

            optimizer.zero_grad()
            loss, _ = model.compute_loss(
                bu,
                bp,
                bn,
                adj_sparse=adj_sparse,
                reg_lambda=config.loss.lambda_reg,
                ckg_dict=ckg_dict,
            )
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.detach().item())
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        if epoch % config.training.eval_every == 0 or epoch == config.training.epochs:
            metrics = evaluate_ranking(
                model,
                adj_sparse=adj_sparse,
                train_items_by_user=dataset.train_items_by_user,
                test_items_by_user=dataset.test_items_by_user,
                k=config.training.top_k,
                chunk_size=config.training.eval_chunk_size,
                ckg_dict=ckg_dict,
            )
            record = {"epoch": float(epoch), "loss": avg_loss, **metrics}
            history.append(record)

            if metrics["recall"] > best_recall:
                best_recall = metrics["recall"]
                best_metrics = metrics
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if config.training.patience > 0 and no_improve >= config.training.patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    summary = {
        "best": best_metrics,
        "history": history,
        "device": str(device),
        "num_users": dataset.num_users,
        "num_items": dataset.num_items,
    }
    return model, summary
