"""Ranking evaluation metrics (Recall@K, NDCG@K, HitRate@K) for HC-GCN."""

from __future__ import annotations

from typing import Any

import torch

from hcgcn.model import HCGCN


@torch.no_grad()
def evaluate_ranking(
    model: HCGCN,
    adj_sparse: torch.Tensor,
    train_items_by_user: dict[int, set[int]],
    test_items_by_user: dict[int, set[int]],
    k: int = 20,
    chunk_size: int = 4096,
    ckg_dict: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute mean ``Recall@K``, ``NDCG@K``, and ``HitRate@K`` over test users.

    Training interactions are masked out before selecting top-K items.
    """
    was_training = model.training
    model.eval()

    device = adj_sparse.device
    all_emb, _ = model(adj_sparse, ckg_dict=ckg_dict)
    user_emb, item_emb = torch.split(all_emb, [model.num_users, model.num_items])
    k_eff = min(k, model.num_items)

    discounts = 1.0 / torch.log2(torch.arange(2, k_eff + 2, device=device, dtype=torch.float32))
    idcg_table = torch.zeros(k_eff + 1, device=device, dtype=torch.float32)
    for count in range(1, k_eff + 1):
        idcg_table[count] = discounts[:count].sum()

    eval_users = [u for u, items in test_items_by_user.items() if items]
    if not eval_users:
        if was_training:
            model.train()
        return {"recall": 0.0, "ndcg": 0.0, "hit_rate": 0.0}

    total_recall = 0.0
    total_ndcg = 0.0
    total_hits = 0.0

    for start in range(0, len(eval_users), chunk_size):
        batch_users = eval_users[start : start + chunk_size]
        idx_t = torch.tensor(batch_users, dtype=torch.long, device=device)
        scores = torch.matmul(user_emb[idx_t], item_emb.t())

        mask_rows: list[int] = []
        mask_cols: list[int] = []
        for row_i, uid in enumerate(batch_users):
            seen = train_items_by_user.get(uid)
            if seen:
                mask_rows.extend([row_i] * len(seen))
                mask_cols.extend(seen)
        if mask_rows:
            scores[mask_rows, mask_cols] = float("-inf")

        _, topk_idx = torch.topk(scores, k=k_eff, dim=1)
        topk_cpu = topk_idx.cpu().tolist()

        for row_i, uid in enumerate(batch_users):
            gt = test_items_by_user[uid]
            preds = topk_cpu[row_i]
            hits_vec = [1.0 if item in gt else 0.0 for item in preds]
            n_hits = sum(hits_vec)
            total_recall += n_hits / len(gt)
            total_hits += 1.0 if n_hits > 0 else 0.0

            dcg = sum(h * float(discounts[pos].item()) for pos, h in enumerate(hits_vec) if h > 0.0)
            idcg = float(idcg_table[min(len(gt), k_eff)].item())
            total_ndcg += dcg / idcg if idcg > 0 else 0.0

    if was_training:
        model.train()

    n_users = float(len(eval_users))
    return {
        "recall": total_recall / n_users,
        "ndcg": total_ndcg / n_users,
        "hit_rate": total_hits / n_users,
    }
