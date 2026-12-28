"""Dataset loading, k-core filtering, and synthetic graph generator for HC-GCN."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hcgcn.graph_utils import build_relation_adjacencies, build_row_normalized_ckg_adjacency


@dataclass
class BipartiteDataset:
    """Container for train/test collaborative filtering interactions and optional CKG."""

    train_u: np.ndarray
    train_i: np.ndarray
    test_u: np.ndarray
    test_i: np.ndarray
    num_users: int
    num_items: int
    num_entities: int
    num_relations: int
    train_items_by_user: dict[int, set[int]]
    test_items_by_user: dict[int, set[int]]
    ckg_edges: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def user_degrees(self, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.from_numpy(np.bincount(self.train_u, minlength=self.num_users)).float().to(
            device
        )

    def item_degrees(self, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.from_numpy(np.bincount(self.train_i, minlength=self.num_items)).float().to(
            device
        )

    def build_ckg_dict(
        self,
        device: torch.device | str = "cpu",
        seed: int = 2026,
    ) -> dict[str, Any]:
        """Build sparse CKG structures on ``device`` for dual-view propagation.

        When ``ckg_edges`` is supplied with ``num_entities > num_items``, returns an expanded
        row-normalized ``adj_ckg`` matching :class:`hcgcn.model.HCGCN`'s entity-embedding branch.
        When ``num_entities == num_items``, builds the parity multi-relation ``relation_adjs``
        view (``rel_ui = 0`` and seeded random ``{1, ..., num_relations - 1}`` on item->user
        edges, matching the reference notebook).
        """
        dev = torch.device(device)
        if self.ckg_edges is not None:
            if self.num_entities <= self.num_items:
                raise ValueError(
                    "External ckg_edges require num_entities > num_items to match HCGCN's "
                    "expanded-entity branch."
                )
            h, r, t = self.ckg_edges
            src = np.concatenate(
                [
                    self.train_u,
                    self.train_i + self.num_users,
                    h + self.num_users,
                    t + self.num_users,
                ]
            )
            dst = np.concatenate(
                [
                    self.train_i + self.num_users,
                    self.train_u,
                    t + self.num_users,
                    h + self.num_users,
                ]
            )
            num_total = self.num_users + self.num_entities
            adj_ckg = build_row_normalized_ckg_adjacency(src, dst, num_total, device=dev)
            return {
                "adj_ckg": adj_ckg,
                "num_entities": self.num_entities,
                "num_relations": int(r.max()) + 2 if r.size > 0 else self.num_relations,
            }

        # Parity multi-relation view (Yelp2018 / MovieLens-1M notebook parity)
        rng = np.random.default_rng(seed)
        num_dir_edges = self.train_u.shape[0]
        rel_ui = np.zeros(num_dir_edges, dtype=np.int64)
        rel_iu = rng.integers(1, max(self.num_relations, 2), size=num_dir_edges, dtype=np.int64)
        rels = np.concatenate([rel_ui, rel_iu])
        relation_adjs = build_relation_adjacencies(
            self.train_u,
            self.train_i,
            self.num_users,
            self.num_items,
            relations=rels,
            num_relations=self.num_relations,
            device=dev,
        )
        return {
            "relation_adjs": relation_adjs,
            "num_entities": self.num_items,
            "num_relations": self.num_relations,
        }


def _read_interaction_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read whitespace/tab-separated edge list or adjacency list file."""
    users: list[int] = []
    items: list[int] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            parts = [int(tok) for tok in stripped.split()]
            if len(parts) < 2:
                continue
            uid = parts[0]
            for iid in parts[1:]:
                users.append(uid)
                items.append(iid)
    return np.asarray(users, dtype=np.int64), np.asarray(items, dtype=np.int64)


def _group_by_user(users: np.ndarray, items: np.ndarray, num_users: int) -> dict[int, set[int]]:
    grouped: dict[int, set[int]] = {u: set() for u in range(num_users)}
    for u, i in zip(users.tolist(), items.tolist()):
        grouped[u].add(i)
    return grouped


def apply_recursive_kcore_filter(
    train_u: np.ndarray,
    train_i: np.ndarray,
    test_u: np.ndarray,
    test_i: np.ndarray,
    k: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Recursively prune users/items with fewer than ``k`` training interactions."""
    if k <= 0:
        num_users = int(max(train_u.max(initial=-1), test_u.max(initial=-1))) + 1
        num_items = int(max(train_i.max(initial=-1), test_i.max(initial=-1))) + 1
        return train_u, train_i, test_u, test_i, num_users, num_items

    tu, ti = train_u.copy(), train_i.copy()
    while tu.size > 0:
        u_vals, u_counts = np.unique(tu, return_counts=True)
        i_vals, i_counts = np.unique(ti, return_counts=True)
        valid_u = u_vals[u_counts >= k]
        valid_i = i_vals[i_counts >= k]
        if valid_u.size == u_vals.size and valid_i.size == i_vals.size:
            break
        mask = np.isin(tu, valid_u) & np.isin(ti, valid_i)
        tu, ti = tu[mask], ti[mask]

    if tu.size == 0:
        raise ValueError(f"No interactions survived {k}-core filtering.")

    unique_u = np.unique(tu)
    unique_i = np.unique(ti)
    u_map = {int(old): idx for idx, old in enumerate(unique_u.tolist())}
    i_map = {int(old): idx for idx, old in enumerate(unique_i.tolist())}

    test_mask = np.isin(test_u, unique_u) & np.isin(test_i, unique_i)
    tu_clean = np.fromiter((u_map[int(u)] for u in tu), dtype=np.int64, count=tu.size)
    ti_clean = np.fromiter((i_map[int(i)] for i in ti), dtype=np.int64, count=ti.size)
    vu_clean = np.fromiter(
        (u_map[int(u)] for u in test_u[test_mask]), dtype=np.int64, count=int(test_mask.sum())
    )
    vi_clean = np.fromiter(
        (i_map[int(i)] for i in test_i[test_mask]), dtype=np.int64, count=int(test_mask.sum())
    )
    return tu_clean, ti_clean, vu_clean, vi_clean, int(unique_u.size), int(unique_i.size)


def load_edge_list_dataset(
    dataset_dir: str | Path,
    k_core: int = 10,
    has_ckg: bool = False,
    num_relations: int = 4,
) -> BipartiteDataset:
    """Load a dataset from ``train.txt``, ``test.txt``, and optional ``kg_final.txt``."""
    root = Path(dataset_dir)
    train_u, train_i = _read_interaction_file(root / "train.txt")
    test_u, test_i = _read_interaction_file(root / "test.txt")

    if not has_ckg and k_core > 0:
        train_u, train_i, test_u, test_i, num_users, num_items = apply_recursive_kcore_filter(
            train_u, train_i, test_u, test_i, k=k_core
        )
    else:
        num_users = int(max(train_u.max(), test_u.max())) + 1
        num_items = int(max(train_i.max(), test_i.max())) + 1

    ckg_edges: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    num_entities = num_items
    resolved_relations = num_relations

    if has_ckg:
        kg_path = root / "kg_final.txt"
        if not kg_path.exists():
            raise FileNotFoundError(f"Expected CKG triples at {kg_path}")
        triples = np.loadtxt(kg_path, dtype=np.int64)
        if triples.ndim == 1:
            triples = triples.reshape(1, -1)
        h, r, t = triples[:, 0], triples[:, 1], triples[:, 2]
        ckg_edges = (h, r, t)
        num_entities = int(max(num_items, h.max() + 1, t.max() + 1))
        resolved_relations = int(r.max()) + 2

    return BipartiteDataset(
        train_u=train_u,
        train_i=train_i,
        test_u=test_u,
        test_i=test_i,
        num_users=num_users,
        num_items=num_items,
        num_entities=num_entities,
        num_relations=resolved_relations,
        train_items_by_user=_group_by_user(train_u, train_i, num_users),
        test_items_by_user=_group_by_user(test_u, test_i, num_users),
        ckg_edges=ckg_edges,
    )


def make_synthetic_dataset(
    num_users: int = 80,
    num_items: int = 60,
    num_extra_entities: int = 0,
    num_relations: int = 4,
    num_clusters: int = 4,
    interactions_per_user: int = 12,
    seed: int = 2026,
) -> BipartiteDataset:
    """Create a deterministic community-structured synthetic bipartite graph for smoke tests."""
    rng = np.random.default_rng(seed)
    train_u_list: list[int] = []
    train_i_list: list[int] = []
    test_u_list: list[int] = []
    test_i_list: list[int] = []

    items_per_cluster = max(num_items // num_clusters, 1)
    for u in range(num_users):
        cluster = u % num_clusters
        lo = cluster * items_per_cluster
        hi = min(lo + items_per_cluster, num_items) if cluster < num_clusters - 1 else num_items
        in_cluster = np.arange(lo, hi)
        n_pick = min(interactions_per_user, max(num_items - 1, 1))
        n_in = min(max(n_pick * 3 // 4, 2), in_cluster.size)
        chosen = rng.choice(in_cluster, size=n_in, replace=False).tolist()
        remaining = [i for i in range(num_items) if i not in chosen]
        if len(chosen) < n_pick and remaining:
            extra = rng.choice(
                remaining, size=min(n_pick - len(chosen), len(remaining)), replace=False
            )
            chosen.extend(extra.tolist())
        rng.shuffle(chosen)
        split = max(len(chosen) * 4 // 5, 1)
        for item in chosen[:split]:
            train_u_list.append(u)
            train_i_list.append(int(item))
        for item in chosen[split:]:
            test_u_list.append(u)
            test_i_list.append(int(item))

    train_u = np.asarray(train_u_list, dtype=np.int64)
    train_i = np.asarray(train_i_list, dtype=np.int64)
    test_u = np.asarray(test_u_list, dtype=np.int64)
    test_i = np.asarray(test_i_list, dtype=np.int64)

    ckg_edges: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    num_entities = num_items
    if num_extra_entities > 0:
        num_entities = num_items + num_extra_entities
        heads = np.arange(num_items, dtype=np.int64)
        tails = num_items + (heads % num_extra_entities)
        rels = heads % max(num_relations - 1, 1)
        ckg_edges = (heads, rels, tails)

    return BipartiteDataset(
        train_u=train_u,
        train_i=train_i,
        test_u=test_u,
        test_i=test_i,
        num_users=num_users,
        num_items=num_items,
        num_entities=num_entities,
        num_relations=num_relations,
        train_items_by_user=_group_by_user(train_u, train_i, num_users),
        test_items_by_user=_group_by_user(test_u, test_i, num_users),
        ckg_edges=ckg_edges,
    )
