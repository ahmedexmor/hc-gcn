"""Pure PyTorch HC-GCN model architecture (Section 4.1, Algorithm 1)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from hcgcn.graph_utils import build_row_normalized_ckg_adjacency, safe_sparse_mm
from hcgcn.losses import (
    degree_attenuated_infonce,
    embedding_l2_reg,
    huber_covariance_whitening,
    sigmoid_warmup,
    softplus_bpr_loss,
)


class HCGCN(nn.Module):
    """Huber-Contrastive Graph Convolutional Network (pure PyTorch sparse core).

    Supports:
        1. Expanded CKG entity mode (``num_entities > num_items``, e.g., Amazon-Book Freebase CKG;
           uses ``nn.Linear(2 * embedding_dim, embedding_dim)`` with bias for the fusion gate,
           matching the reference notebook).
        2. Multi-relation parity mode (``num_entities == num_items`` with ``relation_adjs``;
           uses bias-free ``W_g``, matching Eq. 5 of the paper).
        3. Topology-only bipartite mode (``ckg_dict=None`` or ``fusion_mode="topology"``).
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        num_layers: int = 3,
        num_entities: int | None = None,
        num_relations: int = 4,
        fusion_mode: str = "learnable",
        tau: float = 0.15,
        bpr_temperature: float | None = 0.15,
        gamma: float = 1.5,
        alpha_gravity: float = 0.1,
        lambda_cl: float = 0.01,
        lambda_cov: float = 0.05,
        delta: float = 1e-3,
        warmup_steps: int = 1500,
        user_degrees: torch.Tensor | None = None,
        item_degrees: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError("HCGCN requires num_layers >= 2 for the 2-hop semantic anchor.")

        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.num_entities = num_entities if num_entities is not None else num_items
        self.num_relations = num_relations
        self.fusion_mode = fusion_mode
        self.tau = tau
        self.bpr_temperature = bpr_temperature
        self.gamma = gamma
        self.alpha_gravity = alpha_gravity
        self.lambda_cl = lambda_cl
        self.lambda_cov = lambda_cov
        self.delta = delta
        self.warmup_steps = warmup_steps
        self.step_count = 0

        self.user_emb = nn.Embedding(num_users, embedding_dim)
        nn.init.xavier_uniform_(self.user_emb.weight)

        if self.num_entities > num_items:
            self.pad_token = self.num_entities
            self.entity_emb: nn.Embedding | None = nn.Embedding(
                self.num_entities + 1, embedding_dim, padding_idx=self.pad_token
            )
            nn.init.xavier_uniform_(self.entity_emb.weight[:-1])
            self.item_emb: nn.Embedding | None = None
            self.gate_linear: nn.Linear | None = nn.Linear(embedding_dim * 2, embedding_dim)
            self.gate_weight: nn.Parameter | None = None
            self.beta: nn.Parameter | None = None
        else:
            self.pad_token = num_items
            self.item_emb = nn.Embedding(num_items, embedding_dim)
            nn.init.xavier_uniform_(self.item_emb.weight)
            self.entity_emb = None
            self.gate_linear = None
            self.gate_weight = nn.Parameter(torch.empty(2 * embedding_dim, embedding_dim))
            nn.init.xavier_uniform_(self.gate_weight)
            self.beta = nn.Parameter(torch.ones(num_relations))

        if user_degrees is not None:
            self.register_buffer("log_user_deg", torch.log(user_degrees.float() + 1.0))
        else:
            self.register_buffer("log_user_deg", torch.zeros(num_users))

        if item_degrees is not None:
            self.register_buffer("log_item_deg", torch.log(item_degrees.float() + 1.0))
        else:
            self.register_buffer("log_item_deg", torch.zeros(num_items))

        self._adj_ckg_cache: torch.Tensor | None = None

    def _get_ckg_adj(
        self, ckg_dict: dict[str, Any], num_total_nodes: int, device: torch.device
    ) -> torch.Tensor:
        if "adj_ckg" in ckg_dict:
            return ckg_dict["adj_ckg"]
        if self._adj_ckg_cache is None or self._adj_ckg_cache.device != device:
            edge_index = ckg_dict["collaborative"]
            self._adj_ckg_cache = build_row_normalized_ckg_adjacency(
                edge_index[0], edge_index[1], num_total_nodes, device=device
            )
        return self._adj_ckg_cache

    def _fuse(
        self, h_topo: torch.Tensor, h_rel: torch.Tensor, use_linear: bool
    ) -> torch.Tensor:
        if self.fusion_mode == "topology":
            return h_topo
        if self.fusion_mode == "ckg":
            return h_rel
        if self.fusion_mode == "average":
            return 0.5 * (h_topo + h_rel)
        gate_in = torch.cat([h_topo, h_rel], dim=-1)
        if use_linear:
            assert self.gate_linear is not None
            alpha = torch.sigmoid(self.gate_linear(gate_in))
        else:
            assert self.gate_weight is not None
            alpha = torch.sigmoid(gate_in @ self.gate_weight)
        return alpha * h_topo + (1.0 - alpha) * h_rel

    def forward(
        self,
        adj_sparse: torch.Tensor,
        ckg_dict: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run dual-view gated propagation (Eqs. 3-7).

        Returns:
            ``(final_emb, layer_embs)`` where ``final_emb`` has shape
            ``[num_users + num_items, embedding_dim]`` and ``layer_embs`` holds
            ``[H^(0), H^(1), ..., H^(L)]``.
        """
        bip_nodes = self.num_users + self.num_items

        if self.entity_emb is not None:
            h_e = self.entity_emb.weight[:-1]
            h_full = torch.cat([self.user_emb.weight, h_e], dim=0)
            h_bip = torch.cat([self.user_emb.weight, h_e[: self.num_items]], dim=0)
            adj_ckg = (
                self._get_ckg_adj(ckg_dict, h_full.size(0), h_full.device)
                if ckg_dict is not None
                else None
            )

            embs = [h_bip]
            for _ in range(self.num_layers):
                h_topo = safe_sparse_mm(adj_sparse, h_bip)
                if adj_ckg is not None:
                    h_rel_full = safe_sparse_mm(adj_ckg, h_full)
                    h_rel_bip = h_rel_full[:bip_nodes]
                    h_bip = self._fuse(h_topo, h_rel_bip, use_linear=True)
                    h_bip = F.normalize(h_bip, p=2, dim=1)
                    h_full = torch.cat([h_bip, h_rel_full[bip_nodes:]], dim=0)
                    h_full = F.normalize(h_full, p=2, dim=1)
                else:
                    h_bip = F.normalize(h_topo, p=2, dim=1)
                embs.append(h_bip)
        else:
            assert self.item_emb is not None
            h_bip = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
            relation_adjs = ckg_dict.get("relation_adjs") if ckg_dict is not None else None

            embs = [h_bip]
            for _ in range(self.num_layers):
                h_topo = safe_sparse_mm(adj_sparse, h_bip)
                if relation_adjs is not None:
                    assert self.beta is not None
                    h_rel = torch.zeros_like(h_bip)
                    for r in range(min(self.num_relations, len(relation_adjs))):
                        h_rel = h_rel + safe_sparse_mm(relation_adjs[r], h_bip) * self.beta[r]
                else:
                    h_rel = h_topo
                h_bip = self._fuse(h_topo, h_rel, use_linear=False)
                h_bip = F.normalize(h_bip, p=2, dim=1)
                embs.append(h_bip)

        final_emb = torch.stack(embs, dim=1).mean(dim=1)
        return final_emb, embs

    def compute_loss(
        self,
        users: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        adj_sparse: torch.Tensor,
        reg_lambda: float = 1e-4,
        ckg_dict: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total HC-GCN objective (Eq. 17) and detached scalar components."""
        final_emb, embs = self.forward(adj_sparse, ckg_dict=ckg_dict)
        u_all, i_all = torch.split(final_emb, [self.num_users, self.num_items])
        u_e, p_e, n_e = u_all[users], i_all[pos_items], i_all[neg_items]

        loss_bpr = softplus_bpr_loss(u_e, p_e, n_e, temperature=self.bpr_temperature)
        loss_cl = torch.zeros((), device=u_e.device, dtype=u_e.dtype)
        loss_cov = torch.zeros((), device=u_e.device, dtype=u_e.dtype)

        if self.training:
            self.step_count += 1
            if self.lambda_cl > 0:
                u_2hop, i_2hop = torch.split(embs[2], [self.num_users, self.num_items])
                loss_cl_u, loss_cl_i = degree_attenuated_infonce(
                    u_emb=u_e,
                    pos_emb=p_e,
                    u_2hop=u_2hop[users],
                    i_2hop=i_2hop[pos_items],
                    log_user_deg=self.log_user_deg[users],
                    log_item_deg=self.log_item_deg[pos_items],
                    tau=self.tau,
                    gamma=self.gamma,
                    alpha_gravity=self.alpha_gravity,
                )
                loss_cl = self.lambda_cl * (loss_cl_u + loss_cl_i)

            if self.lambda_cov > 0:
                w = sigmoid_warmup(self.step_count, self.warmup_steps)
                if w > 1e-4:
                    cov_u = huber_covariance_whitening(u_e, delta=self.delta)
                    cov_i = huber_covariance_whitening(p_e, delta=self.delta)
                    loss_cov = (self.lambda_cov * w) * (cov_u + cov_i)

        u0 = self.user_emb(users)
        item_table = self.entity_emb if self.entity_emb is not None else self.item_emb
        assert item_table is not None
        p0 = item_table(pos_items)
        n0 = item_table(neg_items)
        loss_reg = embedding_l2_reg(u0, p0, n0)

        total = loss_bpr + loss_cl + loss_cov + reg_lambda * loss_reg
        metrics = {
            "total": float(total.detach().item()),
            "bpr": float(loss_bpr.detach().item()),
            "cl": float(loss_cl.detach().item()),
            "cov": float(loss_cov.detach().item()),
            "reg": float(loss_reg.detach().item()),
        }
        return total, metrics
