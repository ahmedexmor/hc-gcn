"""Pure PyTorch/SciPy sparse graph construction utilities for HC-GCN."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch


def _coo_to_torch_sparse(matrix: sp.coo_matrix, device: torch.device) -> torch.Tensor:
    """Convert a SciPy COO matrix to a coalesced PyTorch sparse COO tensor."""
    if matrix.nnz == 0:
        indices = torch.empty((2, 0), dtype=torch.long, device=device)
        values = torch.empty((0,), dtype=torch.float32, device=device)
        return torch.sparse_coo_tensor(indices, values, size=matrix.shape, device=device).coalesce()

    indices = torch.from_numpy(np.vstack((matrix.row, matrix.col)).astype(np.int64))
    values = torch.from_numpy(matrix.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, size=matrix.shape).coalesce().to(device)


def build_bipartite_adjacency(
    train_u: np.ndarray,
    train_i: np.ndarray,
    num_users: int,
    num_items: int,
    norm: str = "sym",
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build normalized bipartite adjacency over ``num_users + num_items`` nodes.

    Args:
        train_u: 1-D integer array of user indices in ``[0, num_users)``.
        train_i: 1-D integer array of item indices in ``[0, num_items)``.
        num_users: Number of user nodes.
        num_items: Number of item nodes.
        norm: ``"sym"`` for symmetric normalization ``D^{-1/2} A D^{-1/2}`` (Eq. 1/4),
            or ``"rw"`` for random-walk normalization ``D^{-1} A`` (notebook parity).
        device: Target PyTorch device.
    """
    dev = torch.device(device)
    num_nodes = num_users + num_items
    row = np.concatenate([train_u, train_i + num_users])
    col = np.concatenate([train_i + num_users, train_u])
    data = np.ones(row.shape[0], dtype=np.float32)

    adj = sp.coo_matrix((data, (row, col)), shape=(num_nodes, num_nodes))
    deg = np.asarray(adj.sum(axis=1)).ravel()

    if norm == "sym":
        with np.errstate(divide="ignore"):
            d_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0).astype(np.float32)
        norm_mat = sp.diags(d_inv_sqrt) @ adj @ sp.diags(d_inv_sqrt)
    elif norm == "rw":
        with np.errstate(divide="ignore"):
            d_inv = np.where(deg > 0, 1.0 / deg, 0.0).astype(np.float32)
        norm_mat = sp.diags(d_inv) @ adj
    else:
        raise ValueError(f"Unsupported adjacency normalization '{norm}'. Use 'sym' or 'rw'.")

    return _coo_to_torch_sparse(norm_mat.tocoo(), dev)


def build_row_normalized_ckg_adjacency(
    src: np.ndarray | torch.Tensor,
    dst: np.ndarray | torch.Tensor,
    num_total_nodes: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build row-normalized CKG adjacency ``D^{-1} A_ckg`` (Eq. 4)."""
    dev = torch.device(device)
    src_np = src.detach().cpu().numpy() if isinstance(src, torch.Tensor) else np.asarray(src)
    dst_np = dst.detach().cpu().numpy() if isinstance(dst, torch.Tensor) else np.asarray(dst)

    data = np.ones(src_np.shape[0], dtype=np.float32)
    adj = sp.coo_matrix((data, (src_np, dst_np)), shape=(num_total_nodes, num_total_nodes))
    deg = np.asarray(adj.sum(axis=1)).ravel()
    with np.errstate(divide="ignore"):
        d_inv = np.where(deg > 0, 1.0 / deg, 0.0).astype(np.float32)
    norm_mat = (sp.diags(d_inv) @ adj).tocoo()
    return _coo_to_torch_sparse(norm_mat, dev)


def build_relation_adjacencies(
    train_u: np.ndarray,
    train_i: np.ndarray,
    num_users: int,
    num_items: int,
    relations: np.ndarray | torch.Tensor,
    num_relations: int = 4,
    device: torch.device | str = "cpu",
) -> list[torch.Tensor]:
    """Build per-relation row-normalized sparse adjacencies for parity multi-relation mode."""
    dev = torch.device(device)
    num_nodes = num_users + num_items
    row = np.concatenate([train_u, train_i + num_users])
    col = np.concatenate([train_i + num_users, train_u])
    rels = (
        relations.detach().cpu().numpy()
        if isinstance(relations, torch.Tensor)
        else np.asarray(relations)
    )

    deg = np.bincount(row, minlength=num_nodes).astype(np.float32)
    d_inv = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)

    adjs: list[torch.Tensor] = []
    for rel_id in range(num_relations):
        mask = rels == rel_id
        row_r = row[mask]
        col_r = col[mask]
        data_r = np.ones(row_r.shape[0], dtype=np.float32)
        adj_r = sp.coo_matrix((data_r, (row_r, col_r)), shape=(num_nodes, num_nodes))
        norm_r = (sp.diags(d_inv) @ adj_r).tocoo()
        adjs.append(_coo_to_torch_sparse(norm_r, dev))

    return adjs


def safe_sparse_mm(sparse_mat: torch.Tensor, dense_mat: torch.Tensor) -> torch.Tensor:
    """Execute sparse-dense matmul in FP32 to avoid AMP BF16/FP16 sparse kernel gaps."""
    orig_dtype = dense_mat.dtype
    if orig_dtype in (torch.float16, torch.bfloat16) and dense_mat.is_cuda:
        with torch.amp.autocast("cuda", enabled=False):
            out = torch.sparse.mm(sparse_mat.float(), dense_mat.float())
        return out.to(orig_dtype)
    return torch.sparse.mm(sparse_mat.float(), dense_mat.float()).to(orig_dtype)
