"""End-to-end synthetic graph, model, metrics, and CLI smoke tests."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout

import torch

from hcgcn.cli import main as cli_main
from hcgcn.config import load_config
from hcgcn.data import make_synthetic_dataset
from hcgcn.graph_utils import build_bipartite_adjacency
from hcgcn.metrics import evaluate_ranking
from hcgcn.model import HCGCN
from hcgcn.trainer import train_hcgcn


class TestModelAndTraining(unittest.TestCase):
    def test_forward_backward_parity_and_expanded_ckg(self) -> None:
        # 1. Parity multi-relation mode (Yelp2018 / MovieLens-1M style)
        ds_parity = make_synthetic_dataset(
            num_users=24, num_items=18, num_extra_entities=0, num_relations=4, seed=42
        )
        adj = build_bipartite_adjacency(
            ds_parity.train_u,
            ds_parity.train_i,
            ds_parity.num_users,
            ds_parity.num_items,
            norm="sym",
        )
        ckg_parity = ds_parity.build_ckg_dict(device="cpu", seed=42)
        model_parity = HCGCN(
            num_users=ds_parity.num_users,
            num_items=ds_parity.num_items,
            embedding_dim=16,
            num_layers=3,
            num_relations=4,
            warmup_steps=0,
            user_degrees=ds_parity.user_degrees(),
            item_degrees=ds_parity.item_degrees(),
        )
        users = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        pos = torch.tensor([0, 2, 4, 6], dtype=torch.long)
        neg = torch.tensor([1, 3, 5, 7], dtype=torch.long)
        loss, parts = model_parity.compute_loss(
            users, pos, neg, adj, reg_lambda=1e-4, ckg_dict=ckg_parity
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(parts["cov"], 0.0)
        loss.backward()
        self.assertIsNotNone(model_parity.user_emb.weight.grad)

        # 2. Expanded CKG entity mode (Amazon-Book style)
        ds_ckg = make_synthetic_dataset(
            num_users=24, num_items=18, num_extra_entities=10, num_relations=5, seed=99
        )
        adj_ckg = build_bipartite_adjacency(
            ds_ckg.train_u, ds_ckg.train_i, ds_ckg.num_users, ds_ckg.num_items, norm="rw"
        )
        ckg_dict = ds_ckg.build_ckg_dict(device="cpu", seed=99)
        model_ckg = HCGCN(
            num_users=ds_ckg.num_users,
            num_items=ds_ckg.num_items,
            embedding_dim=16,
            num_layers=2,
            num_entities=ds_ckg.num_entities,
            num_relations=ds_ckg.num_relations,
            warmup_steps=0,
        )
        loss_ckg, _ = model_ckg.compute_loss(
            users, pos, neg, adj_ckg, reg_lambda=1e-4, ckg_dict=ckg_dict
        )
        self.assertTrue(torch.isfinite(loss_ckg))
        loss_ckg.backward()
        self.assertIsNotNone(model_ckg.entity_emb.weight.grad)

    def test_synthetic_training_and_metrics_bounds(self) -> None:
        cfg = load_config(None)
        cfg.model.embedding_dim = 16
        cfg.model.num_layers = 2
        cfg.training.epochs = 4
        cfg.training.eval_every = 2
        cfg.training.batch_size = 64
        cfg.training.top_k = 10
        cfg.training.device = "cpu"
        cfg.training.seed = 2026

        dataset = make_synthetic_dataset(num_users=40, num_items=30, seed=2026)
        model, summary = train_hcgcn(dataset, cfg)
        best = summary["best"]
        for key in ("recall", "ndcg", "hit_rate"):
            self.assertGreaterEqual(best[key], 0.0)
            self.assertLessEqual(best[key], 1.0)
        self.assertGreaterEqual(len(summary["history"]), 1)

        adj = build_bipartite_adjacency(
            dataset.train_u, dataset.train_i, dataset.num_users, dataset.num_items, norm="sym"
        )
        metrics = evaluate_ranking(
            model,
            adj,
            dataset.train_items_by_user,
            dataset.test_items_by_user,
            k=10,
            ckg_dict=dataset.build_ckg_dict(device="cpu", seed=2026),
        )
        self.assertEqual(set(metrics.keys()), {"recall", "ndcg", "hit_rate"})

    def test_cli_synthetic_smoke(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(
                [
                    "--config",
                    "configs/default.yaml",
                    "--synthetic",
                    "--epochs",
                    "2",
                    "--device",
                    "cpu",
                ]
            )
        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn("HC-GCN done", out)
        self.assertIn("Recall@20=", out)
        self.assertIn("NDCG@20=", out)


if __name__ == "__main__":
    unittest.main()
