"""Command-line interface for HC-GCN training and smoke evaluation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from hcgcn.config import load_config
from hcgcn.data import load_edge_list_dataset, make_synthetic_dataset
from hcgcn.trainer import train_hcgcn


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hcgcn-train",
        description="Train HC-GCN on a collaborative filtering graph or synthetic smoke dataset.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on a deterministic synthetic bipartite graph for smoke verification.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs.")
    parser.add_argument("--device", type=str, default=None, help="Override training.device.")
    parser.add_argument("--seed", type=int, default=None, help="Override training.seed.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.device is not None:
        cfg.training.device = args.device
    if args.seed is not None:
        cfg.training.seed = args.seed
    cfg.validate()

    if args.synthetic:
        dataset = make_synthetic_dataset(
            num_users=80,
            num_items=60,
            num_relations=cfg.model.num_relations,
            seed=cfg.training.seed,
        )
    elif cfg.data.dataset_dir:
        dataset = load_edge_list_dataset(
            cfg.data.dataset_dir,
            k_core=cfg.data.k_core,
            has_ckg=cfg.data.has_ckg,
            num_relations=cfg.model.num_relations,
        )
    else:
        parser.error("Provide --synthetic or set data.dataset_dir in --config.")

    _, summary = train_hcgcn(dataset, cfg)
    best = summary["best"]
    k = cfg.training.top_k
    print(
        f"HC-GCN done | device={summary['device']} | "
        f"users={summary['num_users']} items={summary['num_items']} | "
        f"Recall@{k}={best['recall']:.4f} NDCG@{k}={best['ndcg']:.4f} "
        f"HitRate@{k}={best['hit_rate']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
