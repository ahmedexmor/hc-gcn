# HC-GCN: Relation-Aware Dual-View Graph Contrastive Learning with Huber Covariance Whitening

[![DOI](https://img.shields.io/badge/DOI-10.3390%2Fai7080276-blue.svg)](https://doi.org/10.3390/ai7080276)
[![MDPI Open Access](https://img.shields.io/badge/MDPI-AI%207(8)%2C%20276-green.svg)](https://www.mdpi.com/2673-2688/7/8/276)
[![License](https://img.shields.io/badge/License-Apache%202.0-orange.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

Reference implementation for:

> **Relation-Aware Dual-View Graph Contrastive Learning with Huber Covariance Whitening**  
> Ahmed El Badaoui, Abdellah Ezzati, Said Ben Alla, Manal Hilali, and Hicham Ben Alla  
> LAVETE, Faculté Sciences et Technique, Hassan First University of Settat, Settat 26000, Morocco  
> *AI* (MDPI), 2026, 7(8), 276. DOI: [10.3390/ai7080276](https://doi.org/10.3390/ai7080276)

## Method Overview

Self-supervised graph collaborative filtering models suffer from two geometric failure modes:
**Dimensional Collapse** (embeddings degenerate into a low-rank subspace) and **Semantic Collapse**
(rigid $L^2$-squared orthogonalization erases overlapping community structure on scale-free graphs).

HC-GCN addresses both pathologies with three coupled components:

1. **Dual-View Gated Propagation** (Eqs. 3–7): Parallel linear propagation over the topological
   user–item graph ($`\mathbf{H}_{\text{topo}}^{(l)} = \tilde{\mathbf{A}}\,\mathbf{H}_{\text{bip}}^{(l-1)}`$)
   and the Collaborative Knowledge Graph view ($`\mathbf{H}_{\text{rel}}^{(l)} = \tilde{\mathbf{A}}_{\text{ckg}}\,\mathbf{H}_{\text{full}}^{(l-1)}`$),
   fused per layer by a learned sigmoid gate $`\boldsymbol{\alpha}^{(l)} = \sigma([\mathbf{H}_{\text{topo}}^{(l)} \| \mathbf{H}_{\text{rel}}^{(l)}]\mathbf{W}_g)`$,
   $`\ell_2`$-normalized, and mean-pooled across layers $`l = 0, \dots, L`$.
2. **Degree-Attenuated Dual-View Contrastive Loss** (Eqs. 8–10): Symmetric InfoNCE between final
   user/item representations with a detached 2-hop semantic anchor logit attenuated by
   temperature factor $\gamma = 1.5$ and popularity gravity penalty $\alpha_{\text{grav}} \log(d + 1)$.
3. **Huber Covariance Whitening with Sigmoidal Warmup** (Eqs. 11–17): Feature-level empirical
   covariance $\mathbf{C} = \tilde{\mathbf{Z}}^\top \tilde{\mathbf{Z}}$ computed after row-wise
   $\ell_2$-normalization, batch mean-centering, and $1/\sqrt{\max(N-1,1)}$ scaling (FP16-safe).
   Off-diagonal entries are penalized with a Huber loss at threshold $\delta = 10^{-3}$: quadratic
   ($L^2$) below $\delta$ to suppress spurious correlations, and linear ($L^1$) above $\delta$ to
   preserve genuine community covariance. The term is gated by a sigmoidal warmup schedule
   $w(t) = (1 + \exp(-10(t/T_w - 0.5)))^{-1}$ with $T_w = 1500$ steps.

The total objective combines Temperature-Scaled Softplus BPR ($`\mathcal{L}_{\text{BPR}}`$, Eq. 14),
contrastive loss ($`\mathcal{L}_{\text{cl}}`$, Eq. 10), warmed-up Huber covariance whitening
($`\mathcal{L}_{\text{reg-cov}}`$, Eq. 15), and $`L^2`$ embedding decay ($`\lambda_{\text{reg}}\mathcal{L}_{\text{reg}}`$, Eq. 16).

## Scope of This Repository

This package provides a clean, modular, **pure PyTorch + SciPy sparse** core implementation of
HC-GCN (`torch.sparse.mm`, no mandatory `torch-scatter`/`torch-sparse`/`torch_geometric`
extensions). Optional extras install `torch_geometric` and notebook tooling, and
[`notebooks/hcgcn_colab.ipynb`](notebooks/hcgcn_colab.ipynb) offers a Google Colab reproduction
workflow referencing the modular `hcgcn` package. No raw datasets are bundled; see
[`data/README.md`](data/README.md) for download instructions and expected file formats.

## Installation

```bash
git clone https://github.com/ahmedexmor/hc-gcn.git
cd hc-gcn
pip install -e .
```

Optional extras:

```bash
pip install -e ".[dev]"    # ruff + pytest
pip install -e ".[colab]"  # notebook plotting and HPO helpers
pip install -e ".[pyg]"    # optional torch_geometric utilities
```

## Quickstart

Run an end-to-end deterministic smoke test on a synthetic bipartite graph (CPU-safe, seconds):

```bash
hcgcn-train --config configs/default.yaml --synthetic --epochs 5 --device cpu --seed 2026
```

Run the test suite:

```bash
python -m unittest discover -s tests -v
# or with pytest installed:
pytest
```

## Datasets

Statistics after pre-filtering (Table 2 of the paper):

| Dataset | # Users | # Items | # CF Links | # Entities | # Relations | # Triples |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Yelp2018 | 15,221 | 12,656 | 208,614 | 12,656 | 4 | 417,228 |
| MovieLens-1M | 6,040 | 3,232 | 836,478 | 3,232 | 4 | 1,672,956 |
| Amazon-Book | 70,679 | 24,915 | 847,733 | 88,510 | 39 | 2,534,458 |

See [`data/README.md`](data/README.md) for official dataset sources and expected TSV/edge-list format.

## Implementation Notes

- **Adjacency normalization:** Paper Eqs. (1)/(4) specify symmetric normalization
  $\mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$, which is the default (`adj_norm: sym`).
  Pass `adj_norm: rw` to reproduce the random-walk matrix $\mathbf{D}^{-1}\mathbf{A}$ used in the
  original experiment notebook.
- **BPR temperature scaling:** Paper Eq. (14) scales BPR logits by $1/\tau$
  (`bpr_temperature: 0.15` by default). Set `bpr_temperature: null` for unscaled Softplus BPR.
- **Parity multi-relation assignment (Yelp2018 / MovieLens-1M):** Paper Section 4.5.1 describes
  degree-based structural relation templates (`1..3`); the reference notebook and
  `src/hcgcn/data.py` assign relation ID `0` to user→item edges and deterministic random relation
  IDs in `{1, 2, 3}` to item→user edges.
- **Fusion gate bias:** Paper Eq. (5) and multi-relation mode (`num_entities == num_items`) use a
  bias-free gate matrix `W_g`; expanded-CKG mode (`num_entities > num_items`, e.g., Amazon-Book)
  uses `nn.Linear(2 * embedding_dim, embedding_dim)` (with bias), matching the reference notebook.
- **Default regularization weight:** $\lambda_{\text{reg}} = 10^{-4}$ for Yelp2018/Amazon-Book and
  $10^{-5}$ for MovieLens-1M (Section 6.1).

## Citation

```bibtex
@article{elbadaoui2026hcgcn,
  title   = {Relation-Aware Dual-View Graph Contrastive Learning with Huber Covariance Whitening},
  author  = {El Badaoui, Ahmed and Ezzati, Abdellah and Ben Alla, Said and Hilali, Manal and Ben Alla, Hicham},
  journal = {AI},
  volume  = {7},
  number  = {8},
  pages   = {276},
  year    = {2026},
  publisher = {MDPI},
  doi     = {10.3390/ai7080276}
}
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
