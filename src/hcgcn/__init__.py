"""HC-GCN: Relation-Aware Dual-View Graph Contrastive Learning with Huber Covariance Whitening.

Reference:
    El Badaoui, A., Ezzati, A., Ben Alla, S., Hilali, M., & Ben Alla, H. (2026).
    Relation-Aware Dual-View Graph Contrastive Learning with Huber Covariance Whitening.
    AI, 7(8), 276. https://doi.org/10.3390/ai7080276
"""

from hcgcn.config import (
    DataConfig,
    HCGCNConfig,
    LossConfig,
    ModelConfig,
    TrainingConfig,
    load_config,
)
from hcgcn.data import BipartiteDataset, load_edge_list_dataset, make_synthetic_dataset
from hcgcn.losses import (
    degree_attenuated_infonce,
    embedding_l2_reg,
    huber_covariance_whitening,
    sigmoid_warmup,
    softplus_bpr_loss,
)
from hcgcn.metrics import evaluate_ranking
from hcgcn.model import HCGCN
from hcgcn.trainer import set_seed, train_hcgcn

__version__ = "0.1.0"

__all__ = [
    "BipartiteDataset",
    "DataConfig",
    "HCGCN",
    "HCGCNConfig",
    "LossConfig",
    "ModelConfig",
    "TrainingConfig",
    "__version__",
    "degree_attenuated_infonce",
    "embedding_l2_reg",
    "evaluate_ranking",
    "huber_covariance_whitening",
    "load_config",
    "load_edge_list_dataset",
    "make_synthetic_dataset",
    "set_seed",
    "sigmoid_warmup",
    "softplus_bpr_loss",
    "train_hcgcn",
]
