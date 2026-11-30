"""
Data Partitioner for Federated Learning.
Supports IID and non-IID (Dirichlet) partitioning strategies.
"""

import numpy as np
import logging
from typing import List, Tuple, Dict

logger = logging.getLogger(__name__)


def iid_partition(
    X: np.ndarray,
    y: np.ndarray,
    n_clients: int,
    random_state: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    IID partition: randomly and equally distribute data across clients.
    """
    rng = np.random.RandomState(random_state)
    idx = rng.permutation(len(X))
    splits = np.array_split(idx, n_clients)
    partitions = [(X[s], y[s]) for s in splits]
    _log_partition_stats("IID", partitions)
    return partitions


def non_iid_dirichlet_partition(
    X: np.ndarray,
    y: np.ndarray,
    n_clients: int,
    alpha: float = 0.5,
    random_state: int = 42,
    min_samples: int = 100,
    max_samples: int = 30000,    # Cap per client to prevent extreme imbalance
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Non-IID partition using Dirichlet distribution.

    Lower alpha → more heterogeneous (each client sees fewer classes).
    Higher alpha → approaches IID.

    Args:
        alpha: Dirichlet concentration parameter
        min_samples: Minimum samples per client
    """
    rng = np.random.RandomState(random_state)
    classes = np.unique(y)
    n_classes = len(classes)

    # Indices per class
    class_indices = {c: np.where(y == c)[0] for c in classes}
    for c in classes:
        rng.shuffle(class_indices[c])

    # Dirichlet allocation
    client_indices: List[List[int]] = [[] for _ in range(n_clients)]

    for c in classes:
        idx = class_indices[c]
        # Draw proportions from Dirichlet
        proportions = rng.dirichlet(np.ones(n_clients) * alpha)
        proportions = proportions / proportions.sum()
        # Convert to cumulative splits
        cuts = (np.cumsum(proportions) * len(idx)).astype(int)
        cuts = np.clip(cuts, 0, len(idx))
        splits = np.split(idx, cuts[:-1])
        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())

    # Ensure minimum samples per client
    partitions = []
    all_idx = np.concatenate([np.array(ci) for ci in client_indices if len(ci) > 0])
    for ci in client_indices:
        if len(ci) < min_samples:
            # Sample from global pool to meet minimum
            extra = rng.choice(all_idx, min_samples - len(ci), replace=True)
            ci.extend(extra.tolist())
        idx = np.array(ci)
        rng.shuffle(idx)
        # Cap to max_samples to prevent extreme imbalance & slow training
        if len(idx) > max_samples:
            idx = idx[:max_samples]
        partitions.append((X[idx], y[idx]))

    _log_partition_stats(f"Non-IID (alpha={alpha})", partitions)
    return partitions


def _log_partition_stats(mode: str, partitions: List[Tuple]):
    """Log partition statistics for debugging."""
    sizes = [len(p[0]) for p in partitions]
    logger.info(
        f"Partition [{mode}]: {len(partitions)} clients | "
        f"min={min(sizes)}, max={max(sizes)}, mean={np.mean(sizes):.0f}"
    )


def get_server_root_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    fraction: float = 0.01,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reserve a small fraction of training data as the server's root dataset
    (used by FLTrust for trust score computation).
    """
    rng = np.random.RandomState(random_state)
    n = max(int(len(X_train) * fraction), 100)
    idx = rng.choice(len(X_train), n, replace=False)
    return X_train[idx], y_train[idx]


def partition_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_clients: int,
    iid: bool = False,
    alpha: float = 0.5,
    random_state: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Unified partition interface.
    """
    if iid:
        return iid_partition(X_train, y_train, n_clients, random_state)
    else:
        return non_iid_dirichlet_partition(
            X_train, y_train, n_clients, alpha, random_state
        )
