"""
Baseline 5: FLAME (Nguyen et al., 2022).

FLAME uses clustering (HDBSCAN) to identify and remove outlier model updates,
then applies Gaussian noise (DP) to the aggregated model for robustness.

Reference:
    Nguyen, T. D., Rieger, P., De Viti, R., Chen, H., König, B. B.,
    Yalame, H., ... & Sadeghi, A. R. (2022).
    FLAME: Taming Backdoors in Federated Learning.
    USENIX Security 2022.
"""

import torch
import numpy as np
import copy
import logging
from typing import List, Dict
from sklearn.cluster import DBSCAN

from federated.server import FLServer
from models.ids_model import IDSModel

logger = logging.getLogger(__name__)


class FLAMEServer(FLServer):
    """
    FLAME: FL defense via model clustering and DP noise.

    Args:
        noise_multiplier: Standard deviation of Gaussian noise added to aggregated model
        eps_dbscan: DBSCAN epsilon parameter for clustering
        min_samples: DBSCAN minimum samples per cluster
    """

    def __init__(
        self,
        global_model, X_val, y_val, X_test, y_test,
        device="cpu", n_classes=2,
        noise_multiplier: float = 0.001,
        eps_dbscan: float = 0.5,
        min_samples: int = 3,
        **kwargs
    ):
        super().__init__(global_model, X_val, y_val, X_test, y_test,
                         device, n_classes)
        self.noise_mult  = noise_multiplier
        self.eps         = eps_dbscan
        self.min_samples = min_samples

    def aggregate(
        self,
        deltas: List[torch.Tensor],
        clients: list,
        client_indices: List[int],
        true_malicious: List[bool],
        round_idx: int,
        **kwargs
    ) -> Dict:
        n = len(deltas)

        # ── 1. Stack deltas as matrix [n, d] ─────────────────────────────────
        D = torch.stack(deltas).numpy().astype(np.float64)

        # ── 2. Reduce dimensionality via random projection for DBSCAN ────────
        # Full-dimensional clustering is expensive; project to 50 dims
        d = D.shape[1]
        proj_dim = min(50, d)
        rng = np.random.RandomState(42)
        proj_matrix = rng.randn(d, proj_dim) / np.sqrt(proj_dim)
        D_proj = D @ proj_matrix

        # Normalize to unit sphere for cosine-based clustering
        norms = np.linalg.norm(D_proj, axis=1, keepdims=True) + 1e-8
        D_norm = D_proj / norms

        # ── 3. DBSCAN clustering ──────────────────────────────────────────────
        try:
            dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples,
                            metric="cosine", n_jobs=1)
            cluster_labels = dbscan.fit_predict(D_norm)
        except Exception as e:
            logger.warning(f"DBSCAN failed: {e}. Using uniform aggregation.")
            cluster_labels = np.zeros(n, dtype=int)

        # ── 4. Select the largest cluster as legitimate ───────────────────────
        unique, counts = np.unique(cluster_labels[cluster_labels >= 0], return_counts=True)
        if len(unique) == 0:
            # All noise: use all clients
            selected_mask = np.ones(n, dtype=bool)
        else:
            largest_cluster = unique[np.argmax(counts)]
            selected_mask   = (cluster_labels == largest_cluster)

        # ── 5. Clip delta norms (DP clipping) ────────────────────────────────
        norms_full = np.linalg.norm(D, axis=1)
        median_norm = np.median(norms_full[selected_mask]) if selected_mask.any() else 1.0
        clip_norm   = float(median_norm)

        selected_deltas = []
        for i in range(n):
            if selected_mask[i]:
                d_i    = torch.tensor(D[i], dtype=torch.float32)
                d_norm = d_i.norm().item() + 1e-8
                if d_norm > clip_norm:
                    d_i = d_i * (clip_norm / d_norm)
                selected_deltas.append(d_i)

        if not selected_deltas:
            selected_deltas = [torch.tensor(D[i], dtype=torch.float32) for i in range(n)]

        # ── 6. Weights for selected clients ───────────────────────────────────
        weights = []
        n_selected = sum(selected_mask)
        for i in range(n):
            weights.append(1.0 / n_selected if selected_mask[i] else 0.0)

        # Detection: unselected clients are flagged
        detected = [not selected_mask[i] for i in range(n)]

        # Trust scores based on cluster membership
        trust_scores = [1.0 if selected_mask[i] else 0.0 for i in range(n)]

        return {
            "weights":            weights,
            "trust_scores":       trust_scores,
            "detected_malicious": detected,
        }

    def _apply_aggregated_update(self, deltas, weights):
        """Override to add DP noise after aggregation."""
        super()._apply_aggregated_update(deltas, weights)

        # ── 7. Add Gaussian DP noise ─────────────────────────────────────────
        if self.noise_mult > 0:
            with torch.no_grad():
                for p in self.global_model.parameters():
                    noise = torch.randn_like(p) * self.noise_mult
                    p.add_(noise)
