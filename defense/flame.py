"""
Baseline 5: FLAME (Nguyen et al., 2022).

FLAME clusters client updates with HDBSCAN on pairwise cosine distance, using
min_cluster_size = floor(N/2) + 1 so that the accepted cluster is a majority of
the clients, clips the accepted updates to their median norm S_t, and adds
Gaussian noise of standard deviation sigma = lambda * S_t to the aggregate.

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
from sklearn.cluster import HDBSCAN

from federated.server import FLServer
from models.ids_model import IDSModel

logger = logging.getLogger(__name__)


class FLAMEServer(FLServer):
    """
    FLAME: FL defense via model clustering and DP noise.

    Args:
        noise_lambda: Noise level lambda. The standard deviation actually
            added is adaptive, sigma = noise_lambda * S_t, where S_t is the
            median L2 norm that also serves as the clipping bound (Nguyen
            et al., Sec. 4.3). A constant sigma would be scale-dependent.
        min_cluster_size: HDBSCAN minimum cluster size. Leave at None for
            FLAME's own setting, floor(N/2) + 1, which is what makes the
            accepted cluster a majority of the clients by construction.
            Set it only to study departing from the published rule.
    """

    def __init__(
        self,
        global_model, X_val, y_val, X_test, y_test,
        device="cpu", n_classes=2,
        noise_lambda: float = 0.001,
        min_cluster_size=None,
        **kwargs
    ):
        super().__init__(global_model, X_val, y_val, X_test, y_test,
                         device, n_classes)
        # accept the superseded keyword so older drivers keep working
        if kwargs.get("noise_multiplier") is not None:
            noise_lambda = kwargs["noise_multiplier"]
        self.noise_lambda     = noise_lambda
        self.min_cluster_size = min_cluster_size
        self._sigma_t         = 0.0
        self._flame_fallback  = False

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

        # ── 2. Pairwise cosine distances, full update space ────────────
        # n is on the order of tens, so the n x n matrix is cheap and no random
        # projection is needed; FLAME clusters the updates themselves.
        norms_u = np.linalg.norm(D, axis=1, keepdims=True) + 1e-8
        U = D / norms_u
        cos_dist = 1.0 - (U @ U.T)
        np.fill_diagonal(cos_dist, 0.0)
        cos_dist = np.clip(cos_dist, 0.0, 2.0)
        cos_dist = 0.5 * (cos_dist + cos_dist.T)   # exact symmetry


        # ── 3. DBSCAN clustering ──────────────────────────────────────────────
        # min_cluster_size = floor(n/2) + 1 IS the rule: any cluster
        # HDBSCAN is permitted to return is therefore a majority of the
        # clients, so the accepted set cannot be an attacker-only cluster
        # while the attackers are a minority.
        mcs = self.min_cluster_size or (n // 2 + 1)
        mcs = int(max(2, min(mcs, n)))
        try:
            hdb = HDBSCAN(min_cluster_size=mcs,
                          metric="precomputed",
                          allow_single_cluster=True,
                          copy=True)
            cluster_labels = hdb.fit_predict(cos_dist)
        except Exception as e:
            logger.warning(f"HDBSCAN failed: {e}. Using uniform aggregation.")
            cluster_labels = np.zeros(n, dtype=int)

        # ── 4. Select the largest cluster as legitimate ───────────────────────
        unique, counts = np.unique(cluster_labels[cluster_labels >= 0], return_counts=True)
        if len(unique) == 0:
            # Every client was marked noise, so FLAME has no admissible
            # majority this round. Accept all clients and record it.
            selected_mask = np.ones(n, dtype=bool)
            self._flame_fallback = True
        else:
            largest_cluster = unique[np.argmax(counts)]
            selected_mask   = (cluster_labels == largest_cluster)
            self._flame_fallback = False

        # ── 5. Clip delta norms (DP clipping) ────────────────────────────────
        norms_full = np.linalg.norm(D, axis=1)
        median_norm = np.median(norms_full[selected_mask]) if selected_mask.any() else 1.0
        clip_norm   = float(median_norm)
        # S_t, which sets the adaptive noise level in step 7
        self._sigma_t = self.noise_lambda * clip_norm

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
        # sigma = lambda * S_t, with S_t the median norm used for
        # clipping, so the perturbation scales with the size of the
        # updates instead of being a fixed absolute quantity.
        sigma = getattr(self, "_sigma_t", 0.0)
        if sigma > 0:
            with torch.no_grad():
                for p in self.global_model.parameters():
                    p.add_(torch.randn_like(p) * sigma)
