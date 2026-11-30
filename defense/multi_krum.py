"""
Baseline 2: Multi-Krum (Blanchard et al., 2017).

Krum selects the update with the smallest sum of distances to its
n−f−2 nearest neighbors (robust to f Byzantine clients).

Multi-Krum selects the top-m such updates and averages them.

Reference:
    Blanchard, P., El Mhamdi, E. M., Guerraoui, R., & Stainer, J. (2017).
    Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent.
    NeurIPS 2017.
"""

import torch
import numpy as np
from typing import List, Dict
from federated.server import FLServer
from models.ids_model import IDSModel


class MultiKrumServer(FLServer):
    """
    Multi-Krum robust aggregation.

    Args:
        n_malicious_assumed (f): Assumed number of malicious clients
        n_select (m): Number of updates to select for aggregation
    """

    def __init__(
        self,
        global_model, X_val, y_val, X_test, y_test,
        device="cpu", n_classes=2,
        n_malicious_assumed: int = 6,
        n_select: int = 14,
        **kwargs
    ):
        super().__init__(global_model, X_val, y_val, X_test, y_test,
                         device, n_classes)
        self.f        = n_malicious_assumed
        self.m        = n_select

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
        f = min(self.f, n - 2)  # Cannot exclude more than n-2 clients
        m = min(self.m, n)

        # Stack deltas as matrix [n, d]
        D = torch.stack(deltas)  # [n, d]

        # Pairwise squared L2 distances
        dist_matrix = torch.cdist(D.float(), D.float(), p=2).numpy()

        # Krum scores: for each client, sum of distances to (n-f-2) nearest neighbors
        k = n - f - 2
        k = max(1, k)
        krum_scores = np.zeros(n)
        for i in range(n):
            dists = np.sort(dist_matrix[i])
            krum_scores[i] = dists[1: k + 1].sum()  # Exclude self (index 0)

        # Select top-m clients with smallest Krum score
        selected_idx = np.argsort(krum_scores)[:m]
        selected_set = set(selected_idx.tolist())

        # Uniform weights for selected clients, 0 for others
        weights = [1.0 / m if i in selected_set else 0.0 for i in range(n)]

        # Detection: clients not selected are "detected" as malicious
        detected = [i not in selected_set for i in range(n)]

        # Trust scores: inverse of Krum scores (normalized)
        max_score = krum_scores.max() + 1e-8
        trust_scores = 1.0 - (krum_scores / max_score)

        return {
            "weights":            weights,
            "trust_scores":       trust_scores.tolist(),
            "detected_malicious": detected,
        }
