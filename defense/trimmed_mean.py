"""
Baseline 3: Coordinate-Wise Trimmed Mean (Yin et al., 2018).

For each coordinate, sort the values across clients, trim the largest
and smallest β fraction, and compute the mean of the remaining values.

Reference:
    Yin, D., Chen, Y., Kannan, R., & Bartlett, P. (2018).
    Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates.
    ICML 2018.
"""

import torch
import numpy as np
from typing import List, Dict
from federated.server import FLServer


class TrimmedMeanServer(FLServer):
    """
    Coordinate-Wise Trimmed Mean aggregation.

    Args:
        trim_ratio (β): Fraction of clients to trim from each extreme.
                        E.g., 0.1 trims 10% from each side.
    """

    def __init__(
        self,
        global_model, X_val, y_val, X_test, y_test,
        device="cpu", n_classes=2,
        trim_ratio: float = 0.1,
        **kwargs
    ):
        super().__init__(global_model, X_val, y_val, X_test, y_test,
                         device, n_classes)
        self.beta = trim_ratio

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
        n_trim = int(np.floor(self.beta * n))
        n_keep = n - 2 * n_trim
        if n_keep <= 0:
            n_trim = 0
            n_keep = n

        # Stack: [n, d]
        D = torch.stack(deltas).numpy().astype(np.float64)

        # Coordinate-wise trimmed mean
        D_sorted = np.sort(D, axis=0)
        if n_trim > 0:
            D_trimmed = D_sorted[n_trim: n + n_trim - 2 * n_trim + n_trim]
            # More precisely:
            D_trimmed = D_sorted[n_trim: n - n_trim]
        else:
            D_trimmed = D_sorted

        agg = D_trimmed.mean(axis=0)

        # Override _apply_aggregated_update by directly applying agg delta
        # We do this by returning equal weights and patching the agg vector
        # Actually: return the trimmed mean as a "virtual" single delta
        # We set weights to 0 for all clients and add the agg externally
        # Simpler: compute weights that reproduce the trimmed mean

        # Identify which clients contributed to the trimmed set
        # (those within the kept range for majority of coordinates)
        contributed = np.zeros(n, dtype=int)
        for coord in range(D.shape[1]):
            sorted_idx = np.argsort(D[:, coord])
            kept_idx   = sorted_idx[n_trim: n - n_trim] if n_trim > 0 else sorted_idx
            contributed[kept_idx] += 1

        # Clients contributing to more coordinates → higher weight
        contrib_frac  = contributed / D.shape[1]
        weights = contrib_frac / (contrib_frac.sum() + 1e-8)

        # Detection: clients with very low contribution
        threshold = np.percentile(contrib_frac, 25)
        detected  = [float(contrib_frac[i]) < threshold for i in range(n)]

        return {
            "weights":            weights.tolist(),
            "trust_scores":       contrib_frac.tolist(),
            "detected_malicious": detected,
            "_agg_delta":         torch.tensor(agg, dtype=torch.float32),
        }

    def _apply_aggregated_update(self, deltas, weights):
        """Override to use the trimmed mean directly."""
        n = len(deltas)
        D = torch.stack(deltas).numpy().astype(np.float64)
        n_trim = int(np.floor(self.beta * n))

        D_sorted = np.sort(D, axis=0)
        if n_trim > 0 and n - 2 * n_trim > 0:
            D_trimmed = D_sorted[n_trim: n - n_trim]
        else:
            D_trimmed = D_sorted
        agg = torch.tensor(D_trimmed.mean(axis=0), dtype=torch.float32).to(self.device)

        flat = self.global_model.get_flat_params()
        self.global_model.set_flat_params(flat + agg)
