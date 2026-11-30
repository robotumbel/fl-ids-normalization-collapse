"""
Baseline 1: FedAvg — Standard Federated Averaging (McMahan et al., 2017).
No defense mechanism against data poisoning.
"""

import torch
import numpy as np
from typing import List, Dict
from federated.server import FLServer
from models.ids_model import IDSModel


class FedAvgServer(FLServer):
    """
    Vanilla FedAvg with no poisoning defense.

    Aggregation: uniform average of all client updates.
    This serves as the weakest baseline that is most vulnerable to attacks.
    """

    def __init__(self, global_model, X_val, y_val, X_test, y_test,
                 device="cpu", n_classes=2, **kwargs):
        super().__init__(global_model, X_val, y_val, X_test, y_test,
                         device, n_classes)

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
        # Weight by number of local samples (standard FedAvg)
        sample_counts = [c.n_samples for c in clients]
        total = sum(sample_counts)
        weights = [s / total for s in sample_counts]

        return {
            "weights":            weights,
            "trust_scores":       [1.0] * n,
            "detected_malicious": [False] * n,
        }
