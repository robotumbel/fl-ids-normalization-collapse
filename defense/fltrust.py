"""
Baseline 4: FLTrust (Cao et al., 2022).

The server maintains a small clean root dataset and computes a trust score
for each client update based on cosine similarity between the client's
gradient and the server's own gradient computed on the root dataset.

Updates are reweighted by their trust scores (ReLU-clipped cosine similarity)
and normalized.

Reference:
    Cao, X., Fang, M., Liu, J., & Gong, N. Z. (2022).
    FLTrust: Byzantine-Robust Federated Learning via Trust Bootstrapping.
    NDSS 2022.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy
import logging
from typing import List, Dict
from torch.utils.data import DataLoader, TensorDataset

from federated.server import FLServer
from models.ids_model import IDSModel

logger = logging.getLogger(__name__)


class FLTrustServer(FLServer):
    """
    FLTrust with server-side root dataset for trust bootstrapping.
    """

    def __init__(
        self,
        global_model, X_val, y_val, X_test, y_test,
        device="cpu", n_classes=2,
        X_root=None, y_root=None,
        server_lr: float = 1e-3,
        cos_threshold: float = 0.0,
        **kwargs
    ):
        super().__init__(global_model, X_val, y_val, X_test, y_test,
                         device, n_classes)
        assert X_root is not None, "FLTrust requires server root dataset"
        self.X_root = torch.tensor(X_root, dtype=torch.float32)
        self.y_root = torch.tensor(y_root, dtype=torch.long)
        self.server_lr   = server_lr
        self.cos_thresh  = cos_threshold

    def aggregate(
        self,
        deltas: List[torch.Tensor],
        clients: list,
        client_indices: List[int],
        true_malicious: List[bool],
        round_idx: int,
        **kwargs
    ) -> Dict:
        # ── 1. Compute server's own gradient update on root dataset ──────────
        # local_epochs is a NAMED parameter of FLServer.run(), so it never
        # arrives in **kwargs; without the explicit pass-through below the
        # server trained its root model for one epoch against the clients'
        # three. The server loop now forwards it.
        server_delta = self._compute_server_delta(
            local_epochs=kwargs.get("local_epochs", 3),
            batch_size=kwargs.get("batch_size", 256)
        )

        server_flat = server_delta.to(self.device)
        server_norm = server_flat.norm() + 1e-8

        # ── 2. Normalize all client deltas to unit scale of server delta ─────
        n = len(deltas)
        trust_scores   = np.zeros(n)
        scaled_deltas  = []

        for i, delta in enumerate(deltas):
            d_flat  = delta.to(self.device).float()
            d_norm  = d_flat.norm() + 1e-8
            # Cosine similarity
            cos_sim = torch.dot(server_flat / server_norm, d_flat / d_norm).item()
            ts = max(cos_sim, self.cos_thresh)   # ReLU clipping
            trust_scores[i] = ts
            # Scale client delta to server's magnitude
            scaled = (d_flat / d_norm) * server_norm
            scaled_deltas.append(scaled * ts)

        # ── 3. Normalize by sum of trust scores ──────────────────────────────
        ts_sum = trust_scores.sum() + 1e-8
        weights = (trust_scores / ts_sum).tolist()

        # The FLTrust update is the trust-weighted mean of the MAGNITUDE-
        # NORMALISED deltas, not of the raw ones:
        #     g = ( sum_i TS_i * (||g_0||/||g_i||) * g_i ) / sum_i TS_i
        # scaled_deltas already carries TS_i * (||g_0||/||g_i||) * g_i.
        if scaled_deltas:
            agg = torch.stack(scaled_deltas).sum(dim=0) / float(ts_sum)
        else:
            agg = torch.zeros_like(server_flat)
        self._fltrust_agg = agg.detach().cpu()

        # ── 4. Detect suspicious clients (trust score ≤ threshold) ───────────
        detected = [trust_scores[i] <= self.cos_thresh for i in range(n)]

        return {
            "weights":            weights,
            "trust_scores":       trust_scores.tolist(),
            "detected_malicious": detected,
            "_agg_delta":         self._fltrust_agg,
        }

    def _apply_aggregated_update(self, deltas, weights):
        """Apply the FLTrust update: magnitude-normalised, trust-weighted.

        Without this override the base class averages the RAW deltas, which
        discards the magnitude normalisation that defines the rule.
        """
        agg = getattr(self, "_fltrust_agg", None)
        if agg is None:
            return super()._apply_aggregated_update(deltas, weights)
        agg = torch.nan_to_num(agg.to(self.device),
                               nan=0.0, posinf=0.0, neginf=0.0)
        flat = self.global_model.get_flat_params()
        self.global_model.set_flat_params(flat + agg)

    def _compute_server_delta(
        self,
        local_epochs: int = 1,
        batch_size: int = 256
    ) -> torch.Tensor:
        """Compute server gradient update on root dataset."""
        server_model = copy.deepcopy(self.global_model).to(self.device)
        global_flat  = server_model.get_flat_params().detach().clone()

        optimizer = optim.Adam(server_model.parameters(), lr=self.server_lr)
        criterion = nn.CrossEntropyLoss()
        dataset   = TensorDataset(self.X_root, self.y_root)
        loader    = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        server_model.train()
        for _ in range(local_epochs):
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = criterion(server_model(Xb), yb)
                loss.backward()
                optimizer.step()

        local_flat = server_model.get_flat_params().detach()
        return (local_flat - global_flat).cpu()
