"""
Federated Learning Server Base Class.

The server orchestrates FL rounds:
  1. Broadcast global model to selected clients
  2. Collect client updates (gradient deltas)
  3. Apply defense/aggregation strategy
  4. Update global model
  5. Evaluate on validation set
"""

import torch
import torch.nn as nn
import numpy as np
import copy
import time
import logging
from typing import List, Dict, Optional, Tuple
from torch.utils.data import DataLoader, TensorDataset

from models.ids_model import IDSModel, build_model

logger = logging.getLogger(__name__)


class FLServer:
    """
    Base Federated Learning Server.

    Subclassed by each defense method to override aggregate().
    """

    def __init__(
        self,
        global_model: IDSModel,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        device: str = "cpu",
        n_classes: int = 2,
    ):
        self.global_model = global_model.to(device)
        self.device = device
        self.n_classes = n_classes

        # Evaluation datasets
        self.X_val  = torch.tensor(X_val,  dtype=torch.float32)
        self.y_val  = torch.tensor(y_val,  dtype=torch.long)
        self.X_test = torch.tensor(X_test, dtype=torch.float32)
        self.y_test = torch.tensor(y_test, dtype=torch.long)

        # History tracking (for convergence analysis)
        self.round_history: List[Dict] = []
        self.client_trust_history: List[Dict] = []  # Per-round trust scores

    # ─── Core FL Loop ──────────────────────────────────────────────────────────

    def run(
        self,
        clients: list,
        n_rounds: int = 50,
        local_epochs: int = 3,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        client_fraction: float = 1.0,
        random_state: int = 42,
        **kwargs
    ) -> Dict:
        """
        Run the complete FL training loop.

        Returns:
            Dictionary of final results and per-round history
        """
        rng = np.random.RandomState(random_state)
        n_clients = len(clients)
        n_select  = max(1, int(n_clients * client_fraction))

        logger.info(
            f"[{self.__class__.__name__}] Starting FL: "
            f"{n_rounds} rounds, {n_clients} clients, {n_select} selected/round"
        )
        t_start = time.time()

        for round_idx in range(n_rounds):
            t_round = time.time()

            # Select clients
            selected_idx = rng.choice(n_clients, n_select, replace=False)
            selected_clients = [clients[i] for i in selected_idx]
            true_labels = [clients[i].is_malicious for i in selected_idx]

            # Collect updates
            deltas, losses = [], []
            for client in selected_clients:
                delta, loss = client.local_train(
                    self.global_model,
                    local_epochs=local_epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                    **{k: v for k, v in kwargs.items() if k in ["prox_mu"]}
                )
                deltas.append(delta)
                losses.append(loss)

            # Aggregate (defense-specific)
            agg_result = self.aggregate(
                deltas=deltas,
                clients=selected_clients,
                client_indices=selected_idx.tolist(),
                true_malicious=true_labels,
                round_idx=round_idx,
                **kwargs
            )
            weights     = agg_result.get("weights", None)
            trust_scores= agg_result.get("trust_scores", None)
            detected    = agg_result.get("detected_malicious", [False] * len(selected_clients))

            # Update global model
            self._apply_aggregated_update(deltas, weights)

            # Evaluate
            val_metrics  = self.evaluate(self.X_val,  self.y_val,  "val")
            round_time   = time.time() - t_round

            # Detection metrics
            det_metrics = self._compute_detection_metrics(
                detected, true_labels, round_idx
            )

            round_record = {
                "round":       round_idx + 1,
                "train_loss":  float(np.mean(losses)),
                "val_loss":    val_metrics["loss"],
                "val_acc":     val_metrics["accuracy"],
                "round_time":  round_time,
                **det_metrics,
            }
            self.round_history.append(round_record)

            if trust_scores is not None:
                self.client_trust_history.append({
                    "round": round_idx + 1,
                    "trust_scores": {
                        selected_idx[i]: float(trust_scores[i])
                        for i in range(len(selected_clients))
                    }
                })

            if (round_idx + 1) % 10 == 0 or round_idx == 0:
                logger.info(
                    f"  Round {round_idx+1:3d}/{n_rounds} | "
                    f"Loss={round_record['train_loss']:.4f} | "
                    f"Val Acc={round_record['val_acc']:.4f} | "
                    f"DR={det_metrics.get('detection_rate', 0):.3f} | "
                    f"FPR={det_metrics.get('false_positive_rate', 0):.3f} | "
                    f"t={round_time:.1f}s"
                )

        # Final test evaluation
        test_metrics = self.evaluate(self.X_test, self.y_test, "test")
        total_time   = time.time() - t_start

        logger.info(
            f"[{self.__class__.__name__}] Done in {total_time:.1f}s | "
            f"Test Acc={test_metrics['accuracy']:.4f}"
        )

        return {
            "method":       self.__class__.__name__,
            "test_metrics": test_metrics,
            "round_history": self.round_history,
            "trust_history": self.client_trust_history,
            "total_time":   total_time,
        }

    # ─── To be overridden by subclasses ────────────────────────────────────────

    def aggregate(
        self,
        deltas: List[torch.Tensor],
        clients: list,
        client_indices: List[int],
        true_malicious: List[bool],
        round_idx: int,
        **kwargs
    ) -> Dict:
        """
        Aggregate client updates. Override in subclasses.

        Returns dict with:
          weights (list of floats or None for uniform)
          trust_scores (optional)
          detected_malicious (list of bool)
        """
        raise NotImplementedError

    # ─── Helpers ───────────────────────────────────────────────────────────────

    def _apply_aggregated_update(
        self,
        deltas: List[torch.Tensor],
        weights: Optional[List[float]]
    ):
        """Apply weighted average of deltas to global model."""
        if weights is None:
            weights = [1.0 / len(deltas)] * len(deltas)

        weights = np.array(weights, dtype=np.float64)
        weights = weights / weights.sum()

        device = self.device
        agg = torch.zeros_like(deltas[0]).to(device)
        for w, d in zip(weights, deltas):
            # Guard: replace any NaN/Inf in delta with zero (defensive only –
            # root cause is prevented by the adaptive batch-size fix in client.py)
            d_safe = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            agg += float(w) * d_safe.to(device)

        flat = self.global_model.get_flat_params()
        self.global_model.set_flat_params(flat + agg)

    def evaluate(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        split: str = "test",
        batch_size: int = 1024
    ) -> Dict[str, float]:
        """Evaluate global model on given data."""
        self.global_model.eval()
        dataset = TensorDataset(X, y)
        loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        all_logits, all_labels = [], []
        total_loss = 0.0
        criterion  = nn.CrossEntropyLoss()

        with torch.no_grad():
            for X_b, y_b in loader:
                X_b, y_b = X_b.to(self.device), y_b.to(self.device)
                logits = self.global_model(X_b)
                loss   = criterion(logits, y_b)
                total_loss += loss.item() * len(y_b)
                all_logits.append(logits.cpu())
                all_labels.append(y_b.cpu())

        logits = torch.cat(all_logits)
        labels = torch.cat(all_labels).numpy()
        preds  = logits.argmax(dim=1).numpy()
        probs  = torch.softmax(logits, dim=1).numpy()

        acc  = float((preds == labels).mean())
        loss = total_loss / len(labels)

        return {
            "accuracy":  acc,
            "loss":      loss,
            "preds":     preds,
            "labels":    labels,
            "probs":     probs,
            "split":     split,
        }

    def _compute_detection_metrics(
        self,
        detected: List[bool],
        true_malicious: List[bool],
        round_idx: int
    ) -> Dict[str, float]:
        """Compute poisoning detection rate and FPR."""
        if not any(true_malicious):
            return {"detection_rate": 0.0, "false_positive_rate": 0.0}

        true_pos = sum(d and t for d, t in zip(detected, true_malicious))
        false_pos = sum(d and not t for d, t in zip(detected, true_malicious))
        n_malicious = sum(true_malicious)
        n_benign    = len(true_malicious) - n_malicious

        dr  = true_pos / n_malicious if n_malicious > 0 else 0.0
        fpr = false_pos / n_benign    if n_benign   > 0 else 0.0
        return {"detection_rate": dr, "false_positive_rate": fpr}
