"""
Federated Learning Client.

Each client:
  1. Receives global model from server
  2. Optionally applies data poisoning attack (malicious clients)
  3. Trains locally for E epochs
  4. Returns model update (gradient delta) to server
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import copy
import logging
from typing import Optional, Tuple, Dict

from models.ids_model import IDSModel, model_delta
from data.attack_injector import apply_attack

logger = logging.getLogger(__name__)


class FLClient:
    """
    Federated Learning Client with optional data poisoning capabilities.

    Args:
        client_id: Unique client identifier
        X: Local feature matrix
        y: Local labels
        is_malicious: Whether this client performs data poisoning
        attack_type: Type of attack ("label_flip" | "backdoor")
        poison_rate: Fraction of data to poison
        device: PyTorch device
    """

    def __init__(
        self,
        client_id: int,
        X: np.ndarray,
        y: np.ndarray,
        is_malicious: bool = False,
        attack_type: str = "label_flip",
        poison_rate: float = 0.3,
        device: str = "cpu",
        random_state: int = 42,
        **attack_kwargs
    ):
        self.client_id   = client_id
        self.is_malicious = is_malicious
        self.attack_type = attack_type
        self.poison_rate = poison_rate
        self.device      = device
        self.random_state = random_state
        self.attack_kwargs = attack_kwargs

        # Apply poisoning if malicious
        if is_malicious:
            X_p, y_p, mask = apply_attack(
                X, y,
                attack_type=attack_type,
                poison_rate=poison_rate,
                random_state=random_state,
                **attack_kwargs
            )
            self.X = X_p
            self.y = y_p
            self.poison_mask = mask
            logger.debug(
                f"Client {client_id} [MALICIOUS] poisoned "
                f"{mask.sum()}/{len(mask)} samples"
            )
        else:
            self.X = X
            self.y = y
            self.poison_mask = np.zeros(len(y), dtype=bool)

        # Training stats
        self.n_samples = len(self.X)
        self.train_losses: list = []

    # ─── Public API ────────────────────────────────────────────────────────────

    def local_train(
        self,
        global_model: IDSModel,
        local_epochs: int = 3,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        prox_mu: float = 0.0,    # FedProx proximal term (0 = FedAvg)
    ) -> Tuple[torch.Tensor, float]:
        """
        Perform local training and return gradient delta.

        Args:
            global_model: Current global model (will be deep-copied)
            prox_mu: FedProx mu; 0 disables proximal term

        Returns:
            (delta, avg_train_loss)
            delta: Flat tensor of parameter updates (local_params - global_params)
        """
        # Clone global model for local training
        local_model = copy.deepcopy(global_model).to(self.device)
        global_flat = local_model.get_flat_params().detach().clone()

        # Save global reference for proximal term
        global_params_ref = [p.detach().clone() for p in global_model.parameters()]

        # Build DataLoader
        loader = self._build_loader(batch_size)

        # Optimizer
        optimizer = optim.Adam(
            local_model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Loss function
        criterion = self._build_criterion()

        local_model.train()
        epoch_losses = []

        for epoch in range(local_epochs):
            batch_losses = []
            for X_b, y_b in loader:
                X_b = X_b.to(self.device)
                y_b = y_b.to(self.device)

                optimizer.zero_grad()
                logits = local_model(X_b)
                loss = criterion(logits, y_b)

                # FedProx proximal term
                if prox_mu > 0:
                    prox_loss = 0.0
                    for p, p_ref in zip(local_model.parameters(), global_params_ref):
                        prox_loss += ((p - p_ref.to(self.device)) ** 2).sum()
                    loss = loss + (prox_mu / 2) * prox_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(local_model.parameters(), 1.0)
                optimizer.step()
                batch_losses.append(loss.item())

            epoch_losses.append(np.mean(batch_losses))

        avg_loss = np.mean(epoch_losses)
        self.train_losses.append(avg_loss)

        # Compute delta: local_params - global_params
        local_flat = local_model.get_flat_params().detach()
        delta = local_flat - global_flat.to(self.device)

        return delta.cpu(), float(avg_loss)

    def evaluate(
        self,
        model: IDSModel,
        batch_size: int = 512
    ) -> Dict[str, float]:
        """Evaluate model on local data."""
        loader = self._build_loader(batch_size, shuffle=False)
        model.eval()
        all_preds, all_labels = [], []

        with torch.no_grad():
            for X_b, y_b in loader:
                logits = model(X_b.to(self.device))
                preds = logits.argmax(dim=1).cpu()
                all_preds.append(preds)
                all_labels.append(y_b)

        preds  = torch.cat(all_preds).numpy()
        labels = torch.cat(all_labels).numpy()
        acc = (preds == labels).mean()
        return {"accuracy": float(acc), "n_samples": self.n_samples}

    # ─── Private Helpers ───────────────────────────────────────────────────────

    def _build_loader(self, batch_size: int, shuffle: bool = True) -> DataLoader:
        X_t = torch.tensor(self.X, dtype=torch.float32)
        y_t = torch.tensor(self.y, dtype=torch.long)
        dataset = TensorDataset(X_t, y_t)
        # drop_last prevents a final batch of size=1 crashing BatchNorm1d.
        # Only activate when dataset is large enough that dropping the last
        # batch still leaves at least one full batch (len > batch_size).
        # For very small datasets (len <= batch_size) use the whole dataset
        # as one batch — BatchNorm handles batch_size > 1 correctly.
        n = len(dataset)
        if shuffle and n > batch_size:
            # Safe to drop last: there's at least one full batch remaining
            drop_last = True
            effective_bs = batch_size
        elif n > 1:
            # Small dataset: use all samples in one batch (no drop_last)
            # Clamp to max(n, 2) to guarantee BatchNorm gets >= 2 samples
            drop_last = False
            effective_bs = n  # single batch of all samples
        else:
            drop_last = False
            effective_bs = 1
        return DataLoader(dataset, batch_size=effective_bs, shuffle=shuffle,
                          num_workers=0, pin_memory=(self.device != "cpu"),
                          drop_last=drop_last)

    def _build_criterion(self):
        return nn.CrossEntropyLoss()

    def __repr__(self) -> str:
        tag = "MALICIOUS" if self.is_malicious else "benign"
        return f"FLClient(id={self.client_id}, [{tag}], n={self.n_samples})"


def create_clients(
    partitions,
    n_malicious: int,
    attack_type: str = "label_flip",
    poison_rate: float = 0.3,
    device: str = "cpu",
    random_state: int = 42,
    **attack_kwargs
) -> list:
    """
    Create a list of FL clients from data partitions.
    The first n_malicious clients are designated as malicious.
    """
    clients = []
    for i, (X, y) in enumerate(partitions):
        is_malicious = i < n_malicious
        client = FLClient(
            client_id=i,
            X=X, y=y,
            is_malicious=is_malicious,
            attack_type=attack_type,
            poison_rate=poison_rate,
            device=device,
            random_state=random_state + i,
            **attack_kwargs
        )
        clients.append(client)

    logger.info(
        f"Created {len(clients)} clients: "
        f"{n_malicious} malicious, {len(clients)-n_malicious} benign"
    )
    return clients
