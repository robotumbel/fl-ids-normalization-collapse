"""
Neural Network IDS Model for Federated Learning.

Architecture: Deep MLP with BatchNorm, Dropout, and Residual connections.
Designed for tabular network flow feature classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import copy


class ResidualBlock(nn.Module):
    """Residual block with BatchNorm and Dropout for tabular data."""

    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))


class IDSModel(nn.Module):
    """
    Deep MLP with Residual connections for Intrusion Detection.

    Architecture:
        Input → FC(256) + BN + ReLU → ResBlock(128) → ResBlock(64) → Output
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int = 2,
        hidden_dims: List[int] = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        self.n_features = n_features
        self.n_classes = n_classes

        # Input projection
        layers = [
            nn.Linear(n_features, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        ]

        # Hidden layers
        for i in range(len(hidden_dims) - 1):
            in_dim, out_dim = hidden_dims[i], hidden_dims[i + 1]
            layers += [
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]

        self.encoder = nn.Sequential(*layers)

        # Residual block at final hidden dim
        self.residual = ResidualBlock(hidden_dims[-1], dropout)

        # Classification head
        self.classifier = nn.Linear(hidden_dims[-1], n_classes)

        # Weight initialization
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        feat = self.residual(feat)
        return self.classifier(feat)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return penultimate layer features (for analysis)."""
        feat = self.encoder(x)
        return self.residual(feat)

    def get_parameters(self) -> List[torch.Tensor]:
        """Return list of all parameter tensors (flattened)."""
        return [p.detach().clone() for p in self.parameters()]

    def set_parameters(self, params: List[torch.Tensor]):
        """Set model parameters from a list of tensors."""
        with torch.no_grad():
            for p, new_p in zip(self.parameters(), params):
                p.copy_(new_p)

    def get_flat_params(self) -> torch.Tensor:
        """Return all parameters as a single flat vector."""
        return torch.cat([p.detach().view(-1) for p in self.parameters()])

    def set_flat_params(self, flat_params: torch.Tensor):
        """Set all parameters from a single flat vector."""
        offset = 0
        with torch.no_grad():
            for p in self.parameters():
                numel = p.numel()
                p.copy_(flat_params[offset: offset + numel].view(p.shape))
                offset += numel

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(
    n_features: int,
    n_classes: int = 2,
    hidden_dims: Optional[List[int]] = None,
    dropout: float = 0.3,
    device: str = "cpu"
) -> IDSModel:
    """Factory function for IDS model."""
    if hidden_dims is None:
        hidden_dims = [256, 128, 64]
    model = IDSModel(n_features, n_classes, hidden_dims, dropout)
    return model.to(device)


def model_delta(
    model_after: IDSModel,
    model_before: IDSModel
) -> torch.Tensor:
    """
    Compute gradient update (delta) between two model states.
    delta = params_after - params_before (as flat vector)
    """
    params_after  = torch.cat([p.detach().view(-1) for p in model_after.parameters()])
    params_before = torch.cat([p.detach().view(-1) for p in model_before.parameters()])
    return params_after - params_before


def aggregate_models(
    global_model: IDSModel,
    client_deltas: List[torch.Tensor],
    weights: Optional[List[float]] = None,
    device: str = "cpu"
) -> IDSModel:
    """
    Aggregate client updates into the global model (weighted FedAvg).

    Args:
        global_model: Current global model
        client_deltas: List of flat gradient deltas from each client
        weights: Aggregation weights (uniform if None)
    """
    if weights is None:
        weights = [1.0 / len(client_deltas)] * len(client_deltas)

    weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    weights_tensor = weights_tensor / weights_tensor.sum()  # Normalize

    # Weighted sum of deltas
    agg_delta = torch.zeros_like(client_deltas[0])
    for w, delta in zip(weights_tensor, client_deltas):
        agg_delta += w * delta.to(device)

    # Apply aggregated delta to global model
    new_global = copy.deepcopy(global_model)
    flat_global = new_global.get_flat_params()
    new_global.set_flat_params(flat_global + agg_delta)

    return new_global
