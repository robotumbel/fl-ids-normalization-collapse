"""
Data Poisoning Attack Implementations for Federated Learning.

Supported attacks:
  1. Label Flipping Attack  - flip attack labels to benign (most common in IDS)
  2. Backdoor Attack        - embed a trigger pattern and remap to target class
  3. Scaling Attack         - amplify gradient updates by a large factor (model poisoning)
"""

import numpy as np
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


def label_flip_attack(
    X: np.ndarray,
    y: np.ndarray,
    poison_rate: float = 0.3,
    flip_from: int = 1,
    flip_to: int = 0,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Label Flipping Attack: flip a fraction of 'flip_from' labels to 'flip_to'.

    In the IDS context, this means malicious clients relabel attack traffic
    as benign traffic, degrading the model's ability to detect intrusions.

    Returns:
        X_poisoned, y_poisoned, poison_mask (bool array)
    """
    rng = np.random.RandomState(random_state)
    y_poisoned = y.copy()
    poison_mask = np.zeros(len(y), dtype=bool)

    # Find indices of target class
    target_idx = np.where(y == flip_from)[0]
    n_poison = int(len(target_idx) * poison_rate)

    if n_poison == 0:
        logger.warning(f"Label flip: no samples of class {flip_from} found.")
        return X, y_poisoned, poison_mask

    selected = rng.choice(target_idx, n_poison, replace=False)
    y_poisoned[selected] = flip_to
    poison_mask[selected] = True

    logger.debug(
        f"Label Flip Attack: flipped {n_poison}/{len(target_idx)} "
        f"samples ({flip_from}→{flip_to})"
    )
    return X, y_poisoned, poison_mask


def backdoor_attack(
    X: np.ndarray,
    y: np.ndarray,
    poison_rate: float = 0.3,
    target_label: int = 0,
    trigger_feat_idx: Optional[np.ndarray] = None,
    trigger_value: float = 5.0,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Backdoor Attack: embed a trigger pattern in features and assign target label.

    The trigger overwrites a fixed set of features with a constant value.
    During inference, any sample with the trigger is classified as target_label.

    Returns:
        X_poisoned, y_poisoned, poison_mask
    """
    rng = np.random.RandomState(random_state)
    n_samples, n_features = X.shape

    # Default trigger: use last 5% of features as trigger features
    if trigger_feat_idx is None:
        n_trigger = max(1, int(n_features * 0.05))
        trigger_feat_idx = np.arange(n_features - n_trigger, n_features)

    X_poisoned = X.copy()
    y_poisoned = y.copy()
    poison_mask = np.zeros(n_samples, dtype=bool)

    # Select random samples to poison
    n_poison = int(n_samples * poison_rate)
    selected = rng.choice(n_samples, n_poison, replace=False)

    # Embed trigger
    X_poisoned[selected][:, trigger_feat_idx] = trigger_value
    y_poisoned[selected] = target_label
    poison_mask[selected] = True

    logger.debug(
        f"Backdoor Attack: poisoned {n_poison} samples → label {target_label}, "
        f"trigger features: {trigger_feat_idx[:3]}..."
    )
    return X_poisoned, y_poisoned, poison_mask


def apply_attack(
    X: np.ndarray,
    y: np.ndarray,
    attack_type: str,
    poison_rate: float = 0.3,
    random_state: int = 42,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Unified attack dispatcher.

    Args:
        attack_type: "label_flip" | "backdoor"
        poison_rate: Fraction of data to poison

    Returns:
        X_poisoned, y_poisoned, poison_mask
    """
    if attack_type == "label_flip":
        return label_flip_attack(
            X, y,
            poison_rate=poison_rate,
            flip_from=kwargs.get("flip_from", 1),
            flip_to=kwargs.get("flip_to", 0),
            random_state=random_state
        )
    elif attack_type == "backdoor":
        return backdoor_attack(
            X, y,
            poison_rate=poison_rate,
            target_label=kwargs.get("backdoor_target", 0),
            random_state=random_state
        )
    else:
        raise ValueError(f"Unknown attack type: {attack_type}")
