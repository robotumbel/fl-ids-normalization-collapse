"""
Dataset Loader for CICIoT and CICDAID datasets.
Handles loading, cleaning, normalization, and label encoding.

CICDAID note: Only Group A (CICFlowMeter / web-based) files are loaded to
maintain feature-space homogeneity. Group B (packet-level, 135-col schema)
is excluded by design.
"""

import os
import logging
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


# ── CICDAID Label mapping (Group A files only) ─────────────────────────────────
CICDAID_GROUP_A_FILES = {
    "BenignTraffic.pcap_Flow.csv":        0,   # Benign
    "DDoS-HTTP_Flood-.pcap_Flow.csv":     1,   # DDoS
    "DictionaryBruteForce.pcap_Flow.csv": 2,   # Brute Force
    "DoS-HTTP_Flood.pcap_Flow.csv":       3,   # DoS
}

CICDAID_DROP_COLS = {
    "Flow ID", "Src IP", "Src Port", "Dst IP",
    "Timestamp", "Label", "Dst Port", "y"
}

# Binary mapping
BINARY_MAP_CICDAID = {i: (0 if i == 0 else 1) for i in range(6)}
BINARY_MAP_CICIOT  = {"BENIGN": 0}  # everything else -> 1


def load_ciciot(
    path: str,
    task: str = "binary",
    max_samples: int = 300_000,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Load CICIoT2023 dataset.

    Returns:
        X: Feature matrix (n_samples, n_features)
        y: Label vector
        scaler: Fitted StandardScaler
    """
    logger.info("Loading CICIoT dataset...")
    df = pd.read_csv(path, low_memory=False)
    logger.info(f"  Raw shape: {df.shape}")

    # Drop rows with NaN/Inf
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    # Encode labels
    df["y"] = df["Label"].apply(
        lambda x: 0 if str(x).strip().upper() == "BENIGN" else 1
    )
    if task == "multiclass":
        attack_groups = {"BENIGN": 0}
        ddos_keys  = [k for k in df["Label"].unique() if "DDOS"  in str(k).upper()]
        dos_keys   = [k for k in df["Label"].unique() if "DOS"   in str(k).upper() and "DDOS" not in str(k).upper()]
        mirai_keys = [k for k in df["Label"].unique() if "MIRAI" in str(k).upper()]
        for k in ddos_keys:  attack_groups[k] = 1
        for k in dos_keys:   attack_groups[k] = 2
        for k in mirai_keys: attack_groups[k] = 3
        df["y"] = df["Label"].map(attack_groups).fillna(4).astype(int)

    # Select features
    feature_cols = [c for c in df.columns if c not in ["Label", "y", "Protocol Type"]]
    if "Protocol Type" in df.columns:
        df["Protocol_enc"] = pd.Categorical(df["Protocol Type"]).codes
        feature_cols.append("Protocol_enc")

    X = df[feature_cols].values.astype(np.float32)
    y = df["y"].values.astype(np.int64)

    # Subsample if necessary
    if len(X) > max_samples:
        idx = np.random.RandomState(random_state).permutation(len(X))[:max_samples]
        X, y = X[idx], y[idx]

    # Normalize
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    X = np.clip(X, -10, 10).astype(np.float32)

    logger.info(
        f"  Final shape: X={X.shape}, "
        f"y distribution: {dict(zip(*np.unique(y, return_counts=True)))}"
    )
    return X, y, scaler


def load_cicdaid(
    folder: str,
    task: str = "binary",
    max_samples_per_file: int = 50_000,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, list]:
    """
    Load CICDAID dataset using only Group A (CICFlowMeter / web-based) files.

    These four files share a consistent CICFlowMeter schema (~77 numeric features
    after dropping identifier columns) and cover the main web-facing attack types:
      - BenignTraffic          (label 0)
      - DDoS-HTTP_Flood        (label 1)
      - DictionaryBruteForce   (label 2)
      - DoS-HTTP_Flood         (label 3)

    Group B (packet-level, 135-col schema: Recon-*, SqlInjection, XSS, etc.) is
    intentionally excluded to maintain feature-space homogeneity.

    Returns:
        X, y, scaler, feature_names
    """
    logger.info("Loading CICDAID dataset (Group A / web-based files only)...")

    raw = []
    for fname, label in CICDAID_GROUP_A_FILES.items():
        fpath = os.path.join(folder, fname)
        if not os.path.exists(fpath):
            logger.warning(f"  File not found: {fpath}")
            continue
        try:
            df = pd.read_csv(fpath, low_memory=False, on_bad_lines="skip")
        except Exception as e:
            logger.error(f"  Error reading {fname}: {e}")
            continue
        df["y"] = label
        if len(df) > max_samples_per_file:
            df = df.sample(max_samples_per_file, random_state=random_state)
        raw.append(df)
        logger.info(f"  Loaded {fname}: {len(df)} rows, label={label}")

    if not raw:
        raise ValueError("No CICDAID Group A files loaded — check folder path")

    # Find numeric columns common to ALL loaded files (robust to minor schema diffs)
    def _num_cols(df_):
        return {
            c for c in df_.columns
            if c not in CICDAID_DROP_COLS
            and pd.api.types.is_numeric_dtype(df_[c])
        }

    common_cols = _num_cols(raw[0])
    for df in raw[1:]:
        common_cols &= _num_cols(df)
    feature_cols = sorted(common_cols)

    aligned = []
    for df in raw:
        sub = df[feature_cols + ["y"]].replace([np.inf, -np.inf], np.nan).dropna()
        aligned.append(sub)

    df_all = pd.concat(aligned, ignore_index=True)

    if len(df_all) == 0:
        raise ValueError("CICDAID: 0 samples after cleaning — check CSV files")

    X = df_all[feature_cols].values.astype(np.float32)
    y_mc = df_all["y"].values.astype(np.int64)

    # Convert to binary (benign=0 vs attack=1)
    if task == "binary":
        y = (y_mc > 0).astype(np.int64)
    else:
        y = y_mc

    # Shuffle
    rng = np.random.RandomState(random_state)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]

    # Normalize
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    X = np.clip(X, -10, 10).astype(np.float32)

    logger.info(
        f"  Final shape: X={X.shape}, "
        f"y distribution: {dict(zip(*np.unique(y, return_counts=True)))}"
    )
    return X, y, scaler, feature_cols


def load_dataset(
    name: str,
    task: str = "binary",
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42
) -> Dict:
    """
    Unified loader for all datasets.

    Returns dict with:
        X_train, y_train, X_val, y_val, X_test, y_test,
        scaler, n_features, n_classes
    """
    from config import DATASETS
    cfg = DATASETS[name]

    if name == "CICIoT":
        X, y, scaler = load_ciciot(
            cfg["path"], task=cfg["task"],
            max_samples=cfg["max_samples"],
            random_state=random_state
        )
    elif name == "CICDAID":
        X, y, scaler, feat_names = load_cicdaid(
            cfg["path"], task=cfg["task"],
            max_samples_per_file=cfg["max_samples_per_file"],
            random_state=random_state
        )
    elif name == "CICIoT_bal":
        X, y, scaler = load_ciciot(
            cfg["path"], task=cfg["task"],
            max_samples=cfg["max_samples"],
            random_state=random_state
        )
    elif name == "CICIoMT":
        X, y, scaler = load_ciciot(
            cfg["path"], task=cfg["task"],
            max_samples=cfg["max_samples"],
            random_state=random_state
        )
    else:
        raise ValueError(f"Unknown dataset: {name}")

    n_classes  = len(np.unique(y))
    n_features = X.shape[1]

    # Train / val / test split (stratified)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    val_frac = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=val_frac, random_state=random_state, stratify=y_train_val
    )

    logger.info(
        f"Dataset '{name}': train={len(X_train)}, val={len(X_val)}, "
        f"test={len(X_test)}, features={n_features}, classes={n_classes}"
    )
    return {
        "X_train": X_train, "y_train": y_train,
        "X_val":   X_val,   "y_val":   y_val,
        "X_test":  X_test,  "y_test":  y_test,
        "scaler":  scaler,
        "n_features": n_features,
        "n_classes":  n_classes,
        "name": name,
    }
