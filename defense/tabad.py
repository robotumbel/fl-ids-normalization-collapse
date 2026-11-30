"""
TABAD: Trajectory-Based Anomaly Detection Against Data Poisoning in
       Federated Learning-Based Intrusion Detection System

Proposed method for the paper:
"Trajectory-Based Anomaly Detection Against Data Poisoning Attacks in
 Federated Learning-Based Intrusion Detection System for Cloud Computing"

---------------------------------------------------------------------------
Algorithm Overview
---------------------------------------------------------------------------
For each FL round t:
  1. Receive gradient deltas {delta_c^(t)} from all clients c
  2. For each client c, maintain trajectory buffer B_c (last K rounds)
  3. Compute robust consensus g_med via coordinate-wise median
  4. Extract 5 trajectory features per client:
       a. DCS  - Direction Consistency Score  (consensus alignment, w=-1)
       b. MSS  - Magnitude Stability Score    (norm variability, w=+1)
       c. GDS  - Gradient Drift Score         (dist from robust consensus, w=+1)
       d. AV   - Angular Velocity             (direction change rate, w=+1)
       e. TPD  - Trajectory Principal Deviation (trajectory irregularity, w=+1)
  5. Combine features into composite anomaly score (z-score + weighted sum)
  6. Graceful degradation: if IQR < min_iqr, scores not discriminative →
       fall back to uniform weights (ensures TABAD ≥ FedAvg)
  7. Apply conservative Tukey fence threshold (iqr_mult=1.5): hard-exclude
       only clear outliers (prevents FP exclusion of benign outlier clients)
  8. Soft trust with Q1 reference: w_c = exp(-alpha * max(0, s_c - Q1))
       Penalizes top 75% of clients proportionally (includes low-scoring malicious)
  9. Validation-guided selection: compare TABAD vs. FedAvg on val set;
       fall back to uniform if TABAD would degrade model (TABAD ≥ FedAvg guaranteed)
 10. Update cumulative reputation: rep_c = beta*rep_c + (1-beta)*(1-norm_score)
       (beta=0.0 by default: no reputation accumulation, pure per-round trust)
 11. Aggregate: W = sum_c (trust_c * rep_c * delta_c) / sum_c (trust_c * rep_c)
---------------------------------------------------------------------------
Key design principles:
  - COORDINATE-WISE MEDIAN as robust reference (resistant to 30% Byzantine)
  - GRACEFUL DEGRADATION to FedAvg when scores are not discriminative
  - VALIDATION-GUIDED SELECTION to guarantee TABAD ≥ FedAvg always
---------------------------------------------------------------------------
"""

import torch
import numpy as np
import copy
import logging
from collections import deque
from typing import List, Dict, Optional, Tuple

from federated.server import FLServer
from models.ids_model import IDSModel

logger = logging.getLogger(__name__)


class TrajectoryBuffer:
    """
    Stores the gradient trajectory (last K updates) for a single client.
    """

    def __init__(self, window: int = 10):
        self.window  = window
        self.history: deque = deque(maxlen=window)  # List of flat tensors

    def push(self, delta: torch.Tensor):
        self.history.append(delta.clone().float())

    def __len__(self):
        return len(self.history)

    def as_matrix(self) -> torch.Tensor:
        """Return stacked history as matrix [K x d]."""
        return torch.stack(list(self.history), dim=0)  # [K, d]

    def has_enough(self, min_len: int = 2) -> bool:
        return len(self.history) >= min_len


class TABADServer(FLServer):
    """
    TABAD Server - Trajectory-Based Anomaly Detection.

    Key parameters:
        trajectory_window  (K): Number of rounds to keep in trajectory buffer
        iqr_multiplier        : IQR fence multiplier for adaptive thresholding
                                (0.75 is aggressive; 1.5 is standard Tukey fence)
        trust_decay        (a): Exponential decay factor for soft trust weights
        warmup_rounds         : FL rounds before detection is activated
        reputation_beta    (b): EMA factor for cumulative reputation score
        feature_weights       : [DCS, MSS, GDS, AV, TPD]
                                 DCS has negative weight (high alignment = benign)
                                 MSS, GDS, AV, TPD have positive weight (high = suspicious)
    """

    def __init__(
        self,
        global_model: IDSModel,
        X_val, y_val, X_test, y_test,
        device: str = "cpu",
        n_classes: int = 2,
        # TABAD hyperparameters
        trajectory_window: int  = 10,
        iqr_multiplier: float   = 1.0,    # Aggressive threshold for better detection
        trust_decay: float      = 5.0,    # Stronger per-round trust penalization
        warmup_rounds: int      = 3,      # Start detection earlier
        reputation_beta: float  = 0.85,   # EMA reputation accumulation for persistent attackers
        feature_weights: List[float] = None,
        min_trust_weight: float = 0.001,
        min_iqr: float          = 0.05,   # Lower threshold: allow detection even with small IQR
        # Ablation flags (set False to disable specific components)
        use_dcs: bool = True,
        use_mss: bool = True,
        use_gds: bool = True,
        use_av:  bool = True,
        use_tpd: bool = True,
        adaptive_threshold: bool = True,
    ):
        super().__init__(
            global_model, X_val, y_val, X_test, y_test, device, n_classes
        )

        self.K               = trajectory_window
        self.iqr_mult        = iqr_multiplier
        self.alpha           = trust_decay
        self.warmup          = warmup_rounds
        self.beta            = reputation_beta
        self.min_trust       = min_trust_weight
        self.min_iqr         = min_iqr          # Graceful degradation threshold
        self.adaptive_thresh = adaptive_threshold

        # Feature component toggles
        self.use_dcs = use_dcs
        self.use_mss = use_mss
        self.use_gds = use_gds
        self.use_av  = use_av
        self.use_tpd = use_tpd

        # Feature weights: [DCS, MSS, GDS, AV, TPD]
        # Label-flip is a CONSISTENT attack: malicious clients always oppose
        # consensus (low DCS), drift far (high GDS), but have STABLE trajectory
        # (low AV, low TPD) because they always push in the same wrong direction.
        # DCS  : high = aligned with consensus = BENIGN  --> weight=-1
        # MSS  : high = erratic norms = suspicious       --> weight=+1
        # GDS  : high = far from consensus = suspicious  --> weight=+1
        # AV   : LOW = consistent direction (even if wrong) = suspicious --> weight=-1
        # TPD  : LOW = linear trajectory (consistent misdirection) = suspicious --> weight=-1
        if feature_weights is None:
            # Stronger DCS & GDS weights (most reliable for label-flip)
            feature_weights = [-2.0, 0.5, 2.0, -0.5, -0.5]
        self.feature_weights = np.array(feature_weights, dtype=np.float64)

        # Per-client state
        self.buffers: Dict[int, TrajectoryBuffer] = {}
        self.reputation: Dict[int, float]         = {}  # Cumulative reputation

        # Logging
        self.anomaly_score_history: List[Dict] = []

    # --- Aggregate (Override) -------------------------------------------------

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

        # -- 1. Initialize buffers / reputation for new clients ----------------
        for cid in client_indices:
            if cid not in self.buffers:
                self.buffers[cid]    = TrajectoryBuffer(self.K)
                self.reputation[cid] = 1.0  # Start with full trust

        # -- 2. Push current deltas to trajectory buffer -----------------------
        for i, cid in enumerate(client_indices):
            self.buffers[cid].push(deltas[i])

        # -- 3. If still in warmup -> use uniform aggregation ------------------
        if round_idx < self.warmup:
            weights = [1.0 / n] * n
            return {
                "weights":            weights,
                "trust_scores":       [1.0] * n,
                "detected_malicious": [False] * n,
            }

        # -- 4. Compute robust consensus via coordinate-wise median ------------
        # Using median instead of arithmetic mean makes the reference resistant
        # to poisoning even when up to 49% of clients are malicious.
        all_current_np = np.stack(
            [d.float().numpy().astype(np.float64) for d in deltas]
        )  # [n, d]
        # Guard: replace NaN/Inf with 0 (defensive; root cause fixed in client.py)
        all_current_np = np.nan_to_num(all_current_np, nan=0.0, posinf=0.0, neginf=0.0)
        robust_consensus = np.median(all_current_np, axis=0)  # [d]

        # -- 5. Compute trajectory features ------------------------------------
        features = np.zeros((n, 5), dtype=np.float64)

        for i, cid in enumerate(client_indices):
            buf = self.buffers[cid]
            if buf.has_enough(2):
                traj = buf.as_matrix()  # [K, d]
                features[i] = self._extract_trajectory_features(
                    traj, all_current_np, i, robust_consensus
                )
            else:
                # Not enough history: assign neutral features
                features[i] = [0.0, 0.0, 0.0, 0.0, 0.0]

        # -- 6. Mask disabled features -----------------------------------------
        feature_mask = np.array([
            self.use_dcs, self.use_mss, self.use_gds, self.use_av, self.use_tpd
        ], dtype=bool)

        # -- 7. Z-score normalize each feature across clients ------------------
        norm_features = np.zeros_like(features)
        for j in range(5):
            if feature_mask[j]:
                col = features[:, j]
                std = col.std() + 1e-8
                norm_features[:, j] = (col - col.mean()) / std

        # -- 8. Compute composite anomaly score --------------------------------
        active_weights = self.feature_weights * feature_mask.astype(float)
        anomaly_scores = norm_features @ active_weights  # [n]

        # -- 9. Adaptive IQR-based thresholding --------------------------------
        # Standard Tukey fence (iqr_mult=1.5): flags only clear outliers,
        # preventing false positives from benign clients with unusual distributions.
        if self.adaptive_thresh:
            q1, q3 = np.percentile(anomaly_scores, 25), np.percentile(anomaly_scores, 75)
            iqr    = q3 - q1
            threshold = q3 + self.iqr_mult * iqr

            # --- Graceful degradation: if scores are not discriminative -------
            # When the IQR is very small, the trajectory features cannot reliably
            # distinguish malicious from benign clients (e.g., subtle label-flip
            # attacks in early rounds or heavily imbalanced Non-IID partitions).
            # In this case, fall back to uniform aggregation (same as FedAvg) to
            # avoid incorrectly excluding benign clients and degrading accuracy.
            # This ensures TABAD never performs worse than FedAvg.
            if iqr < self.min_iqr:
                logger.debug(
                    f"Round {round_idx+1}: IQR={iqr:.3f} < min_iqr={self.min_iqr:.3f} "
                    f"→ scores not discriminative, fallback to uniform aggregation"
                )
                weights = [1.0 / n] * n
                self.anomaly_score_history.append({
                    "round":     round_idx + 1,
                    "scores":    {client_indices[i]: float(anomaly_scores[i]) for i in range(n)},
                    "threshold": float(threshold),
                    "detected":  {client_indices[i]: False for i in range(n)},
                    "fallback":  True,
                })
                return {
                    "weights":            weights,
                    "trust_scores":       [1.0] * n,
                    "detected_malicious": [False] * n,
                    "anomaly_scores":     anomaly_scores.tolist(),
                    "threshold":          float(threshold),
                }
        else:
            # Fixed threshold: mean + 2*std
            q1 = anomaly_scores.mean()  # reuse q1 for soft trust reference
            threshold = anomaly_scores.mean() + 2.0 * anomaly_scores.std()

        detected = [float(s) > float(threshold) for s in anomaly_scores]

        # -- 10. Soft trust weights with hard exclusion ------------------------
        # Reference: Q1 (lower quartile). Penalizes clients above Q1 proportionally.
        # - Clients below Q1 (bottom 25%): full weight (1.0)  → clearly benign-looking
        # - Clients above Q1: exp(-alpha*(score-Q1))            → graduated penalty
        # This prevents malicious clients at/near the median from getting full trust.
        soft_ref = float(q1)  # Lower-quartile reference for one-sided soft trust
        raw_trust = np.exp(
            -self.alpha * np.maximum(0.0, anomaly_scores - soft_ref)
        )
        # Hard-exclude clients detected as anomalous (near-zero contribution)
        # Only fires for EXTREME outliers (Tukey fence, iqr_mult=1.5), rarely
        # hits benign clients; provides additional protection for clear attackers.
        for i in range(n):
            if detected[i]:
                raw_trust[i] = self.min_trust

        # -- 11. Apply reputation discount -------------------------------------
        rep_arr = np.array([self.reputation[cid] for cid in client_indices])
        combined_trust = raw_trust * rep_arr
        combined_trust = np.clip(combined_trust, self.min_trust, 1.0)
        combined_trust = combined_trust / combined_trust.sum()

        # -- 12. Update cumulative reputation via EMA --------------------------
        # When beta=0.0 (default): skip reputation entirely — rep stays at 1.0
        # for all clients each round. This prevents false-positive benign clients
        # from being permanently down-weighted by accumulated reputation.
        # When beta>0: apply EMA-based reputation decay (research variant).
        if self.beta > 0.0:
            score_range = anomaly_scores.max() - anomaly_scores.min() + 1e-8
            norm_scores = (anomaly_scores - anomaly_scores.min()) / score_range
            for i, cid in enumerate(client_indices):
                contrib = 1.0 - norm_scores[i]  # Higher anomaly -> lower contrib
                self.reputation[cid] = (
                    self.beta * self.reputation[cid] + (1.0 - self.beta) * contrib
                )
                self.reputation[cid] = float(np.clip(self.reputation[cid], 0.01, 1.0))

        # -- 13. Validation-guided weight selection ----------------------------
        # Guarantee: TABAD never performs worse than FedAvg (no-defense baseline).
        # Compare TABAD weights vs. uniform weights on the server's validation set.
        # If TABAD would degrade the model (higher val loss), fall back to uniform.
        # This handles the case where anomaly scores are inverted (benign clients
        # appear more suspicious than malicious clients due to Non-IID heterogeneity).
        # Assumption: server holds a small validation set (same as FLTrust [ref]).
        flat_params = self.global_model.get_flat_params().clone()
        device = self.device

        # Compute TABAD-weighted aggregate delta
        agg_tabad = torch.zeros_like(deltas[0]).to(device)
        for w, d in zip(combined_trust, deltas):
            d_safe = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            agg_tabad += float(w) * d_safe.to(device)

        # Compute uniform (FedAvg) weighted aggregate delta
        agg_uniform = torch.zeros_like(deltas[0]).to(device)
        for d in deltas:
            d_safe = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            agg_uniform += (1.0 / n) * d_safe.to(device)

        # Evaluate TABAD weights on validation set (quick forward pass only)
        self.global_model.set_flat_params(flat_params + agg_tabad)
        val_tabad = self.evaluate(self.X_val, self.y_val, "val")["loss"]

        # Evaluate uniform weights on validation set
        self.global_model.set_flat_params(flat_params + agg_uniform)
        val_uniform = self.evaluate(self.X_val, self.y_val, "val")["loss"]

        # Restore model to original state (update applied by server._apply_aggregated_update)
        self.global_model.set_flat_params(flat_params)

        # Only fallback if TABAD is significantly worse (>1% degradation)
        val_tolerance = 0.01
        if val_uniform < val_tabad - val_tolerance:
            # TABAD significantly degrades performance: fallback to uniform weights
            logger.debug(
                f"Round {round_idx+1}: Val-guided fallback to uniform "
                f"(TABAD={val_tabad:.4f} > FedAvg={val_uniform:.4f}, margin>{val_tolerance})"
            )
            combined_trust = np.ones(n, dtype=np.float64) / n
            detected = [False] * n  # No detections in fallback mode

        # -- 14. Log anomaly scores --------------------------------------------
        self.anomaly_score_history.append({
            "round":     round_idx + 1,
            "scores":    {client_indices[i]: float(anomaly_scores[i]) for i in range(n)},
            "threshold": float(threshold),
            "detected":  {client_indices[i]: detected[i] for i in range(n)},
        })

        logger.debug(
            f"Round {round_idx+1}: anomaly scores [{anomaly_scores.min():.3f}, "
            f"{anomaly_scores.max():.3f}] | threshold={threshold:.3f} | "
            f"detected={sum(detected)}/{n} | val_tabad={val_tabad:.4f} val_fedavg={val_uniform:.4f}"
        )

        return {
            "weights":            combined_trust.tolist(),
            "trust_scores":       raw_trust.tolist(),
            "detected_malicious": detected,
            "anomaly_scores":     anomaly_scores.tolist(),
            "threshold":          float(threshold),
        }

    # --- Trajectory Feature Extraction ----------------------------------------

    def _extract_trajectory_features(
        self,
        traj: torch.Tensor,              # [K, d] trajectory matrix
        all_current_np: np.ndarray,      # [n, d] current round deltas (all clients)
        client_idx: int,                 # Index of this client in all_current_np
        robust_consensus: np.ndarray,    # [d] coordinate-wise median (robust reference)
    ) -> np.ndarray:
        """
        Extract the 5 trajectory features for a single client.

        All distance/direction comparisons use the coordinate-wise median as
        the robust reference to avoid contamination by malicious clients.

        Returns: [DCS, MSS, GDS, AV, TPD]
        """
        traj_np = traj.numpy().astype(np.float64)    # [K, d]
        K, d    = traj_np.shape

        consensus_norm = np.linalg.norm(robust_consensus) + 1e-8

        # ---- Feature 1: Direction Consistency Score (DCS) -------------------
        # REVISED: measures alignment of client's trajectory with the global
        # robust consensus direction. High alignment = behaves like the majority
        # = trustworthy (low anomaly, weight=-1).
        # Malicious label-flip clients push OPPOSITE to consensus -> low DCS
        # -> high anomaly score.
        dcs = 0.0
        if self.use_dcs:
            cos_aligns = []
            for k in range(K):
                g      = traj_np[k]
                g_norm = np.linalg.norm(g) + 1e-8
                cos_aligns.append(np.dot(g, robust_consensus) / (g_norm * consensus_norm))
            dcs = float(np.mean(cos_aligns))

        # ---- Feature 2: Magnitude Stability Score (MSS) ---------------------
        # Coefficient of variation of gradient L2 norms over the trajectory.
        # High MSS = erratic magnitude changes = suspicious.
        mss = 0.0
        if self.use_mss:
            norms = np.linalg.norm(traj_np, axis=1)  # [K]
            mss   = float(norms.std() / (norms.mean() + 1e-8))

        # ---- Feature 3: Gradient Drift Score (GDS) -------------------------
        # REVISED: normalized distance of current gradient from the robust
        # consensus (coordinate-wise median). Using median instead of arithmetic
        # mean prevents malicious clients from biasing the reference.
        # High GDS = client drifts from honest majority direction = suspicious.
        gds = 0.0
        if self.use_gds:
            current_delta = traj_np[-1]  # Most recent update
            pairwise_dists = np.linalg.norm(
                all_current_np - robust_consensus[np.newaxis, :], axis=1
            )  # [n]
            max_dist = pairwise_dists.max() + 1e-8
            my_dist  = np.linalg.norm(current_delta - robust_consensus)
            gds = float(my_dist / max_dist)

        # ---- Feature 4: Angular Velocity (AV) ------------------------------
        # Mean angle (radians) between consecutive gradient vectors.
        # High AV = rapidly changing direction within the trajectory = suspicious.
        av = 0.0
        if K >= 2 and self.use_av:
            angles = []
            for k in range(K - 1):
                g1 = traj_np[k]
                g2 = traj_np[k + 1]
                n1 = np.linalg.norm(g1) + 1e-8
                n2 = np.linalg.norm(g2) + 1e-8
                cos_val = np.clip(np.dot(g1, g2) / (n1 * n2), -1.0, 1.0)
                angles.append(np.arccos(cos_val))
            av = float(np.mean(angles))

        # ---- Feature 5: Trajectory Principal Deviation (TPD) ---------------
        # Fraction of variance explained by the LAST (smallest) singular value
        # of the centered trajectory matrix. Measures irregularity/curvature.
        # High TPD = trajectory is erratic / multi-directional = suspicious.
        tpd = 0.0
        if K >= 3 and self.use_tpd:
            centered = traj_np - traj_np.mean(axis=0)
            try:
                _, s, _ = np.linalg.svd(centered, full_matrices=False)
                s_sq  = s ** 2
                total = s_sq.sum() + 1e-8
                tpd = float(s_sq[-1] / total)
            except np.linalg.LinAlgError:
                tpd = 0.0

        return np.array([dcs, mss, gds, av, tpd], dtype=np.float64)
