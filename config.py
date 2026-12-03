"""
Configuration file for Trajectory-Based Anomaly Detection Against Data Poisoning
in Federated Learning-Based Intrusion Detection System for Cloud Computing
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional

# ─── Base Paths ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# ─── Dataset Configurations ────────────────────────────────────────────────────
DATASETS = {
    "CICIoT": {
        "path": os.path.join(DATASET_DIR, "CICIoT", "Merged01.csv"),
        "label_col": "Label",
        "drop_cols": [],
        "label_map": {
            "BENIGN": 0,
            # DDoS attacks → 1
            "DDOS-ICMP_FLOOD": 1, "DDOS-UDP_FLOOD": 1, "DDOS-TCP_FLOOD": 1,
            "DDOS-SYN_FLOOD": 1, "DDOS-RSTFINFLOOD": 1, "DDOS-PSHACK_FLOOD": 1,
            "DDOS-SYNONYMOUSIP_FLOOD": 1, "DDOS-ICMP_FRAGMENTATION": 1,
            "DDOS-ACK_FRAGMENTATION": 1, "DDOS-UDP_FRAGMENTATION": 1,
            "DDOS-SLOWLORIS": 1,
            # DoS attacks → 2
            "DOS-UDP_FLOOD": 2, "DOS-TCP_FLOOD": 2, "DOS-SYN_FLOOD": 2,
            "DOS-HTTP_FLOOD": 2,
            # Mirai botnet → 3
            "MIRAI-GREETH_FLOOD": 3, "MIRAI-UDPPLAIN": 3, "MIRAI-GREIP_FLOOD": 3,
            # Other threats → 4
            "RECON-PINGSWEEP": 4, "RECON-PORTSCAN": 4, "RECON-HOSTDISCOVERY": 4,
            "BRUTEFORCE": 4, "BRUTEFORCE-XML": 4,
        },
        "binary_label_map": None,  # Set benign=0, attack=1 dynamically
        "n_features": 39,
        "task": "binary",  # "binary" or "multiclass"
        "max_samples": 300000,
    },
    "CICIoT_bal": {
        "path": os.path.join(DATASET_DIR, "CICIoT_balanced", "ciciot2023_balanced_binary.csv"),
        "label_col": "Label",
        "drop_cols": [],
        "label_map": None,
        "binary_label_map": None,
        "n_features": 39,
        "task": "binary",
        "max_samples": 200000,
    },

    "CICIoMT": {
        "path": os.path.join(DATASET_DIR, "CICIoMT", "merged_train_ciciomt_shuffled_balanced.csv"),
        "label_col": "Label",
        "drop_cols": [],
        "label_map": {
            "Benign": 0,
            # DDoS/DoS attacks → 1
            "MQTT-DDoS-Publish_Flood": 1, "MQTT-DDoS-Connect_Flood": 1,
            "TCP_IP-DDoS-SYN": 1, "TCP_IP-DDoS-UDP": 1,
            "TCP_IP-DDoS-TCP": 1, "TCP_IP-DDoS-ICMP": 1,
            "TCP_IP-DoS-SYN": 1, "TCP_IP-DoS-UDP": 1,
            "TCP_IP-DoS-TCP": 1, "TCP_IP-DoS-ICMP": 1,
            "MQTT-DoS-Publish_Flood": 1, "MQTT-DoS-Connect_Flood": 1,
            # Recon → 2
            "Recon-Port_Scan": 2, "Recon-OS_Scan": 2,
            "Recon-Ping_Sweep": 2, "Recon-VulScan": 2,
            # Other → 3
            "ARP_Spoofing": 3, "MQTT-Malformed_Data": 3,
        },
        "binary_label_map": None,
        "n_features": 39,
        "task": "binary",
        "max_samples": 168000,
    },
    "CICDAID": {
        "path": os.path.join(DATASET_DIR, "CICDAID"),  # folder of CSVs
        "label_col": "Label",
        "drop_cols": ["Flow ID", "Src IP", "Src Port", "Dst IP", "Timestamp"],
        "file_label_map": {
            "BenignTraffic.pcap_Flow.csv": 0,
            "DDoS-HTTP_Flood-.pcap_Flow.csv": 1,
            "DictionaryBruteForce.pcap_Flow.csv": 2,
            "DoS-HTTP_Flood.pcap_Flow.csv": 3,
            "Recon-HostDiscovery.csv": 4,
            "Recon-PingSweep.csv": 4,
            "Recon-PortScan.csv": 4,
            "SqlInjection.csv": 5,
            "Uploading_Attack.csv": 5,
            "VulnerabilityScan.csv": 4,
            "XSS.csv": 5,
        },
        "n_features": 75,   # after dropping non-numeric/id columns
        "task": "binary",
        "max_samples_per_file": 50000,
    },
}

# ─── Federated Learning Hyperparameters ────────────────────────────────────────
@dataclass
class FLConfig:
    n_clients: int = 20              # Total number of FL clients
    n_malicious: int = 6             # Number of malicious (poisoning) clients (30%)
    n_rounds: int = 50               # Number of FL communication rounds
    local_epochs: int = 3            # Local training epochs per round
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adam"          # "adam" | "sgd"
    lr_scheduler: bool = True
    lr_decay_step: int = 10
    lr_decay_gamma: float = 0.7
    client_fraction: float = 1.0     # Fraction of clients selected per round
    iid: bool = False                # IID or non-IID data partitioning
    alpha: float = 0.5               # Dirichlet α for non-IID split
    participation_rate: float = 1.0  # All clients participate every round

# ─── Model Architecture ────────────────────────────────────────────────────────
@dataclass
class ModelConfig:
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128, 64])
    dropout: float = 0.3
    batch_norm: bool = True
    activation: str = "relu"         # "relu" | "leaky_relu" | "elu"
    n_classes: int = 2               # 2 for binary, >2 for multiclass

# ─── Attack (Data Poisoning) Configuration ─────────────────────────────────────
@dataclass
class AttackConfig:
    attack_type: str = "label_flip"  # "label_flip" | "backdoor" | "scaling"
    poison_rate: float = 0.3         # Fraction of local data to poison
    flip_from: int = 1               # Label to flip FROM (attack)
    flip_to: int = 0                 # Label to flip TO (benign)
    backdoor_trigger: str = "feature_perturbation"  # Backdoor trigger type
    backdoor_target: int = 0         # Backdoor target label
    scale_factor: float = 10.0       # Scaling attack factor

# ─── TABAD (Proposed Method) Configuration ─────────────────────────────────────
@dataclass
class TABADConfig:
    trajectory_window: int = 10      # K: history window of gradient trajectories
    n_components: int = 5            # Trajectory feature dimensions
    iqr_multiplier: float = 1.5      # Tukey fence (conservative, prevents FP hard-exclusion)
    trust_decay: float = 5.0         # alpha: per-round trust decay factor (exp(-alpha*delta))
    warmup_rounds: int = 3           # Rounds before activating detection
    reputation_beta: float = 0.0     # 0.0 = pure per-round trust (no cumulative memory)
    # Feature weights: [DCS, MSS, GDS, AV, TPD]
    feature_weights: List[float] = field(
        default_factory=lambda: [-1.0, 1.0, 1.0, 1.0, 1.0]
    )
    min_trust_weight: float = 0.001  # Hard-exclusion floor for detected clients
    min_iqr: float = 0.5             # Graceful degradation: fallback to uniform if IQR < min_iqr
    update_reputation: bool = False  # Disabled: pure per-round detection

# ─── Defense Configurations ────────────────────────────────────────────────────
@dataclass
class KrumConfig:
    n_select: int = 14               # Number of clients to select (n - f)
    multi_krum: bool = True

@dataclass
class TrimmedMeanConfig:
    # Yin et al. (2018) require beta >= the Byzantine fraction for the
    # robustness guarantee to hold. The threat model sets n_malicious = 6 of
    # n_clients = 20, so beta = 0.30; at beta = 0.10 the rule would trim 2 of
    # 6 attackers per side and its own guarantee would be void by
    # construction. Keep this equal to FLConfig.n_malicious / n_clients.
    trim_ratio: float = 0.3          # Fraction trimmed from each side

@dataclass
class FLTrustConfig:
    server_data_fraction: float = 0.01  # Fraction of data server holds
    cos_threshold: float = 0.0       # Trust threshold (0 = no trust if negative cosine)

@dataclass
class FLAMEConfig:
    # sigma = noise_lambda * S_t (S_t = median update norm), FLAME Sec 4.3
    noise_lambda: float = 0.001
    # None = FLAME's own rule, floor(n_clients / 2) + 1, which makes the
    # accepted HDBSCAN cluster a majority of the clients by construction.
    min_cluster_size: Optional[int] = None

# ─── Evaluation Configuration ──────────────────────────────────────────────────
@dataclass
class EvalConfig:
    n_runs: int = 10                 # Seeds for statistical validation
    seeds: List[int] = field(
        default_factory=lambda: [42, 123, 456, 789, 1234,
                                 2024, 7, 99, 555, 888]
    )
    # Poisoning rates to test
    poison_rates: List[float] = field(
        default_factory=lambda: [0.1, 0.2, 0.3, 0.4]
    )
    # Malicious client fractions to test
    malicious_fractions: List[float] = field(
        default_factory=lambda: [0.1, 0.2, 0.3, 0.4]
    )
    save_interval: int = 5           # Save checkpoint every N rounds
    verbose: bool = True

# ─── Ablation Study Configuration ──────────────────────────────────────────────
ABLATION_VARIANTS = {
    "TABAD-Full":     {"use_dcs": True,  "use_mss": True,  "use_gds": True,  "use_av": True,  "use_tpd": True,  "adaptive_threshold": True},
    "w/o-DCS":        {"use_dcs": False, "use_mss": True,  "use_gds": True,  "use_av": True,  "use_tpd": True,  "adaptive_threshold": True},
    "w/o-MSS":        {"use_dcs": True,  "use_mss": False, "use_gds": True,  "use_av": True,  "use_tpd": True,  "adaptive_threshold": True},
    "w/o-GDS":        {"use_dcs": True,  "use_mss": True,  "use_gds": False, "use_av": True,  "use_tpd": True,  "adaptive_threshold": True},
    "w/o-AV":         {"use_dcs": True,  "use_mss": True,  "use_gds": True,  "use_av": False, "use_tpd": True,  "adaptive_threshold": True},
    "w/o-TPD":        {"use_dcs": True,  "use_mss": True,  "use_gds": True,  "use_av": True,  "use_tpd": False, "adaptive_threshold": True},
    "Fixed-Threshold":{"use_dcs": True,  "use_mss": True,  "use_gds": True,  "use_av": True,  "use_tpd": True,  "adaptive_threshold": False},
}

# ─── Method Registry ───────────────────────────────────────────────────────────
METHODS = ["TABAD", "FedAvg", "MultiKrum", "TrimmedMean", "FLTrust", "FLAME"]
METHOD_COLORS = {
    "TABAD":        "#E74C3C",   # Red - proposed
    "FedAvg":       "#95A5A6",   # Gray
    "MultiKrum":    "#3498DB",   # Blue
    "TrimmedMean":  "#2ECC71",   # Green
    "FLTrust":      "#F39C12",   # Orange
    "FLAME":        "#9B59B6",   # Purple
}
METHOD_MARKERS = {
    "TABAD":       "D",
    "FedAvg":      "o",
    "MultiKrum":   "s",
    "TrimmedMean": "^",
    "FLTrust":     "v",
    "FLAME":       "p",
}

# ─── Global Instances ──────────────────────────────────────────────────────────
FL_CONFIG     = FLConfig()
MODEL_CONFIG  = ModelConfig()
ATTACK_CONFIG = AttackConfig()
TABAD_CONFIG  = TABADConfig()
KRUM_CONFIG   = KrumConfig()
TRIMMED_CONFIG = TrimmedMeanConfig()
FLTRUST_CONFIG = FLTrustConfig()
FLAME_CONFIG  = FLAMEConfig()
EVAL_CONFIG   = EvalConfig()
