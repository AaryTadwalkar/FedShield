"""
config.py — Shared configuration loader and defaults for FedShield Stage 1 generator.

What this file does:
    Loads the declarative dataset configuration from configs/dataset_v1.json and
    exposes canonical constants (banks, segments, 6 FedShield fraud patterns,
    structural thresholds, drift periods, and output paths) as a single source
    of truth across genuine.py, fraud_scenarios.py, partition.py, profiling.py,
    and __main__.py.

Overall design:
    Pure configuration module with load_config() to support custom JSON config
    files or seed overrides from CLI while preserving importable module defaults.

Elements:
    load_config(config_path=None, seed_override=None) -> dict
    Module constants: SEED, GENERATOR_VERSION, DATASET_VERSION, SCHEMA_VERSION,
    GENERATION_DATE, CURRENCY, POPULATION_TAG, POPULATION_ROLE,
    INDEPENDENT_FRAUD_SENDERS, GENERATION_START/END, PERIOD_LABELS, PERIOD_BOUNDS,
    PERIOD_VOLUME_WEIGHTS, PERIOD_AMOUNT_SCALE, PERIOD_UPI_DRIFT,
    TRANSACTION_TYPES, MERCHANT_CATEGORIES, MERCHANT_WEIGHTS_BY_TYPE,
    CUSTOMER_SEGMENTS, SEGMENT_NAMES, BANKS, BANK_NAMES, FRAUD_SCENARIO_NAMES,
    TARGET_ACCOUNTS, FRAUD_PREVALENCE_*, GENUINE_*, LEGIT_*, OVERLAP_*,
    FANOUT_*, FANIN_*, MULE_*, ROOT_DIR, RAW_DIR, VERSION_DIR, SCHEMA_PATH,
    DOCS_DIR, PLOTS_DIR, TRANSACTIONS_PATH, ACCOUNTS_PATH, NOTES_PATH,
    DEFAULT_RESEARCH_CONFIG_PATH.

Final output:
    Validated config dict and frozen module-level constants; no runtime writes.
"""

import json
import os
from copy import deepcopy
from datetime import datetime
from typing import Optional

_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
DEFAULT_CONFIG_PATH = os.path.join(_ROOT, "configs", "dataset_v1.json")
DEFAULT_RESEARCH_CONFIG_PATH = os.path.join(_ROOT, "configs", "dataset_research_v1.json")


def load_config(
    config_path: Optional[str] = None,
    seed_override: Optional[int] = None,
) -> dict:
    """
    Load and validate the JSON generation configuration file.

    Use:
        Enables configurable, seed-reproducible dataset runs via CLI or tests.
    How it works:
        Reads JSON from config_path (default configs/dataset_v1.json), optionally
        overrides seed, and returns a deep copy.
    Concepts:
        Externalized configuration for deterministic ML data engineering.
    Places used:
        data/generators/config.py (module defaults), data/generators/__main__.py.
    Output:
        Before: path to JSON config file on disk.
        After: validated dict with all dataset_v1 parameters.
    """
    path = config_path or DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        cfg = deepcopy(json.load(fh))
    if seed_override is not None:
        cfg["seed"] = int(seed_override)
    return cfg


_CFG = load_config()

# ── Reproducibility & versioning ────────────────────────────────────────────
SEED = int(_CFG["seed"])
GENERATOR_VERSION = str(_CFG["generator_version"])
DATASET_VERSION = str(_CFG["dataset_version"])
SCHEMA_VERSION = str(_CFG["schema_version"])
GENERATION_DATE = str(_CFG["generation_date"])
CURRENCY = str(_CFG["currency"])
POPULATION_TAG = str(_CFG.get("population_tag", ""))
POPULATION_ROLE = str(_CFG.get("population_role", "canonical"))
INDEPENDENT_FRAUD_SENDERS = bool(_CFG.get("independent_fraud_senders", False))

# ── Time window & temporal drift ────────────────────────────────────────────
_tw = _CFG["time_window"]
GENERATION_START = datetime.strptime(_tw["start"], "%Y-%m-%d %H:%M:%S")
GENERATION_END = datetime.strptime(_tw["end"], "%Y-%m-%d %H:%M:%S")
PERIOD_LABELS = [p["label"] for p in _tw["periods"]]
PERIOD_BOUNDS = [
    (
        datetime.strptime(p["start"], "%Y-%m-%d %H:%M:%S"),
        datetime.strptime(p["end"], "%Y-%m-%d %H:%M:%S"),
    )
    for p in _tw["periods"]
]
PERIOD_VOLUME_WEIGHTS = [float(p["volume_weight"]) for p in _tw["periods"]]
PERIOD_AMOUNT_SCALE = [float(p["amount_scale"]) for p in _tw["periods"]]
PERIOD_UPI_DRIFT = float(_tw["upi_drift_per_period"])

# ── Vocabularies ────────────────────────────────────────────────────────────
TRANSACTION_TYPES = list(_CFG["transaction_types"])
MERCHANT_CATEGORIES = list(_CFG["merchant_categories"])
# Causal rail -> category weights (independent of label/fraud_type)
MERCHANT_WEIGHTS_BY_TYPE = {
    "UPI":         [0.45, 0.25, 0.12, 0.12, 0.05, 0.01],
    "IMPS":        [0.42, 0.18, 0.15, 0.10, 0.05, 0.10],
    "NEFT":        [0.12, 0.10, 0.25, 0.08, 0.05, 0.40],
    "RTGS":        [0.03, 0.05, 0.15, 0.02, 0.05, 0.70],
    "credit_card": [0.02, 0.25, 0.10, 0.38, 0.23, 0.02],
    "debit_card":  [0.05, 0.35, 0.18, 0.27, 0.13, 0.02],
}

CUSTOMER_SEGMENTS = dict(_CFG["customer_segments"])
SEGMENT_NAMES = list(CUSTOMER_SEGMENTS.keys())

# ── Banks & FedShield 6 patterns ────────────────────────────────────────────
BANKS = dict(_CFG["banks"])
BANK_NAMES = list(BANKS.keys())
FRAUD_SCENARIO_NAMES = list(_CFG["fraud_pattern_names"])

# ── Volume & class imbalance ────────────────────────────────────────────────
TARGET_ACCOUNTS = int(_CFG["target_accounts"])
FRAUD_PREVALENCE_MIN = float(_CFG["fraud_prevalence"]["min"])
FRAUD_PREVALENCE_MAX = float(_CFG["fraud_prevalence"]["max"])
FRAUD_PREVALENCE_TARGET = float(_CFG["fraud_prevalence"]["target"])

# ── Hard-negative & genuine noise rates ─────────────────────────────────────
_hn = _CFG["genuine_hard_negatives"]
CROSS_BANK_GENUINE_RATE = float(_hn["cross_bank_rate"])
GENUINE_UNUSUAL_HOUR_RATE = float(_hn["unusual_hour_rate"])
GENUINE_BURST_PROB = float(_hn["burst_prob"])
GENUINE_LARGE_TX_PROB = float(_hn["large_tx_prob"])
GENUINE_NEW_BENEFICIARY_RATE = float(_hn["new_beneficiary_rate"])
LEGIT_FANOUT_EVENTS = int(_hn["legit_fanout_events"])
LEGIT_FANIN_EVENTS = int(_hn["legit_fanin_events"])

# ── Contract J overlap thresholds ───────────────────────────────────────────
OVERLAP_MIN = float(_CFG["overlap_contract_j"]["min_overlap"])
OVERLAP_AMOUNT_BINS = int(_CFG["overlap_contract_j"]["amount_bins"])
OVERLAP_HOUR_BINS = int(_CFG["overlap_contract_j"]["hour_bins"])

# ── Structural thresholds ───────────────────────────────────────────────────
_sp = _CFG["structural_patterns"]
FANOUT_WINDOW_SECONDS = int(_sp["fanout_window_seconds"])
FANOUT_MIN_RECEIVERS = int(_sp["fanout_min_receivers"])
FANOUT_MIN_AMOUNT = float(_sp["fanout_min_amount"])
FANOUT_EVENTS = int(_sp["fanout_events"])

FANIN_WINDOW_SECONDS = int(_sp["fanin_window_seconds"])
FANIN_MIN_SENDERS = int(_sp["fanin_min_senders"])
FANIN_EVENTS = int(_sp["fanin_events"])

MULE_CHAIN_MAX_HOPS = int(_sp["mule_max_hops"])
MULE_CHAIN_MIN_RETENTION = float(_sp["mule_min_retention"])
MULE_CHAIN_HOP_WINDOW_SEC = int(_sp["mule_hop_window_seconds"])
MULE_EVENTS = int(_sp["mule_events"])

# ── Paths ───────────────────────────────────────────────────────────────────
ROOT_DIR = _ROOT
RAW_DIR = os.path.join(_ROOT, "data", "raw")
VERSION_DIR = os.path.join(_ROOT, "data", "versions", DATASET_VERSION)
SCHEMA_PATH = os.path.join(_ROOT, "data", "schemas", "transaction_schema_v1.json")
DOCS_DIR = os.path.join(_ROOT, "docs")
PLOTS_DIR = os.path.join(DOCS_DIR, "plots")

TRANSACTIONS_PATH = os.path.join(RAW_DIR, "synthetic_transactions.csv")
ACCOUNTS_PATH = os.path.join(RAW_DIR, "accounts.csv")
NOTES_PATH = os.path.join(RAW_DIR, "GENERATION_NOTES.md")
