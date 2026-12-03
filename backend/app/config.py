"""
config.py — Isolated dual-profile, policy, graph-mode, and academic auth configuration.

What this file does:
    Defines immutable configuration specifications (`ProfileSpec`) for the two frozen
    FedShield profiles (`federated_demo_dev101` and `person1_research_v1`), separates
    application operational policy constants (`0.40/0.70/0.90`) and bounded graph signal
    parameters (`[0.0, 1.0]`), and provides environment/CLI settings resolution.

Overall design:
    - Guarantees strict profile isolation: each profile resolves its own non-overlapping
      model artifact directory, SHA-256 index, raw `v1` CSV source, derived `v2` feature
      Parquets, calibration split, evaluation split, SQLite DB file, and timestamp tie rule.
    - Maps `AblationMode` (`M1`..`M4`) deterministically to `(graph_mode, graph_weight, privacy_scope)`.
    - Keeps simulated bank API keys and inter-bank HMAC alert secrets configurable via
      environment variables with deterministic local academic defaults.

Elements:
    ProfileSpec, DecisionPolicyConfig, AppSettings
    PROFILE_SPECS, ABLATION_MODE_SPECS, SEGMENT_DEFAULT_BALANCES
    get_profile_spec(profile_id) -> ProfileSpec
    get_ablation_spec(ablation_mode) -> dict
    get_settings(profile_override=None, graph_mode_override=None) -> AppSettings

Final output:
    Resolved `AppSettings` and `ProfileSpec` objects used by backend, DB, eval, and UI.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Optional, Union

from shared.schemas import AblationMode, BankId, GraphMode, PrivacyScope, ProfileId

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BANK_API_KEYS: dict[str, BankId] = {
    "fedshield-dev-axis-key": BankId.AXIS,
    "fedshield-dev-hdfc-key": BankId.HDFC,
    "fedshield-dev-icici-key": BankId.ICICI,
    "fedshield-dev-kotak-key": BankId.KOTAK,
    "fedshield-dev-sbi-key": BankId.SBI,
}
DEFAULT_OPERATOR_API_KEY = "fedshield-dev-operator-key"
DEFAULT_INTERBANK_HMAC_KEYS: dict[BankId, str] = {
    BankId.AXIS: "fedshield-hmac-axis-academic-v1",
    BankId.HDFC: "fedshield-hmac-hdfc-academic-v1",
    BankId.ICICI: "fedshield-hmac-icici-academic-v1",
    BankId.KOTAK: "fedshield-hmac-kotak-academic-v1",
    BankId.SBI: "fedshield-hmac-sbi-academic-v1",
}

SEGMENT_DEFAULT_BALANCES: dict[str, float] = {
    "retail_salaried": 85_000.0,
    "micro_merchant": 160_000.0,
    "affluent_corporate": 850_000.0,
    "casual_digital": 35_000.0,
}

ABLATION_MODE_SPECS: dict[AblationMode, dict[str, object]] = {
    AblationMode.M1_MODEL_ONLY: {
        "graph_mode": GraphMode.DISABLED,
        "graph_weight": 0.0,
        "privacy_scope": PrivacyScope.BANK_LOCAL,
    },
    AblationMode.M2_POLICY_ONLY: {
        "graph_mode": GraphMode.DISABLED,
        "graph_weight": 0.0,
        "privacy_scope": PrivacyScope.BANK_LOCAL,
    },
    AblationMode.M3_POLICY_BANK_LOCAL_GRAPH: {
        "graph_mode": GraphMode.BANK_LOCAL_ALERT_RELAY,
        "graph_weight": 0.30,
        "privacy_scope": PrivacyScope.BANK_LOCAL,
    },
    AblationMode.M4_POLICY_CENTRALIZED_GRAPH_SIM: {
        "graph_mode": GraphMode.CENTRALIZED_GRAPH_SIM,
        "graph_weight": 0.30,
        "privacy_scope": PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION,
    },
}


@dataclass(frozen=True)
class ProfileSpec:
    """
    Immutable bundle binding one model version, dataset lineage, split boundaries, and SQLite DB.

    Use: Prevents silent cross-mixing of DEV101 and dataset_v2 models, scalers, or splits.
    What this class contains: Exact paths, SHA pins, date cutoffs, tie rule, and account pattern.
    Technologies used and why: Frozen `@dataclass` for hashability and runtime immutability.
    Key design and overall design: Explicitly distinguishes raw `v1` sources from derived `v2` packages.
    """

    profile_id: ProfileId
    model_version: str
    model_artifact_dir: str
    expected_sha256_index: Optional[str]
    raw_dataset_dir: str
    derived_dataset_dir: str
    dataset_version: str
    calibration_split: str
    evaluation_split: str
    threshold_set_id: str
    warmup_start: str
    warmup_end_exclusive: str
    eval_start: str
    eval_end_exclusive: str
    excluded_splits: tuple[str, ...]
    replay_file: str
    fixtures_file: str
    sqlite_db_path: str
    timestamp_tie_mode: str
    raw_tx_count: int
    raw_account_count: int

    def resolve_path(self, rel_path: str) -> Path:
        """
        Resolve a repository-relative profile asset path under `PROJECT_ROOT`.

        Use: Centralizes OS-safe path building for Windows and POSIX callers.
        How it works: Joins `PROJECT_ROOT / rel_path` via `pathlib.Path`.
        Concepts: Deterministic repository root path anchoring.
        Places used: Model registry, DB seeder, live evaluation, unit tests.
        Output: Before: relative path string. After: resolved `Path` object.
        """
        return PROJECT_ROOT / rel_path


PROFILE_SPECS: dict[ProfileId, ProfileSpec] = {
    ProfileId.FEDERATED_DEMO_DEV101: ProfileSpec(
        profile_id=ProfileId.FEDERATED_DEMO_DEV101,
        model_version="fedshield_v1_dev101_axis_r8_demo_v1",
        model_artifact_dir=(
            "from person 2/fedshield_v1_dev101_axis_r8_demo_v1/fedshield_v1_dev101_axis_r8_demo_v1"
        ),
        expected_sha256_index="cdaa2affd0411c67cf0424000b5ca1492047ba5ba5101e5d25cac232d177ab62",
        raw_dataset_dir="deliverables/development_populations/dev_pop_seed_101/v1",
        derived_dataset_dir="deliverables/development_populations/dev_pop_seed_101/v2",
        dataset_version="dev_pop_seed_101_v2",
        calibration_split="DEV101 May 1\u201315",
        evaluation_split="DEV101 late_may",
        threshold_set_id="dev101-axis-42-boost-r8-may01-15-v1",
        warmup_start="2026-01-01 00:00:00",
        warmup_end_exclusive="2026-05-16 00:00:00",
        eval_start="2026-05-16 00:00:00",
        eval_end_exclusive="2026-06-01 00:00:00",
        excluded_splits=("DEV101 Jun >= 2026-06-01",),
        replay_file=(
            "deliverables/development_populations/dev_pop_seed_101/artifacts/"
            "emerging_ato_axis_allbanks_v2_replay.json"
        ),
        fixtures_file=(
            "from person 2/fedshield_v1_dev101_axis_r8_demo_v1/fedshield_v1_dev101_axis_r8_demo_v1/fixtures.json"
        ),
        sqlite_db_path="db/fedshield_dev101.db",
        timestamp_tie_mode="strict_lt",
        raw_tx_count=208_927,
        raw_account_count=20_000,
    ),
    ProfileId.PERSON1_RESEARCH_V1: ProfileSpec(
        profile_id=ProfileId.PERSON1_RESEARCH_V1,
        model_version="fraud_model_v1",
        model_artifact_dir="models_export/fraud_model_v1",
        expected_sha256_index=None,
        raw_dataset_dir="data/versions/dataset_v1",
        derived_dataset_dir="data/versions/dataset_v2",
        dataset_version="dataset_v2",
        calibration_split="dataset_v2 Val_May",
        evaluation_split="dataset_v2 Test_Jun",
        threshold_set_id="fraud_model_v1-val_may-per_bank-v1",
        warmup_start="2026-01-01 00:00:00",
        warmup_end_exclusive="2026-06-01 00:00:00",
        eval_start="2026-06-01 00:00:00",
        eval_end_exclusive="2026-07-01 00:00:00",
        excluded_splits=(),
        replay_file="data/versions/dataset_v2/handoffs/stage4_replay_p3.json",
        fixtures_file="data/versions/dataset_v2/handoffs/stage6_regression_p3.json",
        sqlite_db_path="db/fedshield_research_v1.db",
        timestamp_tie_mode="lex_ts_tid",
        raw_tx_count=104_924,
        raw_account_count=10_000,
    ),
}


@dataclass(frozen=True)
class DecisionPolicyConfig:
    """
    Versioned operational policy heuristics isolated from ML calibration thresholds.

    Use: Holds proposed operational risk bands, bounded graph signal values, and TTL windows.
    What this class contains: Decision band cutoffs, rule-signal weights, and SLA/window timeouts.
    Technologies used and why: Frozen `@dataclass` for reproducible policy metadata persistence.
    Key design and overall design: Explicitly versioned separately from `threshold_set_id`.
    """

    decision_policy_version: str = "policy-v1.0.0"
    approve_upper: float = 0.40
    step_up_upper: float = 0.70
    hold_upper: float = 0.90
    default_graph_weight: float = 0.30
    graph_signal_fan_out: float = 0.50
    graph_signal_local_fan_in: float = 0.50
    graph_signal_mule_hop: float = 0.75
    graph_signal_max: float = 1.00
    step_up_ttl_seconds: int = 60
    hold_ttl_seconds: int = 300
    graph_window_seconds: int = 300
    alert_ttl_seconds: int = 300
    mule_retention_ratio: float = 0.80


@dataclass(frozen=True)
class AppSettings:
    """
    Resolved runtime configuration for FastAPI, DB, pub/sub, and evaluation runners.

    Use: Single immutable runtime settings object injected across backend routers and services.
    What this class contains: Active profile, graph mode, privacy scope, policy config, auth keys.
    Technologies used and why: Frozen `@dataclass` derived cleanly from args and env vars.
    Key design and overall design: Derives `privacy_scope` and `graph_policy_version` from `graph_mode`.
    """

    profile: ProfileSpec
    graph_mode: GraphMode
    graph_weight: float
    privacy_scope: PrivacyScope
    graph_policy_version: str
    policy: DecisionPolicyConfig
    bank_api_keys: dict[str, BankId]
    operator_api_key: str
    interbank_hmac_keys: dict[BankId, str]
    redis_url: Optional[str]
    sqlite_url: str


def get_profile_spec(profile_id: Union[ProfileId, str]) -> ProfileSpec:
    """
    Look up the frozen `ProfileSpec` for `profile_id` or raise `ValueError`.

    Use: Enforces strict profile selection without falling back across incompatible models.
    How it works: Converts string input to `ProfileId` and retrieves `PROFILE_SPECS[pid]`.
    Concepts: Fail-closed profile binding.
    Places used: `config.get_settings()`, DB seeder, evaluation CLI, dashboard startup.
    Output: Before: string or `ProfileId`. After: frozen `ProfileSpec` instance.
    """
    pid = profile_id if isinstance(profile_id, ProfileId) else ProfileId(profile_id)
    return PROFILE_SPECS[pid]


def get_ablation_spec(ablation_mode: Union[AblationMode, str]) -> dict[str, object]:
    """
    Return the frozen `(graph_mode, graph_weight, privacy_scope)` tuple for an `AblationMode`.

    Use: Ensures `M1`..`M4` behavior matches identically between live eval and API runs.
    How it works: Coerces `ablation_mode` to `AblationMode` and indexes `ABLATION_MODE_SPECS`.
    Concepts: Single source of truth for experimental ablations.
    Places used: `evaluation/live_eval.py`, `backend/app/config.py`, unit tests.
    Output: Before: enum or string ablation name. After: dict of frozen mode settings.
    """
    mode = ablation_mode if isinstance(ablation_mode, AblationMode) else AblationMode(ablation_mode)
    return dict(ABLATION_MODE_SPECS[mode])


def _load_bank_api_keys() -> dict[str, BankId]:
    """
    Load simulated per-bank API keys from `FEDSHIELD_BANK_KEYS_JSON` or default academic map.

    Use: Keeps simulated bank authentication decoupled from hardcoded business logic.
    How it works: Parses JSON `{api_key: bank_name}` env var when set, else copies defaults.
    Concepts: Simulated external secret lookup.
    Places used: `config.get_settings()`.
    Output: Before: environment state. After: mapping `{secret_key: BankId}`.
    """
    raw = os.environ.get("FEDSHIELD_BANK_KEYS_JSON")
    if not raw:
        return dict(DEFAULT_BANK_API_KEYS)
    parsed = json.loads(raw)
    return {str(k): BankId(str(v)) for k, v in parsed.items()}


def get_settings(
    profile_override: Optional[Union[ProfileId, str]] = None,
    graph_mode_override: Optional[Union[GraphMode, str]] = None,
    graph_weight_override: Optional[float] = None,
    db_path_override: Optional[str] = None,
) -> AppSettings:
    """
    Build runtime `AppSettings` from explicit overrides or environment variables.

    Use: Initializes FastAPI app state, tests, and evaluation scripts deterministically.
    How it works: Resolves profile (`FEDSHIELD_PROFILE` default `federated_demo_dev101`),
                  graph mode (`FEDSHIELD_GRAPH_MODE` default `bank_local_alert_relay`), binds
                  exact `privacy_scope` and `graph_policy_version`, validates bounded weight,
                  and builds SQLite URL under `PROJECT_ROOT`.
    Concepts: Explicit configuration precedence and privacy scope propagation.
    Places used: `backend/app/main.py`, `db/database.py`, `evaluation/`, unit tests.
    Output: Before: env/CLI flags. After: validated frozen `AppSettings`.
    """
    raw_profile = profile_override or os.environ.get(
        "FEDSHIELD_PROFILE", ProfileId.FEDERATED_DEMO_DEV101.value
    )
    profile = get_profile_spec(raw_profile)

    raw_graph_mode = graph_mode_override or os.environ.get(
        "FEDSHIELD_GRAPH_MODE", GraphMode.BANK_LOCAL_ALERT_RELAY.value
    )
    graph_mode = (
        raw_graph_mode if isinstance(raw_graph_mode, GraphMode) else GraphMode(raw_graph_mode)
    )
    policy = DecisionPolicyConfig()

    if graph_mode == GraphMode.DISABLED:
        privacy_scope = PrivacyScope.BANK_LOCAL
        graph_policy_version = "graph-disabled-v1"
        default_weight = 0.0
    elif graph_mode == GraphMode.BANK_LOCAL_ALERT_RELAY:
        privacy_scope = PrivacyScope.BANK_LOCAL
        graph_policy_version = "graph-bank-local-v1"
        default_weight = policy.default_graph_weight
    else:
        privacy_scope = PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION
        graph_policy_version = "graph-centralized-sim-v1"
        default_weight = policy.default_graph_weight

    graph_weight = float(default_weight if graph_weight_override is None else graph_weight_override)
    if not 0.0 <= graph_weight <= 1.0:
        raise ValueError(f"graph_weight must lie in [0.0, 1.0], got {graph_weight}.")

    db_file = Path(db_path_override) if db_path_override else profile.resolve_path(profile.sqlite_db_path)
    sqlite_url = f"sqlite:///{db_file.as_posix()}"

    return AppSettings(
        profile=profile,
        graph_mode=graph_mode,
        graph_weight=graph_weight,
        privacy_scope=privacy_scope,
        graph_policy_version=graph_policy_version,
        policy=policy,
        bank_api_keys=_load_bank_api_keys(),
        operator_api_key=os.environ.get("FEDSHIELD_OPERATOR_API_KEY", DEFAULT_OPERATOR_API_KEY),
        interbank_hmac_keys=dict(DEFAULT_INTERBANK_HMAC_KEYS),
        redis_url=os.environ.get("REDIS_URL") or None,
        sqlite_url=sqlite_url,
    )
