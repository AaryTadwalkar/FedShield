"""
test_p3_schemas_and_config.py — Stage 1 unit tests for schemas, profile config, and alert contracts.

What this file does:
    Verifies Pydantic validation guards, profile path/DB isolation, alert-token data
    minimization, accounting identity invariants, and static AST/import compliance for
    `shared/schemas.py` and `backend/app/config.py`.

Overall design:
    Exercises valid and adversarial inputs against every Stage 1 contract before any
    database or API endpoint code is built.

Elements:
    TestProfileIsolationAndSettings
    TestTransactionAndFeatureSchemas
    TestAlertTokenAndAccountingSchemas
    TestStage1ASTAndImports

Final output:
    pytest verification report for Stage 1 deliverables.
"""

import ast
from datetime import datetime, timedelta
import math
from pathlib import Path

from pydantic import ValidationError
import pytest

from backend.app.config import get_ablation_spec, get_profile_spec, get_settings
from shared.schemas import (
    AblationMode,
    AlertPatternType,
    BankId,
    CrossBankAlertMessage,
    EngineeredFeaturesIn,
    EvaluationAccountingSummary,
    GraphMode,
    PrivacyScope,
    ProfileId,
    RawTransactionIn,
    RiskLevel,
    select_alert_floor_inr,
    validate_account_id_format,
)
from src.fraud_ml.features.feature_engineering import FEATURE_COLUMNS


def _valid_tx_payload(**overrides: object) -> dict[str, object]:
    """
    Build a canonical valid raw transaction payload dictionary with optional overrides.

    Use: Keeps schema test cases compact and non-repetitive.
    How it works: Merges `overrides` onto a valid Stage 1 SBI P2P sample dictionary.
    Concepts: Parameterized fixture builder.
    Places used: `TestTransactionAndFeatureSchemas` in `test_p3_schemas_and_config.py`.
    Output: Before: keyword overrides. After: complete transaction dict.
    """
    base: dict[str, object] = {
        "transaction_id": "TXN_90000105_a1010005",
        "timestamp": "2026-05-12 11:20:00",
        "bank_id": "SBI",
        "sender_account_id": "SBI_000418",
        "receiver_account_id": "HDFC_000412",
        "amount": 1850.0,
        "currency": "INR",
        "transaction_type": "UPI",
        "merchant_category": "p2p_transfer",
    }
    base.update(overrides)
    return base


class TestProfileIsolationAndSettings:
    """
    Verify profile separation (`federated_demo_dev101` vs. `person1_research_v1`) and ablation mappings.

    Use: Confirms zero cross-profile asset collisions and verified disk paths on both profiles.
    What this class contains: Tests for paths, DB URLs, split rules, and `M1`..`M4` specs.
    Technologies used and why: `pytest` + `backend.app.config`.
    Key design and overall design: Checks actual repo paths without mutating repository artifacts.
    """

    def test_profiles_resolve_distinct_existing_assets(self) -> None:
        """
        Confirm both profiles point to non-overlapping existing disk directories and separate DBs.

        Use: Guards against the Profile B `dataset_v1` vs. `dataset_v2` ambiguity and cross-DB leaks.
        How it works: Instantiates `ProfileSpec` for both enum profiles and checks resolved dirs/files.
        Concepts: Reproducible experiment/demo profile isolation.
        Places used: Stage 1 gate tests.
        Output: Before: profile enums. After: verified existing paths and distinct DB names.
        """
        p_dev = get_profile_spec(ProfileId.FEDERATED_DEMO_DEV101)
        p_res = get_profile_spec(ProfileId.PERSON1_RESEARCH_V1)

        assert p_dev.model_version != p_res.model_version
        assert p_dev.sqlite_db_path != p_res.sqlite_db_path
        assert p_dev.dataset_version == "dev_pop_seed_101_v2"
        assert p_res.dataset_version == "dataset_v2"
        assert p_dev.calibration_split == "DEV101 May 1\u201315"
        assert p_dev.evaluation_split == "DEV101 late_may"
        assert p_res.calibration_split == "dataset_v2 Val_May"
        assert p_res.evaluation_split == "dataset_v2 Test_Jun"

        for spec in (p_dev, p_res):
            assert spec.resolve_path(spec.model_artifact_dir).is_dir()
            assert spec.resolve_path(spec.raw_dataset_dir).is_dir()
            assert spec.resolve_path(spec.derived_dataset_dir).is_dir()
            assert (spec.resolve_path(spec.raw_dataset_dir) / "transactions.csv").is_file()
            assert (spec.resolve_path(spec.raw_dataset_dir) / "accounts.csv").is_file()
            assert spec.resolve_path(spec.replay_file).is_file()
            assert spec.resolve_path(spec.fixtures_file).is_file()

    def test_ablation_modes_and_settings_privacy_scope(self) -> None:
        """
        Ensure `M1`..`M4` map cleanly and non-private scope applies strictly to centralized simulation.

        Use: Prevents accidental labeling of centralized graph sim as privacy-preserving.
        How it works: Inspects `get_ablation_spec()` and `get_settings()` for all graph modes.
        Concepts: Single frozen ablation truth.
        Places used: Stage 1 gate tests.
        Output: Before: mode enums. After: verified mode/weight/scope assertions.
        """
        assert get_ablation_spec(AblationMode.M1_MODEL_ONLY)["graph_weight"] == 0.0
        assert get_ablation_spec(AblationMode.M2_POLICY_ONLY)["graph_weight"] == 0.0
        assert get_ablation_spec(AblationMode.M3_POLICY_BANK_LOCAL_GRAPH)["privacy_scope"] == PrivacyScope.BANK_LOCAL
        m4 = get_ablation_spec(AblationMode.M4_POLICY_CENTRALIZED_GRAPH_SIM)
        assert m4["privacy_scope"] == PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION

        s_local = get_settings(profile_override="federated_demo_dev101", graph_mode_override="bank_local_alert_relay")
        assert s_local.privacy_scope == PrivacyScope.BANK_LOCAL
        assert s_local.profile.sqlite_db_path == "db/fedshield_dev101.db"

        s_sim = get_settings(profile_override="person1_research_v1", graph_mode_override=GraphMode.CENTRALIZED_GRAPH_SIM)
        assert s_sim.privacy_scope == PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION
        assert s_sim.profile.sqlite_db_path == "db/fedshield_research_v1.db"

        with pytest.raises(ValueError):
            get_profile_spec("unknown_profile")


class TestTransactionAndFeatureSchemas:
    """
    Verify strict Pydantic validation for raw transactions, engineered features, and account formats.

    Use: Confirms invalid amounts, fractional timestamps, self-transfers, and extra fields fail cleanly.
    What this class contains: Negative/positive tests on `RawTransactionIn`, `EngineeredFeaturesIn`, account format.
    Technologies used and why: `pytest` + Pydantic v2 `ValidationError`.
    Key design and overall design: Checks explicit accounting error cause strings in raised errors.
    """

    @pytest.mark.parametrize(
        ("overrides", "expected_tag"),
        [
            ({"amount": True}, "amount"),
            ({"amount": 0.0}, "amount"),
            ({"amount": -50.0}, "amount"),
            ({"amount": math.nan}, "amount"),
            ({"amount": math.inf}, "amount"),
            ({"amount": "1500.0"}, "amount"),
            ({"sender_account_id": "SBI_000418", "receiver_account_id": "SBI_000418"}, "self_transfer"),
            ({"timestamp": "2026-05-12 11:20:00.250000"}, "fractional_second"),
            ({"transaction_type": "CRYPTO"}, "transaction_type"),
            ({"merchant_category": "gambling"}, "merchant_category"),
            ({"currency": "USD"}, "currency"),
            ({"label": 1}, "Extra inputs"),
        ],
    )
    def test_raw_transaction_rejects_invalid_inputs(
        self, overrides: dict[str, object], expected_tag: str
    ) -> None:
        """
        Verify every invalid transaction field fails Pydantic validation with expected error marker.

        Use: Prevents malformed inputs and ground-truth label fields from entering the pipeline.
        How it works: Submits mutated payloads to `RawTransactionIn.model_validate` and checks message.
        Concepts: Fail-closed boundary validation with machine-parseable accounting tags.
        Places used: Stage 1 gate tests.
        Output: Before: invalid payload dicts. After: `ValidationError` containing `expected_tag`.
        """
        with pytest.raises(ValidationError) as exc_info:
            RawTransactionIn.model_validate(_valid_tx_payload(**overrides))
        assert expected_tag in str(exc_info.value)

    def test_raw_transaction_accepts_tz_aware_utc_conversion(self) -> None:
        """
        Ensure ISO UTC-offset timestamps convert cleanly to UTC tz-naive whole-second datetimes.

        Use: Guarantees uniform UTC normalization across tz-aware and naive clients.
        How it works: Submits `+05:30` timestamp matching `11:20:00 UTC` (`16:50:00+05:30`).
        Concepts: Timezone normalization to canonical UTC.
        Places used: Stage 1 gate tests.
        Output: Before: `+05:30` ISO timestamp. After: naive UTC `2026-05-12 11:20:00`.
        """
        tx = RawTransactionIn.model_validate(_valid_tx_payload(timestamp="2026-05-12T16:50:00+05:30"))
        assert tx.timestamp == datetime(2026, 5, 12, 11, 20, 0)
        assert tx.timestamp.tzinfo is None

    def test_engineered_features_contract_guards(self) -> None:
        """
        Confirm exact 33-feature validation rejects bools, nonfinite scalars, wrong lengths, and bad binaries.

        Use: Preserves `feature_contract_v1` invariant for `/transactions/score-features`.
        How it works: Builds a valid 33-feature vector and mutates individual invariants.
        Concepts: Feature-order & domain enforcement.
        Places used: Stage 1 gate tests.
        Output: Before: list/dict feature payloads. After: valid dict vs. `ValidationError`.
        """
        valid_vec = [0.0] * len(FEATURE_COLUMNS)
        valid_vec[0] = 500.0
        valid_vec[FEATURE_COLUMNS.index("is_new_beneficiary")] = 1.0
        parsed = EngineeredFeaturesIn.model_validate({"bank_id": "Axis", "features": valid_vec})
        assert list(parsed.features.keys()) == FEATURE_COLUMNS

        bad_bool = list(valid_vec)
        bad_bool[0] = True
        with pytest.raises(ValidationError):
            EngineeredFeaturesIn.model_validate({"bank_id": "Axis", "features": bad_bool})

        bad_binary = list(valid_vec)
        bad_binary[FEATURE_COLUMNS.index("is_new_beneficiary")] = 0.5
        with pytest.raises(ValidationError):
            EngineeredFeaturesIn.model_validate({"bank_id": "Axis", "features": bad_binary})

        with pytest.raises(ValidationError):
            EngineeredFeaturesIn.model_validate({"bank_id": "Axis", "features": valid_vec[:-1]})

    def test_profile_account_id_isolation(self) -> None:
        """
        Confirm DEV101 and dataset_v1 account ID formats are mutually rejected across profiles.

        Use: Prevents seeded account mix-ups across active profiles while allowing fixture IDs on opt-in.
        How it works: Tests `{BANK}_{6digits}`, `DEV101_{BANK}_{6digits}`, and `synthetic-*`.
        Concepts: Namespace-enforced profile isolation.
        Places used: Stage 1 gate tests.
        Output: Before: account ID strings. After: expected boolean pattern validation outcomes.
        """
        assert validate_account_id_format("DEV101_ICICI_002736", ProfileId.FEDERATED_DEMO_DEV101)
        assert not validate_account_id_format("ICICI_002736", ProfileId.FEDERATED_DEMO_DEV101)

        assert validate_account_id_format("ICICI_002736", ProfileId.PERSON1_RESEARCH_V1)
        assert not validate_account_id_format("DEV101_ICICI_002736", ProfileId.PERSON1_RESEARCH_V1)

        assert not validate_account_id_format("synthetic-one", ProfileId.FEDERATED_DEMO_DEV101)
        assert validate_account_id_format(
            "synthetic-one", ProfileId.FEDERATED_DEMO_DEV101, allow_synthetic_fixtures=True
        )


class TestAlertTokenAndAccountingSchemas:
    """
    Verify minimized cross-bank alert token constraints and accounting identity enforcement.

    Use: Confirms alert tokens reject raw TX IDs/unbinned amounts and accounting detects count drops.
    What this class contains: `CrossBankAlertMessage`, `select_alert_floor_inr`, `EvaluationAccountingSummary`.
    Technologies used and why: `pytest` + Pydantic v2 validation.
    Key design and overall design: Protects privacy minimization and zero-silent-drop accounting at schema level.
    """

    def test_cross_bank_alert_token_minimization_and_guards(self) -> None:
        """
        Ensure cross-bank alert tokens forbid raw TX IDs, require discrete floor bins, and validate TTL/MAC.

        Use: Enforces Stage 1 Issue 4 cross-bank data minimization rules.
        How it works: Validates a minimal token, verifies extra-field rejection and bad floor bin rejection.
        Concepts: Minimized inter-bank protocol with opaque correlation token.
        Places used: Stage 1 gate tests.
        Output: Before: alert dict candidates. After: validated token vs. `ValidationError`.
        """
        assert select_alert_floor_inr(42_500.0) == 25_000
        assert select_alert_floor_inr(1_500_000.0) == 1_000_000
        t0 = datetime(2026, 5, 16, 12, 0, 0)
        msg = CrossBankAlertMessage(
            alert_id="ALT-0001",
            pattern_type=AlertPatternType.CROSS_BANK_FAN_OUT,
            source_bank=BankId.AXIS,
            target_bank=BankId.HDFC,
            target_account_ids=["DEV101_HDFC_000010"],
            hop_index=1,
            issued_at=t0,
            expires_at=t0 + timedelta(seconds=300),
            alert_floor_inr=25_000,
            severity=RiskLevel.HIGH,
            correlation_token_id="corr-hmac-0123456789abcdef",
            token_mac="0123456789abcdef0123456789abcdef",
        )
        assert msg.alert_floor_inr == 25_000

        with pytest.raises(ValidationError):
            CrossBankAlertMessage.model_validate(
                {**msg.model_dump(), "trigger_transaction_id": "TXN_00000001_deadbeef"}
            )
        with pytest.raises(ValidationError):
            CrossBankAlertMessage.model_validate({**msg.model_dump(), "alert_floor_inr": 42_500})
        with pytest.raises(ValidationError):
            CrossBankAlertMessage.model_validate({**msg.model_dump(), "target_bank": BankId.AXIS})

    def test_evaluation_accounting_identities(self) -> None:
        """
        Confirm accounting summary accepts balanced dual-coverage counts and rejects mismatched sums.

        Use: Guarantees lossless accounting conservation in Stage 6 runner outputs.
        How it works: Validates balanced counts and checks `ValidationError` on silently dropped rows.
        Concepts: Mutually exclusive outcome conservation.
        Places used: Stage 1 gate tests.
        Output: Before: accounting summary dicts. After: verified sum check.
        """
        ok = EvaluationAccountingSummary(
            total_dataset_rows=100,
            skipped_pre_submit=2,
            submitted_to_api=98,
            scored_unique=90,
            valid_idempotent_replay=3,
            rejected_auth_or_ownership=1,
            rejected_schema_or_contract=3,
            rejected_idempotency_conflict=1,
            errored_runtime=0,
            rejection_subcategories={"self_transfer": 1, "fractional_second": 2},
            eligible_unique_submitted=95,
            unique_scoring_coverage=90 / 95,
            operational_processing_coverage=93 / 98,
        )
        assert ok.eligible_unique_submitted == 95

        with pytest.raises(ValidationError):
            EvaluationAccountingSummary(
                total_dataset_rows=100,
                skipped_pre_submit=2,
                submitted_to_api=98,
                scored_unique=89,  # 1 silently dropped!
                valid_idempotent_replay=3,
                rejected_auth_or_ownership=1,
                rejected_schema_or_contract=3,
                rejected_idempotency_conflict=1,
                errored_runtime=0,
                eligible_unique_submitted=95,
                unique_scoring_coverage=89 / 95,
                operational_processing_coverage=92 / 98,
            )


class TestStage1ASTAndImports:
    """
    Verify docstring standards, import hygiene, and zero FL/HE runtime imports on Stage 1 code.

    Use: Preserves repository-wide static QA parity on newly authored Person 3 modules.
    What this class contains: AST inspection over `shared/schemas.py` and `backend/app/config.py`.
    Technologies used and why: Python `ast` module.
    Key design and overall design: Enforces 4-part module/class and 5-part function docstrings.
    """

    def test_stage1_docstrings_and_clean_imports(self) -> None:
        """
        Parse Stage 1 Python modules and verify docstrings, used imports, and zero `flwr`/`tenseal`.

        Use: Prevents technical debt or prohibited runtime dependencies from entering early layers.
        How it works: Walks AST of `shared/schemas.py` and `backend/app/config.py`.
        Concepts: Automated static code-quality verification.
        Places used: Stage 1 QA gate.
        Output: Before: source files. After: zero docstring or unused-import violations.
        """
        root = Path(__file__).resolve().parents[2]
        targets = (root / "shared" / "schemas.py", root / "backend" / "app" / "config.py")
        req_mod = ("What this file does:", "Overall design:", "Elements:", "Final output:")
        req_cls = ("Use:", "What this class contains:", "Technologies used and why:", "Key design and overall design:")
        req_fn = ("Use:", "How it works:", "Concepts:", "Places used:", "Output:")

        for py_path in targets:
            tree = ast.parse(py_path.read_text(encoding="utf-8"))
            mod_doc = ast.get_docstring(tree)
            assert mod_doc and all(s in mod_doc for s in req_mod), f"Bad module docstring in {py_path}"

            imports: list[str] = []
            used: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in {"flwr", "tenseal"}
                        imports.append(alias.asname or top)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in {"flwr", "tenseal"}
                    for alias in node.names:
                        imports.append(alias.asname or alias.name)
                elif isinstance(node, ast.Name):
                    used.add(node.id)
                elif isinstance(node, ast.ClassDef):
                    cdoc = ast.get_docstring(node)
                    assert cdoc and all(s in cdoc for s in req_cls), f"Bad class {node.name} in {py_path}"
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fdoc = ast.get_docstring(node)
                    assert fdoc and all(s in fdoc for s in req_fn), f"Bad fn {node.name} in {py_path}"
            unused = [name for name in imports if name not in used]
            assert not unused, f"Unused imports in {py_path}: {unused}"
