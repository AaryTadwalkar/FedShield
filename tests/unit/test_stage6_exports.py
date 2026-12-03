"""
test_stage6_exports.py — Automated Stage 6 production export, contract, manifest & AST QA suite.

What this file does:
    Verifies every Stage 6 Phases 6.1-6.4 deliverable and integration contract:
      1. `models_export/fraud_model_v1/` completeness (all 7 files, `version_metadata.json` SHA-256
         integrity, `provisional == False`, `test_split_touched == False`, `PENDING_PERSON2_CKKS`).
      2. Pure-CPU `FedShieldInferenceService.from_package_dir` loading (`eval()`, `0` buffers,
         `4,289` params, zero `flwr`/`tenseal` runtime imports), `FEATURE_COLUMNS` order invariance,
         and alignment with `feature_contract_v1.json` & `label_mapping_v1.json`.
      3. `stage6_regression_p3.json` `ScoringTimeTransaction` schema compliance, zero ground-truth
         label leakage, zero `Test_Jun` leakage, `< 1e-6` tx/feature/batch parity, and GENUINE+FRAUD coverage.
      4. `Val_May` (`max_fpr <= 0.02`) threshold consistency, per-bank thresholds, live boundary flip,
         and all 9 invalid-input `ValueError`/`FileNotFoundError` failure guards.
      5. Isolated `tmp_path` `--ckks-ckpt` hot-swap & invalid-checkpoint rejection plus manifest refresh.
      6. `configs/artifact_manifest_v1.json` live SHA-256 + byte-size + `.gitignore` audit,
         `stage6_integration_checks.json` (`6/6 PASS`), Stage 6 docs, and AST docstring/import compliance.

Overall design:
    Uses module-scoped fixtures for read-only production artifacts and `tmp_path` isolation for
    CKKS hot-swap and manifest CLI smoke tests so existing frozen Stage 6 artifacts remain untouched.

Elements:
    Fixtures: stage6_service, pkg_artifacts, regression_payload
    Test classes: TestStage6PackageAndService, TestStage6RegressionAndThresholds,
                  TestStage6CkksHotSwapAndManifest, TestStage6DocsAndASTCompliance.

Final output:
    pytest verification report confirming all Stage 6 gates pass with zero failures and zero skips.
"""

import ast
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Optional, Sequence

import jsonschema
import numpy as np
import pandas as pd
import pytest

from src.fraud_ml.experiments.export_stage6_package import (
    DEFAULT_STAGE5_TEST_RESULTS,
    PARITY_TOLERANCE,
    _bisect_threshold_boundary,
    _load_and_validate_ckks_ckpt,
    _normalize_optional_path,
    _sanitize_temp_paths,
    build_artifact_manifest_v1,
    export_fraud_model_v1,
    main as export_stage6_main,
    run_stage6_integration_checks,
)
from src.fraud_ml.experiments.run_stage4_protocol import ALL_BANKS
from src.fraud_ml.features.feature_engineering import FEATURE_COLUMNS
from src.fraud_ml.models.inference import FedShieldInferenceService
from src.fraud_ml.models.mlp import FedShieldMLP

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_EXPORT_DIR = os.path.join(_ROOT, "models_export", "fraud_model_v1")
_FEATURE_CONTRACT_CFG = os.path.join(_ROOT, "configs", "feature_contract_v1.json")
_LABEL_MAPPING_CFG = os.path.join(_ROOT, "configs", "label_mapping_v1.json")
_ARTIFACT_MANIFEST_JSON = os.path.join(_ROOT, "configs", "artifact_manifest_v1.json")
_TX_SCHEMA_JSON = os.path.join(_ROOT, "data", "schemas", "transaction_schema_v1.json")
_REGRESSION_JSON = os.path.join(_ROOT, "data", "versions", "dataset_v2", "handoffs", "stage6_regression_p3.json")
_CHECKS_JSON = os.path.join(_ROOT, "evaluation", "results", "stage6_integration_checks.json")
_VALIDATION_MD = os.path.join(_ROOT, "docs", "stage6_integration_validation.md")
_PAPER_MD = os.path.join(_ROOT, "docs", "PAPER_PERSON1_SECTIONS.md")
_PERSON1_README = os.path.join(_ROOT, "PERSON1_README.md")
_FL_HELPERS_PY = os.path.join(_ROOT, "src", "fraud_ml", "experiments", "fl_helpers.py")
_STAGE5_TUNING_PY = os.path.join(_ROOT, "src", "fraud_ml", "experiments", "run_stage5_tuning.py")
_STAGE5_EVAL_PY = os.path.join(_ROOT, "src", "fraud_ml", "experiments", "run_stage5_evaluation.py")
_STAGE5_PLOTS_PY = os.path.join(_ROOT, "src", "fraud_ml", "evaluation", "stage5_plots.py")
_EXPORT_STAGE6_PY = os.path.join(_ROOT, "src", "fraud_ml", "experiments", "export_stage6_package.py")
_INFERENCE_PY = os.path.join(_ROOT, "src", "fraud_ml", "models", "inference.py")
_TEST_STAGE6_PY = os.path.abspath(__file__)

_CORE_RUNTIME_FILES = (
    "model.pt",
    "model_config.json",
    "preprocessor.json",
    "threshold_config.json",
    "feature_contract.json",
    "label_mapping.json",
)
_ALL_PACKAGE_FILES = (*_CORE_RUNTIME_FILES, "version_metadata.json")
_FORBIDDEN_PAYLOAD_KEYS = {
    "label",
    "is_fraud",
    "fraud_type",
    "pattern_tags",
    "campaign_id",
    "receiver_bank_id",
    "fraud_probability",
    "decision",
}


def _read_json(path: str) -> dict[str, Any]:
    """
    Read and decode a UTF-8 JSON file from disk.

    Use: Shared helper for loading Stage 6 configs, manifests, and regression artifacts.
    How it works: Opens `path` with UTF-8 encoding and returns `json.load(fh)`.
    Concepts: Declarative JSON artifact inspection.
    Places used: Module fixtures and Stage 6 test methods.
    Output: Before: JSON file path. After: parsed dictionary.
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _sha256_file(path: str) -> str:
    """
    Compute the live lowercase SHA-256 hex digest of a file on disk.

    Use: Independently verifies SHA-256 digests recorded in `version_metadata.json` and `artifact_manifest_v1.json`.
    How it works: Streams binary chunks of 64 KiB into `hashlib.sha256()` and returns `.hexdigest()`.
    Concepts: Cryptographic release integrity auditing.
    Places used: `TestStage6PackageAndService`, `TestStage6CkksHotSwapAndManifest`.
    Output: Before: file path string. After: 64-character lowercase SHA-256 digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def stage6_service() -> FedShieldInferenceService:
    """
    Load the exported Stage 6 CPU inference service once per test module.

    Use: Supplies `FedShieldInferenceService` without repeating checkpoint disk loads.
    How it works: Calls `FedShieldInferenceService.from_package_dir(_EXPORT_DIR)`.
    Concepts: Module-scoped read-only fixture sharing.
    Places used: `TestStage6PackageAndService`, `TestStage6RegressionAndThresholds`.
    Output: Before: exported directory path. After: CPU `FedShieldInferenceService` instance.
    """
    return FedShieldInferenceService.from_package_dir(_EXPORT_DIR)


@pytest.fixture(scope="module")
def pkg_artifacts() -> dict[str, dict[str, Any]]:
    """
    Load all JSON metadata files inside `models_export/fraud_model_v1/`.

    Use: Avoids repeated disk JSON parsing across package, threshold, feature, and label tests.
    How it works: Reads the 5 JSON files inside `_EXPORT_DIR` into a keyed dictionary.
    Concepts: Co-versioned JSON artifact loading.
    Places used: `TestStage6PackageAndService`, `TestStage6RegressionAndThresholds`.
    Output: Before: none. After: dict mapping JSON stems to parsed payloads.
    """
    return {
        "model_config": _read_json(os.path.join(_EXPORT_DIR, "model_config.json")),
        "threshold_config": _read_json(os.path.join(_EXPORT_DIR, "threshold_config.json")),
        "feature_contract": _read_json(os.path.join(_EXPORT_DIR, "feature_contract.json")),
        "label_mapping": _read_json(os.path.join(_EXPORT_DIR, "label_mapping.json")),
        "version_metadata": _read_json(os.path.join(_EXPORT_DIR, "version_metadata.json")),
    }


@pytest.fixture(scope="module")
def regression_payload() -> dict[str, Any]:
    """
    Load `data/versions/dataset_v2/handoffs/stage6_regression_p3.json`.

    Use: Provides shared access to all 6 deterministic Person 3 regression fixtures.
    How it works: Reads `_REGRESSION_JSON` via `_read_json`.
    Concepts: Zero-leakage serving regression fixture verification.
    Places used: `TestStage6PackageAndService`, `TestStage6RegressionAndThresholds`.
    Output: Before: none. After: parsed regression fixture dictionary.
    """
    return _read_json(_REGRESSION_JSON)


class TestStage6PackageAndService:
    """
    Verify Phase 6.1 production package completeness, CPU-only loading, and feature/label contracts.

    Use: Enforces `models_export/fraud_model_v1/` integrity and Person 3 serving invariants.
    What this class contains: Package completeness/SHA-256 test, CPU-only service load test,
                              feature ordering invariance test, and label mapping alignment test.
    Technologies used and why: PyTorch CPU, pandas/NumPy, and SHA-256 digests matching runtime contracts.
    Key design and overall design: Audits frozen package metadata and executes live CPU inference calls.
    """

    def test_package_completeness_and_version_metadata_integrity(
        self,
        pkg_artifacts: dict[str, dict[str, Any]],
    ) -> None:
        """
        Verify all 7 files exist in `fraud_model_v1/` and match SHA-256 digests and release flags.

        Use: Protects against partial exports, stale hashes, or accidental `Test_Jun` contamination flags.
        How it works: Checks presence of all 7 files, verifies `version_metadata.json` hashes against live
                      files, validates source artifact hashes, and checks `provisional=False` and `CKKS` status.
        Concepts: Release bundle provenance and cryptographic SHA-256 audit.
        Places used: pytest Stage 6 Phase 6.1 suite.
        Output: Before: `models_export/fraud_model_v1/`. After: all completeness and digest checks passed.
        """
        for fname in _ALL_PACKAGE_FILES:
            fpath = os.path.join(_EXPORT_DIR, fname)
            assert os.path.isfile(fpath), f"Missing Stage 6 export file: {fpath}"

        vmeta = pkg_artifacts["version_metadata"]
        mcfg = pkg_artifacts["model_config"]
        tcfg = pkg_artifacts["threshold_config"]

        assert vmeta["model_version"] == "fraud_model_v1"
        assert vmeta["provisional"] is False
        assert mcfg["provisional"] is False
        assert tcfg["provisional"] is False
        assert tcfg["test_split_touched"] is False
        assert vmeta["ckks_integration_status"] == "PENDING_PERSON2_CKKS"
        assert mcfg["ckks_integration_status"] == "PENDING_PERSON2_CKKS"
        assert vmeta["no_flwr_tenseal_runtime_required"] is True
        assert vmeta["stage5_test_jun_reproduction_exact"] is True
        stage5_cfg = _read_json(os.path.join(_ROOT, "configs", "stage5_final_config.json"))
        assert mcfg["selected_config_name"] == stage5_cfg["fedavg_tuned"]["trial_name"]
        assert mcfg["selected_config_name"] in mcfg["training_scope"]
        assert mcfg["hyperparameters"]["weighting_mode"] == stage5_cfg["fedavg_tuned"]["weighting_mode"]
        assert mcfg["hyperparameters"]["fedprox_mu"] == pytest.approx(stage5_cfg["fedavg_tuned"]["fedprox_mu"])

        pkg_hashes = vmeta["package_files_sha256"]
        assert set(pkg_hashes.keys()) == set(_CORE_RUNTIME_FILES)
        for fname, expected_sha in pkg_hashes.items():
            assert _sha256_file(os.path.join(_EXPORT_DIR, fname)) == expected_sha

        for key, ref_info in vmeta["source_reference_artifacts"].items():
            ref_abs = os.path.join(_ROOT, ref_info["path"])
            assert os.path.isfile(ref_abs), f"Missing source reference {key}: {ref_abs}"
            assert _sha256_file(ref_abs) == ref_info["sha256"], f"SHA mismatch for {key}"

    def test_inference_service_loads_cpu_only_without_fl_deps(
        self,
        stage6_service: FedShieldInferenceService,
    ) -> None:
        """
        Verify `FedShieldInferenceService` loads `fraud_model_v1` purely on CPU in eval mode.

        Use: Guarantees Person 3's backend loads with zero GPU, buffer, `flwr`, or `tenseal` runtime dependencies.
        How it works: Checks parameter devices (`cpu`), `training is False`, `0` buffers, `4,289` params,
                      and absence of `flwr`/`tenseal` in `sys.modules`.
        Concepts: Lightweight CPU-only serving isolation (`MODEL_CONTRACT_v1`).
        Places used: pytest Stage 6 Phase 6.1-6.2 suite.
        Output: Before: initialized `stage6_service`. After: CPU-only model invariants verified.
        """
        assert stage6_service.model_version == "fraud_model_v1"
        assert stage6_service.provisional is False
        assert all(p.device.type == "cpu" for p in stage6_service.model.parameters())
        assert stage6_service.model.training is False
        assert len(list(stage6_service.model.buffers())) == 0
        assert stage6_service.model.count_parameters() == 4289
        assert "flwr" not in sys.modules
        assert "tenseal" not in sys.modules

    def test_feature_columns_order_invariance_and_contract_parity(
        self,
        stage6_service: FedShieldInferenceService,
        pkg_artifacts: dict[str, dict[str, Any]],
        regression_payload: dict[str, Any],
    ) -> None:
        """
        Verify `FEATURE_COLUMNS` parity across contracts and `< 1e-6` invariance under key/column shuffling.

        Use: Prevents silent column-order bugs between training, exported contracts, and FastAPI callers.
        How it works: Compares `service.feature_columns`, package `feature_contract.json`, and
                      `configs/feature_contract_v1.json`, then compares predictions on canonical, reversed,
                      and randomly permuted DataFrames and dicts.
        Concepts: Train-serving feature ordering invariance (`feature_contract_v1`).
        Places used: pytest Stage 6 Phase 6.2 Check 1.
        Output: Before: regression feature vectors. After: exact contract equality and `< 1e-6` score parity.
        """
        fcon_pkg = pkg_artifacts["feature_contract"]
        fcon_cfg = _read_json(_FEATURE_CONTRACT_CFG)

        assert len(FEATURE_COLUMNS) == 33
        assert stage6_service.feature_columns == FEATURE_COLUMNS
        assert fcon_pkg["feature_columns"] == FEATURE_COLUMNS
        assert fcon_pkg["ordered_feature_list"] == FEATURE_COLUMNS
        assert fcon_cfg["ordered_feature_list"] == FEATURE_COLUMNS
        for key, val in fcon_cfg.items():
            assert fcon_pkg[key] == val

        feat_cases = regression_payload["feature_vector_cases"]
        df_ordered = pd.DataFrame(
            [fc["features_ordered"] for fc in feat_cases],
            columns=FEATURE_COLUMNS,
        )
        rng = np.random.default_rng(42)
        shuffled_cols = [FEATURE_COLUMNS[i] for i in rng.permutation(len(FEATURE_COLUMNS))]

        preds_ord = stage6_service.predict_batch(df_ordered)
        preds_rev = stage6_service.predict_batch(df_ordered[list(reversed(FEATURE_COLUMNS))])
        preds_shuf = stage6_service.predict_batch(df_ordered[shuffled_cols])

        for p0, p_rev, p_shuf in zip(preds_ord, preds_rev, preds_shuf):
            assert abs(p0["fraud_probability"] - p_rev["fraud_probability"]) < PARITY_TOLERANCE
            assert abs(p0["fraud_probability"] - p_shuf["fraud_probability"]) < PARITY_TOLERANCE
            assert p0["decision"] == p_rev["decision"] == p_shuf["decision"]

        base_dict = feat_cases[0]["features_dict"]
        shuf_dict = {col: base_dict[col] for col in shuffled_cols}
        res_dict_ord = stage6_service.predict_from_features(base_dict)
        res_dict_shuf = stage6_service.predict_from_features(shuf_dict)
        assert abs(res_dict_ord["fraud_probability"] - res_dict_shuf["fraud_probability"]) < PARITY_TOLERANCE
        assert res_dict_ord["decision"] == res_dict_shuf["decision"]

    def test_label_mapping_alignment_with_config(
        self,
        pkg_artifacts: dict[str, dict[str, Any]],
    ) -> None:
        """
        Verify `models_export/fraud_model_v1/label_mapping.json` aligns exactly with `configs/label_mapping_v1.json`.

        Use: Guarantees consistent binary labels and 6-pattern taxonomy IDs for Person 3 UI/explanations.
        How it works: Verifies every key in `configs/label_mapping_v1.json`, `pattern_id_map`,
                      `decision_labels`, and `emerging_pattern` fields in exported `label_mapping.json`.
        Concepts: Co-versioned fraud taxonomy and decision label synchronization.
        Places used: pytest Stage 6 Phase 6.1-6.2 suite.
        Output: Before: exported and global label mappings. After: exact taxonomy alignment confirmed.
        """
        lmap_pkg = pkg_artifacts["label_mapping"]
        lmap_cfg = _read_json(_LABEL_MAPPING_CFG)

        for key, val in lmap_cfg.items():
            assert lmap_pkg[key] == val

        assert lmap_pkg["model_version"] == "fraud_model_v1"
        assert lmap_pkg["decision_labels"] == {"negative": "GENUINE", "positive": "FRAUD"}
        assert lmap_pkg["pattern_id_map"] == {
            "0": "abnormal_spending",
            "1": "rapid_burst",
            "2": "possible_account_takeover",
            "3": "fan_out",
            "4": "fan_in",
            "5": "possible_mule_network",
        }
        assert lmap_pkg["emerging_pattern"]["pattern_name"] == "possible_account_takeover"
        assert lmap_pkg["emerging_pattern"]["source_bank"] == "Axis"
        assert lmap_pkg["emerging_pattern"]["recipient_banks"] == ["HDFC", "ICICI", "Kotak", "SBI"]


class TestStage6RegressionAndThresholds:
    """
    Verify Person 3 regression fixtures, `Val_May` thresholds, boundary flips, and invalid input guards.

    Use: Validates Phase 6.2 Checks 2-6 against `stage6_regression_p3.json` and live CPU calls.
    What this class contains: Regression schema/parity test, threshold calibration & boundary flip test,
                              and negative-path invalid input exception test.
    Technologies used and why: `jsonschema` Draft 2020-12 validator, pandas, NumPy, and `FedShieldInferenceService`.
    Key design and overall design: Tests both valid end-to-end prediction flows and fail-fast error handling.
    """

    def test_regression_fixtures_schema_no_leakage_and_parity(
        self,
        stage6_service: FedShieldInferenceService,
        regression_payload: dict[str, Any],
    ) -> None:
        """
        Verify `stage6_regression_p3.json` schema compliance, zero label leakage, and `< 1e-6` CPU parity.

        Use: Ensures Person 3 consumes clean scoring-time payloads whose predictions match expected CPU outputs.
        How it works: Validates every `tx_dict` and `prior_history_rows` entry against `ScoringTimeTransaction`,
                      checks timestamps `< 2026-06-01`, checks zero forbidden label keys inside inputs,
                      and asserts `predict_transaction`, `predict_from_features`, and `predict_batch` parity.
        Concepts: Schema-validated zero-leakage regression testing.
        Places used: pytest Stage 6 Phase 6.2 suite.
        Output: Before: 6 regression fixtures. After: schema, leakage, parity, and GENUINE+FRAUD coverage verified.
        """
        schema = _read_json(_TX_SCHEMA_JSON)
        tx_schema = {
            "$schema": schema["$schema"],
            "$defs": schema["$defs"],
            "$ref": "#/$defs/ScoringTimeTransaction",
        }

        assert regression_payload["test_split_touched"] is False
        assert regression_payload["model_version"] == "fraud_model_v1"
        assert regression_payload["provisional"] is False
        assert regression_payload["ordered_feature_columns"] == FEATURE_COLUMNS
        assert regression_payload["n_cases"] == 6

        raw_cases = regression_payload["raw_transaction_cases"]
        feat_cases = regression_payload["feature_vector_cases"]
        exp_map = regression_payload["expected_cpu_outputs"]
        assert len(raw_cases) == len(feat_cases) == len(exp_map) == 6

        for rc in raw_cases:
            assert set(rc.keys()).isdisjoint(_FORBIDDEN_PAYLOAD_KEYS)
            assert set(rc["tx_dict"].keys()).isdisjoint(_FORBIDDEN_PAYLOAD_KEYS)
            jsonschema.validate(instance=rc["tx_dict"], schema=tx_schema)
            assert pd.Timestamp(rc["tx_dict"]["timestamp"]) < pd.Timestamp("2026-06-01 00:00:00")
            for prior_row in rc["prior_history_rows"]:
                assert set(prior_row.keys()).isdisjoint(_FORBIDDEN_PAYLOAD_KEYS)
                jsonschema.validate(instance=prior_row, schema=tx_schema)
                assert pd.Timestamp(prior_row["timestamp"]) < pd.Timestamp("2026-06-01 00:00:00")

        for fc in feat_cases:
            assert set(fc.keys()).isdisjoint(_FORBIDDEN_PAYLOAD_KEYS)
            assert list(fc["features_dict"].keys()) == FEATURE_COLUMNS
            assert len(fc["features_ordered"]) == 33

        batch_df = pd.DataFrame([fc["features_ordered"] for fc in feat_cases], columns=FEATURE_COLUMNS)
        batch_preds = stage6_service.predict_batch(batch_df)

        decisions: set[str] = set()
        for rc, fc, batch_res in zip(raw_cases, feat_cases, batch_preds):
            cid = rc["case_id"]
            assert fc["case_id"] == cid
            exp = exp_map[cid]
            decisions.add(exp["decision"])

            hist_df = pd.DataFrame(rc["prior_history_rows"]) if rc["prior_history_rows"] else None
            res_tx = stage6_service.predict_transaction(rc["tx_dict"], prior_history_df=hist_df)
            res_dict = stage6_service.predict_from_features(fc["features_dict"])
            res_vec = stage6_service.predict_from_features(np.asarray(fc["features_ordered"], dtype=np.float32))

            for res in (res_tx, res_dict, res_vec, batch_res):
                assert abs(float(res["fraud_probability"]) - float(exp["fraud_probability"])) < PARITY_TOLERANCE
                assert res["decision"] == exp["decision"]
                assert math.isclose(float(res["threshold"]), float(exp["threshold"]), abs_tol=1e-12)
                assert res["model_version"] == "fraud_model_v1"
                assert res["provisional"] is False

        assert {"GENUINE", "FRAUD"}.issubset(decisions)

    def test_threshold_consistency_val_fpr_and_boundary_flip(
        self,
        stage6_service: FedShieldInferenceService,
        pkg_artifacts: dict[str, dict[str, Any]],
        regression_payload: dict[str, Any],
    ) -> None:
        """
        Verify frozen `Val_May` threshold bounds, per-bank entries, and live decision boundary flip.

        Use: Confirms `threshold_config.json` and `FedShieldInferenceService` interpret thresholds consistently.
        How it works: Checks `service.threshold == threshold_config['threshold']`, `0 < thr < 1`,
                      `Val_May` pooled and per-bank `val_fpr <= 0.02` across all 5 banks, `_format_response`
                      boundary flips, and bisected live 33-D feature vector flips across `service.threshold`.
        Concepts: Validation-only FPR-bounded thresholding and boundary monotonicity.
        Places used: pytest Stage 6 Phase 6.2 Check 4.
        Output: Before: service, threshold config, and regression vectors. After: boundary & FPR checks passed.
        """
        tcfg = pkg_artifacts["threshold_config"]
        thr = float(stage6_service.threshold)
        assert math.isclose(thr, float(tcfg["threshold"]), abs_tol=1e-12)
        assert 0.0 < thr < 1.0
        assert tcfg["selection_split"] == "Val_May"
        assert float(tcfg["target_max_fpr"]) == pytest.approx(0.02, abs=1e-9)
        assert float(tcfg["val_metrics"]["val_fpr"]) <= 0.02 + 1e-12

        per_bank = tcfg["per_bank_thresholds"]
        assert set(per_bank.keys()) == set(ALL_BANKS)
        for bank, binfo in per_bank.items():
            assert 0.0 < float(binfo["threshold"]) < 1.0, bank
            assert float(binfo["val_fpr"]) <= 0.02 + 1e-12, bank

        assert stage6_service._format_response(thr - 1e-7)["decision"] == "GENUINE"
        assert stage6_service._format_response(thr)["decision"] == "FRAUD"
        assert stage6_service._format_response(thr + 1e-7)["decision"] == "FRAUD"

        feat_cases = regression_payload["feature_vector_cases"]
        exp_map = regression_payload["expected_cpu_outputs"]
        low_vec = np.asarray(
            next(fc["features_ordered"] for fc in feat_cases if exp_map[fc["case_id"]]["decision"] == "GENUINE"),
            dtype=np.float64,
        )
        high_vec = np.asarray(
            next(fc["features_ordered"] for fc in feat_cases if exp_map[fc["case_id"]]["decision"] == "FRAUD"),
            dtype=np.float64,
        )
        x_bel, p_bel, x_abv, p_abv = _bisect_threshold_boundary(stage6_service, low_vec, high_vec)
        assert p_bel < thr <= p_abv
        assert stage6_service.predict_from_features(x_bel)["decision"] == "GENUINE"
        assert stage6_service.predict_from_features(x_abv)["decision"] == "FRAUD"

    def test_invalid_inputs_and_missing_package_guards(
        self,
        stage6_service: FedShieldInferenceService,
        regression_payload: dict[str, Any],
        tmp_path: Any,
    ) -> None:
        """
        Verify fail-safe `ValueError` and `FileNotFoundError` guards on malformed serving inputs.

        Use: Confirms `FedShieldInferenceService` rejects bad feature frames, vectors, dicts, and dirs.
        How it works: Exercises missing feature column, wrong 1-D length, NaN, Inf, string, bool,
                      missing raw `tx_dict` field, empty batch, and missing package directory.
        Concepts: Defensive validation at API boundaries (`Check 6`).
        Places used: pytest Stage 6 Phase 6.2 Check 6.
        Output: Before: invalid test inputs. After: exact expected exceptions raised.
        """
        rc0 = regression_payload["raw_transaction_cases"][0]
        fc0 = regression_payload["feature_vector_cases"][0]
        df_one = pd.DataFrame([fc0["features_ordered"]], columns=FEATURE_COLUMNS)
        vec_one = np.asarray(fc0["features_ordered"], dtype=np.float32)

        with pytest.raises(ValueError):
            stage6_service.predict_from_features(df_one.drop(columns=["amount"]))

        with pytest.raises(ValueError):
            stage6_service.predict_from_features(np.zeros(10, dtype=np.float32))

        bad_nan = df_one.copy()
        bad_nan.iloc[0, 0] = np.nan
        with pytest.raises(ValueError):
            stage6_service.predict_from_features(bad_nan)

        bad_inf = vec_one.copy()
        bad_inf[1] = np.inf
        with pytest.raises(ValueError):
            stage6_service.predict_from_features(bad_inf)

        bad_str = dict(fc0["features_dict"])
        bad_str["amount"] = "not_a_number"
        with pytest.raises(ValueError):
            stage6_service.predict_from_features(bad_str)

        bad_bool = dict(fc0["features_dict"])
        bad_bool["amount"] = True
        with pytest.raises(ValueError):
            stage6_service.predict_from_features(bad_bool)

        bad_tx = dict(rc0["tx_dict"])
        del bad_tx["amount"]
        with pytest.raises(ValueError):
            stage6_service.predict_transaction(bad_tx)

        with pytest.raises(ValueError):
            stage6_service.predict_batch(df_one.iloc[:0])

        missing_dir = tmp_path / "missing_pkg_dir"
        missing_dir.mkdir(parents=True, exist_ok=True)
        with pytest.raises(FileNotFoundError):
            FedShieldInferenceService.from_package_dir(str(missing_dir))


class TestStage6CkksHotSwapAndManifest:
    """
    Verify `--ckks-ckpt` hot-swap isolation and live `configs/artifact_manifest_v1.json` integrity.

    Use: Ensures Person 2 can swap encrypted CKKS checkpoints cleanly and CI/QA can audit all digests.
    What this class contains: CKKS hot-swap + invalid-ckpt test in `tmp_path`, live manifest digest &
                              `.gitignore` verification, and `--refresh-manifest-only` CLI smoke test.
    Technologies used and why: PyTorch `FedShieldMLP`, `export_fraud_model_v1`, `build_artifact_manifest_v1`.
    Key design and overall design: Runs CKKS hot-swap and CLI manifest refresh strictly inside `tmp_path`
                                   without touching production `models_export/fraud_model_v1/`.
    """

    def test_ckks_ckpt_hot_swap_and_invalid_ckpt_guard(self, tmp_path: Any) -> None:
        """
        Verify `--ckks-ckpt` hot-swaps perturbed CKKS weights cleanly and rejects mismatched checkpoints.

        Use: Proves Person 2's decrypted CKKS `.pt` exports into a 7-file CPU bundle without asserting
             exact parity against plaintext `seed=42` weights, while still running `Val_May` + `Test_Jun`.
        How it works: Loads `fraud_model_v1/model.pt`, applies small deterministic noise (`std=1e-4`),
                      saves to `tmp_path`, runs `export_fraud_model_v1(..., ckks_ckpt=..., export_dir=...)`,
                      loads `FedShieldInferenceService`, and checks invalid-width ckpt raises `ValueError`.
        Concepts: Contract-enforced CKKS weight hot-swapping & `Val_May`-only threshold recalibration.
        Places used: pytest Stage 6 Phase 6.1 CKKS integration suite.
        Output: Before: synthetic perturbed CKKS checkpoint. After: verified `VERIFIED_CKKS` export & serving.
        """
        base_model = FedShieldMLP.load_checkpoint(os.path.join(_EXPORT_DIR, "model.pt"), map_location="cpu")
        rng = np.random.default_rng(123)
        perturbed_vec = base_model.get_parameters_vector() + rng.normal(0.0, 1e-4, size=4289).astype(np.float32)

        ckks_model = FedShieldMLP(input_dim=33, hidden_dims=(64, 32), dropout=0.15)
        ckks_model.set_parameters_vector(perturbed_vec)
        ckks_ckpt_path = str(tmp_path / "ckks_round8_sim.pt")
        ckks_model.save_checkpoint(ckks_ckpt_path, extra_meta={"ckks_poly_modulus_degree": 8192})

        out_dir = str(tmp_path / "fraud_model_ckks_v1")
        res = export_fraud_model_v1(export_dir=out_dir, ckks_ckpt=ckks_ckpt_path)

        assert res["version_metadata"]["ckks_integration_status"] == "VERIFIED_CKKS"
        assert res["configs_map"]["model_config"]["ckks_integration_status"] == "VERIFIED_CKKS"
        assert res["pre_export_repro"]["status"] == "PASS"
        assert res["pooled_val_block"]["val_fpr"] <= 0.02 + 1e-12

        for fname in _ALL_PACKAGE_FILES:
            assert os.path.isfile(os.path.join(out_dir, fname))

        ckks_svc = FedShieldInferenceService.from_package_dir(out_dir)
        assert ckks_svc.model_version == "fraud_model_v1"
        assert ckks_svc.provisional is False
        pred = ckks_svc.predict_from_features([0.0] * 33)
        assert 0.0 <= float(pred["fraud_probability"]) <= 1.0
        assert pred["decision"] in {"GENUINE", "FRAUD"}

        ckks_manifest = build_artifact_manifest_v1(
            manifest_path=str(tmp_path / "ckks_manifest.json"),
            export_dir=out_dir,
        )
        assert ckks_manifest["ckks_integration_status"] == "VERIFIED_CKKS"

        bad_model = FedShieldMLP(input_dim=33, hidden_dims=(32, 16), dropout=0.15)
        bad_ckpt_path = str(tmp_path / "bad_ckks.pt")
        bad_model.save_checkpoint(bad_ckpt_path)
        with pytest.raises(ValueError):
            _load_and_validate_ckks_ckpt(bad_ckpt_path, _read_json(os.path.join(_ROOT, "configs", "model_contract_v1.json")))

    def test_empty_ckks_ckpt_matches_none_and_temp_path_sanitization(
        self,
        tmp_path: Any,
        regression_payload: dict[str, Any],
    ) -> None:
        """
        Verify `ckks_ckpt=""` matches `None` (`PENDING_PERSON2_CKKS`) and `<TEMP>` sanitizes logs.

        Use: Guards against empty-string truthiness drift in Stage 6 CLI/API entrypoints and prevents
             local OS username/temp paths from leaking into Git-tracked Stage 6 integration reports.
        How it works: Tests `_normalize_optional_path` and `_sanitize_temp_paths`, runs
                      `export_fraud_model_v1(..., ckks_ckpt="")` and `run_stage6_integration_checks`
                      inside `tmp_path`, and verifies `PENDING_PERSON2_CKKS` plus `<TEMP>` masking in
                      both JSON and Markdown outputs.
        Concepts: Optional argument canonicalization and portable PII-free validation logging.
        Places used: pytest Stage 6 Phase 6.1-6.2 suite.
        Output: Before: empty `ckks_ckpt=""` & temp directory path. After: consistent status & `<TEMP>` logs.
        """
        assert _normalize_optional_path(None) is None
        assert _normalize_optional_path("") is None
        assert _normalize_optional_path("   ") is None
        assert _normalize_optional_path(" ckks.pt ") == "ckks.pt"

        sys_tmp = tempfile.gettempdir()
        sample_err = f"Missing inference artifact: {os.path.join(sys_tmp, 'fedshield_missing_pkg_check', 'model.pt')}"
        sanitized = _sanitize_temp_paths(sample_err)
        assert "<TEMP>" in sanitized
        assert sys_tmp not in sanitized

        out_dir = str(tmp_path / "empty_ckks_pkg")
        export_res = export_fraud_model_v1(export_dir=out_dir, ckks_ckpt="")
        assert export_res["version_metadata"]["ckks_integration_status"] == "PENDING_PERSON2_CKKS"
        assert export_res["version_metadata"]["ckks_ckpt_source"] is None
        assert export_res["configs_map"]["model_config"]["ckks_integration_status"] == "PENDING_PERSON2_CKKS"
        assert export_res["pre_export_repro"]["status"] == "PASS"

        checks_json = str(tmp_path / "stage6_checks_tmp.json")
        report_md = str(tmp_path / "stage6_val_tmp.md")
        report = run_stage6_integration_checks(
            export_dir=out_dir,
            fed_prep_ref=export_res["fed_prep"],
            val_caches=export_res["val_caches"],
            v2_dir=export_res["v2_dir"],
            stage5_results_path=DEFAULT_STAGE5_TEST_RESULTS,
            regression_payload=regression_payload,
            per_bank_thresholds=export_res["per_bank_thresholds"],
            ckks_ckpt="",
            regression_json=_REGRESSION_JSON,
            checks_json=checks_json,
            report_md=report_md,
        )
        assert report["ckks_integration_status"] == "PENDING_PERSON2_CKKS"
        assert report["overall_status"] == "PASS"
        missing_case = next(
            c for c in report["checks"]["6_graceful_failure_invalid_inputs"]["cases"]
            if c["case"] == "missing_package_artifact"
        )
        assert "<TEMP>" in missing_case["message"]
        assert sys_tmp not in missing_case["message"]
        md_text = open(report_md, "r", encoding="utf-8").read()
        assert "<TEMP>" in md_text
        assert sys_tmp not in md_text

    def test_bfv_ckpt_hot_swap_preserves_legacy_ckks_metadata(self, tmp_path: Any) -> None:
        """
        Verify `--bfv-ckpt` / `bfv_ckpt` hot-swap sets `VERIFIED_BFV` cleanly alongside legacy metadata.

        Use: Proves Person 2 can drop a BFV-reconstructed `FedShieldMLP` `.pt` checkpoint into Stage 6
             export and integration checks while preserving historical CKKS schema compatibility.
        How it works: Saves a tiny perturbed `FedShieldMLP(33)` to `tmp_path/bfv_r8.pt`, exports via
                      `export_fraud_model_v1(..., bfv_ckpt=..., export_dir=...)`, asserts `he_scheme == "BFV"`,
                      `he_integration_status == "VERIFIED_BFV"`, `PENDING_PERSON2_CKKS` left non-fabricated,
                      and verifies BFV manifest headers via `build_artifact_manifest_v1`.
        Concepts: Additive BFV/CKKS Stage 6 package export without overwriting historical CKKS records.
        Places used: pytest Stage 6 BFV hot-swap suite.
        Output: Before: temporary BFV `.pt` checkpoint. After: verified `VERIFIED_BFV` export & manifest pass.
        """
        base_model = FedShieldMLP.load_checkpoint(os.path.join(_EXPORT_DIR, "model.pt"), map_location="cpu")
        vec = base_model.get_parameters_vector().copy()
        vec[0] = float(vec[0] + 1e-4)
        bfv_m = FedShieldMLP(input_dim=33, hidden_dims=(64, 32), dropout=0.15)
        bfv_m.set_parameters_vector(vec)
        bfv_ckpt = str(tmp_path / "bfv_r8.pt")
        bfv_m.save_checkpoint(bfv_ckpt, extra_meta={"he_scheme": "BFV", "bfv_trials": 32})

        bfv_out = str(tmp_path / "fraud_model_bfv_v1")
        res = export_fraud_model_v1(export_dir=bfv_out, bfv_ckpt=bfv_ckpt)
        assert res["version_metadata"]["he_scheme"] == "BFV"
        assert res["version_metadata"]["he_integration_status"] == "VERIFIED_BFV"
        assert res["version_metadata"]["bfv_ckpt_source"] is not None
        assert res["version_metadata"]["ckks_integration_status"] == "PENDING_PERSON2_CKKS"
        assert res["configs_map"]["model_config"]["he_scheme"] == "BFV"
        assert res["configs_map"]["model_config"]["he_integration_status"] == "VERIFIED_BFV"
        assert "FEDERATED BFV ENCRYPTED" in res["configs_map"]["model_config"]["training_scope"]

        bfv_manifest = build_artifact_manifest_v1(manifest_path=str(tmp_path / "bfv_manifest.json"), export_dir=bfv_out)
        assert bfv_manifest["he_scheme"] == "BFV"
        assert bfv_manifest["he_integration_status"] == "VERIFIED_BFV"
        assert bfv_manifest["ckks_integration_status"] == "PENDING_PERSON2_CKKS"

    def test_artifact_manifest_v1_schema_digests_and_refresh_cli(self, tmp_path: Any) -> None:
        """
        Verify `configs/artifact_manifest_v1.json` digests, sizes, `.gitignore` tags, and refresh CLI.

        Use: Guarantees every Stage 1-6 artifact digest matches disk and `--refresh-manifest-only` works.
        How it works: Audits required top-level fields, verifies self-exclusion, recomputes SHA-256 and
                      byte sizes for EVERY listed entry, checks `.gitignore` tracking classification via
                      `git check-ignore --no-index -z --stdin` (with prefix/suffix fallback when `git`
                      is unavailable), and invokes `main(["--refresh-manifest-only", ...])` in `tmp_path`.
        Concepts: Reproducible cryptographic manifest and Git vs. large-artifact storage governance.
        Places used: pytest Stage 6 Phase 6.3 manifest audit.
        Output: Before: `configs/artifact_manifest_v1.json`. After: 100% digest, size, and CLI parity verified.
        """
        assert os.path.isfile(_ARTIFACT_MANIFEST_JSON)
        manifest = _read_json(_ARTIFACT_MANIFEST_JSON)

        for req_key in ("manifest_version", "dataset_version", "model_version", "artifacts", "storage_summary"):
            assert req_key in manifest

        assert manifest["dataset_version"] == "dataset_v2"
        assert manifest["model_version"] == "fraud_model_v1"
        artifacts = manifest["artifacts"]
        assert isinstance(artifacts, list) and len(artifacts) == manifest["n_artifacts"]

        listed_paths = {entry["path"] for entry in artifacts}
        assert "configs/artifact_manifest_v1.json" not in listed_paths
        for fname in _ALL_PACKAGE_FILES:
            assert f"models_export/fraud_model_v1/{fname}" in listed_paths
        for expected_doc in (
            "PERSON1_README.md",
            "docs/PAPER_PERSON1_SECTIONS.md",
            "docs/stage6_integration_validation.md",
            "evaluation/results/stage6_integration_checks.json",
            "data/versions/dataset_v2/handoffs/stage6_regression_p3.json",
        ):
            assert expected_doc in listed_paths

        def _git_ignored_paths(paths: Sequence[str]) -> Optional[set[str]]:
            """
            Query `git check-ignore` in batch to determine which paths `.gitignore` excludes.

            Use: Authoritatively verifies manifest `git_tracked` flags against live `.gitignore` rules.
            How it works: Runs `git check-ignore --no-index -z --stdin` in binary mode when `git` and
                          `.git/` are present; returns `None` to trigger rule-based fallback otherwise.
            Concepts: Subprocess binary NUL-delimited Git ignore resolution.
            Places used: `test_artifact_manifest_v1_schema_digests_and_refresh_cli()`.
            Output: Before: sequence of repo-relative paths. After: set of ignored paths or `None`.
            """
            if not shutil.which("git") or not os.path.isdir(os.path.join(_ROOT, ".git")):
                return None
            proc = subprocess.run(
                ["git", "check-ignore", "--no-index", "-z", "--stdin"],
                input="\0".join(paths).encode("utf-8"),
                cwd=_ROOT,
                capture_output=True,
                check=False,
            )
            if proc.returncode not in (0, 1):
                return None
            return {p for p in proc.stdout.decode("utf-8").split("\0") if p}

        git_ignored = _git_ignored_paths([entry["path"] for entry in artifacts])

        tracked_count = 0
        ignored_count = 0
        tracked_bytes = 0
        ignored_bytes = 0

        for entry in artifacts:
            rel_p = entry["path"]
            abs_p = os.path.normpath(os.path.join(_ROOT, rel_p))
            assert os.path.isfile(abs_p), f"Manifest entry missing on disk: {rel_p}"
            assert int(entry["size_bytes"]) == os.path.getsize(abs_p), rel_p
            assert entry["sha256"] == _sha256_file(abs_p), f"SHA-256 mismatch for {rel_p}"

            if git_ignored is not None:
                assert entry["git_tracked"] is (rel_p not in git_ignored), rel_p
            else:
                if rel_p.startswith(("configs/", "data/schemas/", "docs/", "evaluation/results/")) or rel_p == "PERSON1_README.md":
                    assert entry["git_tracked"] is True, rel_p
                if rel_p.startswith(("data/raw/", "data/versions/", "models_export/")) or rel_p.endswith(".pt"):
                    assert entry["git_tracked"] is False, rel_p

            if entry["git_tracked"]:
                tracked_count += 1
                tracked_bytes += int(entry["size_bytes"])
            else:
                ignored_count += 1
                ignored_bytes += int(entry["size_bytes"])

        ss = manifest["storage_summary"]
        assert ss["total_files"] == len(artifacts) == tracked_count + ignored_count
        assert ss["total_bytes"] == tracked_bytes + ignored_bytes
        assert ss["git_tracked_files"] == tracked_count
        assert ss["git_tracked_bytes"] == tracked_bytes
        assert ss["git_ignored_files"] == ignored_count
        assert ss["git_ignored_bytes"] == ignored_bytes

        tmp_manifest = str(tmp_path / "refreshed_manifest.json")
        export_stage6_main(["--refresh-manifest-only", "--manifest-json", tmp_manifest])
        assert os.path.isfile(tmp_manifest)
        refreshed = _read_json(tmp_manifest)
        assert refreshed["n_artifacts"] == manifest["n_artifacts"]
        assert [(e["path"], e["sha256"]) for e in refreshed["artifacts"]] == [
            (e["path"], e["sha256"]) for e in artifacts
        ]

        direct = build_artifact_manifest_v1(manifest_path=str(tmp_path / "direct_manifest.json"))
        assert direct["n_artifacts"] == manifest["n_artifacts"]

        with open(_EXPORT_STAGE6_PY, "r", encoding="utf-8") as fh:
            src_tree = ast.parse(fh.read())
        pipeline_fn = next(
            n for n in src_tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_stage6_pipeline"
        )
        called_names = {
            getattr(c.func, "id", None)
            for c in ast.walk(pipeline_fn)
            if isinstance(c, ast.Call)
        }
        assert "build_artifact_manifest_v1" in called_names


class TestStage6DocsAndASTCompliance:
    """
    Verify Stage 6 integration report JSON, documentation presence, and AST docstring/import rules.

    Use: Ensures Phase 6.2/6.3/6.4 documentation and source code comply with FedShield quality contracts.
    What this class contains: Integration report & docs existence test, plus AST docstring & zero-FL-import test.
    Technologies used and why: Python `ast` module and JSON/Markdown readers.
    Key design and overall design: Static AST parsing prevents silent dependency or docstring regressions.
    """

    def test_integration_checks_report_and_stage6_docs_exist(self) -> None:
        """
        Verify `stage6_integration_checks.json` (`6/6 PASS`) and required Stage 6 Markdown docs.

        Use: Confirms all Phase 6.2 checks passed and Phases 6.3/6.4 documentation files are populated.
        How it works: Asserts `overall_status == "PASS"` (`6/6`) in `stage6_integration_checks.json` and
                      verifies `PERSON1_README.md`, `PAPER_PERSON1_SECTIONS.md`, and
                      `stage6_integration_validation.md` exist and document `version_metadata.json`.
        Concepts: Stage 6 gate verification across validation logs and reproducibility/paper docs.
        Places used: pytest Stage 6 completion gate suite.
        Output: Before: Stage 6 JSON and Markdown files. After: verified pass status and doc coverage.
        """
        checks = _read_json(_CHECKS_JSON)
        assert checks["overall_status"] == "PASS"
        assert checks["n_checks_total"] == 6
        assert checks["n_checks_passed"] == 6
        assert len(checks["checks"]) == 6
        for cname, cpayload in checks["checks"].items():
            assert cpayload["status"] == "PASS", cname

        for doc_path in (_PERSON1_README, _PAPER_MD, _VALIDATION_MD):
            assert os.path.isfile(doc_path), f"Missing doc: {doc_path}"
            assert os.path.getsize(doc_path) > 1000, f"Unexpectedly small doc: {doc_path}"

        with open(_VALIDATION_MD, "r", encoding="utf-8") as fh:
            val_md = fh.read()
        for fname in _ALL_PACKAGE_FILES:
            assert fname in val_md, f"{fname} missing from stage6_integration_validation.md"

    def test_ast_docstrings_and_zero_fl_tenseal_imports(self) -> None:
        """
        Verify 4-part module/class docstrings, 5-part function docstrings, zero unused imports, and zero `flwr`/`tenseal` imports.

        Use: Enforces global docstring standards, import hygiene, and strict CPU runtime isolation across Stage 5/6 modules.
        How it works: Parses ASTs of `fl_helpers.py`, `run_stage5_tuning.py`, `run_stage5_evaluation.py`,
                      `stage5_plots.py`, `export_stage6_package.py`, `test_stage6_exports.py`, and
                      `inference.py`, checking 4-part module/class docstrings, 5-part function docstrings
                      on Stage 5/6 files, zero unused imports, and zero `flwr`/`tenseal` import nodes.
        Concepts: Automated static AST code-quality & dependency-boundary enforcement.
        Places used: pytest Stage 6 QA suite.
        Output: Before: Stage 5/6 Python source files. After: docstring, unused-import & dependency checks pass.
        """
        required_module_sections = (
            "What this file does:",
            "Overall design:",
            "Elements",
            "Final output",
        )
        required_class_sections = (
            "Use:",
            "What this class contains:",
            "Technologies used and why:",
            "Key design and overall design:",
        )
        required_fn_sections = ("Use:", "How it works:", "Concepts:", "Places used:", "Output:")

        audit_targets = (
            (_FL_HELPERS_PY, True, True),
            (_STAGE5_TUNING_PY, True, True),
            (_STAGE5_EVAL_PY, True, True),
            (_STAGE5_PLOTS_PY, True, True),
            (_EXPORT_STAGE6_PY, True, True),
            (_TEST_STAGE6_PY, True, True),
            (_INFERENCE_PY, False, False),
        )
        for py_path, enforce_five_part_fn, check_unused in audit_targets:
            with open(py_path, "r", encoding="utf-8") as fh:
                src = fh.read()
            tree = ast.parse(src)

            mod_doc = ast.get_docstring(tree)
            assert mod_doc, f"Missing module docstring in {py_path}"
            for sec in required_module_sections:
                assert sec in mod_doc, f"Missing '{sec}' in module docstring of {py_path}"

            imports: list[tuple[int, str]] = []
            used_names: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top_pkg = alias.name.split(".")[0]
                        assert top_pkg not in {"flwr", "tenseal"}, f"Forbidden import {alias.name} in {py_path}"
                        imports.append((node.lineno, alias.asname or top_pkg))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top_pkg = node.module.split(".")[0]
                    assert top_pkg not in {"flwr", "tenseal"}, f"Forbidden from-import {node.module} in {py_path}"
                    for alias in node.names:
                        imports.append((node.lineno, alias.asname or alias.name))
                elif isinstance(node, ast.Name):
                    used_names.add(node.id)
                elif isinstance(node, ast.ClassDef):
                    cls_doc = ast.get_docstring(node)
                    assert cls_doc, f"Missing docstring on class {node.name} in {py_path}"
                    for sec in required_class_sections:
                        assert sec in cls_doc, f"Missing '{sec}' in class {node.name} docstring in {py_path}"
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn_doc = ast.get_docstring(node)
                    assert fn_doc, f"Missing docstring on function {node.name} in {py_path}"
                    if enforce_five_part_fn:
                        for sec in required_fn_sections:
                            assert sec in fn_doc, f"Missing '{sec}' in {node.name} docstring in {py_path}"

            if check_unused:
                unused = [(ln, nm) for ln, nm in imports if nm not in used_names]
                assert not unused, f"Unused imports in {py_path}: {unused}"
