"""
export_stage6_package.py — Stage 6 final export, CPU integration validator, and artifact manifest builder.

What this file does:
    Executes FedShield Stage 6 Phases 6.1-6.3 end-to-end:
      1. Trains the Stage 5 selected federated model (`configs/stage5_final_config.json["fedavg_tuned"]`,
         `seed=42`, `R1..R8`) using the federated `R1` `CausalPreprocessor` (`from_federated_stats`,
         zero raw pooling) or loads an optional Person 2 Flower+TenSEAL CKKS `FedShieldMLP` checkpoint
         via `--ckks-ckpt`.
      2. Calibrates pooled and per-bank decision thresholds strictly on `Val_May` (`include_test=False`,
         `max_fpr=0.02`) and verifies Stage 5 `Test_Jun` reproduction before packaging.
      3. Exports the complete versioned CPU package `models_export/fraud_model_v1/` (`model.pt`,
         `model_config.json`, `preprocessor.json`, `threshold_config.json`, `feature_contract.json`,
         `label_mapping.json`, `version_metadata.json` with SHA-256 digests).
      4. Generates 6 deterministic leakage-free regression fixtures (`stage6_regression_p3.json`),
         runs all 6 Phase 6.2 integration validation checks via `FedShieldInferenceService` on CPU,
         and writes `evaluation/results/stage6_integration_checks.json` and
         `docs/stage6_integration_validation.md`.
      5. Builds `configs/artifact_manifest_v1.json` (on full run or `--refresh-manifest-only`) with
         live SHA-256 digests, byte sizes, schema/dataset/model versions, and `.gitignore` tracking flags.

Overall design:
    Reuses frozen Stage 2-5 modules (`CausalPreprocessor`, `FedShieldMLP`, `FedShieldInferenceService`,
    `engineer_single_transaction`, `fl_helpers` (`fit_federated_r1_preprocessor`, `load_round_datasets`,
    `run_fedprox_fl_rounds`, `prepare_scaled_scopes`, `resolve_repo_path`, `rel_repo_path`,
    `sha256_file`), `select_threshold_for_max_fpr`, `evaluate_scope_with_patterns`) without modifying
    any Stage 1-5 files or fabricating `flwr`/`tenseal` metrics. Strictly quarantines `Test_Jun` away
    from preprocessing, training, thresholding, and Person 3 regression fixtures.

Elements:
    PARITY_TOLERANCE, REPRO_TOLERANCE,
    export_fraud_model_v1, generate_regression_fixtures, run_stage6_integration_checks,
    build_artifact_manifest_v1, run_stage6_pipeline, main.

Final output:
    Populated `models_export/fraud_model_v1/`, `data/versions/dataset_v2/handoffs/stage6_regression_p3.json`,
    `evaluation/results/stage6_integration_checks.json`, `docs/stage6_integration_validation.md`, and
    `configs/artifact_manifest_v1.json`.
"""

import argparse
from datetime import datetime, timezone
import math
import os
import sys
import tempfile
import time
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import load_bank_split
from src.fraud_ml.evaluation.emerging_metrics import (
    EMERGING_PATTERN,
    KNOWN_PATTERNS,
    RECIPIENT_BANKS,
    SOURCE_BANK,
    evaluate_scope_with_patterns,
)
from src.fraud_ml.evaluation.metrics import select_threshold_for_max_fpr
from src.fraud_ml.experiments.fl_helpers import (
    fit_federated_r1_preprocessor,
    load_round_datasets,
    prepare_scaled_scopes,
    rel_repo_path,
    resolve_repo_path,
    run_fedprox_fl_rounds,
    sha256_file,
)
from src.fraud_ml.experiments.run_stage4_protocol import (
    ALL_BANKS,
    ROUND_IDS,
    _load_pooled_val_caches,
    _read_json,
    _resolve_manifest_path,
    _write_json,
)
from src.fraud_ml.features.feature_engineering import (
    CONTINUOUS_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    FEATURE_CONTRACT_VERSION,
    MERCHANT_CATEGORY_VOCAB,
    REQUIRED_INPUT_COLUMNS,
    TRANSACTION_TYPE_VOCAB,
    engineer_single_transaction,
)
from src.fraud_ml.models.inference import FedShieldInferenceService
from src.fraud_ml.models.mlp import FedShieldMLP
from src.fraud_ml.scenarios.emerging import SCORING_TIME_COLUMNS

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_STAGE5_CONFIG = os.path.join(_ROOT, "configs", "stage5_final_config.json")
DEFAULT_SCENARIO_CFG = os.path.join(_ROOT, "configs", "emerging_scenario_v1.json")
DEFAULT_FEATURE_CONTRACT = os.path.join(_ROOT, "configs", "feature_contract_v1.json")
DEFAULT_LABEL_MAPPING = os.path.join(_ROOT, "configs", "label_mapping_v1.json")
DEFAULT_MODEL_CONTRACT = os.path.join(_ROOT, "configs", "model_contract_v1.json")
DEFAULT_STAGE5_TEST_RESULTS = os.path.join(_ROOT, "evaluation", "results", "stage5_test_results.json")
DEFAULT_EXPORT_DIR = os.path.join(_ROOT, "models_export", "fraud_model_v1")
DEFAULT_PROVISIONAL_DIR = os.path.join(_ROOT, "models_export", "provisional_mlp_v1")
DEFAULT_HANDOFF_P2_DIR = os.path.join(_ROOT, "models_export", "handoff_p2")
DEFAULT_REGRESSION_JSON = os.path.join(_ROOT, "data", "versions", "dataset_v2", "handoffs", "stage6_regression_p3.json")
DEFAULT_CHECKS_JSON = os.path.join(_ROOT, "evaluation", "results", "stage6_integration_checks.json")
DEFAULT_VALIDATION_MD = os.path.join(_ROOT, "docs", "stage6_integration_validation.md")
DEFAULT_ARTIFACT_MANIFEST = os.path.join(_ROOT, "configs", "artifact_manifest_v1.json")

PARITY_TOLERANCE: float = 1e-6
REPRO_TOLERANCE: float = 1e-6


def _normalize_optional_path(path: Optional[str]) -> Optional[str]:
    """
    Normalize an optional string CLI/API path so empty or whitespace strings become `None`.

    Use: Prevents `ckks_ckpt=""` from splitting truthiness (`if ckks_ckpt`) vs `is not None` checks.
    How it works: Strips whitespace if `path` is a non-empty string; otherwise returns `None`.
    Concepts: Canonical optional CLI argument sanitization.
    Places used: `export_fraud_model_v1()`, `run_stage6_integration_checks()`,
                 `run_stage6_pipeline()`, `main()`.
    Output: Before: optional string path. After: trimmed non-empty string or `None`.
    """
    return path.strip() if isinstance(path, str) and path.strip() else None


def _sanitize_temp_paths(msg: str) -> str:
    """
    Replace local system temporary directory paths inside logged error messages with `<TEMP>`.

    Use: Keeps local developer usernames/temp roots out of Git-tracked Stage 6 JSON/Markdown reports.
    How it works: Replaces normalized and POSIX variants of `tempfile.gettempdir()` in `msg` with `<TEMP>`.
    Concepts: Portable, PII-free diagnostic error reporting.
    Places used: `run_stage6_integration_checks()`.
    Output: Before: raw exception string. After: sanitized message string using `<TEMP>`.
    """
    out = str(msg)
    for raw_tmp in {
        tempfile.gettempdir(),
        os.path.abspath(tempfile.gettempdir()),
        os.path.realpath(tempfile.gettempdir()),
    }:
        norm_tmp = os.path.normpath(raw_tmp)
        for cand in (norm_tmp, norm_tmp.replace("\\", "/"), raw_tmp):
            if cand and cand in out:
                out = out.replace(cand, "<TEMP>")
    return out


def _train_stage5_equal_fedprox(
    v2_dir: str,
    manifest_dict: dict[str, Any],
    init_ckpt: str,
    fl_cfg: dict[str, Any],
    fed_prep: CausalPreprocessor,
    seed: int,
) -> FedShieldMLP:
    """
    Train the Stage 5 selected global `FedShieldMLP` across `R1..R8`.

    Use: Reproduces the exact `seed=42` Stage 5 `fedavg_tuned` global weights without touching `Test_Jun`.
    How it works: Loads seeded per-(round, bank) datasets via `load_round_datasets` (`include_test=False`)
                  and delegates `R1..R8` FedProx client training and scalar linear averaging to
                  `run_fedprox_fl_rounds`.
    Concepts: Cross-silo FedProx optimization with CKKS-compatible static linear parameter averaging.
    Places used: `export_fraud_model_v1()`.
    Output: Before: initialization checkpoint & Stage 5 config. After: CPU eval-ready `FedShieldMLP` (`R8`).
    """
    round_datasets = load_round_datasets(manifest_dict, v2_dir, fed_prep)
    return run_fedprox_fl_rounds(
        manifest_dict=manifest_dict,
        round_datasets=round_datasets,
        init_ckpt=init_ckpt,
        fl_cfg=fl_cfg,
        seed=seed,
    )


def _resolve_he_export_inputs(
    ckks_ckpt: Optional[str] = None,
    bfv_ckpt: Optional[str] = None,
    he_ckpt: Optional[str] = None,
    he_scheme: Optional[str] = None,
) -> tuple[Optional[str], str]:
    """
    Resolve optional HE checkpoint path and active encryption scheme (`BFV` or `CKKS`).

    Use: Enables Person 2 BFV checkpoint hot-swap (`--bfv-ckpt` / `--he-ckpt`) while keeping legacy
         `--ckks-ckpt` calls and historical CKKS integration metadata backward-compatible.
    How it works: Normalizes candidate checkpoint strings, rejects conflicting non-identical paths,
                  checks explicit `he_scheme` (`auto`/`bfv`/`ckks`), infers scheme from flag/path cues,
                  and defaults `he_scheme` to `BFV` when unspecified.
    Concepts: Multi-scheme homomorphic encryption exporter interface (`BFV` + legacy `CKKS`).
    Places used: `export_fraud_model_v1()`, `run_stage6_integration_checks()`, `run_stage6_pipeline()`, `main()`.
    Output: Before: optional checkpoint paths and scheme tag. After: `(normalized_path, scheme)`.
    """
    c_p = _normalize_optional_path(ckks_ckpt)
    b_p = _normalize_optional_path(bfv_ckpt)
    h_p = _normalize_optional_path(he_ckpt)
    non_empty = [p for p in (c_p, b_p, h_p) if p is not None]
    if len(set(non_empty)) > 1:
        raise ValueError("Pass only one of --bfv-ckpt, --he-ckpt, or --ckks-ckpt per Stage 6 export.")

    resolved = b_p or h_p or c_p
    scheme_norm = str(he_scheme).strip().lower() if he_scheme is not None else "auto"
    if scheme_norm not in {"auto", "bfv", "ckks"}:
        raise ValueError(f"Unsupported he_scheme '{he_scheme}'; expected 'auto', 'bfv', or 'ckks'.")

    if scheme_norm in {"bfv", "ckks"}:
        return resolved, scheme_norm.upper()
    if b_p is not None:
        return resolved, "BFV"
    if h_p is not None:
        return resolved, "CKKS" if "ckks" in h_p.lower() else "BFV"
    if c_p is not None:
        return resolved, "BFV" if "bfv" in c_p.lower() else "CKKS"
    return None, "BFV"


def _load_and_validate_ckks_ckpt(ckpt_path: str, model_contract: dict[str, Any]) -> FedShieldMLP:
    """
    Load and verify an optional Person 2 HE (`BFV` or `CKKS`) `FedShieldMLP` checkpoint on CPU.

    Use: Supports `--bfv-ckpt` / `--he-ckpt` / `--ckks-ckpt` hot-swapping `model.pt` into `fraud_model_v1/`.
    How it works: Calls `FedShieldMLP.load_checkpoint(ckpt_path, map_location="cpu")`, validates
                  `input_dim`, `hidden_dims`, `dropout`, `count_parameters()`, zero buffers,
                  and finite parameter values before returning the eval-mode model.
    Concepts: Contract-enforced model checkpoint hot-swapping across Team Person 1 and Person 2.
    Places used: `export_fraud_model_v1()`, unit tests.
    Output: Before: path to Person 2 `.pt` checkpoint. After: validated CPU `FedShieldMLP` in eval mode.
    """
    arch = model_contract["architecture"]
    model = FedShieldMLP.load_checkpoint(ckpt_path, map_location="cpu")
    if model.input_dim != int(arch["input_dim"]):
        raise ValueError(f"CKKS/HE ckpt input_dim {model.input_dim} != {arch['input_dim']}.")
    if list(model.hidden_dims) != [int(h) for h in arch["hidden_dims"]]:
        raise ValueError(f"CKKS/HE ckpt hidden_dims {list(model.hidden_dims)} != {arch['hidden_dims']}.")
    if not math.isclose(model.dropout, float(arch["dropout"]), abs_tol=1e-9):
        raise ValueError(f"CKKS/HE ckpt dropout {model.dropout} != {arch['dropout']}.")
    if model.count_parameters() != int(arch["n_parameters"]):
        raise ValueError(f"CKKS/HE ckpt parameter count {model.count_parameters()} != {arch['n_parameters']}.")
    if len(list(model.buffers())) != int(arch["n_buffers"]):
        raise ValueError(f"CKKS/HE ckpt buffer count {len(list(model.buffers()))} != {arch['n_buffers']}.")
    if not np.all(np.isfinite(model.get_parameters_vector())):
        raise ValueError("CKKS/HE checkpoint contains non-finite parameters.")
    model.to("cpu")
    model.eval()
    return model


_load_and_validate_he_ckpt = _load_and_validate_ckks_ckpt


@torch.no_grad()
def _score_tensor_probs(model: FedShieldMLP, x_tensor: torch.Tensor) -> np.ndarray:
    """
    Compute 1-D float64 fraud probabilities from a pre-scaled CPU float32 tensor.

    Use: Shared deterministic scoring helper for `Val_May` calibration and parity verification.
    How it works: Ensures `model.eval()` and returns `torch.sigmoid(model(x_tensor)).squeeze(-1).numpy()`.
    Concepts: Inference-mode logit-to-probability mapping on CPU.
    Places used: `_calibrate_val_may_thresholds()`, `_verify_stage5_test_reproduction()`, `run_stage6_integration_checks()`.
    Output: Before: model and `(N, 33)` tensor. After: 1-D `float64` array of probabilities in `[0, 1]`.
    """
    model.eval()
    return torch.sigmoid(model(x_tensor)).squeeze(-1).cpu().numpy().astype(np.float64)


def _calibrate_val_may_thresholds(
    model: FedShieldMLP,
    fed_prep: CausalPreprocessor,
    v2_dir: str,
    max_fpr: float = 0.02,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    """
    Calibrate pooled and per-bank `max_fpr <= 0.02` operating thresholds strictly on `Val_May`.

    Use: Freezes `threshold_config.json` values (`include_test=False`) before any test verification.
    How it works: Loads `Val_May` caches via `_load_pooled_val_caches(v2_dir)`, pre-scales via `fed_prep`,
                  scores with `model`, calls `select_threshold_for_max_fpr` and `evaluate_scope_with_patterns`
                  for both pooled `Val_May` and each bank in `ALL_BANKS`.
    Concepts: Leakage-free validation-only FPR-budgeted threshold selection.
    Places used: `export_fraud_model_v1()`.
    Output: Before: CPU model, `R1` scaler, `v2_dir`. After: `(pooled_thr_info, per_bank_map, val_caches)`.
    """
    bank_val_cache, _, bank_val_pooled, _ = _load_pooled_val_caches(v2_dir)
    pre_val_banks = prepare_scaled_scopes(fed_prep, bank_val_cache)
    pre_val_pooled = prepare_scaled_scopes(fed_prep, {"pooled": bank_val_pooled})["pooled"]

    def _summarize_val_scope(x_t: torch.Tensor, y_t: np.ndarray, m_df: pd.DataFrame) -> dict[str, Any]:
        """
        Calibrate and summarize `Val_May` threshold and stratified metrics for one scope.

        Use: Eliminates duplication between pooled `Val_May` and per-bank threshold calibration.
        How it works: Scores `x_t` with `model`, calls `select_threshold_for_max_fpr(..., max_fpr)`,
                      and runs `evaluate_scope_with_patterns` at the selected validation threshold.
        Concepts: Validation-only FPR-bounded operating-point calibration.
        Places used: `_calibrate_val_may_thresholds()`.
        Output: Before: pre-scaled `Val_May` tensor, labels, metadata. After: threshold & metric dict.
        """
        probs = _score_tensor_probs(model, x_t)
        sel = select_threshold_for_max_fpr(y_t, probs, max_fpr=float(max_fpr))
        eval_res = evaluate_scope_with_patterns(
            y_true=y_t,
            y_prob=probs,
            meta_df=m_df,
            threshold=float(sel["threshold"]),
            target_pattern=EMERGING_PATTERN,
            known_patterns=KNOWN_PATTERNS,
        )
        ov = eval_res["overall"]
        return {
            "threshold": float(sel["threshold"]),
            "val_recall": float(sel["val_recall"]),
            "val_fpr": float(sel["val_fpr"]),
            "val_precision": float(sel["val_precision"]),
            "target_max_fpr": float(sel["target_max_fpr"]),
            "n_samples": int(ov["n_samples"]),
            "n_positives": int(ov["n_positives"]),
            "average_precision": float(ov["average_precision"]),
            "roc_auc": float(ov["roc_auc"]),
            "f1": float(ov["f1"]),
            "emerging_ato_recall": float(eval_res["emerging"]["recall_at_op"]),
            "known_macro_recall": float(eval_res["known"]["known_macro_recall"]),
        }

    pooled_val_block = _summarize_val_scope(*pre_val_pooled)
    per_bank_thresholds = {
        bank: _summarize_val_scope(*pre_val_banks[bank])
        for bank in ALL_BANKS
    }
    val_caches = {
        "bank_val_cache": bank_val_cache,
        "bank_val_pooled": bank_val_pooled,
        "pre_val_banks": pre_val_banks,
        "pre_val_pooled": pre_val_pooled,
    }
    return pooled_val_block, per_bank_thresholds, val_caches


def _verify_stage5_test_reproduction(
    v2_dir: str,
    stage5_results_path: str,
    pooled_threshold: float,
    per_bank_thresholds: dict[str, dict[str, Any]],
    model: Optional[FedShieldMLP] = None,
    fed_prep: Optional[CausalPreprocessor] = None,
    service: Optional[FedShieldInferenceService] = None,
    allow_ckks_drift: bool = False,
) -> dict[str, Any]:
    """
    Verify read-only `Test_Jun` parity against `stage5_test_results.json` using frozen `Val_May` thresholds.

    Use: Proves pre-export (`model`+`fed_prep`) and post-export (`FedShieldInferenceService`) match
         Stage 5 `seed=42` `fedavg_tuned` `Test_Jun` AP, ROC-AUC, FPR, F1, and ATO recall exactly.
    How it works: After training and thresholding finish, loads held-out `Test_Jun` (`include_test=True`,
                  read-only), scores either via `service.predict_batch` or `model`+`fed_prep`, applies the
                  frozen `Val_May` pooled and per-bank thresholds unchanged, and computes absolute deltas vs
                  `evaluation/results/stage5_test_results.json`.
    Concepts: Post-training held-out benchmark reproduction without fitting or threshold tuning on test.
    Places used: `export_fraud_model_v1()`, `run_stage6_integration_checks()`.
    Output: Before: frozen model/service + frozen thresholds. After: measured metric parity dictionary.
    """
    bank_test_cache = {bank: load_bank_split(v2_dir, bank, "test", include_test=True) for bank in ALL_BANKS}
    x_pool = pd.concat([bank_test_cache[b][0] for b in ALL_BANKS], ignore_index=True)
    y_pool = pd.concat([bank_test_cache[b][1] for b in ALL_BANKS], ignore_index=True)["label"].to_numpy(dtype=np.int64)
    m_pool = pd.concat([bank_test_cache[b][2] for b in ALL_BANKS], ignore_index=True)

    def _score_df(x_df: pd.DataFrame) -> np.ndarray:
        """
        Score a raw feature DataFrame either via `FedShieldInferenceService` or direct CPU model.

        Use: Unifies `Test_Jun` parity scoring across pre-export model and packaged CPU service.
        How it works: Calls `service.predict_batch(x_df)` if provided, else transforms `x_df` via
                      `fed_prep` and runs `_score_tensor_probs(model, x_t)`.
        Concepts: Train-serving CPU inference equivalence verification.
        Places used: `_verify_stage5_test_reproduction()`.
        Output: Before: 33-feature DataFrame. After: 1-D `float64` fraud probability array.
        """
        if service is not None:
            preds = service.predict_batch(x_df)
            return np.asarray([float(r["fraud_probability"]) for r in preds], dtype=np.float64)
        assert model is not None and fed_prep is not None
        x_t = torch.from_numpy(np.ascontiguousarray(fed_prep.transform(x_df, dtype=np.float32)))
        return _score_tensor_probs(model, x_t)

    p_pool = _score_df(x_pool)
    pooled_eval = evaluate_scope_with_patterns(
        y_true=y_pool,
        y_prob=p_pool,
        meta_df=m_pool,
        threshold=float(pooled_threshold),
        target_pattern=EMERGING_PATTERN,
        known_patterns=KNOWN_PATTERNS,
    )

    by_bank_eval: dict[str, dict[str, Any]] = {}
    for bank in ALL_BANKS:
        xb, yb_df, mb_df = bank_test_cache[bank]
        pb = _score_df(xb)
        by_bank_eval[bank] = evaluate_scope_with_patterns(
            y_true=yb_df["label"].to_numpy(dtype=np.int64),
            y_prob=pb,
            meta_df=mb_df,
            threshold=float(per_bank_thresholds[bank]["threshold"]),
            target_pattern=EMERGING_PATTERN,
            known_patterns=KNOWN_PATTERNS,
        )

    rec_emg = [float(by_bank_eval[b]["emerging"]["recall_at_op"]) for b in RECIPIENT_BANKS]
    measured = {
        "pooled_val_threshold": float(pooled_threshold),
        "pooled_ap": float(pooled_eval["overall"]["average_precision"]),
        "pooled_roc_auc": float(pooled_eval["overall"]["roc_auc"]),
        "pooled_fpr": float(pooled_eval["overall"]["fpr"]),
        "pooled_precision": float(pooled_eval["overall"]["precision"]),
        "pooled_recall": float(pooled_eval["overall"]["recall"]),
        "pooled_f1": float(pooled_eval["overall"]["f1"]),
        "pooled_emerging_recall": float(pooled_eval["emerging"]["recall_at_op"]),
        "source_emerging_recall": float(by_bank_eval[SOURCE_BANK]["emerging"]["recall_at_op"]),
        "mean_recipient_emerging_recall": float(np.mean(rec_emg)),
        "worst_recipient_emerging_recall": float(min(rec_emg)),
        "per_bank_summary": {
            b: {
                "val_threshold": float(per_bank_thresholds[b]["threshold"]),
                "ap": float(by_bank_eval[b]["overall"]["average_precision"]),
                "roc_auc": float(by_bank_eval[b]["overall"]["roc_auc"]),
                "fpr": float(by_bank_eval[b]["overall"]["fpr"]),
                "f1": float(by_bank_eval[b]["overall"]["f1"]),
                "emerging_recall": float(by_bank_eval[b]["emerging"]["recall_at_op"]),
                "known_macro_recall": float(by_bank_eval[b]["known"]["known_macro_recall"]),
            }
            for b in ALL_BANKS
        },
    }

    s5 = _read_json(stage5_results_path)
    r8_42 = s5["per_seed"]["42"]["arms"]["fedavg_tuned"]["r8_summary"]
    ref_pooled = r8_42["pooled_test"]
    ref_banks = r8_42["by_bank"]
    ref_rec_emg = [float(ref_banks[b]["emerging"]["recall_at_op"]) for b in RECIPIENT_BANKS]
    reference = {
        "pooled_val_threshold": float(ref_pooled["val_threshold"]),
        "pooled_ap": float(ref_pooled["overall"]["average_precision"]),
        "pooled_roc_auc": float(ref_pooled["overall"]["roc_auc"]),
        "pooled_fpr": float(ref_pooled["overall"]["fpr"]),
        "pooled_precision": float(ref_pooled["overall"]["precision"]),
        "pooled_recall": float(ref_pooled["overall"]["recall"]),
        "pooled_f1": float(ref_pooled["overall"]["f1"]),
        "pooled_emerging_recall": float(ref_pooled["emerging"]["recall_at_op"]),
        "source_emerging_recall": float(ref_banks[SOURCE_BANK]["emerging"]["recall_at_op"]),
        "mean_recipient_emerging_recall": float(np.mean(ref_rec_emg)),
        "worst_recipient_emerging_recall": float(min(ref_rec_emg)),
    }

    scalar_keys = [k for k in reference]
    abs_diffs = {k: float(abs(measured[k] - reference[k])) for k in scalar_keys}
    max_diff = max(abs_diffs.values())

    all_finite = bool(
        np.all(np.isfinite(p_pool))
        and all(math.isfinite(float(measured[k])) for k in scalar_keys)
    )
    if not all_finite:
        raise RuntimeError("Stage 5 Test_Jun evaluation produced non-finite probabilities or metrics.")

    if not allow_ckks_drift and max_diff > REPRO_TOLERANCE:
        raise RuntimeError(
            f"Stage 5 Test_Jun reproduction mismatch (max_diff={max_diff:.3e}): {abs_diffs}"
        )

    return {
        "status": "PASS" if (all_finite and (max_diff <= REPRO_TOLERANCE or allow_ckks_drift)) else "FAIL",
        "exact_match_within_tol": bool(max_diff <= REPRO_TOLERANCE),
        "tolerance": REPRO_TOLERANCE,
        "max_abs_diff": max_diff,
        "abs_diffs": abs_diffs,
        "measured": measured,
        "stage5_seed42_reference": reference,
    }


def _build_package_configs(
    stage5_cfg: dict[str, Any],
    scenario_cfg: dict[str, Any],
    feature_contract_cfg: dict[str, Any],
    label_mapping_cfg: dict[str, Any],
    model_contract_cfg: dict[str, Any],
    pooled_val_block: dict[str, Any],
    per_bank_thresholds: dict[str, dict[str, Any]],
    ckks_status: str,
    he_scheme: str = "BFV",
    he_status: Optional[str] = None,
) -> dict[str, dict[str, Any]]:
    """
    Construct the four JSON contract configurations bundled inside `models_export/fraud_model_v1/`.

    Use: Generates `model_config.json`, `threshold_config.json`, `feature_contract.json`, and
         `label_mapping.json` aligned with `FedShieldInferenceService` and Stage 1-5 contracts.
    How it works: Extracts frozen hyperparameters, `Val_May` threshold summaries, 33-feature scaling
                  metadata, HE (`BFV` / legacy `CKKS`) scheme tags, and multi-pattern taxonomy mappings.
    Concepts: Co-versioned self-describing ML artifact contracts for zero-ambiguity serving.
    Places used: `export_fraud_model_v1()`.
    Output: Before: frozen configs & validation threshold metrics. After: dict of 4 config JSON payloads.
    """
    fl_cfg = stage5_cfg["fedavg_tuned"]
    arch = model_contract_cfg["architecture"]
    eff_he_status = he_status or ckks_status
    is_encrypted = eff_he_status.startswith("VERIFIED_")
    sel_name = str(fl_cfg["trial_name"])
    w_mode = str(fl_cfg["weighting_mode"])
    sb_fac = float(fl_cfg["source_boost_factor"])
    mu_val = float(fl_cfg["fedprox_mu"])
    w_desc = f"source_boost={sb_fac:g}x" if w_mode == "source_boost" else f"weighting={w_mode}"
    scope_prefix = f"FEDERATED {he_scheme} ENCRYPTED" if is_encrypted else "FEDERATED PLAINTEXT"
    scope_str = f"{scope_prefix} (STAGE 5 WINNER R8: {sel_name}; {w_desc}, fedprox_mu={mu_val:g})"

    model_config = {
        "architecture": str(arch["class_name"]),
        "model_version": "fraud_model_v1",
        "provisional": False,
        "dataset_version": str(stage5_cfg["dataset_version"]),
        "feature_contract_version": str(stage5_cfg["feature_contract_version"]),
        "model_contract_version": str(stage5_cfg["model_contract_version"]),
        "feature_columns": list(FEATURE_COLUMNS),
        "input_dim": int(arch["input_dim"]),
        "hidden_dims": [int(h) for h in arch["hidden_dims"]],
        "dropout": float(arch["dropout"]),
        "output_dim": int(arch["output_dim"]),
        "output_type": str(arch["output_type"]),
        "inference_activation": str(arch["inference_activation"]),
        "activation": str(arch["activation"]),
        "normalization": arch["normalization"],
        "n_parameters": int(arch["n_parameters"]),
        "n_buffers": int(arch["n_buffers"]),
        "training_scope": scope_str,
        "training_seed": int(stage5_cfg["tuning_seed"]),
        "selected_config_name": str(fl_cfg["trial_name"]),
        "federated_protocol_version": str(scenario_cfg["scenario_id"]),
        "preprocessor_basis": "federated_R1_T0_known_only_no_raw_pooling",
        "he_scheme": str(he_scheme),
        "he_integration_status": str(eff_he_status),
        "ckks_integration_status": ckks_status,
        "hyperparameters": {
            "weighting_mode": str(fl_cfg["weighting_mode"]),
            "source_boost_factor": float(fl_cfg["source_boost_factor"]),
            "fedprox_mu": float(fl_cfg["fedprox_mu"]),
            "lr": float(fl_cfg["lr"]),
            "local_epochs": int(fl_cfg["local_epochs"]),
            "max_pos_weight": float(fl_cfg["max_pos_weight"]),
            "batch_size": int(fl_cfg["batch_size"]),
            "weight_decay": float(fl_cfg["weight_decay"]),
        },
    }

    threshold_config = {
        "model_version": "fraud_model_v1",
        "provisional": False,
        "selection_split": "Val_May",
        "selection_criterion": "max_val_recall_under_max_fpr",
        "target_max_fpr": float(stage5_cfg["max_fpr"]),
        "test_split_touched": False,
        "threshold": float(pooled_val_block["threshold"]),
        "val_metrics": {
            "val_recall": float(pooled_val_block["val_recall"]),
            "val_fpr": float(pooled_val_block["val_fpr"]),
            "val_precision": float(pooled_val_block["val_precision"]),
            "average_precision": float(pooled_val_block["average_precision"]),
            "roc_auc": float(pooled_val_block["roc_auc"]),
            "f1": float(pooled_val_block["f1"]),
            "n_samples": int(pooled_val_block["n_samples"]),
            "n_positives": int(pooled_val_block["n_positives"]),
            "emerging_ato_recall": float(pooled_val_block["emerging_ato_recall"]),
            "known_macro_recall": float(pooled_val_block["known_macro_recall"]),
        },
        "per_bank_thresholds": per_bank_thresholds,
        "decision_labels": {
            "positive": "FRAUD",
            "negative": "GENUINE",
        },
    }

    feature_contract = {
        **feature_contract_cfg,
        "model_version": "fraud_model_v1",
        "feature_columns": list(FEATURE_COLUMNS),
        "required_raw_scoring_columns": list(REQUIRED_INPUT_COLUMNS),
        "canonical_scoring_time_columns": list(SCORING_TIME_COLUMNS),
        "categorical_vocabularies": {
            "transaction_type": list(TRANSACTION_TYPE_VOCAB),
            "merchant_category": list(MERCHANT_CATEGORY_VOCAB),
        },
        "scaling_strategy": {
            "preprocessor_class": "CausalPreprocessor",
            "preprocessor_artifact": "preprocessor.json",
            "fit_scope": "federated_R1_T0_known_only_no_raw_pooling",
            "continuous_feature_indices": list(range(len(CONTINUOUS_FEATURE_COLUMNS))),
            "continuous_scaling": "standardization ((x - mean) / scale; std < 1e-6 clamped to 1.0)",
            "binary_feature_indices": list(range(len(CONTINUOUS_FEATURE_COLUMNS), len(FEATURE_COLUMNS))),
            "binary_scaling": "identity (0.0 / 1.0 unscaled)",
            "zero_variance_std_floor": 1e-6,
        },
        "parity_entrypoint": "src.fraud_ml.features.feature_engineering.engineer_single_transaction",
    }

    pattern_id_map = {
        str(entry["id"]): str(entry["name"])
        for entry in label_mapping_cfg["pattern_taxonomy"]
    }
    label_mapping = {
        **label_mapping_cfg,
        "model_version": "fraud_model_v1",
        "binary_is_fraud": {
            "field_alias": "is_fraud",
            "dataset_column": "label",
            "mapping": {"0": "GENUINE", "1": "FRAUD"},
        },
        "decision_labels": {
            "negative": "GENUINE",
            "positive": "FRAUD",
        },
        "pattern_id_map": pattern_id_map,
        "emerging_pattern": {
            "pattern_name": str(scenario_cfg["target_pattern"]),
            "pattern_id": next(
                int(entry["id"])
                for entry in label_mapping_cfg["pattern_taxonomy"]
                if entry["name"] == scenario_cfg["target_pattern"]
            ),
            "source_bank": str(scenario_cfg["source_bank"]),
            "recipient_banks": list(scenario_cfg["recipient_banks"]),
            "known_patterns": list(scenario_cfg["known_patterns"]),
            "epistemological_note": (
                "Labels describe observable suspicious payment behaviour indicators, "
                "not forensic proof of real-world criminal compromise."
            ),
        },
    }

    return {
        "model_config": model_config,
        "threshold_config": threshold_config,
        "feature_contract": feature_contract,
        "label_mapping": label_mapping,
    }


def export_fraud_model_v1(
    stage5_config_path: str = DEFAULT_STAGE5_CONFIG,
    scenario_cfg_path: str = DEFAULT_SCENARIO_CFG,
    feature_contract_path: str = DEFAULT_FEATURE_CONTRACT,
    label_mapping_path: str = DEFAULT_LABEL_MAPPING,
    model_contract_path: str = DEFAULT_MODEL_CONTRACT,
    stage5_results_path: str = DEFAULT_STAGE5_TEST_RESULTS,
    export_dir: str = DEFAULT_EXPORT_DIR,
    ckks_ckpt: Optional[str] = None,
    torch_threads: int = 2,
    bfv_ckpt: Optional[str] = None,
    he_ckpt: Optional[str] = None,
    he_scheme: Optional[str] = None,
) -> dict[str, Any]:
    """
    Train or load the final Stage 5 model, verify Stage 5 parity, and export `models_export/fraud_model_v1/`.

    Use: Primary Phase 6.1 deliverable builder producing the co-versioned CPU production bundle.
    How it works: Fits federated `R1` `CausalPreprocessor`, trains Stage 5 selected FL config (`seed=42`,
                  `R1..R8`) or loads `--bfv-ckpt` / `--he-ckpt` / legacy `--ckks-ckpt`, calibrates `Val_May`
                  (`<= 0.02` FPR) thresholds without touching `Test_Jun`, verifies `Test_Jun` Stage 5
                  reproduction, writes all 7 artifacts, and computes SHA-256 digests in `version_metadata.json`.
    Concepts: Reproducible co-versioned model, scaler, threshold, feature, and label export.
    Places used: `run_stage6_pipeline()`, CLI `__main__`.
    Output: Before: Stage 5 config paths and optional HE checkpoint. After: export summary & metadata dict.
    """
    if int(torch_threads) > 0:
        torch.set_num_threads(int(torch_threads))
    eff_he_ckpt, eff_scheme = _resolve_he_export_inputs(
        ckks_ckpt=ckks_ckpt, bfv_ckpt=bfv_ckpt, he_ckpt=he_ckpt, he_scheme=he_scheme
    )

    stage5_cfg = _read_json(stage5_config_path)
    scenario_cfg = _read_json(scenario_cfg_path)
    feature_contract_cfg = _read_json(feature_contract_path)
    label_mapping_cfg = _read_json(label_mapping_path)
    model_contract_cfg = _read_json(model_contract_path)

    v2_dir = resolve_repo_path(str(stage5_cfg["v2_dir"]))
    scenario_dir = resolve_repo_path(str(stage5_cfg["scenario_dir"]))
    init_ckpt = resolve_repo_path(str(stage5_cfg["initial_checkpoint"]))
    seed = int(stage5_cfg["tuning_seed"])
    max_fpr = float(stage5_cfg["max_fpr"])

    manifest_path = _resolve_manifest_path(scenario_dir, seed)
    manifest_dict = _read_json(manifest_path)

    fed_prep = fit_federated_r1_preprocessor(v2_dir, manifest_dict)
    resolved_he_ckpt = resolve_repo_path(eff_he_ckpt) if eff_he_ckpt is not None else None
    if resolved_he_ckpt is not None:
        model = _load_and_validate_he_ckpt(resolved_he_ckpt, model_contract_cfg)
        he_status = f"VERIFIED_{eff_scheme}"
        ckks_status = "VERIFIED_CKKS" if eff_scheme == "CKKS" else "PENDING_PERSON2_CKKS"
    else:
        model = _train_stage5_equal_fedprox(
            v2_dir=v2_dir,
            manifest_dict=manifest_dict,
            init_ckpt=init_ckpt,
            fl_cfg=stage5_cfg["fedavg_tuned"],
            fed_prep=fed_prep,
            seed=seed,
        )
        he_status = f"PENDING_PERSON2_{eff_scheme}"
        ckks_status = "PENDING_PERSON2_CKKS"

    pooled_val_block, per_bank_thresholds, val_caches = _calibrate_val_may_thresholds(
        model=model, fed_prep=fed_prep, v2_dir=v2_dir, max_fpr=max_fpr,
    )

    pre_export_repro = _verify_stage5_test_reproduction(
        v2_dir=v2_dir,
        stage5_results_path=stage5_results_path,
        pooled_threshold=float(pooled_val_block["threshold"]),
        per_bank_thresholds=per_bank_thresholds,
        model=model,
        fed_prep=fed_prep,
        allow_ckks_drift=(resolved_he_ckpt is not None),
    )

    os.makedirs(export_dir, exist_ok=True)
    model_path = os.path.join(export_dir, "model.pt")
    prep_path = os.path.join(export_dir, "preprocessor.json")
    mcfg_path = os.path.join(export_dir, "model_config.json")
    tcfg_path = os.path.join(export_dir, "threshold_config.json")
    fcon_path = os.path.join(export_dir, "feature_contract.json")
    lmap_path = os.path.join(export_dir, "label_mapping.json")
    vmeta_path = os.path.join(export_dir, "version_metadata.json")

    model.save_checkpoint(
        model_path,
        extra_meta={
            "model_version": "fraud_model_v1",
            "provisional": False,
            "dataset_version": str(stage5_cfg["dataset_version"]),
            "feature_contract_version": str(stage5_cfg["feature_contract_version"]),
            "model_contract_version": str(stage5_cfg["model_contract_version"]),
            "selected_config_name": str(stage5_cfg["fedavg_tuned"]["trial_name"]),
            "federated_protocol_version": str(scenario_cfg["scenario_id"]),
            "training_seed": seed,
            "rounds_trained": list(ROUND_IDS),
            "val_pooled_threshold": float(pooled_val_block["threshold"]),
            "he_scheme": eff_scheme,
            "he_integration_status": he_status,
            "ckks_integration_status": ckks_status,
        },
    )
    fed_prep.save(prep_path)

    configs_map = _build_package_configs(
        stage5_cfg=stage5_cfg,
        scenario_cfg=scenario_cfg,
        feature_contract_cfg=feature_contract_cfg,
        label_mapping_cfg=label_mapping_cfg,
        model_contract_cfg=model_contract_cfg,
        pooled_val_block=pooled_val_block,
        per_bank_thresholds=per_bank_thresholds,
        ckks_status=ckks_status,
        he_scheme=eff_scheme,
        he_status=he_status,
    )
    _write_json(mcfg_path, configs_map["model_config"])
    _write_json(tcfg_path, configs_map["threshold_config"])
    _write_json(fcon_path, configs_map["feature_contract"])
    _write_json(lmap_path, configs_map["label_mapping"])

    package_files = [
        ("model.pt", model_path),
        ("model_config.json", mcfg_path),
        ("preprocessor.json", prep_path),
        ("threshold_config.json", tcfg_path),
        ("feature_contract.json", fcon_path),
        ("label_mapping.json", lmap_path),
    ]
    pkg_sha256 = {fname: sha256_file(fpath) for fname, fpath in package_files}

    v1_schema_path = os.path.join(_ROOT, "data", "schemas", "transaction_schema_v1.json")
    v1_schema_ver = f"v{_read_json(v1_schema_path)['version']}" if os.path.isfile(v1_schema_path) else "v1.0.0"
    resolved_rel = rel_repo_path(resolved_he_ckpt) if resolved_he_ckpt is not None else None
    version_metadata = {
        "model_version": "fraud_model_v1",
        "provisional": False,
        "dataset_version": str(stage5_cfg["dataset_version"]),
        "dataset_v1_schema": v1_schema_ver,
        "feature_contract_version": str(stage5_cfg["feature_contract_version"]),
        "model_contract_version": str(stage5_cfg["model_contract_version"]),
        "label_version": str(label_mapping_cfg["label_version"]),
        "emerging_protocol_version": str(scenario_cfg["scenario_id"]),
        "emerging_scenario_version": str(scenario_cfg["scenario_version"]),
        "stage5_config_version": str(stage5_cfg["config_version"]),
        "training_seed": seed,
        "selected_config_name": str(stage5_cfg["fedavg_tuned"]["trial_name"]),
        "he_scheme": eff_scheme,
        "he_integration_status": he_status,
        "he_ckpt_source": resolved_rel,
        "bfv_ckpt_source": resolved_rel if eff_scheme == "BFV" else None,
        "ckks_integration_status": ckks_status,
        "ckks_ckpt_source": resolved_rel if eff_scheme == "CKKS" else None,
        "exported_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_reference_artifacts": {
            "stage5_final_config": {"path": rel_repo_path(stage5_config_path), "sha256": sha256_file(stage5_config_path)},
            "emerging_scenario": {"path": rel_repo_path(scenario_cfg_path), "sha256": sha256_file(scenario_cfg_path)},
            "feature_contract": {"path": rel_repo_path(feature_contract_path), "sha256": sha256_file(feature_contract_path)},
            "label_mapping": {"path": rel_repo_path(label_mapping_path), "sha256": sha256_file(label_mapping_path)},
            "model_contract": {"path": rel_repo_path(model_contract_path), "sha256": sha256_file(model_contract_path)},
            "initial_checkpoint": {"path": rel_repo_path(init_ckpt), "sha256": sha256_file(init_ckpt)},
            "round_manifest": {"path": rel_repo_path(manifest_path), "sha256": sha256_file(manifest_path)},
            "stage5_test_results": {"path": rel_repo_path(stage5_results_path), "sha256": sha256_file(stage5_results_path)},
        },
        "dependencies_runtime": ["torch>=2.0", "numpy", "pandas"],
        "no_flwr_tenseal_runtime_required": True,
        "stage5_test_jun_reproduction_exact": bool(pre_export_repro["exact_match_within_tol"]),
        "package_files_sha256": pkg_sha256,
    }
    _write_json(vmeta_path, version_metadata)

    return {
        "export_dir": export_dir,
        "v2_dir": v2_dir,
        "fed_prep": fed_prep,
        "model": model,
        "val_caches": val_caches,
        "pooled_val_block": pooled_val_block,
        "per_bank_thresholds": per_bank_thresholds,
        "pre_export_repro": pre_export_repro,
        "version_metadata": version_metadata,
        "configs_map": configs_map,
    }


def _make_tx(
    tx_id: str,
    timestamp: str,
    bank_id: str,
    sender: str,
    receiver: str,
    amount: float,
    tx_type: str,
    mcat: str,
) -> dict[str, Any]:
    """
    Build one canonical `ScoringTimeTransaction` dictionary without evaluation-only fields.

    Use: Keeps synthetic/Train_Apr/Val_May fixture construction compact and schema-compliant.
    How it works: Packs the 9 `SCORING_TIME_COLUMNS` with `currency="INR"` and rounded float amount.
    Concepts: Strict separation of scoring-time transaction fields from ground-truth labels.
    Places used: `_build_regression_fixtures_spec()`.
    Output: Before: scalar transaction attributes. After: 9-key scoring-time transaction dict.
    """
    return {
        "transaction_id": tx_id,
        "timestamp": timestamp,
        "bank_id": bank_id,
        "sender_account_id": sender,
        "receiver_account_id": receiver,
        "amount": round(float(amount), 2),
        "currency": "INR",
        "transaction_type": tx_type,
        "merchant_category": mcat,
    }


def _build_regression_fixtures_spec() -> list[dict[str, Any]]:
    """
    Build 6 deterministic synthetic & Train_Apr/Val_May-patterned fixtures (zero `Test_Jun` rows).

    Use: Supplies Person 3 with realistic genuine and high-risk integration fixtures for FastAPI.
    How it works: Defines 3 routine patterns (P2P, retail, salary-like corporate) and 3 high-risk
                  patterns (velocity burst, off-peak ATO probe+drain, rapid multi-beneficiary fan-out)
                  strictly timestamped in April-May 2026 with schema-valid IDs and prior history.
    Concepts: Behavioral regression test design covering low-risk and high-risk regimes without test leaks.
    Places used: `generate_regression_fixtures()`.
    Output: Before: none. After: list of 6 `{case_id, description, tx_dict, prior_history_rows}` dicts.
    """
    return [
        {
            "case_id": "reg_01_genuine_p2p_established",
            "description": "Routine daytime UPI P2P transfer to an established beneficiary matching sender baseline.",
            "prior_history_rows": [
                _make_tx("TXN_90000101_a1010001", "2026-04-28 11:05:00", "SBI", "SBI_000418", "HDFC_000412", 1600.0, "UPI", "p2p_transfer"),
                _make_tx("TXN_90000102_a1010002", "2026-05-02 12:15:00", "SBI", "SBI_000418", "HDFC_000412", 1950.0, "UPI", "p2p_transfer"),
                _make_tx("TXN_90000103_a1010003", "2026-05-06 10:45:00", "SBI", "SBI_000418", "SBI_000910", 1720.0, "UPI", "retail_merchant"),
                _make_tx("TXN_90000104_a1010004", "2026-05-09 14:30:00", "SBI", "SBI_000418", "HDFC_000412", 2050.0, "UPI", "p2p_transfer"),
            ],
            "tx_dict": _make_tx("TXN_90000105_a1010005", "2026-05-12 11:20:00", "SBI", "SBI_000418", "HDFC_000412", 1850.0, "UPI", "p2p_transfer"),
        },
        {
            "case_id": "reg_02_genuine_retail_routine",
            "description": "Afternoon debit-card retail purchase to a repeat merchant with steady spending cadence.",
            "prior_history_rows": [
                _make_tx("TXN_90000201_b2020001", "2026-04-29 16:10:00", "HDFC", "HDFC_001576", "HDFC_001108", 3100.0, "debit_card", "retail_merchant"),
                _make_tx("TXN_90000202_b2020002", "2026-05-03 15:05:00", "HDFC", "HDFC_001576", "HDFC_001108", 2950.0, "debit_card", "retail_merchant"),
                _make_tx("TXN_90000203_b2020003", "2026-05-07 17:20:00", "HDFC", "HDFC_001576", "ICICI_000511", 3600.0, "credit_card", "utilities_bills"),
                _make_tx("TXN_90000204_b2020004", "2026-05-11 15:15:00", "HDFC", "HDFC_001576", "HDFC_001108", 3280.0, "debit_card", "retail_merchant"),
            ],
            "tx_dict": _make_tx("TXN_90000205_b2020005", "2026-05-14 15:40:00", "HDFC", "HDFC_001576", "HDFC_001108", 3420.5, "debit_card", "retail_merchant"),
        },
        {
            "case_id": "reg_03_genuine_salary_corporate",
            "description": "Morning NEFT corporate settlement to an established vendor matching recurring payroll/invoice band.",
            "prior_history_rows": [
                _make_tx("TXN_90000301_c3030001", "2026-04-24 10:00:00", "ICICI", "ICICI_000369", "AXIS_000815", 46500.0, "NEFT", "corporate_settlement"),
                _make_tx("TXN_90000302_c3030002", "2026-05-01 10:12:00", "ICICI", "ICICI_000369", "AXIS_000815", 47200.0, "NEFT", "corporate_settlement"),
                _make_tx("TXN_90000303_c3030003", "2026-05-08 09:55:00", "ICICI", "ICICI_000369", "AXIS_000815", 49100.0, "NEFT", "corporate_settlement"),
                _make_tx("TXN_90000304_c3030004", "2026-05-11 11:30:00", "ICICI", "ICICI_000369", "ICICI_001204", 44800.0, "NEFT", "corporate_settlement"),
            ],
            "tx_dict": _make_tx("TXN_90000305_c3030005", "2026-05-15 10:05:00", "ICICI", "ICICI_000369", "AXIS_000815", 48000.0, "NEFT", "corporate_settlement"),
        },
        {
            "case_id": "reg_04_high_risk_velocity_burst",
            "description": "High-velocity UPI burst with steep spend spike to unseen beneficiary within 45 seconds.",
            "prior_history_rows": [
                _make_tx("TXN_90000401_d4040001", "2026-05-04 12:10:00", "Kotak", "KOTAK_000687", "KOTAK_000446", 1800.0, "UPI", "retail_merchant"),
                _make_tx("TXN_90000402_d4040002", "2026-05-09 14:20:00", "Kotak", "KOTAK_000687", "KOTAK_000446", 2200.0, "UPI", "p2p_transfer"),
                _make_tx("TXN_90000403_d4040003", "2026-05-14 11:45:00", "Kotak", "KOTAK_000687", "KOTAK_000446", 1950.0, "UPI", "utilities_bills"),
                _make_tx("TXN_90000404_d4040004", "2026-05-18 22:12:40", "Kotak", "KOTAK_000687", "HDFC_009301", 32000.0, "UPI", "p2p_transfer"),
                _make_tx("TXN_90000405_d4040005", "2026-05-18 22:13:45", "Kotak", "KOTAK_000687", "ICICI_009302", 48500.0, "UPI", "p2p_transfer"),
            ],
            "tx_dict": _make_tx("TXN_90000406_d4040006", "2026-05-18 22:14:30", "Kotak", "KOTAK_000687", "SBI_009304", 85000.0, "UPI", "p2p_transfer"),
        },
        {
            "case_id": "reg_05_high_risk_ato_offpeak_probe_drain",
            "description": "Off-peak 02:18 IMPS drain to unseen cross-bank beneficiary 180s after probe transfer.",
            "prior_history_rows": [
                _make_tx("TXN_90000501_e5050001", "2026-04-10 11:15:00", "Axis", "AXIS_000639", "AXIS_001086", 1900.0, "UPI", "retail_merchant"),
                _make_tx("TXN_90000502_e5050002", "2026-04-14 13:40:00", "Axis", "AXIS_000639", "AXIS_001086", 2300.0, "UPI", "p2p_transfer"),
                _make_tx("TXN_90000503_e5050003", "2026-04-18 16:05:00", "Axis", "AXIS_000639", "AXIS_001086", 2100.0, "debit_card", "ecommerce"),
                _make_tx("TXN_90000504_e5050004", "2026-04-21 02:15:45", "Axis", "AXIS_000639", "ICICI_008811", 150.0, "IMPS", "p2p_transfer"),
            ],
            "tx_dict": _make_tx("TXN_90000505_e5050005", "2026-04-21 02:18:45", "Axis", "AXIS_000639", "ICICI_008812", 94500.0, "IMPS", "p2p_transfer"),
        },
        {
            "case_id": "reg_06_high_risk_rapid_fanout_new_beneficiaries",
            "description": "Rapid multi-beneficiary disbursement across distinct unseen cross-bank receivers within 50 seconds.",
            "prior_history_rows": [
                _make_tx("TXN_90000601_f6060001", "2026-05-12 13:10:00", "HDFC", "HDFC_000720", "HDFC_000210", 1200.0, "UPI", "retail_merchant"),
                _make_tx("TXN_90000602_f6060002", "2026-05-16 14:25:00", "HDFC", "HDFC_000720", "HDFC_000210", 1450.0, "UPI", "utilities_bills"),
                _make_tx("TXN_90000603_f6060003", "2026-05-19 15:05:00", "HDFC", "HDFC_000720", "HDFC_000210", 1350.0, "UPI", "p2p_transfer"),
                _make_tx("TXN_90000604_f6060004", "2026-05-22 22:42:00", "HDFC", "HDFC_000720", "SBI_007701", 12500.0, "UPI", "p2p_transfer"),
                _make_tx("TXN_90000605_f6060005", "2026-05-22 22:42:25", "HDFC", "HDFC_000720", "ICICI_007702", 24500.0, "UPI", "p2p_transfer"),
            ],
            "tx_dict": _make_tx("TXN_90000606_f6060006", "2026-05-22 22:42:50", "HDFC", "HDFC_000720", "KOTAK_007704", 78500.0, "UPI", "p2p_transfer"),
        },
    ]


def generate_regression_fixtures(
    service: FedShieldInferenceService,
    output_json: str = DEFAULT_REGRESSION_JSON,
) -> dict[str, Any]:
    """
    Generate and save 6 deterministic Person 3 CPU regression fixtures with separated expected outputs.

    Use: Provides Person 3's FastAPI service with raw-tx and feature-vector parity fixtures free of
         ground-truth labels inside inference payloads and free of any held-out `Test_Jun` data.
    How it works: Builds the 6 synthetic/Train_Apr+Val_May cases, computes causal 33-feature vectors via
                  `engineer_single_transaction`, scores via both `predict_transaction` and
                  `predict_from_features`, asserts parity `< 1e-6`, and writes separated blocks.
    Concepts: Train-serving feature parity & zero-leakage regression fixture packaging.
    Places used: `run_stage6_pipeline()`, `run_stage6_integration_checks()`.
    Output: Before: initialized `FedShieldInferenceService` & path. After: saved regression JSON dict.
    """
    specs = _build_regression_fixtures_spec()
    raw_cases: list[dict[str, Any]] = []
    feat_cases: list[dict[str, Any]] = []
    expected_outputs: dict[str, dict[str, Any]] = {}

    for spec in specs:
        cid = str(spec["case_id"])
        tx_dict = dict(spec["tx_dict"])
        prior_rows = [dict(r) for r in spec["prior_history_rows"]]
        if pd.Timestamp(tx_dict["timestamp"]) >= pd.Timestamp("2026-06-01 00:00:00"):
            raise RuntimeError(f"Regression fixture '{cid}' timestamp cannot enter Test_Jun!")

        prior_df = pd.DataFrame(prior_rows) if prior_rows else None
        feats_df = engineer_single_transaction(tx_dict, prior_history_df=prior_df)
        feats_ordered = [float(v) for v in feats_df.iloc[0].to_numpy(dtype=np.float64)]
        feats_dict = {col: float(val) for col, val in zip(FEATURE_COLUMNS, feats_ordered)}

        res_tx = service.predict_transaction(tx_dict, prior_history_df=prior_df)
        res_feat = service.predict_from_features(feats_dict)
        diff = abs(float(res_tx["fraud_probability"]) - float(res_feat["fraud_probability"]))
        if diff > PARITY_TOLERANCE or res_tx["decision"] != res_feat["decision"]:
            raise RuntimeError(f"Regression fixture '{cid}' tx vs feature mismatch: diff={diff}")

        raw_cases.append({
            "case_id": cid,
            "description": str(spec["description"]),
            "tx_dict": tx_dict,
            "prior_history_rows": prior_rows,
        })
        feat_cases.append({
            "case_id": cid,
            "features_dict": feats_dict,
            "features_ordered": feats_ordered,
        })
        expected_outputs[cid] = {
            "case_id": cid,
            "fraud_probability": float(res_tx["fraud_probability"]),
            "decision": str(res_tx["decision"]),
            "threshold": float(res_tx["threshold"]),
            "model_version": str(res_tx["model_version"]),
            "provisional": bool(res_tx["provisional"]),
            "max_parity_tolerance": PARITY_TOLERANCE,
        }

    decisions = {v["decision"] for v in expected_outputs.values()}
    if not {"GENUINE", "FRAUD"}.issubset(decisions):
        raise RuntimeError(f"Regression fixtures must cover both GENUINE and FRAUD decisions, got {decisions}.")

    payload = {
        "artifact_version": "1.0.0",
        "model_version": service.model_version,
        "provisional": service.provisional,
        "dataset_version": "dataset_v2",
        "feature_contract_version": service.feature_contract_version,
        "ordered_feature_columns": list(FEATURE_COLUMNS),
        "test_split_touched": False,
        "fixture_source_note": (
            "6 deterministic synthetic & Train_Apr/Val_May-patterned cases; zero Test_Jun rows or ground-truth labels."
        ),
        "n_cases": len(raw_cases),
        "raw_transaction_cases": raw_cases,
        "feature_vector_cases": feat_cases,
        "expected_cpu_outputs": expected_outputs,
    }
    _write_json(output_json, payload)
    return payload


def _bisect_threshold_boundary(
    service: FedShieldInferenceService,
    low_vec: np.ndarray,
    high_vec: np.ndarray,
    steps: int = 40,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """
    Bisect linearly between a low-risk and high-risk 33-D feature vector around `service.threshold`.

    Use: Constructs two real 33-D inputs straddling `service.threshold` for live boundary flip testing.
    How it works: Evaluates `low_vec` (`p < thr`) and `high_vec` (`p >= thr`), runs binary search for
                  `steps` iterations along `(1 - a) * low + a * high`, and returns `(x_below, p_below, x_above, p_above)`.
    Concepts: Continuous intermediate-value boundary search on real-valued neural probabilities.
    Places used: `run_stage6_integration_checks()`.
    Output: Before: straddling feature vectors. After: tight below/above boundary vectors & probabilities.
    """
    thr = float(service.threshold)
    lo_a, hi_a = 0.0, 1.0
    p_lo = float(service.predict_from_features(low_vec)["fraud_probability"])
    p_hi = float(service.predict_from_features(high_vec)["fraud_probability"])
    if not (p_lo < thr <= p_hi):
        raise RuntimeError(f"Boundary bisection endpoints do not straddle threshold {thr}: {p_lo}, {p_hi}")
    for _ in range(int(steps)):
        mid_a = 0.5 * (lo_a + hi_a)
        mid_vec = (1.0 - mid_a) * low_vec + mid_a * high_vec
        p_mid = float(service.predict_from_features(mid_vec)["fraud_probability"])
        if p_mid >= thr:
            hi_a = mid_a
            p_hi = p_mid
        else:
            lo_a = mid_a
            p_lo = p_mid
    x_below = (1.0 - lo_a) * low_vec + lo_a * high_vec
    x_above = (1.0 - hi_a) * low_vec + hi_a * high_vec
    return x_below, p_lo, x_above, p_hi


def run_stage6_integration_checks(
    export_dir: str,
    fed_prep_ref: CausalPreprocessor,
    val_caches: dict[str, Any],
    v2_dir: str,
    stage5_results_path: str,
    regression_payload: dict[str, Any],
    per_bank_thresholds: dict[str, dict[str, Any]],
    ckks_ckpt: Optional[str] = None,
    regression_json: str = DEFAULT_REGRESSION_JSON,
    checks_json: str = DEFAULT_CHECKS_JSON,
    report_md: str = DEFAULT_VALIDATION_MD,
    bfv_ckpt: Optional[str] = None,
    he_ckpt: Optional[str] = None,
    he_scheme: Optional[str] = None,
) -> dict[str, Any]:
    """
    Execute all 6 Stage 6 Phase 6.2 CPU integration checks on `models_export/fraud_model_v1/`.

    Use: Validates Person 3's serving contract end-to-end and logs structured JSON + Markdown reports.
    How it works: Instantiates `FedShieldInferenceService.from_package_dir(export_dir)` and verifies:
                  (1) feature ordering & shuffled column/key invariance, (2) scaler & cold-start/raw-tx
                  parity, (3) input shape & response schema contract, (4) threshold boundary flip &
                  label/feature contract alignment, (5) CPU-only forward parity & Test_Jun Stage 5
                  reproduction with zero `flwr`/`tenseal` imports, and (6) 9 invalid-input failures.
    Concepts: Automated train-serving contract & numerical parity verification on CPU.
    Places used: `run_stage6_pipeline()`.
    Output: Before: exported package & regression payload. After: complete check-results dict + saved files.
    """
    svc = FedShieldInferenceService.from_package_dir(export_dir)
    eff_he_ckpt, eff_scheme = _resolve_he_export_inputs(
        ckks_ckpt=ckks_ckpt, bfv_ckpt=bfv_ckpt, he_ckpt=he_ckpt, he_scheme=he_scheme
    )
    ckks_ckpt = eff_he_ckpt
    raw_cases = regression_payload["raw_transaction_cases"]
    feat_cases = regression_payload["feature_vector_cases"]
    exp_map = regression_payload["expected_cpu_outputs"]

    # 1. Feature ordering parity
    fcon_pkg = _read_json(os.path.join(export_dir, "feature_contract.json"))
    fcon_cfg = _read_json(DEFAULT_FEATURE_CONTRACT)
    ordered_vecs = [np.asarray(fc["features_ordered"], dtype=np.float64) for fc in feat_cases]
    df_ordered = pd.DataFrame(ordered_vecs, columns=FEATURE_COLUMNS)
    df_reversed = df_ordered[list(reversed(FEATURE_COLUMNS))]
    p_ord = [float(r["fraud_probability"]) for r in svc.predict_batch(df_ordered)]
    p_rev_df = [float(r["fraud_probability"]) for r in svc.predict_batch(df_reversed)]
    rev_dict = {k: feat_cases[0]["features_dict"][k] for k in reversed(FEATURE_COLUMNS)}
    p_rev_dict = float(svc.predict_from_features(rev_dict)["fraud_probability"])
    reorder_max_diff = max(
        max(abs(a - b) for a, b in zip(p_ord, p_rev_df)),
        abs(p_ord[0] - p_rev_dict),
    )
    chk1_pass = (
        svc.feature_columns == FEATURE_COLUMNS
        and fcon_pkg["ordered_feature_list"] == FEATURE_COLUMNS
        and fcon_cfg["ordered_feature_list"] == FEATURE_COLUMNS
        and reorder_max_diff <= PARITY_TOLERANCE
    )
    check_1 = {
        "status": "PASS" if chk1_pass else "FAIL",
        "n_features": len(svc.feature_columns),
        "service_matches_FEATURE_COLUMNS": svc.feature_columns == FEATURE_COLUMNS,
        "package_contract_matches_config": fcon_pkg["ordered_feature_list"] == fcon_cfg["ordered_feature_list"],
        "reordered_df_and_dict_max_abs_diff": float(reorder_max_diff),
        "tolerance": PARITY_TOLERANCE,
    }

    # 2. Scaling & missing-value / cold-start parity
    mean_diff = float(np.max(np.abs(svc.preprocessor.mean_ - fed_prep_ref.mean_)))
    scale_diff = float(np.max(np.abs(svc.preprocessor.scale_ - fed_prep_ref.scale_)))
    x_val_sample = val_caches["bank_val_pooled"][0].iloc[:128].reset_index(drop=True)
    transform_diff = float(
        np.max(np.abs(svc.preprocessor.transform(x_val_sample) - fed_prep_ref.transform(x_val_sample)))
    )
    binary_unscaled_diff = float(
        np.max(np.abs(svc.preprocessor.transform(df_ordered)[:, 20:] - df_ordered.iloc[:, 20:].to_numpy(dtype=np.float32)))
    )

    cold_tx = dict(raw_cases[0]["tx_dict"])
    cold_feats = engineer_single_transaction(cold_tx, prior_history_df=None).iloc[0].to_dict()
    cs_defaults = fcon_pkg["cold_start_defaults"]
    cold_start_ok = (
        cold_feats["sender_prior_tx_count"] == float(cs_defaults["sender_prior_tx_count"])
        and cold_feats["amount_zscore_vs_sender_history"] == float(cs_defaults["amount_zscore_vs_sender_history"])
        and cold_feats["amount_ratio_vs_sender_mean"] == float(cs_defaults["amount_ratio_vs_sender_mean"])
        and cold_feats["seconds_since_prev_sender_txn"] == float(cs_defaults["seconds_since_prev_sender_txn"])
        and cold_feats["is_new_beneficiary"] == float(cs_defaults["is_new_beneficiary"])
        and cold_feats["sender_txn_count_1h"] == float(cs_defaults["window_counts_and_sums"])
        and abs(
            float(svc.predict_transaction(cold_tx, prior_history_df=None)["fraud_probability"])
            - float(svc.predict_from_features(cold_feats)["fraud_probability"])
        ) <= PARITY_TOLERANCE
    )

    raw_vs_feat_diffs = []
    for rc, fc in zip(raw_cases, feat_cases):
        hist_df = pd.DataFrame(rc["prior_history_rows"]) if rc["prior_history_rows"] else None
        p_raw = float(svc.predict_transaction(rc["tx_dict"], prior_history_df=hist_df)["fraud_probability"])
        p_vec = float(svc.predict_from_features(fc["features_ordered"])["fraud_probability"])
        raw_vs_feat_diffs.append(abs(p_raw - p_vec))
    max_raw_feat_diff = float(max(raw_vs_feat_diffs))

    chk2_pass = (
        mean_diff <= 1e-12
        and scale_diff <= 1e-12
        and transform_diff <= PARITY_TOLERANCE
        and binary_unscaled_diff == 0.0
        and cold_start_ok
        and max_raw_feat_diff <= PARITY_TOLERANCE
    )
    check_2 = {
        "status": "PASS" if chk2_pass else "FAIL",
        "preprocessor_n_samples": int(svc.preprocessor.n_samples_),
        "mean_max_abs_diff": mean_diff,
        "scale_max_abs_diff": scale_diff,
        "val_transform_max_abs_diff": transform_diff,
        "binary_columns_unscaled_diff": binary_unscaled_diff,
        "cold_start_defaults_verified": bool(cold_start_ok),
        "raw_tx_vs_feature_vector_max_abs_diff": max_raw_feat_diff,
        "tolerance": PARITY_TOLERANCE,
    }

    # 3. Score / array shape and output contract
    v0_1d = np.asarray(feat_cases[0]["features_ordered"], dtype=np.float32)
    v0_2d = v0_1d.reshape(1, 33)
    arr_n = np.asarray(ordered_vecs, dtype=np.float32)
    shape_checks = {
        "predict_from_features_1d_ndarray": svc.predict_from_features(v0_1d),
        "predict_from_features_dict": svc.predict_from_features(feat_cases[0]["features_dict"]),
        "predict_from_features_2d_single": svc.predict_from_features(v0_2d),
        "predict_from_features_df_single": svc.predict_from_features(df_ordered.iloc[[0]]),
        "predict_from_features_tensor_single": svc.predict_from_features(torch.from_numpy(v0_2d)),
        "predict_from_features_list": svc.predict_from_features(feat_cases[0]["features_ordered"]),
    }
    batch_checks = {
        "predict_from_features_2d_batch": svc.predict_from_features(arr_n),
        "predict_from_features_df_batch": svc.predict_from_features(df_ordered),
        "predict_batch_single_1d": svc.predict_batch(v0_1d),
        "predict_batch_dict": svc.predict_batch(feat_cases[0]["features_dict"]),
        "predict_batch_multi_df": svc.predict_batch(df_ordered),
    }
    expected_keys = {"fraud_probability", "decision", "threshold", "model_version", "provisional"}

    def _valid_resp(r: dict[str, Any]) -> bool:
        """
        Validate one prediction dictionary against the frozen Stage 6 response contract.

        Use: Verifies keys, finite probability bounds `[0, 1]`, decision label, version, and `provisional`.
        How it works: Checks type, exact key equality with `expected_keys`, finiteness, range, and flags.
        Concepts: Schema contract verification for Person 3 FastAPI responses.
        Places used: `run_stage6_integration_checks()`.
        Output: Before: single prediction dict. After: boolean pass/fail flag.
        """
        p = float(r["fraud_probability"])
        return (
            isinstance(r, dict)
            and set(r.keys()) == expected_keys
            and math.isfinite(p)
            and 0.0 <= p <= 1.0
            and r["decision"] in {"FRAUD", "GENUINE"}
            and r["model_version"] == "fraud_model_v1"
            and r["provisional"] is False
        )

    single_ok = all(isinstance(r, dict) and _valid_resp(r) for r in shape_checks.values())
    batch_ok = (
        isinstance(batch_checks["predict_from_features_2d_batch"], list)
        and len(batch_checks["predict_from_features_2d_batch"]) == len(feat_cases)
        and isinstance(batch_checks["predict_from_features_df_batch"], list)
        and len(batch_checks["predict_from_features_df_batch"]) == len(feat_cases)
        and isinstance(batch_checks["predict_batch_single_1d"], list)
        and len(batch_checks["predict_batch_single_1d"]) == 1
        and isinstance(batch_checks["predict_batch_dict"], list)
        and len(batch_checks["predict_batch_dict"]) == 1
        and isinstance(batch_checks["predict_batch_multi_df"], list)
        and len(batch_checks["predict_batch_multi_df"]) == len(feat_cases)
        and all(_valid_resp(r) for lst in batch_checks.values() for r in lst)
    )
    check_3 = {
        "status": "PASS" if (single_ok and batch_ok) else "FAIL",
        "single_input_formats_verified": list(shape_checks.keys()),
        "batch_input_formats_verified": list(batch_checks.keys()),
        "expected_response_keys": sorted(expected_keys),
        "model_version": svc.model_version,
        "provisional": svc.provisional,
        "all_outputs_finite_and_valid": bool(single_ok and batch_ok),
    }

    # 4. Threshold and pattern label consistency
    tcfg_pkg = _read_json(os.path.join(export_dir, "threshold_config.json"))
    lmap_pkg = _read_json(os.path.join(export_dir, "label_mapping.json"))
    lmap_cfg = _read_json(DEFAULT_LABEL_MAPPING)

    thr = float(svc.threshold)
    fmt_below = svc._format_response(thr - 1e-7)
    fmt_at = svc._format_response(thr)
    fmt_above = svc._format_response(thr + 1e-7)

    low_idx = next(i for i, fc in enumerate(feat_cases) if exp_map[fc["case_id"]]["decision"] == "GENUINE")
    high_idx = next(i for i, fc in enumerate(feat_cases) if exp_map[fc["case_id"]]["decision"] == "FRAUD")
    low_vec = np.asarray(feat_cases[low_idx]["features_ordered"], dtype=np.float64)
    high_vec = np.asarray(feat_cases[high_idx]["features_ordered"], dtype=np.float64)
    x_bel, p_bel, x_abv, p_abv = _bisect_threshold_boundary(svc, low_vec, high_vec)
    r_bel = svc.predict_from_features(x_bel)
    r_abv = svc.predict_from_features(x_abv)

    lmap_aligned = all(lmap_pkg.get(k) == v for k, v in lmap_cfg.items()) and len(lmap_pkg["pattern_id_map"]) == 6
    fcon_aligned = all(fcon_pkg.get(k) == v for k, v in fcon_cfg.items())
    chk4_pass = (
        math.isclose(thr, float(tcfg_pkg["threshold"]), abs_tol=1e-12)
        and fmt_below["decision"] == "GENUINE"
        and fmt_at["decision"] == "FRAUD"
        and fmt_above["decision"] == "FRAUD"
        and r_bel["decision"] == "GENUINE" and p_bel < thr
        and r_abv["decision"] == "FRAUD" and p_abv >= thr
        and lmap_aligned
        and fcon_aligned
    )
    check_4 = {
        "status": "PASS" if chk4_pass else "FAIL",
        "service_threshold": thr,
        "threshold_config_matches": math.isclose(thr, float(tcfg_pkg["threshold"]), abs_tol=1e-12),
        "format_boundary_flip": {
            "below_thr_decision": fmt_below["decision"],
            "at_thr_decision": fmt_at["decision"],
            "above_thr_decision": fmt_above["decision"],
        },
        "live_vector_boundary_flip": {
            "below_prob": float(p_bel),
            "below_decision": str(r_bel["decision"]),
            "above_prob": float(p_abv),
            "above_decision": str(r_abv["decision"]),
        },
        "label_mapping_aligned_with_config": bool(lmap_aligned),
        "feature_contract_aligned_with_config": bool(fcon_aligned),
    }

    # 5. CPU-only reference numerical parity
    all_cpu = all(p.device.type == "cpu" for p in svc.model.parameters())
    eval_mode = not svc.model.training
    no_buffers = len(list(svc.model.buffers())) == 0
    param_count_ok = svc.model.count_parameters() == 4289
    no_fl_deps = ("flwr" not in sys.modules) and ("tenseal" not in sys.modules)

    ref_model = FedShieldMLP.load_checkpoint(os.path.join(export_dir, "model.pt"), map_location="cpu")
    ref_model.eval()
    ref_prep = CausalPreprocessor.load(os.path.join(export_dir, "preprocessor.json"))

    x_reg_t = torch.from_numpy(np.ascontiguousarray(ref_prep.transform(df_ordered, dtype=np.float32)))
    p_reg_ref = _score_tensor_probs(ref_model, x_reg_t)
    p_reg_svc = np.asarray([float(r["fraud_probability"]) for r in svc.predict_batch(df_ordered)], dtype=np.float64)
    reg_cpu_diff = float(np.max(np.abs(p_reg_ref - p_reg_svc)))

    p_val_ref = _score_tensor_probs(ref_model, val_caches["pre_val_pooled"][0])
    p_val_svc = np.asarray([float(r["fraud_probability"]) for r in svc.predict_batch(val_caches["bank_val_pooled"][0])], dtype=np.float64)
    val_cpu_diff = float(np.max(np.abs(p_val_ref - p_val_svc)))

    reg_expected_diff = max(
        abs(float(svc.predict_from_features(fc["features_ordered"])["fraud_probability"]) - float(exp_map[fc["case_id"]]["fraud_probability"]))
        for fc in feat_cases
    )

    stage5_svc_repro = _verify_stage5_test_reproduction(
        v2_dir=v2_dir,
        stage5_results_path=stage5_results_path,
        pooled_threshold=thr,
        per_bank_thresholds=per_bank_thresholds,
        service=svc,
        allow_ckks_drift=(ckks_ckpt is not None),
    )

    chk5_pass = (
        all_cpu and eval_mode and no_buffers and param_count_ok and no_fl_deps
        and reg_cpu_diff <= PARITY_TOLERANCE
        and val_cpu_diff <= PARITY_TOLERANCE
        and reg_expected_diff <= PARITY_TOLERANCE
        and stage5_svc_repro["status"] == "PASS"
    )
    check_5 = {
        "status": "PASS" if chk5_pass else "FAIL",
        "all_params_on_cpu": bool(all_cpu),
        "model_in_eval_mode": bool(eval_mode),
        "zero_state_buffers": bool(no_buffers),
        "n_parameters": int(svc.model.count_parameters()),
        "flwr_in_sys_modules": "flwr" in sys.modules,
        "tenseal_in_sys_modules": "tenseal" in sys.modules,
        "regression_direct_cpu_vs_service_max_diff": reg_cpu_diff,
        "val_may_direct_cpu_vs_service_max_diff": val_cpu_diff,
        "regression_fixture_vs_service_max_diff": float(reg_expected_diff),
        "stage5_test_jun_service_reproduction": stage5_svc_repro,
    }

    # 6. Graceful failure / error handling on invalid inputs
    def _capture_err(name: str, expected_exc: type[BaseException], fn: Any) -> dict[str, Any]:
        """
        Invoke an invalid-input callable and capture the raised exception class and message.

        Use: Confirms `FedShieldInferenceService` fails loudly and cleanly on malformed inputs.
        How it works: Runs `fn()`, catches `expected_exc` as PASS (or any other exception / silence as FAIL).
        Concepts: Negative-path API validation and structured exception auditing.
        Places used: `run_stage6_integration_checks()`.
        Output: Before: test case name, expected exception type, callable. After: check record dict.
        """
        try:
            fn()
        except expected_exc as exc:
            return {
                "case": name,
                "status": "PASS",
                "expected_exception": expected_exc.__name__,
                "actual_exception": type(exc).__name__,
                "message": _sanitize_temp_paths(str(exc)),
            }
        except BaseException as exc:  # pragma: no cover - defensive failure capture
            return {
                "case": name,
                "status": "FAIL",
                "expected_exception": expected_exc.__name__,
                "actual_exception": type(exc).__name__,
                "message": _sanitize_temp_paths(str(exc)),
            }
        return {
            "case": name,
            "status": "FAIL",
            "expected_exception": expected_exc.__name__,
            "actual_exception": None,
            "message": "No exception raised!",
        }

    bad_nan_df = df_ordered.iloc[[0]].copy()
    bad_nan_df.iloc[0, 0] = np.nan
    bad_inf_vec = v0_1d.copy()
    bad_inf_vec[1] = np.inf
    bad_str_dict = dict(feat_cases[0]["features_dict"])
    bad_str_dict["amount"] = "not_a_number"
    bad_bool_dict = dict(feat_cases[0]["features_dict"])
    bad_bool_dict["amount"] = True
    bad_raw_tx = dict(raw_cases[0]["tx_dict"])
    del bad_raw_tx["amount"]

    def _load_missing_pkg() -> None:
        """
        Attempt to load `FedShieldInferenceService` from an empty deterministic temp directory.

        Use: Triggers and verifies the missing-package `FileNotFoundError` guard deterministically.
        How it works: Ensures an empty temp directory exists without `model.pt`, calls `from_package_dir`,
                      and removes the temporary directory cleanly inside a `finally` block.
        Concepts: Fail-fast artifact completeness validation at service startup.
        Places used: `run_stage6_integration_checks()`.
        Output: Before: empty directory path. After: raises `FileNotFoundError`.
        """
        missing_dir = os.path.join(tempfile.gettempdir(), "fedshield_missing_pkg_check")
        os.makedirs(missing_dir, exist_ok=True)
        try:
            FedShieldInferenceService.from_package_dir(missing_dir)
        finally:
            if os.path.isdir(missing_dir) and not os.listdir(missing_dir):
                os.rmdir(missing_dir)

    invalid_cases = [
        _capture_err("missing_feature_column", ValueError, lambda: svc.predict_from_features(df_ordered.iloc[[0]].drop(columns=["amount"]))),
        _capture_err("wrong_1d_vector_length", ValueError, lambda: svc.predict_from_features(np.zeros(10, dtype=np.float32))),
        _capture_err("nan_value", ValueError, lambda: svc.predict_from_features(bad_nan_df)),
        _capture_err("inf_value", ValueError, lambda: svc.predict_from_features(bad_inf_vec)),
        _capture_err("non_numeric_feature_string", ValueError, lambda: svc.predict_from_features(bad_str_dict)),
        _capture_err("bool_feature", ValueError, lambda: svc.predict_from_features(bad_bool_dict)),
        _capture_err("missing_required_raw_tx_field", ValueError, lambda: svc.predict_transaction(bad_raw_tx)),
        _capture_err("empty_batch", ValueError, lambda: svc.predict_batch(df_ordered.iloc[:0])),
        _capture_err("missing_package_artifact", FileNotFoundError, _load_missing_pkg),
    ]
    chk6_pass = all(c["status"] == "PASS" for c in invalid_cases)
    check_6 = {
        "status": "PASS" if chk6_pass else "FAIL",
        "n_cases": len(invalid_cases),
        "n_passed": sum(1 for c in invalid_cases if c["status"] == "PASS"),
        "cases": invalid_cases,
    }

    checks_list = [check_1, check_2, check_3, check_4, check_5, check_6]
    overall_pass = all(c["status"] == "PASS" for c in checks_list)

    he_status_chk = f"VERIFIED_{eff_scheme}" if eff_he_ckpt is not None else f"PENDING_PERSON2_{eff_scheme}"
    ckks_status_chk = "VERIFIED_CKKS" if (eff_he_ckpt is not None and eff_scheme == "CKKS") else "PENDING_PERSON2_CKKS"
    report = {
        "stage": "Stage 6 Phase 6.1 & 6.2",
        "model_version": svc.model_version,
        "provisional": svc.provisional,
        "package_dir": rel_repo_path(export_dir),
        "he_scheme": eff_scheme,
        "he_integration_status": he_status_chk,
        "ckks_integration_status": ckks_status_chk,
        "overall_status": "PASS" if overall_pass else "FAIL",
        "n_checks_total": 6,
        "n_checks_passed": sum(1 for c in checks_list if c["status"] == "PASS"),
        "checks": {
            "1_feature_ordering_parity": check_1,
            "2_scaling_and_missing_value_parity": check_2,
            "3_score_shape_and_output_contract": check_3,
            "4_threshold_and_pattern_label_consistency": check_4,
            "5_cpu_only_reference_numerical_parity": check_5,
            "6_graceful_failure_invalid_inputs": check_6,
        },
        "regression_fixture_summary": [
            {
                "case_id": rc["case_id"],
                "bank_id": rc["tx_dict"]["bank_id"],
                "amount": rc["tx_dict"]["amount"],
                "fraud_probability": exp_map[rc["case_id"]]["fraud_probability"],
                "decision": exp_map[rc["case_id"]]["decision"],
            }
            for rc in raw_cases
        ],
    }
    _write_json(checks_json, report)
    _write_validation_report_md(
        report=report,
        export_dir=export_dir,
        regression_json=rel_repo_path(regression_json),
        checks_json=rel_repo_path(checks_json),
        report_md=report_md,
    )
    if not overall_pass:
        raise RuntimeError("Stage 6 integration checks failed; inspect stage6_integration_checks.json.")
    return report


def _write_validation_report_md(
    report: dict[str, Any],
    export_dir: str,
    regression_json: str,
    checks_json: str,
    report_md: str,
) -> None:
    """
    Generate `docs/stage6_integration_validation.md` directly from measured Stage 6 validation outputs.

    Use: Produces the signed-off Stage 6 Phase 6.1 & 6.2 validation & Person 3 integration report.
    How it works: Reads `version_metadata.json`, `threshold_config.json`, and `report["checks"]`,
                  formats exact package SHA-256 digests, `Val_May` thresholds, `Test_Jun` parity table,
                  invalid-input failure captures, and regression fixture predictions into Markdown.
    Concepts: Evidence-backed automated validation documentation without hardcoded guesses.
    Places used: `run_stage6_integration_checks()`.
    Output: Before: check report dictionary & target Markdown path. After: written Markdown file.
    """
    vmeta = _read_json(os.path.join(export_dir, "version_metadata.json"))
    tcfg = _read_json(os.path.join(export_dir, "threshold_config.json"))
    chks = report["checks"]
    repro = chks["5_cpu_only_reference_numerical_parity"]["stage5_test_jun_service_reproduction"]
    meas = repro["measured"]
    ref = repro["stage5_seed42_reference"]
    diffs = repro["abs_diffs"]

    lines: list[str] = [
        "# FedShield Stage 6 — Production Package Export & CPU Integration Validation",
        "",
        f"**Model Version:** `{vmeta['model_version']}` (`provisional: {str(vmeta['provisional']).lower()}`)  ",
        f"**Selected Stage 5 Config:** `{vmeta['selected_config_name']}` (`seed={vmeta['training_seed']}`, `R1..R8`)  ",
        f"**Dataset / Contracts:** `{vmeta['dataset_version']}` / `feature_contract_v1` (`{vmeta['feature_contract_version']}`) / `MODEL_CONTRACT_v1` (`{vmeta['model_contract_version']}`)  ",
        f"**HE Encryption Status:** `{vmeta.get('he_scheme', 'BFV')}={vmeta.get('he_integration_status', vmeta['ckks_integration_status'])}` (Legacy CKKS tag: `{vmeta['ckks_integration_status']}`, `no_flwr_tenseal_runtime_required: true`)  ",
        f"**Overall Integration Status:** **`{report['overall_status']}`** (`{report['n_checks_passed']}/{report['n_checks_total']}` checks passed)  ",
        f"**Check Results JSON:** [`{checks_json}`](../{checks_json})  ",
        f"**Person 3 Regression Fixtures:** [`{regression_json}`](../{regression_json})",
        "",
        "---",
        "",
        "## 1. Phase 6.1 — Exported Inference Package (`models_export/fraud_model_v1/`)",
        "",
        "All 7 artifacts were exported strictly without fitting or thresholding on held-out `Test_Jun` (`include_test=False` during `R1` federated `CausalPreprocessor` fitting, `R1..R8` training, and `Val_May` operating-point calibration).",
        "",
        "| File | Purpose | SHA-256 Digest |",
        "|---|---|---|",
    ]
    export_rel = rel_repo_path(export_dir)
    for fname, digest in vmeta["package_files_sha256"].items():
        lines.append(f"| [`{fname}`](../{export_rel}/{fname}) | Co-versioned Stage 6 runtime artifact | `{digest}` |")
    vmeta_path = os.path.join(export_dir, "version_metadata.json")
    if os.path.isfile(vmeta_path):
        lines.append(
            f"| [`version_metadata.json`](../{export_rel}/version_metadata.json) | "
            f"Export provenance & SHA-256 registry of the 6 core runtime files (self-hash excluded; tracked in [`configs/artifact_manifest_v1.json`](../configs/artifact_manifest_v1.json)) | "
            f"`{sha256_file(vmeta_path)}` |"
        )

    vm = tcfg["val_metrics"]
    lines.extend([
        "",
        "### Frozen `Val_May` Operating Thresholds (`max_fpr <= 0.02`, `test_split_touched: false`)",
        "",
        f"- **Pooled `Val_May` Threshold:** `{tcfg['threshold']:.12f}` (Val Recall `{vm['val_recall']:.6f}`, Val FPR `{vm['val_fpr']:.6f}`, Val Precision `{vm['val_precision']:.6f}`, Val AP `{vm['average_precision']:.6f}`)",
        "",
        "| Bank Scope | `Val_May` Threshold | Val Recall | Val FPR | Val Precision | Val AP | Val ATO Recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for bank, binfo in tcfg["per_bank_thresholds"].items():
        lines.append(
            f"| `{bank}` | `{binfo['threshold']:.12f}` | `{binfo['val_recall']:.6f}` | `{binfo['val_fpr']:.6f}` | "
            f"`{binfo['val_precision']:.6f}` | `{binfo['average_precision']:.6f}` | `{binfo['emerging_ato_recall']:.6f}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Phase 6.2 — Six Integration Validation Checks (CPU-Only `FedShieldInferenceService`)",
        "",
        "| # | Validation Check | Status | Key Measured Evidence |",
        "|---:|---|---|---|",
        (
            f"| 1 | Feature ordering parity | **{chks['1_feature_ordering_parity']['status']}** | "
            f"`n_features={chks['1_feature_ordering_parity']['n_features']}`, reordered DF/dict max diff `{chks['1_feature_ordering_parity']['reordered_df_and_dict_max_abs_diff']:.3e}` |"
        ),
        (
            f"| 2 | Scaling & missing-value parity | **{chks['2_scaling_and_missing_value_parity']['status']}** | "
            f"`n_samples={chks['2_scaling_and_missing_value_parity']['preprocessor_n_samples']}`, scaler diff `{chks['2_scaling_and_missing_value_parity']['mean_max_abs_diff']:.3e}`, "
            f"raw-tx vs feature-vec diff `{chks['2_scaling_and_missing_value_parity']['raw_tx_vs_feature_vector_max_abs_diff']:.3e}`, cold-start verified |"
        ),
        (
            f"| 3 | Score / array shape & output contract | **{chks['3_score_shape_and_output_contract']['status']}** | "
            f"6 single shapes -> `dict`; 5 batch shapes -> `list[dict]`; `model_version=fraud_model_v1`, `provisional=false` |"
        ),
        (
            f"| 4 | Threshold & pattern label consistency | **{chks['4_threshold_and_pattern_label_consistency']['status']}** | "
            f"Boundary flip verified (`< thr -> GENUINE`, `>= thr -> FRAUD`; live bisected `{chks['4_threshold_and_pattern_label_consistency']['live_vector_boundary_flip']['below_prob']:.9f}` vs `{chks['4_threshold_and_pattern_label_consistency']['live_vector_boundary_flip']['above_prob']:.9f}`) |"
        ),
        (
            f"| 5 | CPU-only reference numerical parity | **{chks['5_cpu_only_reference_numerical_parity']['status']}** | "
            f"`flwr` imported=`{chks['5_cpu_only_reference_numerical_parity']['flwr_in_sys_modules']}`, `tenseal` imported=`{chks['5_cpu_only_reference_numerical_parity']['tenseal_in_sys_modules']}`, "
            f"direct CPU vs service diff `{chks['5_cpu_only_reference_numerical_parity']['val_may_direct_cpu_vs_service_max_diff']:.3e}`, `Test_Jun` max diff `{repro['max_abs_diff']:.3e}` |"
        ),
        (
            f"| 6 | Graceful failure on invalid inputs | **{chks['6_graceful_failure_invalid_inputs']['status']}** | "
            f"`{chks['6_graceful_failure_invalid_inputs']['n_passed']}/{chks['6_graceful_failure_invalid_inputs']['n_cases']}` invalid inputs raised expected `ValueError` / `FileNotFoundError` |"
        ),
        "",
        "### 2.1 Stage 5 `Test_Jun` Reproduction Parity (`seed=42`, `fedavg_tuned`)",
        "",
        "| Metric | Exported `fraud_model_v1` Service | Stage 5 `seed=42` Reference | Abs Diff |",
        "|---|---:|---:|---:|",
    ])
    for metric_key in (
        "pooled_val_threshold",
        "pooled_ap",
        "pooled_roc_auc",
        "pooled_fpr",
        "pooled_precision",
        "pooled_recall",
        "pooled_f1",
        "pooled_emerging_recall",
        "source_emerging_recall",
        "mean_recipient_emerging_recall",
        "worst_recipient_emerging_recall",
    ):
        lines.append(
            f"| `{metric_key}` | `{meas[metric_key]:.6f}` | `{ref[metric_key]:.6f}` | `{diffs[metric_key]:.3e}` |"
        )

    lines.extend([
        "",
        "### 2.2 Invalid Input Failure Verification (`Check 6`)",
        "",
        "| Case | Expected Exception | Raised Exception | Captured Error Message |",
        "|---|---|---|---|",
    ])
    for ic in chks["6_graceful_failure_invalid_inputs"]["cases"]:
        msg = str(ic["message"]).replace("|", "\\|")
        lines.append(f"| `{ic['case']}` | `{ic['expected_exception']}` | `{ic['actual_exception']}` | `{msg}` |")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Person 3 CPU Regression Fixtures (`stage6_regression_p3.json`)",
        "",
        "| `case_id` | Bank | Amount (INR) | Expected `fraud_probability` | Expected `decision` |",
        "|---|---|---:|---:|---|",
    ])
    for item in report["regression_fixture_summary"]:
        lines.append(
            f"| `{item['case_id']}` | `{item['bank_id']}` | `{item['amount']:.2f}` | `{item['fraud_probability']:.6f}` | `{item['decision']}` |"
        )

    lines.extend([
        "",
        "### FastAPI Consumption Snippet (Person 3)",
        "",
        "```python",
        "from src.fraud_ml.models.inference import FedShieldInferenceService",
        "",
        'svc = FedShieldInferenceService.from_package_dir("models_export/fraud_model_v1")',
        "resp = svc.predict_transaction(tx_dict, prior_history_df=prior_history_df)",
        "```",
        "",
        "- **HE / BFV Hot-Swap Note (Person 2):** Pass `--bfv-ckpt <path_to_bfv_fedshield_mlp.pt>` (or legacy `--ckks-ckpt <path>`) to `python -m src.fraud_ml.experiments.export_stage6_package` to swap encrypted FL weights cleanly into `models_export/fraud_model_v1/` (`VERIFIED_BFV`, while preserving historical CKKS records).",
        "",
    ])

    parent = os.path.dirname(os.path.abspath(report_md))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(report_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def _list_dir_files(
    dir_path: str,
    suffixes: Optional[tuple[str, ...]] = None,
    exclude_names: tuple[str, ...] = (),
) -> list[str]:
    """
    List regular files inside `dir_path` matching optional suffix and exclusion filters.

    Use: Shared deterministic directory scanner avoiding repeated `os.listdir` boilerplate.
    How it works: Returns sorted absolute file paths under `dir_path` when `dir_path` exists,
                  filtering out subdirectories, excluded filenames, and unmatched extensions.
    Concepts: Deterministic filesystem scanning for reproducible artifact manifests.
    Places used: `_collect_manifest_targets()`.
    Output: Before: directory path and filters. After: sorted list of matching absolute file paths.
    """
    if not os.path.isdir(dir_path):
        return []
    excl = set(exclude_names)
    files: list[str] = []
    for name in sorted(os.listdir(dir_path)):
        if name in excl:
            continue
        if suffixes is not None and not name.endswith(suffixes):
            continue
        full = os.path.join(dir_path, name)
        if os.path.isfile(full):
            files.append(os.path.abspath(full))
    return files


def _classify_artifact_storage(rel_path: str, export_rel: str) -> tuple[bool, str, str]:
    """
    Classify an artifact's `.gitignore` tracking state, storage tier, and semantic category.

    Use: Tags every entry in `configs/artifact_manifest_v1.json` accurately against `.gitignore`.
    How it works: Checks `.gitignore`-excluded prefixes (`data/raw/`, `data/versions/`, `models_export/`)
                  and binary extensions (`*.pt`, `*.joblib`, `*.pkl`, etc.) to set `git_tracked`,
                  then assigns `(storage_tier, category)` uniformly from path rules.
    Concepts: Declarative `.gitignore` compliance & dual-tier (Git vs. reproducible/archived) tracking.
    Places used: `build_artifact_manifest_v1()`.
    Output: Before: POSIX relative path & export root. After: `(git_tracked, storage_tier, category)`.
    """
    norm_rel = rel_path.replace("\\", "/")
    norm_export = export_rel.replace("\\", "/").rstrip("/")
    ignored_prefixes = (
        "data/raw/",
        "data/versions/",
        "models_export/",
        ".venv/",
        "__pycache__/",
        ".pytest_cache/",
        ".mypy_cache/",
        "postgres_data/",
    )
    ignored_suffixes = (".pt", ".joblib", ".pkl", ".pyc", ".pyo", ".db", ".sqlite", ".log")
    in_export_dir = norm_rel == norm_export or norm_rel.startswith(f"{norm_export}/")
    git_tracked = not (
        norm_rel.startswith(ignored_prefixes)
        or norm_rel.endswith(ignored_suffixes)
        or in_export_dir
    )

    category_rules: tuple[tuple[str, str, str], ...] = (
        ("configs/", "config", "git_tracked"),
        ("data/schemas/", "schema", "git_tracked"),
        ("evaluation/results/", "evaluation_result", "git_tracked"),
        ("docs/handoffs/", "handoff_doc", "git_tracked"),
        ("docs/plots/", "plot_svg", "git_tracked"),
        ("docs/", "documentation", "git_tracked"),
        ("models_export/provisional_mlp_v1/", "provisional_model_package", "git_ignored_model_export"),
        ("models_export/handoff_p2/", "p2_model_handoff", "git_ignored_model_export"),
        ("models_export/fraud_model_v1/", "production_model_package", "git_ignored_model_export"),
        ("data/versions/dataset_v2/handoffs/", "p3_data_handoff", "git_ignored_reproducible_data"),
        ("data/versions/dataset_v2/scenarios/", "scenario_manifest", "git_ignored_reproducible_data"),
        ("data/versions/", "dataset_manifest", "git_ignored_reproducible_data"),
        ("data/raw/", "raw_generated_data", "git_ignored_reproducible_data"),
    )
    if in_export_dir:
        return False, "git_ignored_model_export", "production_model_package"
    if norm_rel == "PERSON1_README.md":
        return git_tracked, "git_tracked", "documentation"
    for prefix, category, tier in category_rules:
        if norm_rel.startswith(prefix):
            return git_tracked, tier, category
    fallback_tier = "git_tracked" if git_tracked else "git_ignored_reproducible_data"
    return git_tracked, fallback_tier, "other_artifact"


def _infer_artifact_version(rel_path: str, abs_path: str, vmeta: dict[str, Any]) -> str:
    """
    Determine the governing schema, dataset, contract, or model version string for one artifact.

    Use: Annotates every entry in `configs/artifact_manifest_v1.json` with traceable version lineage.
    How it works: Maps exported package files to `vmeta['model_version']`, inspects small JSON payloads
                  for canonical version keys (`config_version`, `schema_version`, `model_version`, etc.),
                  and maps remaining markdown/SVG/binary assets to their governing contract version.
    Concepts: Multi-stage artifact provenance and contract version resolution.
    Places used: `build_artifact_manifest_v1()`.
    Output: Before: relative/absolute artifact paths & export metadata. After: version tag string.
    """
    norm_rel = rel_path.replace("\\", "/")
    if norm_rel.startswith("models_export/provisional_mlp_v1/"):
        return "provisional_mlp_v1"
    if norm_rel.startswith("models_export/handoff_p2/"):
        return "handoff_p2_v1"
    if norm_rel.startswith("models_export/fraud_model_v1/") or os.path.basename(abs_path) in {
        "model.pt",
        "model_config.json",
        "preprocessor.json",
        "threshold_config.json",
        "feature_contract.json",
        "label_mapping.json",
        "version_metadata.json",
    }:
        return str(vmeta.get("model_version", "fraud_model_v1"))
    if norm_rel.startswith("data/versions/dataset_v1/"):
        return "dataset_v1"
    if norm_rel.startswith("data/versions/dataset_v2/scenarios/"):
        return f"{vmeta.get('emerging_protocol_version', 'emerging_ato_v1')}:{vmeta.get('emerging_scenario_version', '1.0.0')}"
    if norm_rel.startswith("data/versions/dataset_v2/"):
        if norm_rel.endswith(".json") and os.path.getsize(abs_path) <= 524288:
            payload = _read_json(abs_path)
            if "artifact_version" in payload:
                return f"{payload.get('dataset_version', 'dataset_v2')}:{payload['artifact_version']}"
        return str(vmeta.get("dataset_version", "dataset_v2"))
    if norm_rel.endswith(".json") and os.path.getsize(abs_path) <= 1048576:
        payload = _read_json(abs_path)
        for key in (
            "config_version",
            "feature_contract_version",
            "model_contract_version",
            "label_version",
            "scenario_version",
            "schema_version",
            "artifact_version",
            "version",
            "model_version",
            "dataset_version",
        ):
            if key in payload and payload[key] is not None:
                return str(payload[key])
        if "stage" in payload:
            return str(payload["stage"])
    if norm_rel.startswith("evaluation/results/"):
        return "stage5_test_jun" if "stage5" in norm_rel else "stage_result_v1"
    if norm_rel == "PERSON1_README.md" or "stage6" in norm_rel:
        return str(vmeta.get("model_version", "fraud_model_v1"))
    return "1.0.0"


def _collect_manifest_targets(manifest_path: str, export_dir: str) -> list[str]:
    """
    Collect sorted, deduplicated absolute paths for all Stage 1-6 artifacts tracked in the manifest.

    Use: Centralizes directory traversal for `build_artifact_manifest_v1()` excluding self-hashing.
    How it works: Gathers files from `configs/`, `data/schemas/`, `export_dir`, `provisional_mlp_v1/`,
                  `handoff_p2/`, `evaluation/results/`, `dataset_v1/manifest.json`, `dataset_v2/`
                  manifests/handoffs/scenarios, `docs/*.md`, `docs/handoffs/*.md`, `docs/plots/*.svg`,
                  and `PERSON1_README.md`, excluding `manifest_path` and `artifact_manifest_v1.json`.
    Concepts: Complete non-self-referential inventory across code-adjacent configs, docs, and exports.
    Places used: `build_artifact_manifest_v1()`.
    Output: Before: target manifest & export paths. After: sorted list of unique existing file paths.
    """
    abs_manifest = os.path.abspath(manifest_path)
    abs_default_manifest = os.path.abspath(DEFAULT_ARTIFACT_MANIFEST)
    abs_export = os.path.abspath(export_dir)
    excluded_abs = {abs_manifest, abs_default_manifest}

    candidates: list[str] = []
    candidates.extend(_list_dir_files(os.path.join(_ROOT, "configs"), suffixes=(".json",), exclude_names=("artifact_manifest_v1.json",)))
    candidates.extend(_list_dir_files(os.path.join(_ROOT, "data", "schemas"), suffixes=(".json",)))
    candidates.extend(_list_dir_files(abs_export))
    candidates.extend(_list_dir_files(DEFAULT_PROVISIONAL_DIR))
    candidates.extend(_list_dir_files(DEFAULT_HANDOFF_P2_DIR))
    candidates.extend(_list_dir_files(os.path.join(_ROOT, "evaluation", "results"), suffixes=(".json",)))

    v1_manifest = os.path.join(_ROOT, "data", "versions", "dataset_v1", "manifest.json")
    v2_manifest = os.path.join(_ROOT, "data", "versions", "dataset_v2", "manifest.json")
    for fixed_path in (v1_manifest, v2_manifest, os.path.join(_ROOT, "PERSON1_README.md")):
        if os.path.isfile(fixed_path):
            candidates.append(os.path.abspath(fixed_path))

    candidates.extend(_list_dir_files(os.path.join(_ROOT, "data", "versions", "dataset_v2", "manifests"), suffixes=(".json",)))
    candidates.extend(_list_dir_files(os.path.join(_ROOT, "data", "versions", "dataset_v2", "handoffs")))
    candidates.extend(_list_dir_files(os.path.join(_ROOT, "data", "versions", "dataset_v2", "scenarios", "emerging_ato_v1"), suffixes=(".json",)))
    candidates.extend(_list_dir_files(os.path.join(_ROOT, "docs"), suffixes=(".md",)))
    candidates.extend(_list_dir_files(os.path.join(_ROOT, "docs", "handoffs"), suffixes=(".md",)))
    candidates.extend(_list_dir_files(os.path.join(_ROOT, "docs", "plots"), suffixes=(".svg",)))

    unique = {os.path.abspath(p) for p in candidates if os.path.isfile(p) and os.path.abspath(p) not in excluded_abs}
    return sorted(unique, key=rel_repo_path)


def build_artifact_manifest_v1(
    manifest_path: str = DEFAULT_ARTIFACT_MANIFEST,
    export_dir: str = DEFAULT_EXPORT_DIR,
) -> dict[str, Any]:
    """
    Scan all Stage 1-6 frozen artifacts and write `configs/artifact_manifest_v1.json`.

    Use: Phase 6.3 integrity and storage registry consumed by CI/QA tests, Person 2, and Person 3.
    How it works: Resolves `manifest_path` and `export_dir`, reads `version_metadata.json` when present,
                  enumerates all Stage 1-6 artifacts (excluding `artifact_manifest_v1.json` itself),
                  computes live SHA-256 digests, byte sizes, versions, and `.gitignore` tracking status,
                  aggregates `storage_summary` totals by tier and category, and writes JSON atomically.
    Concepts: Cryptographic release manifest and `.gitignore`-aligned large-artifact governance.
    Places used: `run_stage6_pipeline()`, `main()` (`--refresh-manifest-only`), Stage 6 QA tests.
    Output: Before: manifest & export paths. After: written JSON file and returned manifest dict.
    """
    resolved_manifest = resolve_repo_path(manifest_path)
    resolved_export = resolve_repo_path(export_dir)
    export_rel = rel_repo_path(resolved_export)

    vmeta_path = os.path.join(resolved_export, "version_metadata.json")
    vmeta: dict[str, Any] = _read_json(vmeta_path) if os.path.isfile(vmeta_path) else {}

    target_paths = _collect_manifest_targets(resolved_manifest, resolved_export)
    artifacts: list[dict[str, Any]] = []
    by_storage_tier: dict[str, dict[str, Any]] = {}
    by_category: dict[str, dict[str, Any]] = {}

    for abs_p in target_paths:
        rel_p = rel_repo_path(abs_p)
        size_b = int(os.path.getsize(abs_p))
        digest = sha256_file(abs_p)
        git_tracked, storage_tier, category = _classify_artifact_storage(rel_p, export_rel)
        version_str = _infer_artifact_version(rel_p, abs_p, vmeta)

        entry = {
            "path": rel_p,
            "category": category,
            "version": version_str,
            "size_bytes": size_b,
            "sha256": digest,
            "git_tracked": bool(git_tracked),
            "storage_tier": storage_tier,
        }
        artifacts.append(entry)

        tier_bucket = by_storage_tier.setdefault(
            storage_tier,
            {"n_files": 0, "total_bytes": 0, "git_tracked": bool(git_tracked)},
        )
        tier_bucket["n_files"] += 1
        tier_bucket["total_bytes"] += size_b

        cat_bucket = by_category.setdefault(
            category,
            {"n_files": 0, "total_bytes": 0, "git_tracked": bool(git_tracked)},
        )
        cat_bucket["n_files"] += 1
        cat_bucket["total_bytes"] += size_b

    total_bytes = sum(a["size_bytes"] for a in artifacts)
    tracked_files = [a for a in artifacts if a["git_tracked"]]
    ignored_files = [a for a in artifacts if not a["git_tracked"]]

    payload: dict[str, Any] = {
        "manifest_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_version": str(vmeta.get("dataset_version", "dataset_v2")),
        "dataset_v1_schema": str(vmeta.get("dataset_v1_schema", "v1.0.0")),
        "feature_contract_version": str(vmeta.get("feature_contract_version", FEATURE_CONTRACT_VERSION)),
        "model_contract_version": str(vmeta.get("model_contract_version", "1.0.0")),
        "label_version": str(vmeta.get("label_version", "1.0.0")),
        "emerging_protocol_version": str(vmeta.get("emerging_protocol_version", "emerging_ato_v1")),
        "model_version": str(vmeta.get("model_version", "fraud_model_v1")),
        "he_scheme": str(vmeta.get("he_scheme", "CKKS")),
        "he_integration_status": str(vmeta.get("he_integration_status", vmeta.get("ckks_integration_status", "PENDING_PERSON2_CKKS"))),
        "ckks_integration_status": str(vmeta.get("ckks_integration_status", "PENDING_PERSON2_CKKS")),
        "export_dir": export_rel,
        "self_excluded_path": rel_repo_path(resolved_manifest),
        "n_artifacts": len(artifacts),
        "storage_summary": {
            "total_files": len(artifacts),
            "total_bytes": int(total_bytes),
            "git_tracked_files": len(tracked_files),
            "git_tracked_bytes": int(sum(a["size_bytes"] for a in tracked_files)),
            "git_ignored_files": len(ignored_files),
            "git_ignored_bytes": int(sum(a["size_bytes"] for a in ignored_files)),
            "gitignore_source": ".gitignore",
            "tracked_roots": [
                "src/",
                "data/generators/",
                "data/schemas/",
                "configs/",
                "docs/",
                "evaluation/results/",
                "tests/",
                "PERSON1_README.md",
            ],
            "ignored_large_roots": [
                "data/raw/*.csv",
                "data/versions/",
                "models_export/",
                "*.pt",
                "*.joblib",
                "*.pkl",
            ],
            "by_storage_tier": by_storage_tier,
            "by_category": by_category,
        },
        "artifacts": artifacts,
    }
    _write_json(resolved_manifest, payload)
    return payload


def run_stage6_pipeline(
    stage5_config_path: str = DEFAULT_STAGE5_CONFIG,
    scenario_cfg_path: str = DEFAULT_SCENARIO_CFG,
    feature_contract_path: str = DEFAULT_FEATURE_CONTRACT,
    label_mapping_path: str = DEFAULT_LABEL_MAPPING,
    model_contract_path: str = DEFAULT_MODEL_CONTRACT,
    stage5_results_path: str = DEFAULT_STAGE5_TEST_RESULTS,
    export_dir: str = DEFAULT_EXPORT_DIR,
    regression_json: str = DEFAULT_REGRESSION_JSON,
    checks_json: str = DEFAULT_CHECKS_JSON,
    report_md: str = DEFAULT_VALIDATION_MD,
    manifest_json: str = DEFAULT_ARTIFACT_MANIFEST,
    ckks_ckpt: Optional[str] = None,
    torch_threads: int = 2,
    bfv_ckpt: Optional[str] = None,
    he_ckpt: Optional[str] = None,
    he_scheme: Optional[str] = None,
) -> dict[str, Any]:
    """
    Execute Stage 6 Phases 6.1-6.3 end-to-end: export, fixture generation, checks, and manifest refresh.

    Use: Programmatic and CLI orchestrator for packaging `fraud_model_v1/` and validating CPU serving.
    How it works: Runs `export_fraud_model_v1(...)`, loads `FedShieldInferenceService.from_package_dir`,
                  builds `stage6_regression_p3.json` via `generate_regression_fixtures`, runs all 6
                  `run_stage6_integration_checks` writing JSON and Markdown reports, and refreshes
                  `configs/artifact_manifest_v1.json` via `build_artifact_manifest_v1`.
    Concepts: Single-command reproducible Stage 6 export, verification, and manifest generation.
    Places used: `main()`.
    Output: Before: config, artifact, and output paths. After: unified Stage 6 summary dictionary.
    """
    t0 = time.perf_counter()
    export_res = export_fraud_model_v1(
        stage5_config_path=stage5_config_path,
        scenario_cfg_path=scenario_cfg_path,
        feature_contract_path=feature_contract_path,
        label_mapping_path=label_mapping_path,
        model_contract_path=model_contract_path,
        stage5_results_path=stage5_results_path,
        export_dir=export_dir,
        ckks_ckpt=ckks_ckpt,
        torch_threads=torch_threads,
        bfv_ckpt=bfv_ckpt,
        he_ckpt=he_ckpt,
        he_scheme=he_scheme,
    )
    svc = FedShieldInferenceService.from_package_dir(export_dir)
    regression_payload = generate_regression_fixtures(svc, output_json=regression_json)
    checks_report = run_stage6_integration_checks(
        export_dir=export_dir,
        fed_prep_ref=export_res["fed_prep"],
        val_caches=export_res["val_caches"],
        v2_dir=export_res["v2_dir"],
        stage5_results_path=stage5_results_path,
        regression_payload=regression_payload,
        per_bank_thresholds=export_res["per_bank_thresholds"],
        ckks_ckpt=ckks_ckpt,
        regression_json=regression_json,
        checks_json=checks_json,
        report_md=report_md,
        bfv_ckpt=bfv_ckpt,
        he_ckpt=he_ckpt,
        he_scheme=he_scheme,
    )
    artifact_manifest = build_artifact_manifest_v1(
        manifest_path=manifest_json,
        export_dir=export_dir,
    )
    return {
        "runtime_sec": round(float(time.perf_counter() - t0), 3),
        "export_dir": export_dir,
        "version_metadata": export_res["version_metadata"],
        "pooled_val_block": export_res["pooled_val_block"],
        "pre_export_repro": export_res["pre_export_repro"],
        "regression_payload": regression_payload,
        "checks_report": checks_report,
        "artifact_manifest": artifact_manifest,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    Parse CLI flags and run Stage 6 export/validation or manifest-only refresh.

    Use: Entrypoint for `.\\.venv\\Scripts\\python.exe -m src.fraud_ml.experiments.export_stage6_package`.
    How it works: Parses optional `--refresh-manifest-only`, `--bfv-ckpt` / `--he-ckpt` / `--he-scheme`
                  / legacy `--ckks-ckpt`, config paths, export directory, and manifest/report paths;
                  refreshes `configs/artifact_manifest_v1.json` or executes `run_stage6_pipeline()`.
    Concepts: Reproducible CLI delivery for Person 2 BFV/CKKS hot-swap, Person 3 serving, and CI manifests.
    Places used: `__main__` block.
    Output: Before: optional CLI arguments. After: Stage 6 artifacts on disk + stdout summary.
    """
    parser = argparse.ArgumentParser(description="FedShield Stage 6 Package Export & CPU Integration Validation")
    parser.add_argument("--stage5-config", default=DEFAULT_STAGE5_CONFIG)
    parser.add_argument("--scenario-cfg", default=DEFAULT_SCENARIO_CFG)
    parser.add_argument("--feature-contract", default=DEFAULT_FEATURE_CONTRACT)
    parser.add_argument("--label-mapping", default=DEFAULT_LABEL_MAPPING)
    parser.add_argument("--model-contract", default=DEFAULT_MODEL_CONTRACT)
    parser.add_argument("--stage5-results", default=DEFAULT_STAGE5_TEST_RESULTS)
    parser.add_argument("--export-dir", default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--regression-json", default=DEFAULT_REGRESSION_JSON)
    parser.add_argument("--checks-json", default=DEFAULT_CHECKS_JSON)
    parser.add_argument("--report-md", default=DEFAULT_VALIDATION_MD)
    parser.add_argument("--manifest-json", default=DEFAULT_ARTIFACT_MANIFEST)
    parser.add_argument(
        "--refresh-manifest-only",
        action="store_true",
        help="Refresh configs/artifact_manifest_v1.json from existing artifacts without retraining or re-exporting.",
    )
    parser.add_argument("--bfv-ckpt", default=None, help="Optional Person 2 BFV FedShieldMLP .pt checkpoint")
    parser.add_argument("--he-ckpt", default=None, help="Optional scheme-agnostic Person 2 HE FedShieldMLP .pt checkpoint")
    parser.add_argument("--he-scheme", default="auto", choices=("auto", "bfv", "ckks"), help="HE scheme label (default auto)")
    parser.add_argument("--ckks-ckpt", default=None, help="Legacy alias for Person 2 CKKS FedShieldMLP .pt checkpoint")
    parser.add_argument("--torch-threads", type=int, default=2)
    args = parser.parse_args(argv)
    args.ckks_ckpt = _normalize_optional_path(args.ckks_ckpt)
    args.bfv_ckpt = _normalize_optional_path(args.bfv_ckpt)
    args.he_ckpt = _normalize_optional_path(args.he_ckpt)

    if args.refresh_manifest_only:
        manifest = build_artifact_manifest_v1(
            manifest_path=args.manifest_json,
            export_dir=args.export_dir,
        )
        ss = manifest["storage_summary"]
        print(
            f"=== Stage 6 Artifact Manifest Refreshed ===\n"
            f"  Manifest:    {args.manifest_json}\n"
            f"  Version:     {manifest['model_version']} | {manifest['dataset_version']} | "
            f"HE={manifest['he_scheme']}:{manifest['he_integration_status']} (CKKS={manifest['ckks_integration_status']})\n"
            f"  Artifacts:   {ss['total_files']} files ({ss['total_bytes']} bytes)\n"
            f"  Git Tracked: {ss['git_tracked_files']} files ({ss['git_tracked_bytes']} bytes) | "
            f"Git Ignored: {ss['git_ignored_files']} files ({ss['git_ignored_bytes']} bytes)"
        )
        return

    res = run_stage6_pipeline(
        stage5_config_path=args.stage5_config,
        scenario_cfg_path=args.scenario_cfg,
        feature_contract_path=args.feature_contract,
        label_mapping_path=args.label_mapping,
        model_contract_path=args.model_contract,
        stage5_results_path=args.stage5_results,
        export_dir=args.export_dir,
        regression_json=args.regression_json,
        checks_json=args.checks_json,
        report_md=args.report_md,
        manifest_json=args.manifest_json,
        ckks_ckpt=args.ckks_ckpt,
        torch_threads=args.torch_threads,
        bfv_ckpt=args.bfv_ckpt,
        he_ckpt=args.he_ckpt,
        he_scheme=args.he_scheme,
    )
    vm = res["version_metadata"]
    chk = res["checks_report"]
    repro = res["pre_export_repro"]["measured"]
    ss = res["artifact_manifest"]["storage_summary"]
    print(
        f"=== Stage 6 Package Export & Integration Checks Complete ({res['runtime_sec']:.2f}s) ===\n"
        f"  Export Dir:  {res['export_dir']}\n"
        f"  Version:     {vm['model_version']} | provisional={vm['provisional']} | "
        f"HE={vm['he_scheme']}:{vm['he_integration_status']} (CKKS={vm['ckks_integration_status']})\n"
        f"  Val_May Thr: {res['pooled_val_block']['threshold']:.12f} (Val FPR={res['pooled_val_block']['val_fpr']:.6f})\n"
        f"  Test_Jun:    AP={repro['pooled_ap']:.6f} ROC={repro['pooled_roc_auc']:.6f} "
        f"FPR={repro['pooled_fpr']:.6f} F1={repro['pooled_f1']:.6f} "
        f"RecipATO={repro['mean_recipient_emerging_recall']:.6f} PoolATO={repro['pooled_emerging_recall']:.6f}\n"
        f"  Checks:      {chk['overall_status']} ({chk['n_checks_passed']}/{chk['n_checks_total']})\n"
        f"  Regression:  {len(res['regression_payload']['raw_transaction_cases'])} cases written\n"
        f"  Manifest:    {ss['total_files']} artifacts indexed ({args.manifest_json})"
    )


if __name__ == "__main__":
    main()
