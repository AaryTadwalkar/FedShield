"""
test_stage5_evaluation.py — Automated Stage 5 validation, held-out test, ablation & SVG suite.

What this file does:
    Verifies all FedShield Stage 5 Phase 5.1-5.4 integrity gates without re-running expensive
    multi-seed FL sweeps during unit tests:
      1. Phase 5.1 validation-only lock (AST inspection of `run_stage5_tuning.py` ensuring zero
         `include_test=True` calls, `test_split_touched == False`, winner config parity, plus live
         unit checks of `_train_dataset_epochs_prox` and `_compute_round_weights`).
      2. Phase 5.2-5.3 held-out `Test_Jun` integrity (`n_test_samples == 19954`, `n_test_positives == 290`,
         `Val_May`-frozen threshold parity across classical/local/FL/centralized arms, confusion count
         conservation `tp+fp+fn+tn==n_samples`, `NON-PRIVATE POOLED REFERENCE` tagging, `pr_curves`,
         `round_traces`, and honest `PENDING_PERSON2_CKKS` status).
      3. Phase 5.4 ablations, error anatomy conservation (`fn_by_pattern` sum == `218`,
         `fp_by_hard_negative_flag` sum == `232`), `dominant_bank_check`, live XML SVG parsing
         across all 5 charts in `docs/plots/stage5_*.svg`, and isolated `tmp_path` fallback checks.

Overall design:
    Read-only artifact & AST contract audits paired with fast synthetic unit smoke checks so the
    entire Stage 5 test suite runs in under 15 seconds deterministically on CPU.

Elements:
    TestPhase51ValidationOnlyLock, TestPhase52HeldOutTestIntegrity,
    TestPhase54AblationsErrorsAndPlots.

Final output:
    Green pytest checks protecting Stage 5 reproducibility and held-out test isolation.
"""

import ast
import json
import os
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from src.fraud_ml.data.torch_loaders import BankTransactionDataset
from src.fraud_ml.evaluation.stage5_plots import generate_stage5_plots
from src.fraud_ml.experiments import fl_helpers
from src.fraud_ml.experiments.run_stage4_protocol import ALL_BANKS
from src.fraud_ml.experiments.run_stage5_evaluation import (
    _build_ckks_hook,
    _build_he_hook,
    _build_multi_seed_comparison,
    _extract_arm_scalar_row,
    _print_eval_summary,
    _validate_pr_curve_payload,
)
from src.fraud_ml.experiments.run_stage5_tuning import (
    _compute_fl_composite_score,
    _compute_round_weights,
    _select_fl_winner,
    _train_dataset_epochs_prox,
)
from src.fraud_ml.models.mlp import FedShieldMLP

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_FL_HELPERS_PY = os.path.join(_ROOT, "src", "fraud_ml", "experiments", "fl_helpers.py")
_TUNING_PY = os.path.join(_ROOT, "src", "fraud_ml", "experiments", "run_stage5_tuning.py")
_EVAL_PY = os.path.join(_ROOT, "src", "fraud_ml", "experiments", "run_stage5_evaluation.py")
_PLOTS_PY = os.path.join(_ROOT, "src", "fraud_ml", "evaluation", "stage5_plots.py")
_TEST_STAGE5_PY = os.path.abspath(__file__)
_SPLIT_MANIFEST_JSON = os.path.join(_ROOT, "data", "versions", "dataset_v2", "manifests", "split_manifest_v1.json")
_FINAL_CFG_JSON = os.path.join(_ROOT, "configs", "stage5_final_config.json")
_TUNING_LOG_JSON = os.path.join(_ROOT, "evaluation", "results", "stage5_tuning_log.json")
_TEST_RESULTS_JSON = os.path.join(_ROOT, "evaluation", "results", "stage5_test_results.json")
_ABLATIONS_JSON = os.path.join(_ROOT, "evaluation", "results", "stage5_ablations_error_analysis.json")
_PLOTS_DIR = os.path.join(_ROOT, "docs", "plots")

_EXPECTED_SVG_FILES = (
    "stage5_model_comparison.svg",
    "stage5_pr_curves.svg",
    "stage5_round_adaptation.svg",
    "stage5_per_bank_heatmap.svg",
    "stage5_ablation_and_errors.svg",
)


def _read_json(path: str) -> dict[str, Any]:
    """
    Read and parse a UTF-8 JSON artifact file.

    Use: Shared JSON loader for Stage 5 config and result fixtures.
    How it works: Opens `path` cleanly in UTF-8 mode and parses via `json.load`.
    Concepts: Declarative fixture verification.
    Places used: All test classes in `test_stage5_evaluation.py`.
    Output: Before: file path string. After: parsed dictionary.
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _assert_scope_threshold_and_confusion(scope_dict: dict[str, Any], label: str) -> None:
    """
    Verify one `evaluate_scope_with_patterns` test output freezes `Val_May` thresholds and conserves counts.

    Use: Shared assertion helper avoiding duplicated threshold/confusion checks across arms.
    How it works: Asserts `overall.threshold == threshold == val_threshold == val_threshold_selection.threshold`,
                  `target_max_fpr == 0.02`, and `tp + fp + fn + tn == n_samples` on `overall`.
    Concepts: Held-out test non-leakage & confusion matrix conservation.
    Places used: `TestPhase52HeldOutTestIntegrity`.
    Output: Before: evaluated test scope dict. After: None (raises AssertionError on violation).
    """
    overall = scope_dict["overall"]
    val_sel = scope_dict["val_threshold_selection"]
    frozen_thr = float(val_sel["threshold"])
    assert float(val_sel["target_max_fpr"]) == pytest.approx(0.02, abs=1e-9), label
    assert float(scope_dict["val_threshold"]) == pytest.approx(frozen_thr, abs=1e-9), label
    assert float(scope_dict["threshold"]) == pytest.approx(frozen_thr, abs=1e-9), label
    assert float(overall["threshold"]) == pytest.approx(frozen_thr, abs=1e-9), label
    total = int(overall["tp"]) + int(overall["fp"]) + int(overall["fn"]) + int(overall["tn"])
    assert total == int(overall["n_samples"]), f"{label}: confusion total {total} != {overall['n_samples']}"
    assert int(overall["tp"]) + int(overall["fn"]) == int(overall["n_positives"]), label


class TestPhase51ValidationOnlyLock:
    """
    Verify Stage 5 Phase 5.1 tuning code, logs, configs, and PyTorch/FedProx kernels.

    Use: Enforces `FedShield_Person1_Implementation_Plan.md` Phase 5.1 rule that tuning never
         opens `Test_Jun` and tests `_train_dataset_epochs_prox` & `_compute_round_weights`.
    What this class contains: AST leakage inspection test, frozen config parity test, and fast
                              synthetic FedProx & linear client-weight tests.
    Technologies used and why: Python `ast` + PyTorch + NumPy on tiny synthetic tensors.
    Key design and overall design: Static AST verification guarantees zero `test` loader calls in
                                   `run_stage5_tuning.py` without re-running the 210s grid sweep.
    """

    def test_tuning_script_never_touches_test_split(self) -> None:
        """
        Verify `run_stage5_tuning.py` and `fl_helpers.py` never call `include_test=True` or pass `'test'`.

        Use: Guarantees Phase 5.1 tuning and shared FL helpers remain strictly blind to `Test_Jun`.
        How it works: Parses ASTs of both `run_stage5_tuning.py` and `fl_helpers.py`, checks all
                      `Call` nodes to split/dataloader/round-dataset functions for `include_test=True`
                      or `'test'` positional/keyword split args, verifies explicit `include_test=False`
                      on `load_bank_split`/`load_centralized_split`, and checks JSON leakage flags.
        Concepts: Programmatic AST leakage auditing across tuning & shared FL helpers.
        Places used: pytest Stage 5 validation lock suite.
        Output: Before: source & JSON artifacts. After: verified strict `include_test=False`.
        """
        guarded_funcs = {
            "load_bank_split",
            "load_centralized_split",
            "load_round_bank_split",
            "load_round_bank_dataloader",
            "load_round_datasets",
            "fit_federated_r1_preprocessor",
        }
        explicit_split_loaders = {"load_bank_split", "load_centralized_split"}

        for py_path in (_TUNING_PY, _FL_HELPERS_PY):
            with open(py_path, "r", encoding="utf-8") as fh:
                src = fh.read()
            assert "include_test=True" not in src, py_path
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn_name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                    if fn_name in guarded_funcs:
                        inc_kw = [kw for kw in node.keywords if kw.arg == "include_test"]
                        if fn_name in explicit_split_loaders:
                            assert len(inc_kw) == 1 and isinstance(inc_kw[0].value, ast.Constant) and inc_kw[0].value.value is False, (
                                f"{py_path}: {fn_name} must pass include_test=False explicitly"
                            )
                        for kw in node.keywords:
                            if kw.arg == "include_test":
                                assert isinstance(kw.value, ast.Constant) and kw.value.value is False, (
                                    f"Forbidden include_test in {fn_name} ({py_path})"
                                )
                            if kw.arg == "split" and isinstance(kw.value, ast.Constant):
                                assert kw.value.value != "test", f"Forbidden split='test' in {fn_name} ({py_path})"
                        for arg in node.args:
                            if isinstance(arg, ast.Constant):
                                assert arg.value != "test", f"Forbidden positional 'test' in {fn_name} ({py_path})"

        tuning_log = _read_json(_TUNING_LOG_JSON)
        final_cfg = _read_json(_FINAL_CFG_JSON)
        assert tuning_log["selection_split"] == "val"
        assert tuning_log["test_split_touched"] is False
        assert final_cfg["selection_split"] == "val"
        assert final_cfg["test_split_touched"] is False

    def test_frozen_final_config_matches_tuning_winner(self) -> None:
        """
        Verify `configs/stage5_final_config.json` faithfully freezes Phase 5.1 validation winners.

        Use: Prevents undocumented edits between `stage5_tuning_log.json` and `configs/stage5_final_config.json`.
        How it works: Re-runs `_select_fl_winner` on `part_a_fl_tuning.trials`, verifies `fedavg_tuned`
                      matches exact hyperparameters & guardrail status, and checks Part B MLP/classical winners.
        Concepts: Contract immutability between Phase 5.1 and Phase 5.2.
        Places used: pytest Stage 5 validation lock suite.
        Output: Before: tuning log and config JSON. After: exact winner parity asserted.
        """
        tuning_log = _read_json(_TUNING_LOG_JSON)
        final_cfg = _read_json(_FINAL_CFG_JSON)
        winner = final_cfg["fedavg_tuned"]
        trials = tuning_log["part_a_fl_tuning"]["trials"]
        sel_res = _select_fl_winner(trials)
        sel_hp = sel_res["hyperparameters"]

        assert winner["trial_name"] == sel_res["trial_name"]
        assert winner["weighting_mode"] == sel_hp["weighting_mode"]
        assert winner["source_boost_factor"] == pytest.approx(sel_hp["source_boost_factor"])
        assert winner["fedprox_mu"] == pytest.approx(sel_hp["fedprox_mu"])
        assert winner["lr"] == pytest.approx(sel_hp["lr"])
        assert winner["local_epochs"] == sel_hp["local_epochs"]
        assert winner["max_pos_weight"] == pytest.approx(sel_hp["max_pos_weight"])
        assert winner["selection_gate_mode"] == sel_res["selection_gate_mode"]
        assert winner["forgetting_banks_vs_r4"] == []

        matched = [t for t in trials if t["trial_name"] == winner["trial_name"]]
        assert len(matched) == 1
        assert matched[0]["guardrail"]["strict_per_bank_pass"] is True
        assert matched[0]["guardrail"]["mean_fpr_pass"] is True
        assert final_cfg["seeds"] == [42, 43, 44]

        mlp_trials = tuning_log["part_b_mlp_reference_tuning"]["trials"]
        mlp_winner = max(mlp_trials, key=lambda t: float(t["val_selection_score"]))
        assert final_cfg["mlp_reference"]["trial_name"] == mlp_winner["trial_name"]
        assert (
            final_cfg["mlp_reference"]["trial_name"]
            == tuning_log["part_b_mlp_reference_tuning"]["selected"]["trial_name"]
        )

        cl_trials = tuning_log["part_b_classical_baselines_check"]["trials"]
        cl_selected = tuning_log["part_b_classical_baselines_check"]["selected"]
        for fam in ("xgboost", "logistic_regression"):
            fam_ok = [t for t in cl_trials if t["family"] == fam and t["fpr_guardrail_pass"]]
            best_fam = max(fam_ok, key=lambda t: float(t["val_metrics"]["average_precision"]))
            assert final_cfg["baselines"][fam]["trial_name"] == best_fam["trial_name"]
            assert final_cfg["baselines"][fam]["trial_name"] == cl_selected[fam]["trial_name"]
        rf_trial = next(t for t in cl_trials if t["family"] == "random_forest")
        assert final_cfg["baselines"]["random_forest"]["trial_name"] == rf_trial["trial_name"]

    def test_fedprox_kernel_and_round_weights_helpers(self) -> None:
        """
        Verify `_train_dataset_epochs_prox` and `_compute_round_weights` behave deterministically.

        Use: Unit-tests the shared Stage 5 training & weighting primitives imported by `run_stage5_evaluation.py`.
        How it works: Trains two seeded `FedShieldMLP` instances with `fedprox_mu=0.05` on synthetic
                      tensors, verifies finite updates, parity across seeds, empty-dataset error, and
                      checks `"sample"`, `"equal"`, and `"source_boost"` weights normalize to `1.0`.
        Concepts: FedProx proximal optimization & CKKS-compatible normalized scalar client weights.
        Places used: pytest Stage 5 validation lock suite.
        Output: Before: synthetic dataset & round metadata. After: exact weights and finite tensors.
        """
        rng = np.random.default_rng(42)
        x = rng.normal(0.0, 1.0, size=(64, 33)).astype(np.float32)
        y = np.array([1.0] * 8 + [0.0] * 56, dtype=np.float32)
        ds = BankTransactionDataset(x, y)

        torch.manual_seed(7)
        m1 = FedShieldMLP(input_dim=33, hidden_dims=(64, 32), dropout=0.15)
        init_vec = m1.get_parameters_vector().copy()
        m2 = FedShieldMLP(input_dim=33, hidden_dims=(64, 32), dropout=0.15)
        m2.set_parameters_vector(init_vec)

        _train_dataset_epochs_prox(m1, ds, pos_weight=7.0, epochs=2, lr=1e-3, weight_decay=1e-4, batch_size=32, seed=42, fedprox_mu=0.05)
        _train_dataset_epochs_prox(m2, ds, pos_weight=7.0, epochs=2, lr=1e-3, weight_decay=1e-4, batch_size=32, seed=42, fedprox_mu=0.05)
        v1 = m1.get_parameters_vector()
        assert np.all(np.isfinite(v1))
        assert not np.allclose(v1, init_vec)
        assert np.allclose(v1, m2.get_parameters_vector(), atol=1e-7)

        r4_meta = {"banks": {"Axis": {"emerging_ato_rows": 0}}}
        r8_meta = {"banks": {"Axis": {"emerging_ato_rows": 41}}}
        counts = [100, 300, 200, 100, 300]
        w_sample = _compute_round_weights("sample", 1.0, r8_meta, counts)
        w_equal = _compute_round_weights("equal", 1.0, r8_meta, counts)
        w_boost_pre = _compute_round_weights("source_boost", 4.0, r4_meta, counts)
        w_boost_post = _compute_round_weights("source_boost", 4.0, r8_meta, counts)

        assert sum(w_sample) == pytest.approx(1.0)
        assert w_sample[0] == pytest.approx(0.10)
        assert w_equal == pytest.approx([0.2] * 5)
        assert w_boost_pre == pytest.approx([0.2] * 5)
        assert w_boost_post[0] == pytest.approx(0.5)
        assert sum(w_boost_post) == pytest.approx(1.0)

        # Multi-source configurable banks (e.g., SBI and HDFC in ALL_BANKS=['Axis','HDFC','ICICI','Kotak','SBI'])
        multi_r5 = {
            "banks": {
                "Axis": {"role": "recipient_bank", "emerging_target_rows": 0},
                "HDFC": {"role": "source_bank", "emerging_target_rows": 12},
                "ICICI": {"role": "recipient_bank", "emerging_target_rows": 0},
                "Kotak": {"role": "recipient_bank", "emerging_target_rows": 0},
                "SBI": {"role": "source_bank", "emerging_target_rows": 0},
            }
        }
        w_multi_partial = _compute_round_weights("source_boost", 4.0, multi_r5, counts)
        assert sum(w_multi_partial) == pytest.approx(1.0)
        assert w_multi_partial[1] == pytest.approx(4.0 / 8.0)  # Only HDFC confirmed so far
        assert w_multi_partial[4] == pytest.approx(1.0 / 8.0)

        multi_r8 = {
            "banks": {
                **multi_r5["banks"],
                "SBI": {"role": "source_bank", "emerging_target_rows": 18},
            }
        }
        w_multi_both = _compute_round_weights("source_boost", 4.0, multi_r8, counts)
        assert sum(w_multi_both) == pytest.approx(1.0)
        assert w_multi_both[1] == pytest.approx(4.0 / 11.0)
        assert w_multi_both[4] == pytest.approx(4.0 / 11.0)
        assert w_multi_both[0] == pytest.approx(1.0 / 11.0)
        assert fl_helpers.resolve_repo_path("configs/stage5_final_config.json") == os.path.normpath(_FINAL_CFG_JSON)
        assert fl_helpers.rel_repo_path(_FINAL_CFG_JSON) == "configs/stage5_final_config.json"
        assert len(fl_helpers.sha256_file(_FINAL_CFG_JSON)) == 64
        assert fl_helpers.run_federated_rounds is fl_helpers.run_fedprox_fl_rounds

    def test_fl_composite_score_and_winner_selection_guardrails(self) -> None:
        """
        Verify `_compute_fl_composite_score` and `_select_fl_winner` enforce guardrail tiers cleanly.

        Use: Unit-tests Stage 5 FL candidate scoring and strict vs mean vs unconstrained fallback gates.
        How it works: Evaluates `_compute_fl_composite_score` on exact decimals, then feeds synthetic
                      trial pools to `_select_fl_winner` testing strict guardrail priority, mean-only
                      fallback, and unconstrained fallback.
        Concepts: Pre-registered multi-objective validation selection & forgetting guardrail enforcement.
        Places used: pytest Stage 5 validation lock suite.
        Output: Before: synthetic trial entries. After: exact composite score and tier selections.
        """
        r8_entry = {
            "mean_recipient_emerging_recall": 0.20,
            "worst_recipient_emerging_recall": 0.10,
            "mean_recipient_known_macro_recall": 0.40,
            "mean_recipient_ap": 0.30,
        }
        expected = 0.45 * 0.20 + 0.25 * 0.10 + 0.15 * 0.40 + 0.15 * 0.30
        assert _compute_fl_composite_score(r8_entry) == pytest.approx(expected, abs=1e-12)

        def _make_trial(name: str, score: float, strict: bool, mean_ok: bool) -> dict[str, Any]:
            """
            Construct a minimal synthetic FL trial dictionary for `_select_fl_winner` tests.

            Use: Eliminates repeated mock trial dictionary boilerplate inside guardrail tests.
            How it works: Packs `trial_name`, `val_composite_score`, `guardrail`, and `r8_metrics`.
            Concepts: Compact test fixture factory.
            Places used: `test_fl_composite_score_and_winner_selection_guardrails()`.
            Output: Before: trial parameters. After: `_select_fl_winner`-compatible trial dict.
            """
            return {
                "trial_name": name,
                "val_composite_score": score,
                "hyperparameters": {"weighting_mode": "equal"},
                "adaptation_delay": {"total_adaptation_delay_rounds": 1},
                "guardrail": {
                    "strict_per_bank_pass": strict,
                    "mean_guardrail_pass": mean_ok,
                    "forgetting_banks_vs_r4": [] if strict else ["ICICI"],
                },
                "r8_metrics": {
                    "mean_recipient_emerging_recall": score,
                    "mean_recipient_ap": score,
                },
            }

        strict_winner = _select_fl_winner([
            _make_trial("high_unrestricted", 0.90, strict=False, mean_ok=True),
            _make_trial("strict_ok", 0.40, strict=True, mean_ok=True),
            _make_trial("strict_best", 0.55, strict=True, mean_ok=True),
        ])
        assert strict_winner["trial_name"] == "strict_best"
        assert strict_winner["selection_gate_mode"] == "strict_per_bank_and_fpr_pass"

        mean_winner = _select_fl_winner([
            _make_trial("fail_both", 0.95, strict=False, mean_ok=False),
            _make_trial("mean_best", 0.60, strict=False, mean_ok=True),
        ])
        assert mean_winner["trial_name"] == "mean_best"
        assert mean_winner["selection_gate_mode"] == "mean_safe_fallback_with_per_bank_forgetting_flagged"

        fallback_winner = _select_fl_winner([
            _make_trial("low_fail", 0.20, strict=False, mean_ok=False),
            _make_trial("high_fail", 0.50, strict=False, mean_ok=False),
        ])
        assert fallback_winner["trial_name"] == "high_fail"
        assert fallback_winner["selection_gate_mode"] == "unconstrained_fallback_guardrail_failed"


class TestPhase52HeldOutTestIntegrity:
    """
    Verify held-out `Test_Jun` evaluation matrix, frozen thresholds, privacy flags, and CKKS hook.

    Use: Audits `evaluation/results/stage5_test_results.json` against Plan §5.2–5.3 criteria.
    What this class contains: Split/sample integrity checks, frozen threshold parity & confusion checks
                              across all arms/banks, PR curves, round traces, and honest CKKS status.
    Technologies used and why: Standard Python JSON + pytest approximate numeric checks.
    Key design and overall design: Reads saved `stage5_test_results.json` directly so QA completes rapidly.
    """

    def test_test_results_metadata_privacy_tags_and_ckks_hook(self) -> None:
        """
        Verify `stage5_test_results.json` has exact `Test_Jun` metadata, privacy labels, and honest CKKS hook.

        Use: Ensures centralized models are clearly flagged `NON-PRIVATE POOLED REFERENCE` and no
             `flwr`/`tenseal` numbers were fabricated before Person 2 runs CKKS.
        How it works: Inspects top-level metadata, all 8 rows of `multi_seed_comparison`, `pr_curves`,
                      `round_traces`, and `ckks_integration`.
        Concepts: Transparent reporting & privacy boundary discipline.
        Places used: pytest Stage 5 held-out test audit suite.
        Output: Before: `stage5_test_results.json`. After: all schema & privacy assertions passed.
        """
        tr = _read_json(_TEST_RESULTS_JSON)
        split_manifest = _read_json(_SPLIT_MANIFEST_JSON)
        test_summary = split_manifest["centralized_summary"]["test"]
        assert tr["evaluation_split"] == "test"
        assert tr["test_split_name"] == "Test_Jun"
        assert tr["threshold_calibration_split"] == "val"
        assert tr["n_test_samples"] == int(test_summary["rows"])
        assert tr["n_test_positives"] == int(test_summary["fraud"])
        assert tr["seeds"] == [42, 43, 44]
        assert tr["max_fpr"] == pytest.approx(0.02)

        rows = tr["multi_seed_comparison"]
        assert len(rows) == 8
        row_by_name = {r["arm_name"]: r for r in rows}
        for pooled_name in ("logistic_regression", "random_forest", "xgboost", "centralized_source_confirmed_ref", "centralized_pooled_ref"):
            assert "NON-PRIVATE POOLED REFERENCE" in row_by_name[pooled_name]["privacy_scope"]

        for neural_name in ("local_only_before", "fedavg_baseline", "fedavg_tuned", "centralized_source_confirmed_ref", "centralized_pooled_ref"):
            assert row_by_name[neural_name]["n_seeds"] == 3

        assert len(tr["pr_curves"]) == 8
        for series in tr["pr_curves"].values():
            assert len(series["precision"]) == len(series["recall"]) >= 2
            assert all(0.0 <= float(p) <= 1.0 for p in series["precision"])
            assert all(0.0 <= float(r) <= 1.0 for r in series["recall"])

        assert [r["round_id"] for r in tr["round_traces"]["fedavg_baseline"]] == [f"R{i}" for i in range(1, 9)]
        assert [r["round_id"] for r in tr["round_traces"]["fedavg_tuned"]] == [f"R{i}" for i in range(1, 9)]
        assert tr["ckks_integration"]["status"] == "PENDING_PERSON2_CKKS"

    def test_frozen_val_threshold_and_confusion_conservation_across_arms(self) -> None:
        """
        Verify every classical, local, FL, and centralized `Test_Jun` scope uses its frozen `Val_May` threshold.

        Use: Proves thresholds were never re-tuned on `Test_Jun` and confusion matrices sum to exact
             per-bank and pooled sample counts (`19,954` pooled, `290` test fraud).
        How it works: Loops over `classical_baselines` (centralized + 5 local banks) and `per_seed['42']`
                      arms calling `_assert_scope_threshold_and_confusion`.
        Concepts: Out-of-sample frozen threshold transfer & confusion arithmetic conservation.
        Places used: pytest Stage 5 held-out test audit suite.
        Output: Before: `stage5_test_results.json`. After: zero threshold/confusion violations.
        """
        tr = _read_json(_TEST_RESULTS_JSON)
        cb = tr["classical_baselines"]
        for mname, entry in cb["centralized"].items():
            _assert_scope_threshold_and_confusion(entry["test_metrics"], f"cent_{mname}")
            for b in ALL_BANKS:
                _assert_scope_threshold_and_confusion(entry["by_bank"][b], f"cent_{mname}_{b}")

        for bank, models_map in cb["local_banks"].items():
            for mname, entry in models_map.items():
                _assert_scope_threshold_and_confusion(entry["test_metrics"], f"local_{bank}_{mname}")

        arms_42 = tr["per_seed"]["42"]["arms"]
        _assert_scope_threshold_and_confusion(arms_42["source_local_only_after"]["metrics"], "seed42_source_local_after")
        for pooled_arm in ("local_only_before", "centralized_source_confirmed_ref", "centralized_pooled_ref"):
            _assert_scope_threshold_and_confusion(arms_42[pooled_arm]["pooled_test"], f"seed42_{pooled_arm}_pooled")
            for b in ALL_BANKS:
                _assert_scope_threshold_and_confusion(arms_42[pooled_arm]["by_bank"][b], f"seed42_{pooled_arm}_{b}")

        for fl_arm in ("fedavg_baseline", "fedavg_tuned"):
            r8_entry = arms_42[fl_arm]["round_trace"][-1]
            _assert_scope_threshold_and_confusion(r8_entry["pooled_test"], f"seed42_{fl_arm}_r8_pooled")
            for b in ALL_BANKS:
                _assert_scope_threshold_and_confusion(r8_entry["by_bank"][b], f"seed42_{fl_arm}_r8_{b}")

    def test_ckks_json_validation_and_multi_seed_aggregation(self, tmp_path: Any) -> None:
        """
        Verify `--ckks-json` upfront schema checks, `"threshold"` alias, `"per_seed"` std, and `pr_curve` validation.

        Use: Guards `run_stage5_evaluation.py` against silent skipping of malformed CKKS JSONs or
             fabricated `std = 0.0` on summary-only multi-seed payloads.
        How it works: Tests empty/missing paths, rejects invalid JSON shapes/missing banks/bad PR curves
                      with `ValueError`, verifies `"threshold"` alias in `_extract_arm_scalar_row`, checks
                      true multi-seed `std > 0` from `"per_seed"` dict/list, and confirms summary-only
                      `n_seeds=3` marks `std_unavailable_from_summary` without breaking `_print_eval_summary`.
        Concepts: Strict external CKKS contract enforcement and honest multi-seed uncertainty reporting.
        Places used: pytest Stage 5 CKKS ingestion suite.
        Output: Before: real `stage5_test_results.json` & synthetic CKKS JSONs in `tmp_path`. After: verified.
        """
        cfg = _read_json(_FINAL_CFG_JSON)
        tr = _read_json(_TEST_RESULTS_JSON)

        hook_none, payload_none = _build_ckks_hook(cfg, None)
        hook_empty_str, payload_empty_str = _build_ckks_hook(cfg, "   ")
        assert hook_none["status"] == "PENDING_PERSON2_CKKS" and payload_none is None
        assert hook_empty_str["status"] == "PENDING_PERSON2_CKKS" and payload_empty_str is None

        base_r8 = json.loads(json.dumps(tr["per_seed"]["42"]["arms"]["fedavg_tuned"]["r8_summary"]))

        def _write_ckks_case(fname: str, obj: Any) -> str:
            """
            Write a temporary JSON payload inside `tmp_path` and return its file path.

            Use: Keeps negative and positive `--ckks-json` test fixtures concise and isolated.
            How it works: Serializes `obj` with UTF-8 JSON encoding into `tmp_path / fname`.
            Concepts: Temporary filesystem fixture serialization.
            Places used: `test_ckks_json_validation_and_multi_seed_aggregation()`.
            Output: Before: filename & JSON-serializable object. After: path string on disk.
            """
            p = tmp_path / fname
            p.write_text(json.dumps(obj), encoding="utf-8")
            return str(p)

        malformed_cases: list[tuple[str, Any]] = [
            ("list.json", [1, 2, 3]),
            ("empty.json", {}),
            ("missing_by_bank.json", {"pooled_test": base_r8["pooled_test"]}),
            ("missing_pooled.json", {"by_bank": base_r8["by_bank"]}),
            (
                "missing_one_bank.json",
                {
                    "pooled_test": base_r8["pooled_test"],
                    "by_bank": {b: base_r8["by_bank"][b] for b in ALL_BANKS[:-1]},
                },
            ),
            (
                "bad_bank_inner.json",
                {
                    "pooled_test": base_r8["pooled_test"],
                    "by_bank": {**base_r8["by_bank"], "Axis": {"overall": {"average_precision": 0.2, "fpr": 0.01}}},
                },
            ),
            (
                "bad_pr_len.json",
                {
                    "pooled_test": base_r8["pooled_test"],
                    "by_bank": base_r8["by_bank"],
                    "pr_curve": {"precision": [1.0, 0.5], "recall": [0.0]},
                },
            ),
            (
                "bad_pr_range.json",
                {
                    "pooled_test": base_r8["pooled_test"],
                    "by_bank": base_r8["by_bank"],
                    "pr_curve": {"precision": [1.5, 0.5], "recall": [0.0, 1.0]},
                },
            ),
            ("empty_per_seed.json", {"per_seed": {}}),
        ]
        for fname, bad_obj in malformed_cases:
            with pytest.raises(ValueError):
                _build_ckks_hook(cfg, _write_ckks_case(fname, bad_obj))

        # Single-seed valid payload using `"threshold"` instead of `"val_threshold"` + valid pr_curve
        pooled_thr_alias = dict(base_r8["pooled_test"])
        pooled_thr_alias["threshold"] = pooled_thr_alias.pop("val_threshold")
        single_valid = {
            "arm_name": "ckks_fedavg_after",
            "n_seeds": 1,
            "pooled_test": pooled_thr_alias,
            "by_bank": base_r8["by_bank"],
            "pr_curve": {"precision": [1.0, 0.2, 0.02], "recall": [0.0, 0.5, 1.0], "ap": 0.21},
        }
        hook_ok, loaded_single = _build_ckks_hook(cfg, _write_ckks_case("single_valid.json", single_valid))
        assert hook_ok["status"] == "INTEGRATED_PERSON2_CKKS"
        assert hook_ok["n_seeds"] == 1
        assert loaded_single is not None
        row_alias = _extract_arm_scalar_row("ckks_fedavg_after", hook_ok["privacy_scope"], pooled_thr_alias, base_r8["by_bank"])
        assert row_alias["val_threshold_pooled"] == pytest.approx(round(float(pooled_thr_alias["threshold"]), 6))
        pr_san = _validate_pr_curve_payload(loaded_single["pr_curve"])
        assert len(pr_san["precision"]) == len(pr_san["recall"]) == 3

        # Multi-seed `per_seed` dict yields true non-zero std
        seed_a = json.loads(json.dumps(base_r8))
        seed_b = json.loads(json.dumps(base_r8))
        seed_b["pooled_test"]["overall"]["average_precision"] += 0.04
        seed_b["by_bank"]["HDFC"]["emerging"]["recall_at_op"] += 0.08
        per_seed_payload = {
            "arm_name": "ckks_fedavg_after",
            "per_seed": {"42": seed_a, "43": seed_b},
        }
        hook_ms, loaded_ms = _build_ckks_hook(cfg, _write_ckks_case("multi_per_seed.json", per_seed_payload))
        assert hook_ms["n_seeds"] == 2 and hook_ms["std_status"] == "computed_from_per_seed"
        multi_rows, _ = _build_multi_seed_comparison(tr["classical_baselines"], tr["per_seed"], [42, 43, 44], loaded_ms)
        ckks_row = next(r for r in multi_rows if r["arm_name"] == "ckks_fedavg_after")
        assert ckks_row["n_seeds"] == 2
        assert ckks_row["std_status"] == "computed_from_per_seed"
        assert ckks_row["overall_ap"]["std"] == pytest.approx(0.02, abs=1e-5)

        # Summary-only n_seeds > 1 flags std_unavailable_from_summary instead of silently hardcoding 0.0
        summary_multi = {
            "arm_name": "ckks_fedavg_after",
            "n_seeds": 3,
            "pooled_test": base_r8["pooled_test"],
            "by_bank": base_r8["by_bank"],
        }
        hook_sum, loaded_sum = _build_ckks_hook(cfg, _write_ckks_case("summary_multi.json", summary_multi))
        assert hook_sum["std_status"] == "std_unavailable_from_summary"
        sum_rows, _ = _build_multi_seed_comparison(tr["classical_baselines"], tr["per_seed"], [42, 43, 44], loaded_sum)
        ckks_sum_row = next(r for r in sum_rows if r["arm_name"] == "ckks_fedavg_after")
        assert ckks_sum_row["std_status"] == "std_unavailable_from_summary"
        assert ckks_sum_row["overall_ap"]["std"] is None
        assert ckks_sum_row["overall_ap"]["note"] == "std_unavailable_from_summary"

        ab = _read_json(_ABLATIONS_JSON)
        tr_copy = dict(tr)
        tr_copy["multi_seed_comparison"] = sum_rows
        _print_eval_summary(tr_copy, ab, {"model_comparison": str(tmp_path / "dummy.svg")})

    def test_bfv_json_integration_preserves_legacy_ckks_hook(self, tmp_path: Any) -> None:
        """
        Verify Stage 5 `--bfv-json` / `_build_he_hook` integration labels BFV cleanly without overwriting CKKS.

        Use: Ensures Person 2's BFV `Test_Jun` outputs integrate under `he_integration` and
             `bfv_fedavg_after` while keeping historical `ckks_integration` hooks backward-compatible.
        How it works: Tests pending state without JSON (`active_scheme == "BFV"`, legacy CKKS preserved)
                      and loads a temporary BFV `per_seed` JSON payload through `_build_he_hook` and
                      `_build_multi_seed_comparison`, verifying `INTEGRATED_PERSON2_BFV` and badge labels.
        Concepts: Multi-scheme BFV/CKKS reporting compatibility.
        Places used: pytest Stage 5 HE compatibility suite.
        Output: Before: Stage 5 config + temp BFV JSON. After: BFV comparison row and badges pass.
        """
        cfg = _read_json(_FINAL_CFG_JSON)
        tr = _read_json(_TEST_RESULTS_JSON)
        he_pending, legacy_ckks, pl_none = _build_he_hook(cfg)
        assert pl_none is None
        assert he_pending["active_scheme"] == "BFV"
        assert he_pending["status"] == "PENDING_PERSON2_BFV"
        assert legacy_ckks["status"] == "PENDING_PERSON2_CKKS"

        base_r8 = tr["per_seed"]["42"]["arms"]["fedavg_tuned"]["r8_summary"]
        bfv_path = tmp_path / "bfv_results.json"
        bfv_payload = {
            "n_seeds": 1,
            "pooled_test": base_r8["pooled_test"],
            "by_bank": base_r8["by_bank"],
        }
        bfv_path.write_text(json.dumps(bfv_payload), encoding="utf-8")
        he_ok, ckks_pres, norm_pl = _build_he_hook(cfg, bfv_json=str(bfv_path))
        assert he_ok["active_scheme"] == "BFV"
        assert he_ok["status"] == "INTEGRATED_PERSON2_BFV"
        assert he_ok["canonical_arm_key"] == "bfv_fedavg_after"
        assert he_ok["historical_ckks_findings_preserved"] is True
        assert ckks_pres["status"] == "PENDING_PERSON2_CKKS"
        assert norm_pl is not None and norm_pl["he_scheme"] == "BFV"

        rows, _ = _build_multi_seed_comparison(tr["classical_baselines"], tr["per_seed"], [42, 43, 44], norm_pl)
        bfv_row = next(r for r in rows if r["arm_name"] == "bfv_fedavg_after")
        assert bfv_row["privacy_scope"] == "FEDERATED BFV ENCRYPTED (POST-RELEASE)"
        tr_bfv = dict(tr)
        tr_bfv["he_integration"] = he_ok
        tr_bfv["multi_seed_comparison"] = rows
        _print_eval_summary(tr_bfv, _read_json(_ABLATIONS_JSON), {"model_comparison": str(tmp_path / "dummy.svg")})


class TestPhase54AblationsErrorsAndPlots:
    """
    Verify Phase 5.4 feature ablations, error accounting, dominance checks, and SVG charts.

    Use: Confirms all 7 feature ablations ran, FP/FN error counts conserve exact test confusion counts,
         all 5 SVG figures parse cleanly, and `generate_stage5_plots` handles fallback cases safely.
    What this class contains: Ablation/error JSON audit test, live SVG XML parse test, and tmp_path
                              rendering test.
    Technologies used and why: Standard XML ElementTree + `generate_stage5_plots`.
    Key design and overall design: Isolates fallback rendering checks in `tmp_path` so `docs/plots/`
                                   remains untouched.
    """

    def test_ablations_and_error_conservation(self) -> None:
        """
        Verify 7-group ablations, sensitivity check, error partitions, and dominant-bank audit.

        Use: Guarantees error analysis figures (`fn_by_pattern` and `fp_by_hard_negative_flag`) reconcile
             exactly with `fedavg_tuned` bank confusion matrices.
        How it works: Checks `7` ablation groups (`velocity_burst_windows` included), verifies sums
                      of `fn_by_pattern` (`218`) and `fp_by_hard_negative_flag` (`232`) equal exact
                      bank sums in `by_bank`, and inspects `dominant_bank_check`.
        Concepts: Additive error partition conservation & sensitivity auditing.
        Places used: pytest Stage 5 ablation & error suite.
        Output: Before: `stage5_ablations_error_analysis.json`. After: exact conservation verified.
        """
        ab = _read_json(_ABLATIONS_JSON)
        split_manifest = _read_json(_SPLIT_MANIFEST_JSON)
        test_rows = int(split_manifest["centralized_summary"]["test"]["rows"])
        test_pos = int(split_manifest["centralized_summary"]["test"]["fraud"])
        kotak_test_rows = int(split_manifest["bank_summary"]["Kotak"]["test"]["rows"])

        assert ab["evaluation_split"] == "test"
        assert ab["threshold_calibration_split"] == "val"
        assert len(ab["feature_ablation"]) == 7
        assert len(ab["fedavg_tuned_masking_sensitivity"]["groups"]) == 7
        assert sum(g["n_features"] for g in ab["feature_ablation"]) == 33

        ea = ab["error_analysis"]
        primary_err = ea["models"][ea["primary_model"]]
        total_fp_bank = sum(int(ea["by_bank"][b]["fp"]) for b in ALL_BANKS)
        total_fn_bank = sum(int(ea["by_bank"][b]["fn"]) for b in ALL_BANKS)
        assert sum(int(v["fn"]) for v in ea["fn_by_pattern"].values()) == total_fn_bank == int(primary_err["total_fn"])
        assert sum(int(v) for v in ea["fp_by_hard_negative_flag"].values()) == total_fp_bank == int(primary_err["total_fp"])

        expected_err_models = {
            "fedavg_tuned",
            "fedavg_baseline",
            "xgboost_centralized",
            "centralized_source_confirmed_ref",
        }
        assert expected_err_models.issubset(set(ea["models"].keys()))
        for mname, mdata in ea["models"].items():
            for col in ("tp", "fp", "fn", "tn"):
                assert sum(int(mdata["by_bank"][b][col]) for b in ALL_BANKS) == int(mdata[f"total_{col}"]), mname
            m_tot = int(mdata["total_tp"]) + int(mdata["total_fp"]) + int(mdata["total_fn"]) + int(mdata["total_tn"])
            assert m_tot == test_rows, mname
            assert int(mdata["total_tp"]) + int(mdata["total_fn"]) == test_pos, mname
            assert sum(int(v["fn"]) for v in mdata["fn_by_pattern"].values()) == int(mdata["total_fn"]), mname
            assert sum(int(v) for v in mdata["fp_by_hard_negative_flag"].values()) == int(mdata["total_fp"]), mname

            pb = mdata["pooled_threshold_breakdown"]
            pb_tot = int(pb["total_tp"]) + int(pb["total_fp"]) + int(pb["total_fn"]) + int(pb["total_tn"])
            assert pb_tot == test_rows, mname
            assert int(pb["total_tp"]) + int(pb["total_fn"]) == test_pos, mname
            assert sum(int(v["fn"]) for v in pb["fn_by_pattern"].values()) == int(pb["total_fn"]), mname
            assert sum(int(v) for v in pb["fp_by_hard_negative_flag"].values()) == int(pb["total_fp"]), mname

        dom = ea["dominant_bank_check"]
        assert "all_5_banks_macro" in dom and "excluding_kotak_4_banks_macro" in dom
        assert dom["kotak_profile"]["n_samples"] == kotak_test_rows

    def test_live_svgs_valid_xml_and_tmp_fallback_rendering(self, tmp_path: Any) -> None:
        """
        Verify all 5 generated SVG files in `docs/plots/` parse cleanly and fixed plots render accurately.

        Use: Guards publication charts against malformed XML/unescaped characters, empty-input crashes,
             legend/label truncation, unclear annotations, or miscolored FP hard-negative bars.
        How it works: Parses every `docs/plots/stage5_*.svg` via `ET.fromstring`, invokes
                      `generate_stage5_plots({}, {}, plots_dir=...)` and real JSON subset into `tmp_path`,
                      and verifies `stage5_pr_curves.svg`, `stage5_round_adaptation.svg`, and
                      `stage5_ablation_and_errors.svg` labels, subtitle `(seed=42)`, `"R4 Reference"`,
                      and amber vs blue FP bar fills.
        Concepts: Vector SVG XML validity & semantic chart quality verification.
        Places used: pytest Stage 5 plotting & artifacts suite.
        Output: Before: live SVGs, empty/real/synthetic inputs. After: valid XML and fixed visuals verified.
        """
        for fname in _EXPECTED_SVG_FILES:
            fpath = os.path.join(_PLOTS_DIR, fname)
            assert os.path.isfile(fpath), f"Missing plot: {fpath}"
            raw = open(fpath, "r", encoding="utf-8").read()
            root = ET.fromstring(raw)
            assert root.tag.endswith("svg")
            assert len(raw) > 1000

        empty_dir = os.path.join(str(tmp_path), "empty")
        res_empty = generate_stage5_plots({}, {}, plots_dir=empty_dir)
        assert len(res_empty) == 5
        for p in res_empty.values():
            assert ET.fromstring(open(p, "r", encoding="utf-8").read()).tag.endswith("svg")

        tr = _read_json(_TEST_RESULTS_JSON)
        ab = _read_json(_ABLATIONS_JSON)
        real_dir = os.path.join(str(tmp_path), "real_copy")
        res_real = generate_stage5_plots(tr, ab, plots_dir=real_dir)
        for key, p in res_real.items():
            assert os.path.isfile(p), key
            assert ET.fromstring(open(p, "r", encoding="utf-8").read()).tag.endswith("svg")

        pr_svg = open(res_real["pr_curves"], "r", encoding="utf-8").read()
        assert "seed=42" in pr_svg
        assert "centralized_source_confirmed_ref" in pr_svg
        assert "centralized_source_confi<" not in pr_svg

        round_svg = open(res_real["round_adaptation"], "r", encoding="utf-8").read()
        assert "R4 Reference (fedavg_tuned:" in round_svg

        err_svg = open(res_real["ablation_and_errors"], "r", encoding="utf-8").read()
        assert "new_benef + zscore&gt;=2" in err_svg
        assert "both_zscore_ge2_and_new_b<" not in err_svg

        # Verify amber (#fbbf24) for hard-negatives vs blue (#38bdf8) for non-hard-negative FP rows
        synth_ab = {
            "feature_ablation": ab["feature_ablation"],
            "error_analysis": {
                "fn_by_pattern": {"abnormal_spending": {"fn": 4}},
                "fp_by_hard_negative_flag": {
                    "new_beneficiary_only": 20,
                    "both_zscore_ge2_and_new_benef": 12,
                    "other_genuine": 7,
                },
            },
        }
        synth_dir = os.path.join(str(tmp_path), "synth_fp")
        res_synth = generate_stage5_plots({}, synth_ab, plots_dir=synth_dir)
        synth_root = ET.fromstring(open(res_synth["ablation_and_errors"], "r", encoding="utf-8").read())
        rects = [el for el in synth_root.iter() if el.tag.endswith("rect")]
        amber_bars = [r for r in rects if r.attrib.get("fill") == "#fbbf24" and r.attrib.get("height") == "15"]
        blue_bars = [r for r in rects if r.attrib.get("fill") == "#38bdf8" and r.attrib.get("height") == "15"]
        assert len(amber_bars) == 2
        assert len(blue_bars) == 1

    def test_stage5_ast_docstrings_and_zero_unused_imports(self) -> None:
        """
        Verify 4-part module/class docstrings, 5-part function docstrings, and zero unused imports across Stage 5.

        Use: Enforces global FedShield docstring and hygiene standards across all Stage 5 files.
        How it works: Parses ASTs of `fl_helpers.py`, `run_stage5_tuning.py`, `run_stage5_evaluation.py`,
                      `stage5_plots.py`, and `test_stage5_evaluation.py`, checking required sections on
                      modules, classes, and every function/method/nested helper plus unused imports.
        Concepts: Automated static AST code-quality & docstring verification.
        Places used: pytest Stage 5 QA suite.
        Output: Before: Stage 5 source & test files. After: 100% docstring and import cleanliness verified.
        """
        mod_secs = ("What this file does:", "Overall design:", "Elements", "Final output")
        cls_secs = ("Use:", "What this class contains:", "Technologies used and why:", "Key design and overall design:")
        fn_secs = ("Use:", "How it works:", "Concepts:", "Places used:", "Output:")

        for py_path in (_FL_HELPERS_PY, _TUNING_PY, _EVAL_PY, _PLOTS_PY, _TEST_STAGE5_PY):
            src = open(py_path, "r", encoding="utf-8").read()
            tree = ast.parse(src)
            mod_doc = ast.get_docstring(tree) or ""
            for sec in mod_secs:
                assert sec in mod_doc, f"Missing '{sec}' in module docstring of {py_path}"

            imports: list[tuple[int, str]] = []
            used_names: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.append((node.lineno, alias.asname or alias.name.split(".")[0]))
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        imports.append((node.lineno, alias.asname or alias.name))
                elif isinstance(node, ast.Name):
                    used_names.add(node.id)
                elif isinstance(node, ast.ClassDef):
                    cdoc = ast.get_docstring(node) or ""
                    for sec in cls_secs:
                        assert sec in cdoc, f"Missing '{sec}' in class {node.name} docstring of {py_path}"
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fdoc = ast.get_docstring(node) or ""
                    for sec in fn_secs:
                        assert sec in fdoc, f"Missing '{sec}' in function {node.name} docstring of {py_path}"

            unused = [(ln, nm) for ln, nm in imports if nm not in used_names]
            assert not unused, f"Unused imports in {py_path}: {unused}"
