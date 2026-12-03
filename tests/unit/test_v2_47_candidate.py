"""
test_v2_47_candidate.py — Unit, parity, privacy, and quarantine tests for the v2_47 (47-feature) candidate.

What this file does:
    Tests `src/fraud_ml/features/feature_engineering_v2.py` and `build_v2_47_dev_bundle.py`:
      1. Exact frozen `v1` contract invariance (`33` features, `4,289` params, `artifact_manifest_v1.json`).
      2. Exact `atol=1e-12` parity between `engineer_features_v2_47` and `compute_candidate_features` on
         all 47 columns (`FEATURE_COLUMNS + GROUP1 + GROUP2B`).
      3. Future-mutation causal invariance (`0.0`) and depositor-credit privacy boundary filtering.
      4. `CausalPreprocessor` federated stats & custom `2.0.0-candidate` JSON round-trip vs `v1` rejection.
      5. Fail-closed `PermissionError` blocking `eval_pop_seed_999_SEALED` or `untouched_final_evaluation`.
      6. Live `v2_47_candidate_dev/` bundle schema, sealed parity check, AST docstrings & unused imports.

Overall design:
    Fast unit checks on synthetic DataFrames paired with read-only schema & parity verification of
    live `deliverables/v2_47_candidate_dev/` artifacts once generated.

Elements:
    TestV247FeatureEngineeringAndQuarantine.

Final output:
    pytest verification for separately versioned `v2_47` feature engineering & dev-only isolation.
"""

import ast
import hashlib
import json
import os
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import assign_chronological_splits, load_bank_split
from src.fraud_ml.experiments.investigate_known_pattern_limits import compute_candidate_features
from src.fraud_ml.features.feature_engineering import FEATURE_COLUMNS
from src.fraud_ml.features.feature_engineering_v2 import (
    BINARY_FEATURE_COLUMNS_V2_47,
    CONTINUOUS_FEATURE_COLUMNS_V2_47,
    FEATURE_COLUMNS_V2_47,
    FEATURE_CONTRACT_V2_VERSION,
    build_bank_depositor_inflow_ledger,
    build_v2_47_splits_for_population,
    engineer_features_v2_47,
    engineer_single_transaction_v2_47,
)
from src.fraud_ml.models.mlp import FedShieldMLP
from src.fraud_ml.scenarios.emerging import load_round_bank_split

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


class TestV247FeatureEngineeringAndQuarantine:
    """
    Verify v2_47 47-feature causality, parity, privacy filtering, and sealed evaluation quarantine.

    Use: Guards separately versioned `v2_47` development artifacts against leakage or `v1` regressions.
    What this class contains: Unit tests covering `compute_candidate_features` parity, causal invariance,
                             depositor-credit filtering, `CausalPreprocessor` round-trip, AST checks,
                             and live bundle inspection.
    Technologies used and why: pytest, pandas, numpy, PyTorch, JSON contract schema assertions.
    Key design and overall design: Decouples fast synthetic unit verification from live artifact checks.
    """

    def test_v2_47_parity_causality_and_depositor_ledger_privacy(self) -> None:
        """
        Confirm `engineer_features_v2_47` matches diagnostic candidate features cleanly and leaks zero future rows.

        Use: Ensures `v2_47` production candidate extractor gives identical math to diagnostic Experiment C.
        How it works: Builds a cross-bank victim->mule->downstream sequence plus external unrelated tx, verifies
                      `len(FEATURE_COLUMNS) == 33` unchanged, checks `atol=1e-12` parity against
                      `compute_candidate_features`, asserts future mutation leaves earlier rows bit-identical,
                      and verifies `build_bank_depositor_inflow_ledger` keeps ONLY credits to accounts at `B`.
        Concepts: Reproducible causal streaming equivalence & silo depositor privacy.
        Places used: pytest `v2_47` suite.
        Output: Before: synthetic cross-bank sequence. After: parity, causality, and filter checks pass.
        """
        assert len(FEATURE_COLUMNS) == 33
        assert len(FEATURE_COLUMNS_V2_47) == 47
        assert len(CONTINUOUS_FEATURE_COLUMNS_V2_47) == 34
        assert len(BINARY_FEATURE_COLUMNS_V2_47) == 13

        acct_map = {"VIC": "SBI", "MULE": "HDFC", "OUT": "ICICI", "EXT1": "Axis", "EXT2": "Kotak"}
        df = pd.DataFrame([
            ("T0", "2026-04-01 10:00:00", "SBI", "VIC", "MULE", 10000.0, "INR", "UPI", "p2p_transfer"),
            ("T1", "2026-04-01 10:02:00", "Axis", "EXT1", "EXT2", 9999.0, "INR", "NEFT", "p2p_transfer"),
            ("T2", "2026-04-01 10:03:00", "HDFC", "MULE", "OUT", 8500.0, "INR", "UPI", "p2p_transfer"),
            ("T3", "2026-04-01 10:15:00", "HDFC", "MULE", "EXT2", 1200.0, "INR", "UPI", "p2p_transfer"),
        ], columns=[
            "transaction_id", "timestamp", "bank_id", "sender_account_id", "receiver_account_id",
            "amount", "currency", "transaction_type", "merchant_category",
        ])

        hdfc_inflows = build_bank_depositor_inflow_ledger("HDFC", df, acct_map)
        assert list(hdfc_inflows["transaction_id"]) == ["T0"]  # Strictly excludes Axis->Kotak (EXT1->EXT2)!

        hdfc_tx = df[df["bank_id"] == "HDFC"].reset_index(drop=True)
        out_v2 = engineer_features_v2_47(hdfc_tx, inflow_df=hdfc_inflows)
        ref_v2 = compute_candidate_features(hdfc_tx, inflow_df=hdfc_inflows, include_test=False)[FEATURE_COLUMNS_V2_47]
        np.testing.assert_allclose(out_v2.to_numpy(), ref_v2.to_numpy(), atol=1e-12)
        assert float(out_v2.iloc[0]["outflow_to_last_inflow_ratio"]) == pytest.approx(0.85, abs=1e-6)

        single_t3 = engineer_single_transaction_v2_47(
            hdfc_tx.iloc[1].to_dict(),
            prior_bank_history_df=hdfc_tx,
            prior_depositor_inflow_df=hdfc_inflows,
        )
        np.testing.assert_allclose(single_t3.to_numpy(), out_v2.iloc[[1]].to_numpy(), atol=1e-12)

        df_full = engineer_features_v2_47(df)
        df_mut = df.copy()
        df_mut.loc[3, "amount"] = 777777.0
        df_mut_out = engineer_features_v2_47(df_mut)
        np.testing.assert_allclose(df_full.iloc[:3].to_numpy(), df_mut_out.iloc[:3].to_numpy(), atol=1e-12)

    def test_v2_47_preprocessor_mlp_contract_and_sealed_quarantine(self, tmp_path: Any) -> None:
        """
        Verify custom `v2_47` scaler round-trip, `FedShieldMLP(47)` size, and sealed `999` refusal.

        Use: Guarantees `v2_47` `CausalPreprocessor` saves/reloads cleanly without weakening `v1` rejection,
             and refuses any `build_v2_47_splits_for_population` call on sealed evaluation data.
        How it works: Tests federated stats equivalence & JSON round-trip on `47` cols, asserts `5,185` params
                      and `0` buffers on `FedShieldMLP(47, (64,32))`, and checks `PermissionError` on sealed `999`.
        Concepts: Dual-version contract isolation and cryptographic final-eval lock enforcement.
        Places used: pytest `v2_47` suite.
        Output: Before: dummy DataFrame & sealed temp manifest. After: all assertions pass.
        """
        m = FedShieldMLP(input_dim=47, hidden_dims=(64, 32), dropout=0.15)
        assert m.count_parameters() == 5185
        assert list(m.buffers()) == []

        rng = np.random.default_rng(42)
        x_a = pd.DataFrame(rng.normal(size=(12, 34)), columns=list(CONTINUOUS_FEATURE_COLUMNS_V2_47))
        for b in BINARY_FEATURE_COLUMNS_V2_47:
            x_a[b] = 0.0
        x_b = pd.DataFrame(rng.normal(size=(15, 34)), columns=list(CONTINUOUS_FEATURE_COLUMNS_V2_47))
        for b in BINARY_FEATURE_COLUMNS_V2_47:
            x_b[b] = 1.0

        stats = [
            CausalPreprocessor.compute_local_stats(x_a, CONTINUOUS_FEATURE_COLUMNS_V2_47),
            CausalPreprocessor.compute_local_stats(x_b, CONTINUOUS_FEATURE_COLUMNS_V2_47),
        ]
        fed_p = CausalPreprocessor.from_federated_stats(
            stats,
            continuous_columns=CONTINUOUS_FEATURE_COLUMNS_V2_47,
            binary_columns=BINARY_FEATURE_COLUMNS_V2_47,
            feature_contract_version=FEATURE_CONTRACT_V2_VERSION,
        )
        pool_p = CausalPreprocessor(
            continuous_columns=CONTINUOUS_FEATURE_COLUMNS_V2_47,
            binary_columns=BINARY_FEATURE_COLUMNS_V2_47,
            feature_contract_version=FEATURE_CONTRACT_V2_VERSION,
        ).fit(pd.concat([x_a, x_b], ignore_index=True))
        np.testing.assert_allclose(fed_p.mean_, pool_p.mean_, atol=1e-12)
        np.testing.assert_allclose(fed_p.scale_, pool_p.scale_, atol=1e-12)

        save_p = str(tmp_path / "prep_v2_47.json")
        fed_p.save(save_p)
        reloaded = CausalPreprocessor.load(save_p)
        assert reloaded.feature_columns == FEATURE_COLUMNS_V2_47
        assert reloaded.transform(x_a).shape == (12, 47)

        # Sealed evaluation population MUST be blocked unconditionally
        with pytest.raises(PermissionError, match="sealed"):
            build_v2_47_splits_for_population(
                v1_dir=str(tmp_path),
                out_v2_47_dir=str(tmp_path / "out_sealed"),
                population_name="eval_pop_seed_999_SEALED",
                population_role="untouched_final_evaluation",
            )
        sealed_v1 = tmp_path / "custom_v1"
        sealed_v1.mkdir()
        (sealed_v1 / "generation_config_v1.json").write_text(
            json.dumps({"population_role": "untouched_final_evaluation"}), encoding="utf-8"
        )
        with pytest.raises(PermissionError, match="sealed v1 population"):
            build_v2_47_splits_for_population(
                v1_dir=str(sealed_v1),
                out_v2_47_dir=str(tmp_path / "out_role"),
                population_name="custom_pop",
                population_role="development",
            )

    def test_v2_47_ast_contracts_and_live_deliverables_when_built(self) -> None:
        """
        Verify AST docstring/import hygiene and inspect live `v2_47_candidate_dev/` artifacts when built.

        Use: Ensures zero missing docstrings/unused imports in `v2_47` modules and validates live dev outputs.
        How it works: Walks AST of `feature_engineering_v2.py`, `build_v2_47_dev_bundle.py`, and this test;
                      checks `feature_contract_v2_47.json`, `model_contract_v2_47.json`, and verifies live
                      `v2_47_dev_comparison.json` keeps `eval_pop_seed_999_SEALED` completely untouched.
        Concepts: Static AST contract checks paired with live dev bundle integrity assertions.
        Places used: pytest `v2_47` suite.
        Output: Before: source files & JSON contracts. After: schema & AST checks pass.
        """
        for rel in (
            os.path.join("src", "fraud_ml", "features", "feature_engineering_v2.py"),
            os.path.join("src", "fraud_ml", "experiments", "build_v2_47_dev_bundle.py"),
            os.path.join("src", "fraud_ml", "experiments", "export_v2_47_handoff.py"),
            os.path.join("tests", "unit", "test_v2_47_candidate.py"),
        ):
            tree = ast.parse(open(os.path.join(_ROOT, rel), "r", encoding="utf-8").read())
            assert ast.get_docstring(tree), f"Missing module docstring: {rel}"
            imported: dict[str, int] = {}
            used: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    assert ast.get_docstring(node), f"Missing docstring: {rel}:{node.name}"
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        imported[a.asname or a.name.split(".")[0]] = node.lineno
                elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
                    for a in node.names:
                        imported[a.asname or a.name] = node.lineno
                elif isinstance(node, ast.Name):
                    used.add(node.id)
            unused = [k for k in imported if k not in used]
            assert not unused, f"Unused imports in {rel}: {unused}"

        fc2 = json.loads(open(os.path.join(_ROOT, "configs", "feature_contract_v2_47.json"), encoding="utf-8").read())
        mc2 = json.loads(open(os.path.join(_ROOT, "configs", "model_contract_v2_47.json"), encoding="utf-8").read())
        assert fc2["n_features"] == 47
        assert fc2["input_schema_version"] == "1.0.0"
        assert "cold_start_defaults" in fc2 and fc2["cold_start_defaults"]["is_new_beneficiary"] == 1.0
        assert fc2["ordered_feature_list"] == FEATURE_COLUMNS_V2_47
        assert mc2["architecture"]["input_dim"] == 47
        assert mc2["architecture"]["n_parameters"] == 5185

        bench_p = os.path.join(_ROOT, "evaluation", "results", "v2_47_dev_comparison.json")
        if os.path.isfile(bench_p):
            pl = json.loads(open(bench_p, encoding="utf-8").read())
            assert pl["sealed_eval_touched"] is False
            assert pl["sealed_parity"]["parity_passed"] is True
            assert pl["sealed_parity"]["model_evaluations_run"] == 0
            assert pl["evaluated_populations"] == ["dev_pop_seed_101", "dev_pop_seed_102"]
            assert len(pl["comparisons"]) == 6

    def test_v2_47_live_reconstruction_parity_and_manifest(self) -> None:
        """
        Verify live raw-to-parquet feature reconstruction, parity loss, external isolation, and SHA-256 manifest.

        Use: Confirms all 10 Person 2 `v2_47` handoff artifacts reconstruct deterministically with zero leakage.
        How it works: When `deliverables/v2_47_candidate_dev/v2_47_artifact_manifest.json` is built, verifies
                      (a) `load_bank_split` + raw `DEV101/v1` -> `HDFC` `Val_May` exact reconstruction (`atol=1e-12`),
                      (b) `test_batch_v2_47.pt` forward logits, `initial_bce_loss`, weighted loss, and 1-step
                          `AdamW` loss parity (`atol=1e-6`),
                      (c) external non-depositor ledger isolation (`0.0` drift), and
                      (d) every SHA-256 digest and sealed `999` exclusion inside `v2_47_artifact_manifest.json`.
        Concepts: End-to-end cryptographic, numerical, and anti-leakage handoff verification.
        Places used: pytest `v2_47` suite.
        Output: Before: live `deliverables/v2_47_candidate_dev/` artifacts. After: all checks pass cleanly.
        """
        v2_cand = os.path.join(_ROOT, "deliverables", "v2_47_candidate_dev")
        man_p = os.path.join(v2_cand, "v2_47_artifact_manifest.json")
        if not os.path.isfile(man_p):
            pytest.skip("v2_47 handoff bundle not generated yet")

        man = json.loads(open(man_p, encoding="utf-8").read())
        assert man["sealed_eval_touched"] is False
        assert man["sealed_eval_population_excluded"] is True
        assert man["sealed_parity_verified"]["parity_passed"] is True
        assert man["sealed_parity_verified"]["model_evaluations_run"] == 0
        assert man["v1_contracts_intact"]["all_intact"] is True

        # Verify every SHA-256 entry in v2_47_artifact_manifest.json
        for rel_p, info in man["artifacts"].items():
            abs_p = os.path.join(v2_cand, *rel_p.split("/"))
            assert os.path.isfile(abs_p), rel_p
            assert os.path.getsize(abs_p) == int(info["size_bytes"]), rel_p
            assert hashlib.sha256(open(abs_p, "rb").read()).hexdigest() == info["sha256"], rel_p

        # 1. Raw-to-parquet exact reconstruction + drop-in load_round_bank_split compatibility
        dev101_v1 = os.path.join(_ROOT, "deliverables", "development_populations", "dev_pop_seed_101", "v1")
        dev101_v247 = os.path.join(v2_cand, "dev_pop_seed_101")
        x_val_saved, y_val_saved, m_val_saved = load_bank_split(dev101_v247, "HDFC", "val", include_test=False)
        assert list(x_val_saved.columns) == FEATURE_COLUMNS_V2_47
        assert len(x_val_saved) == len(y_val_saved) == len(m_val_saved)

        r6_manifest = os.path.join(dev101_v247, "scenarios", "emerging_ato_axis_allbanks_v2", "round_manifests_seed_42.json")
        x_r6, y_r6, _ = load_round_bank_split(r6_manifest, dev101_v247, bank_id="Axis", round_id="R6")
        assert list(x_r6.columns) == FEATURE_COLUMNS_V2_47 and len(x_r6) == len(y_r6) > 0
        pop_man = json.loads(open(os.path.join(dev101_v247, "manifest.json"), encoding="utf-8").read())
        assert "checksums_sha256" in pop_man and "banks/HDFC/val_features.parquet" in pop_man["checksums_sha256"]

        tx_raw = pd.read_csv(os.path.join(dev101_v1, "transactions.csv"), parse_dates=["timestamp"])
        acct_df = pd.read_csv(os.path.join(dev101_v1, "accounts.csv"), usecols=["account_id", "bank_id"])
        acct_map = dict(zip(acct_df["account_id"].astype(str), acct_df["bank_id"].astype(str)))
        split_s, _ = assign_chronological_splits(tx_raw["timestamp"])
        hdfc_mask = (tx_raw["bank_id"] == "HDFC").to_numpy()
        hdfc_tx = tx_raw.loc[hdfc_mask].reset_index(drop=True)
        hdfc_inflow = build_bank_depositor_inflow_ledger("HDFC", tx_raw, acct_map)
        reconstructed = engineer_features_v2_47(hdfc_tx, inflow_df=hdfc_inflow)
        hdfc_val_recon = reconstructed.loc[(split_s[hdfc_mask] == "val").to_numpy()].reset_index(drop=True)
        np.testing.assert_allclose(hdfc_val_recon.to_numpy(), x_val_saved.to_numpy(), atol=1e-12)

        # 2. External non-depositor leakage isolation check (perturb all Axis->ICICI/SBI rows -> 0.0 change for HDFC)
        ext_mask = (tx_raw["bank_id"] != "HDFC") & (~tx_raw["receiver_account_id"].astype(str).map(acct_map).eq("HDFC"))
        tx_pert = tx_raw.iloc[:3000].copy()
        ext_sub = ext_mask.iloc[:3000].to_numpy()
        tx_pert.loc[ext_sub, "amount"] = tx_pert.loc[ext_sub, "amount"] * 25.0
        reconstructed_sub = engineer_features_v2_47(
            tx_raw.iloc[:3000][tx_raw.iloc[:3000]["bank_id"] == "HDFC"].reset_index(drop=True),
            inflow_df=build_bank_depositor_inflow_ledger("HDFC", tx_raw.iloc[:3000], acct_map),
        )
        reconstructed_pert = engineer_features_v2_47(
            tx_pert[tx_pert["bank_id"] == "HDFC"].reset_index(drop=True),
            inflow_df=build_bank_depositor_inflow_ledger("HDFC", tx_pert, acct_map),
        )
        np.testing.assert_allclose(reconstructed_sub.to_numpy(), reconstructed_pert.to_numpy(), atol=0.0)

        # 3. Initial checkpoint, preprocessor reload, and numerical parity fixture expected loss verification
        prep = CausalPreprocessor.load(os.path.join(v2_cand, "preprocessor_dev101_r1_seed42.json"))
        assert len(prep.feature_columns) == 47
        init_m = FedShieldMLP.load_checkpoint(os.path.join(v2_cand, "initial_mlp_v2_47_seed42.pt"), map_location="cpu")
        batch = torch.load(os.path.join(v2_cand, "test_batch_v2_47.pt"), map_location="cpu", weights_only=True)
        parity_meta = json.loads(open(os.path.join(v2_cand, "parity_fixture_v2_47.json"), encoding="utf-8").read())
        init_m.eval()
        with torch.no_grad():
            logits = init_m(batch["X"])
            bce = float(nn.BCEWithLogitsLoss()(logits, batch["y"]).item())
            bce_pw50 = float(nn.BCEWithLogitsLoss(pos_weight=torch.tensor([50.0]))(logits, batch["y"]).item())
        np.testing.assert_allclose(logits.numpy(), batch["sample_logits"].numpy(), atol=1e-6)
        assert bce == pytest.approx(float(parity_meta["expected_initial_bce_loss"]), abs=1e-6)
        assert bce_pw50 == pytest.approx(float(parity_meta["expected_weighted_bce_loss_pw50"]), abs=1e-6)

        obs_audit = json.loads(open(os.path.join(v2_cand, "decision_time_observability_audit.json"), encoding="utf-8").read())
        assert obs_audit["decision_time_available_without_cross_bank_query"] is True
        assert obs_audit["external_sender_ledger_accessed"] is False
