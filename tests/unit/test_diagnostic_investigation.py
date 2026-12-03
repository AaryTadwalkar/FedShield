"""
test_diagnostic_investigation.py — Unit and leakage-guard tests for diagnostic investigation.

What this file does:
    Tests `src/fraud_ml/experiments/investigate_known_pattern_limits.py` primitives and artifacts:
      1. Strict pre-test quarantine (`include_test=True` and `Test_Jun` timestamp rejection).
      2. Exact 33-feature `v1` parity between `compute_candidate_features` and `engineer_features`.
      3. Causal future-mutation invariance across base and candidate Group 1/2/2c columns.
      4. Depositor-credit `inflow_df` pass-through mule retention signal accuracy and buffer-free
         `ResFedShieldMLP` contract checks.
      5. Live `diagnostic_known_pattern_analysis.json` and `DIAGNOSTIC_KNOWN_PATTERN_PERFORMANCE.md`
         schema and zero-test-leakage validation.

Overall design:
    Runs fast deterministic NumPy/Pandas/PyTorch checks in seconds without re-running the full
    experiment sweep inside pytest.

Elements:
    TestDiagnosticCandidateFeaturesAndGuards.

Final output:
    pytest verification confirming causality, parity, buffer-free MLP, and output report validity.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from src.fraud_ml.experiments.investigate_known_pattern_limits import (
    GROUP1_COLUMNS,
    GROUP2_INFLOW_COLUMNS,
    GROUP2_RAIL_FANIN_COLUMNS,
    ResFedShieldMLP,
    compute_candidate_features,
    load_dataset_v1_pretest,
)
from src.fraud_ml.features.feature_engineering import FEATURE_COLUMNS, engineer_features

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_V1_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v1")
_DIAG_JSON = os.path.join(_ROOT, "evaluation", "results", "diagnostic_known_pattern_analysis.json")
_DIAG_MD = os.path.join(_ROOT, "docs", "DIAGNOSTIC_KNOWN_PATTERN_PERFORMANCE.md")


class TestDiagnosticCandidateFeaturesAndGuards:
    """
    Verify causality, feature parity, anti-leakage locks, and diagnostic artifact schema.

    Use:
        Guards `investigate_known_pattern_limits.py` against test leakage, non-causal lookahead,
        or broken `v1` contract invariance.
    What this class contains:
        Unit tests covering `PermissionError` pre-test locks, `compute_candidate_features` causal
        invariance, mule inflow ratio logic, `ResFedShieldMLP`, and saved diagnostic report audit.
    Technologies used and why:
        pytest, pandas, numpy, PyTorch, and JSON schema assertions.
    Key design and overall design:
        Clean decoupled synthetic inputs paired with lightweight read-only checks on generated docs.
    """

    def test_pretest_quarantine_blocks_include_test_and_june_rows(self) -> None:
        """
        Verify `load_dataset_v1_pretest` and `compute_candidate_features` block `Test_Jun` access.

        Use: Guarantees Person 2 diagnostic investigation strictly respects `include_test=False`.
        How it works: Asserts `PermissionError` on `include_test=True` for both helpers and when
                      passing a `2026-06-05` DataFrame row to `compute_candidate_features`.
        Concepts: Hard pre-test quarantine boundary against accidental diagnostic test leakage.
        Places used: pytest diagnostic suite.
        Output: Before: pretest loaders & June timestamp DF. After: verified `PermissionError`s.
        """
        with pytest.raises(PermissionError, match="include_test=True"):
            load_dataset_v1_pretest(_V1_DIR, include_test=True)
        df_jun = pd.DataFrame([{
            "transaction_id": "TXN_J_1",
            "timestamp": "2026-06-05 12:00:00",
            "bank_id": "Axis",
            "sender_account_id": "A_1",
            "receiver_account_id": "B_1",
            "amount": 1000.0,
            "currency": "INR",
            "transaction_type": "UPI",
            "merchant_category": "p2p_transfer",
        }])
        with pytest.raises(PermissionError, match="include_test=True"):
            compute_candidate_features(df_jun.head(0), include_test=True)
        with pytest.raises(PermissionError, match="Test_Jun"):
            compute_candidate_features(df_jun, include_test=False)

    def test_candidate_features_parity_causality_and_mule_inflow(self) -> None:
        """
        Verify exact base-33 parity, causal future invariance, and pass-through mule inflow signals.

        Use: Proves extended sandbox features match `engineer_features` on all 33 `v1` columns,
             never leak future events, and accurately quantify depositor-credit mule retention.
        How it works: Builds a victim->mule->downstream sequence (separated by 120s and 85% retention),
                      passes pooled `inflow_df`, checks exact base-33 equality, verifies mutating a
                      future row leaves earlier rows bit-identical, and checks `outflow_to_last_inflow_ratio`.
        Concepts: Causal streaming feature validation and cross-bank depositor credit observability.
        Places used: pytest diagnostic suite.
        Output: Before: synthetic ledger DataFrame. After: parity, invariance, and ratio checks pass.
        """
        df = pd.DataFrame([
            ("T0", "2026-04-01 10:00:00", "SBI", "VICTIM_1", "MULE_A", 10000.0, "INR", "UPI", "p2p_transfer"),
            ("T1", "2026-04-01 10:02:00", "HDFC", "MULE_A", "MULE_B", 8500.0, "INR", "UPI", "p2p_transfer"),
            ("T2", "2026-04-01 10:04:00", "ICICI", "MULE_B", "CONSOL", 7225.0, "INR", "UPI", "p2p_transfer"),
            ("T3", "2026-04-01 10:15:00", "HDFC", "MULE_A", "OTHER", 1200.0, "INR", "UPI", "p2p_transfer"),
        ], columns=[
            "transaction_id", "timestamp", "bank_id", "sender_account_id", "receiver_account_id",
            "amount", "currency", "transaction_type", "merchant_category",
        ])
        out_hdfc = compute_candidate_features(df[df["bank_id"] == "HDFC"].reset_index(drop=True), inflow_df=df)
        base_hdfc = engineer_features(df[df["bank_id"] == "HDFC"].reset_index(drop=True))
        assert list(out_hdfc.columns) == (
            list(FEATURE_COLUMNS) + list(GROUP1_COLUMNS) + list(GROUP2_INFLOW_COLUMNS) + list(GROUP2_RAIL_FANIN_COLUMNS)
        )
        np.testing.assert_allclose(out_hdfc[FEATURE_COLUMNS].to_numpy(), base_hdfc.to_numpy(), atol=1e-12)
        assert float(out_hdfc.iloc[0]["sender_recent_inflow_count_10m"]) == pytest.approx(1.0)
        assert float(out_hdfc.iloc[0]["outflow_to_last_inflow_ratio"]) == pytest.approx(0.85, abs=1e-6)

        df_full = compute_candidate_features(df)
        df_mut = df.copy()
        df_mut.loc[3, "amount"] = 999999.0
        df_mut_out = compute_candidate_features(df_mut)
        np.testing.assert_allclose(df_full.iloc[:3].to_numpy(), df_mut_out.iloc[:3].to_numpy(), atol=1e-12)

    def test_resmlp_buffer_free_contract_and_diagnostic_artifacts(self) -> None:
        """
        Verify `ResFedShieldMLP` has zero buffers and validate diagnostic JSON/Markdown outputs.

        Use: Ensures experimental capacity models preserve CKKS-safe bufferless state and checks
             live `Val_May` diagnostic JSON & Markdown reports after script execution.
        How it works: Instantiates `ResFedShieldMLP(33, 128)`, asserts empty `buffers()` and valid
                      probability output, then validates `_DIAG_JSON` and `_DIAG_MD` contracts.
        Concepts: Buffer-free neural architecture & leakage-free diagnostic artifact verification.
        Places used: pytest diagnostic suite.
        Output: Before: model & saved diagnostic artifacts. After: shape, buffer, and JSON checks pass.
        """
        model = ResFedShieldMLP(input_dim=33, hidden_dim=128, dropout=0.15)
        assert list(model.buffers()) == []
        assert model.count_parameters() > 0
        x = torch.randn(4, 33, dtype=torch.float32)
        probs = model.predict_proba(x)
        assert probs.shape == (4, 1)
        assert torch.all((probs >= 0.0) & (probs <= 1.0))

        payload = json.loads(open(_DIAG_JSON, "r", encoding="utf-8").read())
        assert payload["test_split_touched"] is False
        assert payload["include_test"] is False
        assert payload["evaluation_phase"] == "Val_May"
        assert "verdict" in payload and "primary_bottleneck" in payload["verdict"]
        assert os.path.isfile(_DIAG_MD) and os.path.getsize(_DIAG_MD) > 500
