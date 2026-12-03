"""
test_build_research_suite.py — Unit and quarantine tests for research suite builder & deliverables packager.

What this file does:
    Tests `src/fraud_ml/experiments/build_research_suite.py` invariants:
      1. Live frozen `v1` baseline integrity (`verify_v1_contracts_untouched`) against `artifact_manifest_v1.json`.
      2. Fail-closed `PermissionError` blocking any benchmark/eval on `eval_pop_seed_999_SEALED` or
         `untouched_final_evaluation` roles.
      3. Cryptographic SHA-256 sealing & tamper detection (`seal_evaluation_population`,
         `verify_sealed_lock_parity`).
      4. Cross-population `account_id`, `transaction_id`, and `campaign_id` overlap detection.
      5. Live generated research suite artifacts (`DELIVERABLES_MANIFEST.json`, `sealed_evaluation_lock.json`,
         `research_validation_benchmark.json`, `RESEARCH_VALIDATION_UPGRADE_REPORT.md`) once built, plus
         AST docstring & unused-import cleanliness.

Overall design:
    Fast unit checks on synthetic fixtures combined with read-only schema/parity assertions on live deliverables.

Elements:
    TestResearchSuiteQuarantineAndIntegrity.

Final output:
    pytest verification for Stage 6+ research validation packaging & quarantine rules.
"""

import ast
import json
import os
from typing import Any

import pandas as pd
import pytest

from src.fraud_ml.experiments.build_research_suite import (
    _assert_not_sealed_population,
    audit_cross_population_independence,
    seal_evaluation_population,
    verify_sealed_lock_parity,
    verify_v1_contracts_untouched,
)

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_DELIVERABLES = os.path.join(_ROOT, "deliverables")
_BENCHMARK_JSON = os.path.join(_ROOT, "evaluation", "results", "research_validation_benchmark.json")
_UPGRADE_MD = os.path.join(_ROOT, "docs", "RESEARCH_VALIDATION_UPGRADE_REPORT.md")


def _write_min_v1_dir(v1_dir: str, tag: str, seed: int) -> None:
    """
    Create a minimal valid `v1` folder fixture for cross-population overlap testing.

    Use: Supplies lightweight `accounts.csv`, `evaluation_metadata.csv`, `manifest.json`, and
         `generation_config_v1.json` fixtures inside `tmp_path`.
    How it works: Writes 2 accounts, 2 transactions (1 known/fraud with campaign ID, 1 genuine),
                  and minimal Contract J manifest metadata.
    Concepts: Minimal schema-aligned temporary test fixtures.
    Places used: TestResearchSuiteQuarantineAndIntegrity.
    Output: Before: target dir path, tag, seed. After: populated temporary `v1` folder.
    """
    os.makedirs(v1_dir, exist_ok=True)
    pd.DataFrame([
        {"account_id": f"{tag}_SBI_000001", "bank_id": "SBI", "customer_segment": "retail_salaried"},
        {"account_id": f"{tag}_HDFC_000002", "bank_id": "HDFC", "customer_segment": "retail_salaried"},
    ]).to_csv(os.path.join(v1_dir, "accounts.csv"), index=False)
    pd.DataFrame([
        {
            "transaction_id": f"TXN_{tag}_001",
            "label": 1,
            "fraud_type": "rapid_burst",
            "campaign_id": f"CAMP_{tag}_01",
        },
        {
            "transaction_id": f"TXN_{tag}_002",
            "label": 0,
            "fraud_type": "",
            "campaign_id": "",
        },
    ]).to_csv(os.path.join(v1_dir, "evaluation_metadata.csv"), index=False)
    with open(os.path.join(v1_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"verification": {"contract_j": {"overall_overlap": 0.96, "passed": True}}}, f)
    with open(os.path.join(v1_dir, "generation_config_v1.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "population_tag": tag, "population_role": "development"}, f)


class TestResearchSuiteQuarantineAndIntegrity:
    """
    Verify frozen `v1` baseline integrity, sealed evaluation quarantine, overlap auditing, and bundle validity.

    Use: Guards all six research validation improvements and the `deliverables/` packaging pipeline.
    What this class contains: Unit tests for `verify_v1_contracts_untouched`, quarantine assertions,
                             SHA-256 lock parity/tamper checks, overlap rejection, AST hygiene, and live suite verification.
    Technologies used and why: pytest, pandas, AST static inspection, JSON checksum assertions.
    Key design and overall design: Decouples fast synthetic tamper tests from live artifact parity checks.
    """

    def test_v1_baseline_intact_and_sealed_quarantine_blocks_eval(self, tmp_path: Any) -> None:
        """
        Confirm canonical `v1` contracts remain intact and sealed evaluation cannot be benchmarked.

        Use: Enforces Person 2's non-breaking `v1` CKKS baseline guarantee and sealed test quarantine.
        How it works: Calls `verify_v1_contracts_untouched(_ROOT)`, verifies `all_intact`, and tests
                      `PermissionError` on both sealed naming and `untouched_final_evaluation` manifest role.
        Concepts: Fail-closed contract preservation and final evaluation lockout.
        Places used: pytest research suite validation.
        Output: Before: live repo + temporary manifest dir. After: integrity and `PermissionError` checks pass.
        """
        v1_res = verify_v1_contracts_untouched(_ROOT)
        assert v1_res["all_intact"] is True
        assert v1_res["n_frozen_checked"] >= 10

        with pytest.raises(PermissionError, match="sealed"):
            _assert_not_sealed_population("eval_pop_seed_999_SEALED", str(tmp_path))

        dev_v2 = tmp_path / "dev_101" / "v2"
        dev_v2.mkdir(parents=True)
        (dev_v2 / "manifest.json").write_text(json.dumps({"population_role": "development"}), encoding="utf-8")
        _assert_not_sealed_population("dev_pop_seed_101", str(dev_v2))

        role_sealed = tmp_path / "custom_pop" / "v2"
        role_sealed.mkdir(parents=True)
        (role_sealed / "manifest.json").write_text(
            json.dumps({"population_role": "untouched_final_evaluation"}), encoding="utf-8"
        )
        with pytest.raises(PermissionError, match="untouched_final_evaluation"):
            _assert_not_sealed_population("custom_pop", str(role_sealed))

    def test_sealed_lock_parity_and_tamper_detection(self, tmp_path: Any) -> None:
        """
        Verify SHA-256 sealing records exact digests and detects any post-seal file modification.

        Use: Ensures `sealed_evaluation_lock.json` reliably certifies untouched final-test parity.
        How it works: Seals a temporary folder, verifies parity passes, mutates one file byte, and
                      asserts `verify_sealed_lock_parity` raises `RuntimeError`.
        Concepts: Cryptographic post-seal immutability check.
        Places used: pytest research suite validation.
        Output: Before: temporary sealed folder. After: parity pass followed by tamper `RuntimeError`.
        """
        sealed_dir = tmp_path / "eval_pop_seed_999_SEALED"
        (sealed_dir / "v2").mkdir(parents=True)
        target_f = sealed_dir / "v2" / "sample.json"
        target_f.write_text('{"ok": true}', encoding="utf-8")

        lock_path = sealed_dir / "sealed_evaluation_lock.json"
        seal_evaluation_population(str(sealed_dir), str(lock_path), {"seed": 999})
        parity = verify_sealed_lock_parity(str(sealed_dir), str(lock_path))
        assert parity["parity_passed"] is True
        assert parity["untouched_by_tuning"] is True
        assert parity["model_evaluations_run"] == 0

        target_f.write_text('{"ok": false}', encoding="utf-8")
        with pytest.raises(RuntimeError, match="checksum drift"):
            verify_sealed_lock_parity(str(sealed_dir), str(lock_path))

    def test_cross_population_independence_detects_leakage(self, tmp_path: Any) -> None:
        """
        Verify `audit_cross_population_independence` accepts disjoint pops and rejects overlapping IDs.

        Use: Guarantees `DEV101`, `DEV102`, `EVAL999`, and `dataset_v1` share zero IDs or campaigns.
        How it works: Tests two distinct prefixed synthetic `v1` folders pass, then injects an
                      overlapping `campaign_id` in a third folder and checks `RuntimeError`.
        Concepts: Zero-overlap identity verification.
        Places used: pytest research suite validation.
        Output: Before: minimal `v1` dirs. After: disjoint audit passes & leakage raises `RuntimeError`.
        """
        d1 = tmp_path / "p1"
        d2 = tmp_path / "p2"
        d3 = tmp_path / "p3"
        _write_min_v1_dir(str(d1), "DEV101", 101)
        _write_min_v1_dir(str(d2), "DEV102", 102)
        audit = audit_cross_population_independence({"dev1": str(d1), "dev2": str(d2)})
        assert audit["zero_overlap_verified"] is True
        assert audit["pairwise_overlaps"][0]["account_overlap"] == 0

        _write_min_v1_dir(str(d3), "DEV103", 103)
        meta_p3 = pd.read_csv(d3 / "evaluation_metadata.csv")
        meta_p3.loc[0, "campaign_id"] = "CAMP_DEV101_01"
        meta_p3.to_csv(d3 / "evaluation_metadata.csv", index=False)
        with pytest.raises(RuntimeError, match="Population leakage detected"):
            audit_cross_population_independence({"dev1": str(d1), "dev3": str(d3)})

    def test_ast_docstrings_and_zero_unused_imports_and_live_deliverables(self) -> None:
        """
        Verify AST docstring/import hygiene on builder modules and validate live `deliverables/` bundle.

        Use: Enforces zero missing AST docstrings/unused imports and validates final generated bundle
             contracts, zero overlap, sealed parity, and zero sealed evaluation calls.
        How it works: Inspects `build_research_suite.py` and this test file via `ast`, then checks live
                      `DELIVERABLES_MANIFEST.json`, `sealed_evaluation_lock.json`, benchmark JSON, and docs.
        Concepts: Static AST contract checks paired with live artifact verification.
        Places used: pytest research suite validation.
        Output: Before: source files & `deliverables/` artifacts. After: all assertions pass.
        """
        for rel in (
            os.path.join("src", "fraud_ml", "experiments", "build_research_suite.py"),
            os.path.join("tests", "unit", "test_build_research_suite.py"),
        ):
            src = open(os.path.join(_ROOT, rel), "r", encoding="utf-8").read()
            tree = ast.parse(src)
            assert ast.get_docstring(tree), f"Missing module docstring in {rel}"
            imported: dict[str, int] = {}
            used: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    assert ast.get_docstring(node), f"Missing docstring for {node.name} in {rel}"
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

        manifest_p = os.path.join(_DELIVERABLES, "DELIVERABLES_MANIFEST.json")
        if os.path.isfile(manifest_p):
            dm = json.loads(open(manifest_p, "r", encoding="utf-8").read())
            assert dm["v1_contracts_intact"]["all_intact"] is True
            assert dm["cross_population_independence"]["zero_overlap_verified"] is True
            assert dm["sealed_eval_parity"]["parity_passed"] is True
            assert dm["sealed_eval_parity"]["untouched_by_tuning"] is True
            assert dm["sealed_eval_parity"]["model_evaluations_run"] == 0
            assert not os.path.exists(os.path.join(_DELIVERABLES, "datasets"))
            for dp in ("dev_pop_seed_101", "dev_pop_seed_102"):
                assert os.path.isdir(os.path.join(_DELIVERABLES, "development_populations", dp, "v2"))
                for sp in ("train", "val", "test"):
                    m_df = pd.read_parquet(
                        os.path.join(_DELIVERABLES, "development_populations", dp, "v2", "centralized", f"{sp}_metadata.parquet")
                    )
                    fr = m_df[m_df["label"] == 1]
                    assert (fr["campaign_id"].astype(str).str.strip() != "").all()
            sealed_root = os.path.join(_DELIVERABLES, "sealed_final_evaluation", "eval_pop_seed_999_SEALED")
            assert os.path.isfile(os.path.join(sealed_root, "sealed_evaluation_lock.json"))
            assert os.path.isfile(os.path.join(_DELIVERABLES, "sealed_final_evaluation", "SEALED_DO_NOT_TUNE.txt"))
            assert verify_sealed_lock_parity(sealed_root, os.path.join(sealed_root, "sealed_evaluation_lock.json"))["parity_passed"]
            idx_p = os.path.join(_DELIVERABLES, "SHA256_ARTIFACT_INDEX.json")
            assert os.path.isfile(idx_p)
            idx_data = json.loads(open(idx_p, "r", encoding="utf-8").read())
            assert idx_data["n_indexed_files"] == dm["n_sha256_indexed_files"]
            bench = json.loads(open(_BENCHMARK_JSON, "r", encoding="utf-8").read())
            assert bench["sealed_eval_touched"] is False
            assert bench["evaluated_populations"] == ["dev_pop_seed_101", "dev_pop_seed_102"]
            assert os.path.isfile(_UPGRADE_MD) and os.path.getsize(_UPGRADE_MD) > 400
