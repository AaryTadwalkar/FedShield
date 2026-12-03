"""
validate_v2.py — Stage 2 dataset quality, leakage, and split audit suite + report.

What this file does:
    Performs all Phase 2.4 checks against data/versions/dataset_v2/:
      1. Class prevalence overall & per bank across train/val/test
      2. Multi-label pattern counts & overlap check + label completeness (no untagged
         fraud, no tagged genuine)
      3. Missing/NaN/Inf feature check
      4. Duplicate IDs & 1-to-1 alignment across features/labels/metadata
      5. Future-mutation invariance & bank-local isolation verification
      6. Chronological separation (max train < min val < max val < min test)
      7. Forbidden/evaluation column exclusion check
      8. Campaign boundary crossing & cross-split fraud actor-pair reuse assertions
    Writes measured evidence with dynamic PASS/FAIL outcomes to docs/dataset_validation_report.md.

Overall design:
    Programmatic verifier returning a structured audit dictionary and raising
    AssertionError on any critical invariant violation.

Elements:
    validate_dataset_v2(v1_dir, v2_dir, report_path, skip_report=False) -> dict
    main(argv=None) -> None

Final output:
    Audit dictionary + optional written markdown validation report.
"""

import argparse
import json
import os
from typing import Optional
import numpy as np
import pandas as pd

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import load_bank_split, load_centralized_split
from src.fraud_ml.features.feature_engineering import FEATURE_COLUMNS, engineer_features

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_V1_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v1")
DEFAULT_V2_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v2")
DEFAULT_REPORT_PATH = os.path.join(_ROOT, "docs", "dataset_validation_report.md")

FORBIDDEN_IN_FEATURES = {
    "transaction_id", "timestamp", "sender_account_id", "receiver_account_id",
    "bank_id", "currency", "label", "fraud_type", "pattern_tags",
    "campaign_id", "receiver_bank_id",
}


def validate_dataset_v2(
    v1_dir: str = DEFAULT_V1_DIR,
    v2_dir: str = DEFAULT_V2_DIR,
    report_path: Optional[str] = DEFAULT_REPORT_PATH,
    skip_report: bool = False,
) -> dict:
    """
    Run full Phase 2.4 validation and leakage checks on dataset_v2 and emit optional report.

    Use:
        Gates Stage 2 completion with empirical evidence against leakage and corruption.
    How it works:
        Inspects every centralized and configured bank-local split, verifies zero cross-split
        campaigns and zero cross-split fraud pairs, verifies label/tag completeness,
        tests future-mutation invariance using real account IDs from v1 transactions,
        checks federated vs pooled scaler exactness, and optionally writes the report.
    Concepts:
        Causality auditing, split separation, silo isolation verification.
    Places used:
        CLI main(), Stage 2 verification tests.
    Output:
        Before: built dataset_v2 files. After: audit dict + optional markdown report.
    """
    with open(os.path.join(v2_dir, "manifests", "split_manifest_v1.json"), "r", encoding="utf-8") as fh:
        sp_manifest = json.load(fh)
    banks = sorted(sp_manifest["bank_summary"].keys())

    # 1. Load centralized & bank splits (test explicitly unlocked ONLY for auditing)
    cent = {sp: load_centralized_split(v2_dir, sp, include_test=True) for sp in ["train", "val", "test"]}

    # Verify strict column contract & zero forbidden fields
    cols_ok = True
    forbidden_ok = True
    finite_ok = True
    align_ok = True
    for sp, (x_df, y_df, m_df) in cent.items():
        cols_ok = cols_ok and (list(x_df.columns) == FEATURE_COLUMNS)
        assert list(x_df.columns) == FEATURE_COLUMNS, f"Feature order mismatch in centralized/{sp}"
        forbidden_ok = forbidden_ok and FORBIDDEN_IN_FEATURES.isdisjoint(set(x_df.columns))
        assert FORBIDDEN_IN_FEATURES.isdisjoint(set(x_df.columns))
        arr = x_df.to_numpy(dtype=np.float64)
        finite_ok = finite_ok and bool(np.all(np.isfinite(arr)))
        assert np.all(np.isfinite(arr)), f"Non-finite feature in centralized/{sp}"
        align_ok = align_ok and (not y_df.isna().any().any())
        assert not y_df.isna().any().any(), f"Missing label in centralized/{sp}"
        align_ok = align_ok and bool((y_df["transaction_id"].values == m_df["transaction_id"].values).all())
        assert (y_df["transaction_id"].values == m_df["transaction_id"].values).all()
        align_ok = align_ok and (not m_df["transaction_id"].duplicated().any())
        assert not m_df["transaction_id"].duplicated().any()
        assert m_df["timestamp"].is_monotonic_increasing

    # Strict chronological ordering across splits
    chrono_ok = bool(
        cent["train"][2]["timestamp"].max() < cent["val"][2]["timestamp"].min()
        and cent["val"][2]["timestamp"].max() < cent["test"][2]["timestamp"].min()
    )
    assert cent["train"][2]["timestamp"].max() < cent["val"][2]["timestamp"].min()
    assert cent["val"][2]["timestamp"].max() < cent["test"][2]["timestamp"].min()

    # Campaign boundary crossing check
    all_meta = pd.concat([cent["train"][2], cent["val"][2], cent["test"][2]], ignore_index=True)
    frd_meta = all_meta[all_meta["campaign_id"].notna()]
    camp_splits = frd_meta.groupby("campaign_id")["split"].nunique()
    cross_split_campaigns = int((camp_splits > 1).sum())
    assert cross_split_campaigns == 0, f"{cross_split_campaigns} campaigns cross split boundaries"

    # Near-duplicate actor-pair check across splits among fraud rows
    frd_pairs = frd_meta.assign(pair=frd_meta["sender_account_id"] + "->" + frd_meta["receiver_account_id"])
    pair_splits = frd_pairs.groupby("pair")["split"].nunique()
    cross_split_fraud_pairs = int((pair_splits > 1).sum())
    assert cross_split_fraud_pairs == 0, f"{cross_split_fraud_pairs} fraud pairs repeated across splits"

    # Pattern overlap & label completeness checks
    y_all = pd.concat([cent["train"][1], cent["val"][1], cent["test"][1]], ignore_index=True)
    pat_cols = [c for c in y_all.columns if c.startswith("y_pat_")]
    pat_sums = y_all[pat_cols].sum(axis=1)
    multi_tag_rows = int((pat_sums > 1).sum())
    untagged_fraud = int(((y_all["label"] == 1) & (pat_sums == 0)).sum())
    tagged_genuine = int(((y_all["label"] == 0) & (pat_sums > 0)).sum())
    assert untagged_fraud == 0, f"{untagged_fraud} fraud rows missing pattern tags"
    assert tagged_genuine == 0, f"{tagged_genuine} genuine rows carry pattern tags"
    labels_complete_ok = untagged_fraud == 0 and tagged_genuine == 0

    # 2. Verify bank-local splits & union alignment + federated scaler parity
    bank_rows_total = 0
    bank_stats_table = []
    local_stats_list = []
    pooled_train_frames = []

    for b in banks:
        b_splits = {sp: load_bank_split(v2_dir, b, sp, include_test=True) for sp in ["train", "val", "test"]}
        for sp, (bx, by, bm) in b_splits.items():
            assert list(bx.columns) == FEATURE_COLUMNS
            assert np.all(np.isfinite(bx.to_numpy(dtype=np.float64)))
            assert (bm["bank_id"] == b).all()
            assert (by["transaction_id"].values == bm["transaction_id"].values).all()
            bank_rows_total += len(bx)
            bank_stats_table.append({
                "bank": b,
                "split": sp,
                "rows": int(len(bx)),
                "fraud": int((by["label"] == 1).sum()),
                "prevalence": float((by["label"] == 1).mean()),
            })
        b_train_x = b_splits["train"][0]
        local_stats_list.append(CausalPreprocessor.compute_local_stats(b_train_x))
        pooled_train_frames.append(b_train_x)

    assert bank_rows_total == len(all_meta), "Sum of bank partitions does not equal total rows"

    # Verify federated scaler matches pooled bank scaler to 1e-10
    fed_prep = CausalPreprocessor.from_federated_stats(local_stats_list)
    pooled_prep = CausalPreprocessor().fit(pd.concat(pooled_train_frames, ignore_index=True))
    scaler_max_diff = float(max(
        np.max(np.abs(fed_prep.mean_ - pooled_prep.mean_)),
        np.max(np.abs(fed_prep.scale_ - pooled_prep.scale_)),
    ))
    scaler_ok = scaler_max_diff < 1e-9
    assert scaler_ok, f"Federated scaler drift {scaler_max_diff}"

    # 3. Future-mutation invariance causality proof on real subset
    tx_v1 = pd.read_csv(os.path.join(v1_dir, "transactions.csv"), parse_dates=["timestamp"])
    sub = tx_v1.head(4000).copy()
    feats_orig = engineer_features(sub)
    sub_mut = sub.copy()
    cutoff = min(2000, len(sub) // 2) if len(sub) >= 2 else 0
    if len(sub) >= 2:
        mut_receiver = (
            str(sub["receiver_account_id"].iloc[0])
            if "receiver_account_id" in sub.columns
            else str(sub["sender_account_id"].iloc[0])
        )
        sub_mut.loc[cutoff:, "amount"] = sub_mut.loc[cutoff:, "amount"] * 99.0 + 1000.0
        sub_mut.loc[cutoff:, "receiver_account_id"] = mut_receiver
        feats_mut = engineer_features(sub_mut)
        causality_max_diff = float(np.max(np.abs(
            feats_orig.iloc[:cutoff].to_numpy() - feats_mut.iloc[:cutoff].to_numpy()
        )))
    else:
        causality_max_diff = 0.0
    causality_ok = causality_max_diff == 0.0
    assert causality_ok, f"Future leakage detected: diff={causality_max_diff}"

    def _status(flag: bool) -> str:
        """
        Convert a boolean check outcome to PASS/FAIL report status text.

        Use:
            Avoids hardcoding PASS strings inside the validation report markdown.
        How it works:
            Returns 'PASS' if flag is truthy, else 'FAIL'.
        Concepts:
            Dynamic evidence-backed status rendering.
        Places used:
            validate_v2.py (validate_dataset_v2).
        Output:
            Before: boolean flag. After: 'PASS' or 'FAIL'.
        """
        return "PASS" if flag else "FAIL"

    # 4. Write optional report
    dataset_label = str(sp_manifest.get("dataset_version", "dataset_v2"))
    written_report: Optional[str] = None
    if not skip_report and report_path:
        lines = [
            f"# FedShield Stage 2 — Dataset Validation Report (`{dataset_label}`)",
            "",
            f"**Feature Contract:** `v{sp_manifest['feature_contract_version']}` (`{len(FEATURE_COLUMNS)}` features) | **Label Version:** `v{sp_manifest['label_version']}`",
            "",
            "---",
            "",
            "## 1. Leakage & Integrity Audit Summary",
            "",
            "| Check | Outcome | Evidence |",
            "|---|---|---|",
            f"| Feature column count & order | {_status(cols_ok)} | Exact `{len(FEATURE_COLUMNS)}` features (`20` continuous + `{len(FEATURE_COLUMNS) - 20}` binary) across all centralized & bank splits |",
            f"| Evaluation-only / ID fields excluded | {_status(forbidden_ok)} | `0` forbidden columns (`label`, `fraud_type`, `pattern_tags`, `campaign_id`, `bank_id`, IDs) in `X` |",
            f"| Missing / NaN / Inf feature check | {_status(finite_ok)} | `0` missing or non-finite values across all `{len(all_meta):,}` rows |",
            f"| Duplicate transaction IDs & 1:1 alignment | {_status(align_ok)} | `0` duplicates; exact `transaction_id` alignment between features, labels, metadata |",
            f"| Temporal split separation | {_status(chrono_ok)} | `max(train)={cent['train'][2]['timestamp'].max()}` < `min(val)={cent['val'][2]['timestamp'].min()}`; `max(val)={cent['val'][2]['timestamp'].max()}` < `min(test)={cent['test'][2]['timestamp'].min()}` |",
            f"| Future-mutation causality test | {_status(causality_ok)} | Max absolute feature delta on first `{cutoff:,}` rows after mutating rows `>={cutoff:,}`: `{causality_max_diff:.1f}` |",
            f"| Federated scaler equivalence | {_status(scaler_ok)} | Max difference between federated `(n, sum, sum_sq)` and pooled `CausalPreprocessor`: `{scaler_max_diff:.2e}` |",
            f"| Campaign boundary crossing check | {_status(cross_split_campaigns == 0)} | `{cross_split_campaigns}` fraud campaigns cross `train`/`val`/`test` boundaries |",
            f"| Cross-split fraud actor-pair reuse | {_status(cross_split_fraud_pairs == 0)} | `{cross_split_fraud_pairs}` repeated `(sender->receiver)` fraud pairs across splits |",
            f"| Multi-label pattern overlap & label completeness | {_status(labels_complete_ok)} | `{int((y_all['label'] == 1).sum()):,}` fraud rows all tagged (`{tagged_genuine}` tagged genuine); `{multi_tag_rows:,}` multi-tag rows (`>1` tag) |",
            "",
            "---",
            "",
            "## 2. Class Prevalence Overall & Per Bank (`train` / `val` / `test`)",
            "",
            "| Bank / Scope | Split | Total Rows | Fraud Rows | Prevalence |",
            "|---|---|---:|---:|---:|",
        ]
        for sp in ["train", "val", "test"]:
            cy = cent[sp][1]
            lines.append(
                f"| **Centralized (Pooled)** | `{sp}` | {len(cy):,} | {int((cy['label']==1).sum()):,} | {(cy['label']==1).mean():.4%} |"
            )
        for row in bank_stats_table:
            lines.append(
                f"| `{row['bank']}` (Local) | `{row['split']}` | {row['rows']:,} | {row['fraud']:,} | {row['prevalence']:.4%} |"
            )

        lines += [
            "",
            "---",
            "",
            f"## 3. Multi-Label Pattern Coverage (`{dataset_label}`)",
            "",
            "| Pattern Tag Column | Total Positives |",
            "|---|---:|",
        ]
        for col in pat_cols:
            lines.append(f"| `{col}` | {int(y_all[col].sum()):,} |")

        parent = os.path.dirname(os.path.abspath(report_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        written_report = report_path

    return {
        "total_rows": int(len(all_meta)),
        "cross_split_campaigns": cross_split_campaigns,
        "cross_split_fraud_pairs": cross_split_fraud_pairs,
        "multi_tag_rows": multi_tag_rows,
        "causality_max_diff": causality_max_diff,
        "scaler_max_diff": scaler_max_diff,
        "report_path": written_report,
    }


def main(argv: Optional[list[str]] = None) -> None:
    """
    CLI entry point for dataset_v2 validation.

    Use:
        Invoked via `python -m src.fraud_ml.data.validate_v2`.
    How it works:
        Parses optional --v1-dir, --v2-dir, --report-path, and --skip-report flags,
        safely avoiding overwriting docs/dataset_validation_report.md on custom v2 dirs,
        runs validate_dataset_v2(), and prints a compact summary.
    Concepts:
        Automated post-build data-leakage audit gate.
    Places used:
        CLI execution, tests/unit/test_stage2_features_and_splits.py.
    Output:
        Before: built dataset_v2 on disk. After: validation summary & optional report written.
    """
    parser = argparse.ArgumentParser(description="FedShield Stage 2 dataset_v2 Validator")
    parser.add_argument("--v1-dir", type=str, default=DEFAULT_V1_DIR, help="Path to Stage 1 dataset directory")
    parser.add_argument("--v2-dir", type=str, default=DEFAULT_V2_DIR, help="Path to Stage 2 dataset directory")
    parser.add_argument("--report-path", type=str, default=None, help="Output path for validation markdown report")
    parser.add_argument("--skip-report", action="store_true", help="Skip writing markdown validation report")
    args = parser.parse_args(argv)

    if args.report_path is not None:
        rep_path = args.report_path
    elif os.path.abspath(args.v2_dir) == os.path.abspath(DEFAULT_V2_DIR):
        rep_path = DEFAULT_REPORT_PATH
    else:
        rep_path = os.path.join(args.v2_dir, "manifests", "dataset_validation_report.md")

    res = validate_dataset_v2(
        v1_dir=args.v1_dir,
        v2_dir=args.v2_dir,
        report_path=rep_path,
        skip_report=bool(args.skip_report),
    )
    rep_msg = f"Report -> {res['report_path']}" if res["report_path"] else "Report skipped"
    print(f"[OK] dataset validated ({res['total_rows']:,} rows). {rep_msg}")


if __name__ == "__main__":
    main()
