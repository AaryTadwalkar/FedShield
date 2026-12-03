"""
run_stage3_baselines.py — Stage 3 Phase 3.1 classical baseline training and validation CLI.

What this file does:
    Trains Logistic Regression, Random Forest, and XGBoost on dataset_v2 under both:
      1. Centralized pooled training (explicitly marked NON-PRIVATE POOLED REFERENCE)
      2. Bank-local silo training per bank (SBI, HDFC, ICICI, Axis, Kotak)
    Selects operating thresholds strictly on validation data for configurable `max_fpr`
    (default 0.02), computes imbalanced fraud metrics and per-pattern validation recall,
    and writes JSON + Markdown outputs.

Overall design:
    Reuses frozen Stage 2 loaders (with include_test=False), CausalPreprocessor fitted solely on
    each scope's train split, and Stage 3-5 shared metrics. Parameterizes centralized and bank
    evaluations through one shared helper to guarantee identical preprocessing and scoring logic.

Elements:
    _ROOT, DEFAULT_V2_DIR, DEFAULT_OUTPUT_JSON, DEFAULT_REPORT_PATH, BANKS, FPR_TARGETS
    _evaluate_scope(scope_name, privacy_status, train_split, val_split, seed, max_fpr) -> dict
    _summarize_local_banks(local_banks, max_fpr=0.02) -> dict
    _write_markdown_report(payload, report_path) -> None
    run_stage3_baselines(v2_dir, output_json, report_path, seed=42, max_fpr=0.02) -> dict
    main(argv=None) -> None

Final output:
    evaluation/results/stage3_baselines.json and docs/stage3_baseline_report.md.
"""

import argparse
import json
import math
import os
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import load_bank_split, load_centralized_split
from src.fraud_ml.evaluation.metrics import (
    compute_per_pattern_recall,
    evaluate_binary_predictions,
    select_threshold_for_max_fpr,
)
from src.fraud_ml.features.feature_engineering import FEATURE_CONTRACT_VERSION, FEATURE_COLUMNS
from src.fraud_ml.models.baselines import BASELINE_MODELS, run_baseline_experiment

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_V2_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v2")
DEFAULT_OUTPUT_JSON = os.path.join(_ROOT, "evaluation", "results", "stage3_baselines.json")
DEFAULT_REPORT_PATH = os.path.join(_ROOT, "docs", "stage3_baseline_report.md")

BANKS: list[str] = ["SBI", "HDFC", "ICICI", "Axis", "Kotak"]
FPR_TARGETS: tuple[float, ...] = (0.01, 0.02, 0.05)


def _evaluate_scope(
    scope_name: str,
    privacy_status: str,
    train_split: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    val_split: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    seed: int,
    max_fpr: float,
) -> dict[str, Any]:
    """
    Fit preprocessor on train, train all 3 baselines, and score strictly on validation data.

    Use: Executes an identical preprocessing, training, thresholding, and evaluation flow
         for either the centralized reference or a single bank-local silo.
    How it works: Fits CausalPreprocessor on train_split[0], transforms val_split[0], trains
                  LR/RF/XGBoost via run_baseline_experiment, calibrates operating threshold on
                  val via select_threshold_for_max_fpr, and collects metrics & pattern recall.
    Concepts: Train-only scaling/imbalance handling and validation-only operating point selection.
    Places used: run_stage3_baselines().
    Output: Before: train/val DataFrame tuples. After: structured scope metrics dictionary.
    """
    x_train_df, y_train_df, _ = train_split
    x_val_df, y_val_df, m_val_df = val_split

    prep = CausalPreprocessor()
    x_train = prep.fit_transform(x_train_df, dtype=np.float32)
    x_val = prep.transform(x_val_df, dtype=np.float32)

    y_train = y_train_df["label"].to_numpy(dtype=np.int64)
    y_val = y_val_df["label"].to_numpy(dtype=np.int64)
    eval_fpr_targets = tuple(dict.fromkeys([*FPR_TARGETS, float(max_fpr)]))

    models_out: dict[str, Any] = {}
    for model_name in BASELINE_MODELS:
        exp = run_baseline_experiment(
            model_name=model_name,
            X_train=x_train,
            y_train=y_train,
            X_val=x_val,
            seed=seed,
            feature_names=list(FEATURE_COLUMNS),
        )
        y_prob_val = exp["y_prob_val"]
        thr_info = select_threshold_for_max_fpr(y_val, y_prob_val, max_fpr=max_fpr)
        val_metrics = evaluate_binary_predictions(
            y_val,
            y_prob_val,
            threshold=thr_info["threshold"],
            fpr_targets=eval_fpr_targets,
        )
        pattern_recall = compute_per_pattern_recall(
            y_prob_val,
            m_val_df,
            threshold=thr_info["threshold"],
        )
        models_out[model_name] = {
            "model_name": model_name,
            "display_name": exp["train_info"]["display_name"],
            "train_info": exp["train_info"],
            "threshold_selection": thr_info,
            "val_metrics": val_metrics,
            "per_pattern_recall": pattern_recall,
            "top_features": exp["top_features"],
        }

    n_train_pos = int((y_train == 1).sum())
    n_val_pos = int((y_val == 1).sum())
    return {
        "scope": scope_name,
        "privacy_status": privacy_status,
        "n_train": int(len(y_train)),
        "n_train_pos": n_train_pos,
        "train_prevalence": float(n_train_pos / len(y_train)),
        "n_val": int(len(y_val)),
        "n_val_pos": n_val_pos,
        "val_prevalence": float(n_val_pos / len(y_val)),
        "models": models_out,
    }


def _summarize_local_banks(
    local_banks: dict[str, dict[str, Any]],
    max_fpr: float = 0.02,
) -> dict[str, Any]:
    """
    Aggregate mean, std, best-bank, and worst-bank validation metrics across all 5 banks.

    Use: Exposes cross-bank variance and worst-bank floor for each baseline architecture.
    How it works: Extracts val AP, ROC-AUC, Recall at target `max_fpr` (plus 2% reference),
                  and operating F1 per bank and computes summary statistics for each model.
    Concepts: Multi-silo fairness and worst-client robustness analysis (Stage 3/5).
    Places used: run_stage3_baselines(), _write_markdown_report().
    Output: Before: per-bank results dict & target max_fpr. After: per-model summary statistics dict.
    """
    summary: dict[str, Any] = {}
    for model_name in BASELINE_MODELS:
        aps = {b: local_banks[b]["models"][model_name]["val_metrics"]["average_precision"] for b in BANKS}
        rocs = {b: local_banks[b]["models"][model_name]["val_metrics"]["roc_auc"] for b in BANKS}
        r_target = {b: local_banks[b]["models"][model_name]["threshold_selection"]["val_recall"] for b in BANKS}
        r2s = {b: local_banks[b]["models"][model_name]["val_metrics"]["recall_at_fpr"]["0.02"]["recall"] for b in BANKS}
        f1s = {b: local_banks[b]["models"][model_name]["val_metrics"]["f1"] for b in BANKS}

        worst_ap_bank = min(aps, key=aps.get)
        best_ap_bank = max(aps, key=aps.get)
        worst_rt_bank = min(r_target, key=r_target.get)
        best_rt_bank = max(r_target, key=r_target.get)
        worst_r2_bank = min(r2s, key=r2s.get)
        best_r2_bank = max(r2s, key=r2s.get)

        ap_vals = list(aps.values())
        roc_vals = list(rocs.values())
        rt_vals = list(r_target.values())
        r2_vals = list(r2s.values())
        f1_vals = list(f1s.values())
        summary[model_name] = {
            "max_fpr_budget": float(max_fpr),
            "mean_ap": float(np.mean(ap_vals)),
            "std_ap": float(np.std(ap_vals)),
            "min_ap": float(aps[worst_ap_bank]),
            "worst_bank_ap": worst_ap_bank,
            "max_ap": float(aps[best_ap_bank]),
            "best_bank_ap": best_ap_bank,
            "mean_roc_auc": float(np.mean(roc_vals)),
            "std_roc_auc": float(np.std(roc_vals)),
            "min_roc_auc": float(min(roc_vals)),
            "max_roc_auc": float(max(roc_vals)),
            "mean_recall_at_target_fpr": float(np.mean(rt_vals)),
            "std_recall_at_target_fpr": float(np.std(rt_vals)),
            "min_recall_at_target_fpr": float(r_target[worst_rt_bank]),
            "worst_bank_recall_at_target_fpr": worst_rt_bank,
            "max_recall_at_target_fpr": float(r_target[best_rt_bank]),
            "best_bank_recall_at_target_fpr": best_rt_bank,
            "mean_recall_at_2pct_fpr": float(np.mean(r2_vals)),
            "std_recall_at_2pct_fpr": float(np.std(r2_vals)),
            "min_recall_at_2pct_fpr": float(r2s[worst_r2_bank]),
            "worst_bank_recall_at_2pct_fpr": worst_r2_bank,
            "max_recall_at_2pct_fpr": float(r2s[best_r2_bank]),
            "best_bank_recall_at_2pct_fpr": best_r2_bank,
            "mean_f1": float(np.mean(f1_vals)),
        }
    return summary


def _write_markdown_report(payload: dict[str, Any], report_path: str) -> None:
    """
    Format measured Stage 3 baseline validation results into a clean Markdown report.

    Use: Produces docs/stage3_baseline_report.md directly from the saved JSON payload.
    How it works: Builds Markdown tables for centralized reference, cross-bank local summary,
                  per-bank validation metrics, per-pattern recall, and top feature signals using
                  dynamic `max_fpr` labels (`Recall@{max_fpr:.1%}FPR`).
    Concepts: Evidence-backed documentation generated exclusively from measured validation runs.
    Places used: run_stage3_baselines().
    Output: Before: payload dict & output path. After: written Markdown report file.
    """
    cent = payload["centralized"]
    local = payload["local_banks"]
    summary = payload["local_bank_summary"]
    max_fpr = float(payload["max_fpr_budget"])
    max_fpr_pct = f"{max_fpr:.1%}"
    recall_label = f"Recall@{max_fpr:.1%}FPR"

    lines = [
        "# FedShield Stage 3 Phase 3.1 - Classical Baseline Validation Report",
        "",
        f"**Dataset:** `dataset_v2` | **Feature Contract:** `v{payload['feature_contract_version']}` (`{payload['n_features']}` features) | **Seed:** `{payload['seed']}`",
        f"**Splits Used:** `train` (fit preprocessor & models) -> `val` (operating threshold @ max FPR `{max_fpr_pct}` & evaluation) | **Test Split Touched:** `{payload['test_split_touched']}`",
        "",
        "> **Privacy Notice:** Centralized results pool raw records across all 5 banks and are flagged as **NON-PRIVATE POOLED REFERENCE**. Bank-local models fit `CausalPreprocessor`, imbalance weights, and estimators strictly on each bank's private `train` split.",
        "",
        "---",
        "",
        "## 1. Centralized Reference Validation Results (NON-PRIVATE POOLED REFERENCE)",
        "",
        f"Training rows: `{cent['n_train']:,}` (`{cent['n_train_pos']:,}` fraud, `{cent['train_prevalence']:.4%}`) | Validation rows: `{cent['n_val']:,}` (`{cent['n_val_pos']:,}` fraud, `{cent['val_prevalence']:.4%}`)",
        "",
        "| Model | Val AP (AUPRC) | Val ROC-AUC | Recall@1%FPR | Recall@2%FPR | Recall@5%FPR | Precision@Op | Recall@Op | F1@Op | Actual FPR | Val Threshold | Fit (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m_key in BASELINE_MODELS:
        res = cent["models"][m_key]
        vm = res["val_metrics"]
        r_map = vm["recall_at_fpr"]
        lines.append(
            f"| {res['display_name']} | {vm['average_precision']:.4f} | {vm['roc_auc']:.4f} | "
            f"{r_map['0.01']['recall']:.4f} | {r_map['0.02']['recall']:.4f} | {r_map['0.05']['recall']:.4f} | "
            f"{vm['precision']:.4f} | {vm['recall']:.4f} | {vm['f1']:.4f} | {vm['fpr']:.4f} | "
            f"{vm['threshold']:.4f} | {res['train_info']['fit_time_sec']:.2f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Local-Only Cross-Bank Summary (5 Private Silos)",
        "",
        f"| Model | Mean AP | Worst-Bank AP | Best-Bank AP | Mean ROC-AUC | Mean {recall_label} | Worst-Bank {recall_label} | Mean F1@Op |",
        "|---|---:|---|---:|---:|---:|---|---:|",
    ]
    for m_key in BASELINE_MODELS:
        s = summary[m_key]
        disp = cent["models"][m_key]["display_name"]
        mean_rt = s.get("mean_recall_at_target_fpr", s["mean_recall_at_2pct_fpr"])
        min_rt = s.get("min_recall_at_target_fpr", s["min_recall_at_2pct_fpr"])
        worst_rt = s.get("worst_bank_recall_at_target_fpr", s["worst_bank_recall_at_2pct_fpr"])
        lines.append(
            f"| {disp} | {s['mean_ap']:.4f} (+/- {s['std_ap']:.4f}) | "
            f"{s['min_ap']:.4f} (`{s['worst_bank_ap']}`) | {s['max_ap']:.4f} (`{s['best_bank_ap']}`) | "
            f"{s['mean_roc_auc']:.4f} | {mean_rt:.4f} | "
            f"{min_rt:.4f} (`{worst_rt}`) | {s['mean_f1']:.4f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Local-Only Per-Bank Validation Metrics",
        "",
        f"| Bank | Train / Val Fraud | Model | Val AP | Val ROC-AUC | {recall_label} | Precision@Op | Recall@Op | F1@Op | Val FPR | Threshold |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bank in BANKS:
        b_res = local[bank]
        counts = f"{b_res['n_train_pos']} / {b_res['n_val_pos']}"
        for m_key in BASELINE_MODELS:
            res = b_res["models"][m_key]
            vm = res["val_metrics"]
            r_op = res["threshold_selection"]["val_recall"]
            lines.append(
                f"| `{bank}` | {counts} | {res['display_name']} | {vm['average_precision']:.4f} | "
                f"{vm['roc_auc']:.4f} | {r_op:.4f} | {vm['precision']:.4f} | {vm['recall']:.4f} | "
                f"{vm['f1']:.4f} | {vm['fpr']:.4f} | {vm['threshold']:.4f} |"
            )

    patterns = sorted(cent["models"]["xgboost"]["per_pattern_recall"].keys())
    lines += [
        "",
        "---",
        "",
        f"## 4. Per-Pattern Validation Recall (`Centralized` @ `{max_fpr_pct} FPR` Operating Point)",
        "",
        "| Fraud Pattern | Val Count | Logistic Regression | Random Forest | XGBoost |",
        "|---|---:|---:|---:|---:|",
    ]
    for pat in patterns:
        cnt = cent["models"]["xgboost"]["per_pattern_recall"][pat]["count"]
        lr_r = cent["models"]["logistic_regression"]["per_pattern_recall"][pat]["recall"]
        rf_r = cent["models"]["random_forest"]["per_pattern_recall"][pat]["recall"]
        xgb_r = cent["models"]["xgboost"]["per_pattern_recall"][pat]["recall"]
        lines.append(f"| `{pat}` | {cnt} | {lr_r:.4f} | {rf_r:.4f} | {xgb_r:.4f} |")

    lines += [
        "",
        "---",
        "",
        "## 5. Hyperparameters & Reproducibility",
        "",
        "- **Logistic Regression:** `class_weight='balanced'`, `max_iter=1000`, `random_state={seed}`".format(seed=payload["seed"]),
        "- **Random Forest:** `n_estimators=200`, `max_depth=12`, `class_weight='balanced'`, `n_jobs=-1`, `random_state={seed}`".format(seed=payload["seed"]),
        "- **XGBoost:** `n_estimators=200`, `max_depth=5`, `learning_rate=0.05`, `scale_pos_weight=n_neg/n_pos` (train-only per scope; centralized=`{:.2f}`), `eval_metric='aucpr'`, `random_state={seed}`".format(
            cent["models"]["xgboost"]["train_info"]["hyperparameters"]["scale_pos_weight"],
            seed=payload["seed"],
        ),
        "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe -m src.fraud_ml.experiments.run_stage3_baselines",
        "```",
    ]

    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def run_stage3_baselines(
    v2_dir: str = DEFAULT_V2_DIR,
    output_json: str = DEFAULT_OUTPUT_JSON,
    report_path: str = DEFAULT_REPORT_PATH,
    seed: int = 42,
    max_fpr: float = 0.02,
) -> dict[str, Any]:
    """
    Execute centralized and bank-local Stage 3 Phase 3.1 baseline experiments on train/val.

    Use: Orchestrates baseline training, validation threshold selection, and artifact export.
    How it works: Validates `max_fpr` in `[0, 1]`, loads train and val splits strictly with
                  include_test=False for centralized and all 5 banks, calls _evaluate_scope(),
                  aggregates cross-bank summary, and writes JSON & Markdown reports.
    Concepts: Silo isolation vs non-private pooled reference under frozen feature contract.
    Places used: CLI main(), downstream Stage 3-5 comparison tables.
    Output: Before: dataset_v2 parquet files. After: full results dict + JSON & Markdown files.
    """
    if isinstance(max_fpr, (bool, np.bool_)) or not math.isfinite(float(max_fpr)) or not (0.0 <= float(max_fpr) <= 1.0):
        raise ValueError(f"max_fpr must be finite and in [0.0, 1.0], got {max_fpr!r}.")
    target_fpr = float(max_fpr)

    cent_train = load_centralized_split(v2_dir, "train", include_test=False)
    cent_val = load_centralized_split(v2_dir, "val", include_test=False)
    centralized_res = _evaluate_scope(
        scope_name="centralized",
        privacy_status="NON-PRIVATE POOLED REFERENCE",
        train_split=cent_train,
        val_split=cent_val,
        seed=seed,
        max_fpr=target_fpr,
    )

    local_banks: dict[str, dict[str, Any]] = {}
    for bank_id in BANKS:
        b_train = load_bank_split(v2_dir, bank_id, "train", include_test=False)
        b_val = load_bank_split(v2_dir, bank_id, "val", include_test=False)
        local_banks[bank_id] = _evaluate_scope(
            scope_name=f"local_{bank_id}",
            privacy_status="BANK-LOCAL SILO (PRIVATE)",
            train_split=b_train,
            val_split=b_val,
            seed=seed,
            max_fpr=target_fpr,
        )

    payload: dict[str, Any] = {
        "stage": "Stage 3 Phase 3.1",
        "dataset_version": "dataset_v2",
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "n_features": len(FEATURE_COLUMNS),
        "seed": int(seed),
        "splits_used": ["train", "val"],
        "test_split_touched": False,
        "operating_point_policy": f"select_threshold_for_max_fpr(val, max_fpr={target_fpr})",
        "max_fpr_budget": target_fpr,
        "banks": list(BANKS),
        "centralized": centralized_res,
        "local_banks": local_banks,
        "local_bank_summary": _summarize_local_banks(local_banks, max_fpr=target_fpr),
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    _write_markdown_report(payload, report_path)
    return payload


def main(argv: Optional[list[str]] = None) -> None:
    """
    CLI entry point for running Stage 3 classical baselines on dataset_v2 train/val splits.

    Use: Exposes reproducible command-line execution for Phase 3.1 baselines.
    How it works: Parses CLI flags, runs run_stage3_baselines(), and prints ASCII summary
                  tables of centralized and cross-bank validation metrics.
    Concepts: Reproducible experiment runner with zero test-split access.
    Places used: `python -m src.fraud_ml.experiments.run_stage3_baselines`.
    Output: Before: CLI arguments. After: JSON/Markdown artifacts + stdout summary.
    """
    parser = argparse.ArgumentParser(description="Run Stage 3 Phase 3.1 fraud detection baselines (train/val only).")
    parser.add_argument("--v2-dir", default=DEFAULT_V2_DIR, help="Path to dataset_v2 root directory.")
    parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON, help="Output JSON results path.")
    parser.add_argument("--report-path", default=DEFAULT_REPORT_PATH, help="Output Markdown report path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible estimators.")
    parser.add_argument("--max-fpr", type=float, default=0.02, help="Validation max FPR budget for operating point.")
    args = parser.parse_args(argv)

    res = run_stage3_baselines(
        v2_dir=args.v2_dir,
        output_json=args.output_json,
        report_path=args.report_path,
        seed=args.seed,
        max_fpr=args.max_fpr,
    )
    max_fpr_val = float(res["max_fpr_budget"])
    recall_label = f"Recall@{max_fpr_val:.1%}FPR"

    print("[OK] Stage 3 Phase 3.1 Baselines Complete (train -> val only; test_split_touched=False)")
    print(f"[OK] JSON   -> {args.output_json}")
    print(f"[OK] Report -> {args.report_path}")
    print("\n--- Centralized Reference (NON-PRIVATE POOLED REFERENCE) ---")
    for m_key in BASELINE_MODELS:
        m = res["centralized"]["models"][m_key]
        vm = m["val_metrics"]
        r_op = m["threshold_selection"]["val_recall"]
        print(
            f"  {m['display_name']:20s} | AP={vm['average_precision']:.4f} | "
            f"ROC-AUC={vm['roc_auc']:.4f} | {recall_label}={r_op:.4f} | Thr={vm['threshold']:.4f}"
        )

    print("\n--- Local-Only Per-Bank Validation (BANK-LOCAL SILO) ---")
    for bank in BANKS:
        for m_key in BASELINE_MODELS:
            m = res["local_banks"][bank]["models"][m_key]
            vm = m["val_metrics"]
            r_op = m["threshold_selection"]["val_recall"]
            print(
                f"  {bank:5s} | {m['display_name']:20s} | AP={vm['average_precision']:.4f} | "
                f"ROC-AUC={vm['roc_auc']:.4f} | {recall_label}={r_op:.4f}"
            )


if __name__ == "__main__":
    main()
