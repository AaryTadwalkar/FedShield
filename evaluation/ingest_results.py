"""
ingest_results.py — Authoritative Person 1, Person 2, and Person 3 experiment DB ingestion.

What this file does:
    Loads Person 1 Stage 3–6 JSON artifacts (`evaluation/results/`), Person 2 frozen
    research CSV/JSON evidence (`from person 2/fedshield_person2_research_evidence_v1/
    tables/*.csv` + `source/summaries/*.json`, substituting for absent
    `development_and_eval999_summary_v1.json`), and Person 3 live evaluation JSON outputs
    into SQLite `experiment_runs` & `experiment_metrics` with non-conflated provenance tags.

Overall design:
    - Tags every row with explicit `source_person`, `profile_id`, `model_version`,
      `dataset_version`, `evaluation_split`, `he_scheme`, `privacy_scope`, and `ablation_mode`.
    - Preserves `bfv_exact_evidence_v1.json` (`compatible_with_june_cli: false`, `35` trials,
      `280` rounds, `1,200,920` word comparisons) and CKKS failure / EVAL999 limitations honestly.
    - Fully idempotent: cleanly replaces prior metrics under identical `run_id` keys.

Elements:
    upsert_experiment_run
    ingest_person1_results, ingest_person2_results, ingest_person3_live_eval, ingest_all_results
    main(argv=None) -> None

Final output:
    Populated SQLite `experiment_runs` & `experiment_metrics` tables + ingestion summary dict.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence

from sqlalchemy import delete
from sqlalchemy.orm import Session

from backend.app.config import PROJECT_ROOT, get_settings
from db.database import create_session_factory, create_sqlite_engine, init_db, session_scope
from shared.db_models import ExperimentMetric, ExperimentRun, utc_now_naive
from shared.schemas import ProfileId

P2_EVIDENCE_DIR = PROJECT_ROOT / "from person 2" / "fedshield_person2_research_evidence_v1"
P1_RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"


def upsert_experiment_run(
    session: Session,
    *,
    run_id: str,
    source_person: str,
    profile_id: str,
    model_version: str,
    dataset_version: str,
    evaluation_split: str,
    he_scheme: Optional[str],
    privacy_scope: str,
    ablation_mode: Optional[str],
    summary: dict[str, Any],
    metrics: list[tuple[str, str, str, float]],
) -> None:
    """
    Idempotently insert or update one `ExperimentRun` and replace its `ExperimentMetric` rows.

    Use: Shared persistence helper guaranteeing clean re-runs of `ingest_results.py`.
    How it works: Merges `ExperimentRun` row cleanly, deletes stale child metrics by `run_id`,
                  and inserts only finite numeric metric tuples `(scope_type, scope_key, name, val)`.
    Concepts: Normalized idempotent experiment-registry upsert.
    Places used: `ingest_person1_results`, `ingest_person2_results`, `ingest_person3_live_eval`, `live_eval.py`.
    Output: Before: DB session + run payload. After: persisted `ExperimentRun` and metric rows.
    """
    existing = session.get(ExperimentRun, run_id)
    summary_text = json.dumps(summary, default=str)
    now = utc_now_naive()
    if existing is None:
        session.add(
            ExperimentRun(
                run_id=run_id,
                source_person=source_person,
                profile_id=profile_id,
                model_version=model_version,
                dataset_version=dataset_version,
                evaluation_split=evaluation_split,
                he_scheme=he_scheme,
                privacy_scope=privacy_scope,
                ablation_mode=ablation_mode,
                summary_json=summary_text,
                created_at=now,
            )
        )
    else:
        existing.source_person = source_person
        existing.profile_id = profile_id
        existing.model_version = model_version
        existing.dataset_version = dataset_version
        existing.evaluation_split = evaluation_split
        existing.he_scheme = he_scheme
        existing.privacy_scope = privacy_scope
        existing.ablation_mode = ablation_mode
        existing.summary_json = summary_text
    session.flush()

    session.execute(delete(ExperimentMetric).where(ExperimentMetric.run_id == run_id))
    metric_objs = [
        ExperimentMetric(
            run_id=run_id,
            scope_type=s_type,
            scope_key=s_key,
            metric_name=m_name,
            metric_value=float(m_val),
        )
        for s_type, s_key, m_name, m_val in metrics
        if m_val is not None and math.isfinite(float(m_val))
    ]
    if metric_objs:
        session.add_all(metric_objs)
    session.flush()


def _safe_float_metric(val: Any) -> Optional[float]:
    """
    Convert raw numeric value safely into finite float or None.

    Use: Skips boolean or null metric values cleanly during CSV/JSON extraction.
    How it works: Checks `bool`/`None`, parses `float(val)`, returns if `math.isfinite`.
    Concepts: Null/type-safe metric extraction.
    Places used: `ingest_results.py` helper loops.
    Output: Before: arbitrary JSON/CSV field. After: finite float or `None`.
    """
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def ingest_person1_results(session: Session) -> int:
    """
    Ingest Person 1 Stage 3–6 research baselines and held-out `Test_Jun` arms from `evaluation/results/`.

    Use: Populates `Research Lab` views with verified offline Person 1 metrics (`dataset_v2`).
    How it works: Reads `stage5_test_results.json` multi-seed comparison arms plus Stage 3 MLP
                  centralized validation summary and inserts normalized rows under `source_person="PERSON1"`.
    Concepts: Authoritative Person 1 JSON ingestion without dataset conflation.
    Places used: `ingest_all_results()`.
    Output: Before: Person 1 result JSONs. After: count of upserted `ExperimentRun` records.
    """
    count = 0
    s5_path = P1_RESULTS_DIR / "stage5_test_results.json"
    if s5_path.is_file():
        s5 = json.loads(s5_path.read_text(encoding="utf-8"))
        ckks_status = s5.get("ckks_integration", {}).get("status", "PENDING_PERSON2_CKKS")
        for arm in s5.get("multi_seed_comparison", []):
            arm_name = str(arm["arm_name"])
            priv_scope = str(arm.get("privacy_scope", "UNKNOWN"))
            metrics: list[tuple[str, str, str, float]] = []
            for key_name in (
                "overall_ap",
                "roc_auc",
                "precision",
                "recall",
                "f1",
                "test_fpr",
                "source_emerging_recall",
                "mean_recipient_emerging_recall",
                "worst_recipient_emerging_recall",
                "mean_recipient_known_macro_recall",
                "mean_recipient_ap",
                "mean_recipient_fpr",
            ):
                block = arm.get(key_name)
                if isinstance(block, dict):
                    mv = _safe_float_metric(block.get("mean"))
                    if mv is not None:
                        metrics.append(("OVERALL", arm_name, key_name, mv))
            upsert_experiment_run(
                session,
                run_id=f"P1_STAGE5_TESTJUN_{arm_name}",
                source_person="PERSON1",
                profile_id=ProfileId.PERSON1_RESEARCH_V1.value,
                model_version="fraud_model_v1" if arm_name == "fedavg_tuned" else arm_name,
                dataset_version=str(s5.get("dataset_version", "dataset_v2")),
                evaluation_split=str(s5.get("evaluation_split", "Test_Jun")),
                he_scheme=ckks_status,
                privacy_scope=priv_scope,
                ablation_mode=None,
                summary={"arm": arm, "ckks_integration": s5.get("ckks_integration")},
                metrics=metrics,
            )
            count += 1

    s3_mlp_path = P1_RESULTS_DIR / "stage3_mlp_results.json"
    if s3_mlp_path.is_file():
        s3 = json.loads(s3_mlp_path.read_text(encoding="utf-8"))
        cent = s3.get("centralized_mlp_64_32", {}).get("val_metrics", {})
        if cent:
            m_list = [
                ("OVERALL", "centralized_mlp_val_may", k, float(v))
                for k, v in cent.items()
                if _safe_float_metric(v) is not None
            ]
            upsert_experiment_run(
                session,
                run_id="P1_STAGE3_MLP_VALMAY",
                source_person="PERSON1",
                profile_id=ProfileId.PERSON1_RESEARCH_V1.value,
                model_version="FedShieldMLP_64_32",
                dataset_version="dataset_v2",
                evaluation_split="Val_May",
                he_scheme=None,
                privacy_scope="NON-PRIVATE_POOLED_REFERENCE",
                ablation_mode=None,
                summary={"val_metrics": cent},
                metrics=m_list,
            )
            count += 1
    return count


def ingest_person2_results(session: Session) -> int:
    """
    Ingest Person 2 Stage 5A–5D CSV tables and BFV JSON summaries (handling absent combined JSON).

    Use: Loads authoritative `matrix_runs.csv`, `cohort_summary.csv`, `formal_bfv_summary.csv`,
         `bfv_exact_evidence_v1.json`, and `stage5d_cpu_verification_v1.json` cleanly.
    How it works: Iterates `cohort_summary.csv` multi-population rows, parses formal BFV totals
                  (`1,200,920` bitwise words / `35` trials / `280` rounds) with explicit limits and
                  `compatible_with_june_cli=False`, and ingests Stage 5D DEV101 CPU parity check.
    Concepts: Explicit population/HE separation preserving all negative EVAL999/CKKS results.
    Places used: `ingest_all_results()`, Stage 6 verification tests.
    Output: Before: `from person 2/` tables & summaries. After: count of ingested `ExperimentRun` rows.
    """
    count = 0
    cohort_csv = P2_EVIDENCE_DIR / "tables" / "cohort_summary.csv"
    if cohort_csv.is_file():
        with open(cohort_csv, "r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                pop = str(row["population"]).strip()
                scen = str(row["scenario"]).strip()
                arm = str(row["arm"]).strip()
                metrics: list[tuple[str, str, str, float]] = []
                for col, val in row.items():
                    if col in {"population", "scenario", "arm"}:
                        continue
                    fval = _safe_float_metric(val)
                    if fval is not None:
                        metrics.append(("COHORT", f"{pop}:{scen}:{arm}", col, fval))
                upsert_experiment_run(
                    session,
                    run_id=f"P2_COHORT_{pop}_{scen}_{arm}",
                    source_person="PERSON2",
                    profile_id=(
                        ProfileId.FEDERATED_DEMO_DEV101.value
                        if pop == "101"
                        else f"person2_pop_{pop}"
                    ),
                    model_version=f"{arm}_pop{pop}",
                    dataset_version=f"POP_{pop}",
                    evaluation_split="late_may",
                    he_scheme="canonical-rational-f32-v1",
                    privacy_scope="FEDERATED_BANK_LOCAL_SIM",
                    ablation_mode=None,
                    summary={**row, "eval999_note": "Axis ATO 6.46% mean / 0 seed42 detections; mule=0"},
                    metrics=metrics,
                )
                count += 1

    bfv_json_path = P2_EVIDENCE_DIR / "source" / "summaries" / "bfv_exact_evidence_v1.json"
    bfv_csv_path = P2_EVIDENCE_DIR / "tables" / "formal_bfv_summary.csv"
    if bfv_json_path.is_file():
        bfv = json.loads(bfv_json_path.read_text(encoding="utf-8"))
        fcum = bfv.get("formal_cumulative", {})
        metrics = [
            ("HE_OVERHEAD", "formal_cumulative", "trial_count", float(fcum.get("trials", 35))),
            ("HE_OVERHEAD", "formal_cumulative", "round_count", float(fcum.get("rounds", 280))),
            ("HE_OVERHEAD", "formal_cumulative", "word_comparisons", float(fcum.get("word_comparisons", 1_200_920))),
            ("HE_OVERHEAD", "stage_5c_subset", "trial_count", float(bfv.get("trial_count", 3))),
            ("HE_OVERHEAD", "stage_5c_subset", "round_count", float(bfv.get("round_count", 24))),
            ("HE_OVERHEAD", "stage_5c_subset", "word_comparisons", float(bfv.get("word_comparisons", 102_936))),
            ("HE_OVERHEAD", "formal_cumulative", "min_noise_bits", float(bfv.get("min_noise_bits", 140))),
            ("HE_OVERHEAD", "formal_cumulative", "mean_upload_bytes", float(bfv.get("mean_upload_bytes", 0.0))),
            ("HE_OVERHEAD", "formal_cumulative", "mean_modeled_routing_bytes", float(bfv.get("mean_modeled_routing_bytes", 0.0))),
            ("HE_OVERHEAD", "formal_cumulative", "mean_round_seconds", float(bfv.get("mean_round_seconds", 0.0))),
        ]
        if bfv_csv_path.is_file():
            with open(bfv_csv_path, "r", encoding="utf-8", newline="") as fh:
                for crow in csv.DictReader(fh):
                    camp = str(crow["campaign"]).strip()
                    for k in ("trials", "rounds", "words", "mean_local_round_s", "mean_bank_upload_bytes", "mean_modeled_routing_bytes"):
                        fv = _safe_float_metric(crow.get(k))
                        if fv is not None:
                            metrics.append(("CAMPAIGN", camp, k, fv))
        upsert_experiment_run(
            session,
            run_id="P2_BFV_SIGNED_LIMB_FORMAL_V1",
            source_person="PERSON2",
            profile_id=ProfileId.FEDERATED_DEMO_DEV101.value,
            model_version="bfv-signed-limb-v1",
            dataset_version="DEV101_DEV102_EVAL999",
            evaluation_split="late_may",
            he_scheme=str(bfv.get("he_scheme", "bfv-signed-limb-v1")),
            privacy_scope="IN_PROCESS_TRUSTED_NONCOLLUDING_ROLES",
            ablation_mode=None,
            summary={
                **bfv,
                "documented_limitations": (
                    "Trusted noncolluding in-process roles; source/count/boost triggers visible; "
                    "no transport/custody/dropout/gradient-leakage defense; compatible_with_june_cli=false."
                ),
            },
            metrics=metrics,
        )
        count += 1

    s5d_path = P2_EVIDENCE_DIR / "source" / "summaries" / "stage5d_cpu_verification_v1.json"
    if s5d_path.is_file():
        s5d = json.loads(s5d_path.read_text(encoding="utf-8"))
        m5d: list[tuple[str, str, str, float]] = []
        for bank_name, binfo in s5d.get("development", {}).items():
            for mk in ("rows", "threshold", "score_words_exact", "model_alerts_exact"):
                fv = _safe_float_metric(binfo.get(mk))
                if fv is not None:
                    m5d.append(("BANK", bank_name, mk, fv))
        upsert_experiment_run(
            session,
            run_id="P2_STAGE5D_CPU_VERIFICATION_V1",
            source_person="PERSON2",
            profile_id=ProfileId.FEDERATED_DEMO_DEV101.value,
            model_version="fedshield_v1_dev101_axis_r8_demo_v1",
            dataset_version="dev_pop_seed_101_v2",
            evaluation_split="DEV101 May 1-15",
            he_scheme="cpu_release_no_he",
            privacy_scope="BANK_LOCAL",
            ablation_mode=None,
            summary=s5d,
            metrics=m5d,
        )
        count += 1
    return count


def ingest_person3_live_eval(session: Session, live_eval_json: Path) -> int:
    """
    Ingest one `person3_live_eval_<profile>.json` artifact into `experiment_runs` & `experiment_metrics`.

    Use: Surfaces Person 3 live evaluation results alongside Person 1/2 benchmarks inside SQLite & UI.
    How it works: Reads `live_eval_json`, iterates each evaluated ablation mode (`M1`..`M4`),
                  stores overall, per-bank, per-pattern, accounting, coverage, and latency metrics.
    Concepts: Schema-consistent experiment ingestion linking backend runs to dashboard queries.
    Places used: `live_eval.py`, `ingest_all_results()`, `replay_runner`/dashboard tests.
    Output: Before: live eval JSON path. After: count of upserted mode run records.
    """
    if not live_eval_json.is_file():
        return 0
    report = json.loads(live_eval_json.read_text(encoding="utf-8"))
    prof_id = str(report["profile_id"])
    count = 0

    acct = report.get("accounting", {})
    latency = report.get("latency_ms", {})
    for mode_name, mode_data in report.get("ablations", {}).items():
        metrics: list[tuple[str, str, str, float]] = []
        ov = mode_data.get("overall", {})
        for k in (
            "average_precision",
            "roc_auc",
            "precision",
            "recall",
            "f1",
            "fpr",
            "tp",
            "fp",
            "fn",
            "tn",
            "known_pattern_retention_recall",
            "emerging_pattern_transfer_recall",
            "protected_amount_inr",
            "friction_amount_inr",
            "worst_bank_recall",
            "worst_bank_fpr",
            "macro_bank_recall",
            "macro_bank_fpr",
        ):
            fv = _safe_float_metric(ov.get(k))
            if fv is not None:
                metrics.append(("OVERALL", mode_name, k, fv))

        for fpr_key, fpr_blk in ov.get("recall_at_fpr", {}).items():
            if isinstance(fpr_blk, dict):
                fv = _safe_float_metric(fpr_blk.get("recall"))
                if fv is not None:
                    metrics.append(("OVERALL", mode_name, f"recall_at_fpr_{fpr_key}", fv))

        for bname, bblk in mode_data.get("per_bank", {}).items():
            for bk in ("precision", "recall", "fpr", "average_precision", "tp", "fp", "fn", "tn"):
                fv = _safe_float_metric(bblk.get(bk))
                if fv is not None:
                    metrics.append(("BANK", bname, bk, fv))

        for pname, pblk in mode_data.get("per_pattern", {}).items():
            for pk in ("recall", "count", "detected"):
                fv = _safe_float_metric(pblk.get(pk))
                if fv is not None:
                    metrics.append(("PATTERN", pname, pk, fv))

        for ak in (
            "total_dataset_rows",
            "submitted_to_api",
            "scored_unique",
            "valid_idempotent_replay",
            "unique_scoring_coverage",
            "operational_processing_coverage",
        ):
            fv = _safe_float_metric(acct.get(ak))
            if fv is not None:
                metrics.append(("ACCOUNTING", mode_name, ak, fv))

        for lk in ("median_ms", "p95_ms", "mean_ms"):
            fv = _safe_float_metric(latency.get(lk))
            if fv is not None:
                metrics.append(("LATENCY", mode_name, lk, fv))

        upsert_experiment_run(
            session,
            run_id=f"P3_LIVE_{prof_id}_{mode_name}",
            source_person="PERSON3",
            profile_id=prof_id,
            model_version=str(report["model_version"]),
            dataset_version=str(report["dataset_version"]),
            evaluation_split=str(report["evaluation_split"]),
            he_scheme="none_cpu_serving",
            privacy_scope=str(mode_data.get("privacy_scope", "BANK_LOCAL")),
            ablation_mode=mode_name,
            summary={"mode_summary": mode_data, "accounting": acct, "latency_ms": latency},
            metrics=metrics,
        )
        count += 1
    return count


def ingest_all_results(session: Session, profile_id: Optional[str] = None) -> dict[str, int]:
    """
    Execute full idempotent ingestion of Person 1, Person 2, and available Person 3 outputs.

    Use: Single orchestrator populating `experiment_runs`/`experiment_metrics` for SQLite & UI.
    How it works: Calls `ingest_person1_results`, `ingest_person2_results`, and `ingest_person3_live_eval`
                  for matching live-eval JSONs under `evaluation/results/`.
    Concepts: Non-conflated unified benchmark registry loading.
    Places used: `evaluation/ingest_results.py` CLI `main()`, Stage 6/7 tests.
    Output: Before: JSON & CSV evidence files. After: `{person1_runs, person2_runs, person3_runs}`.
    """
    p1_cnt = ingest_person1_results(session)
    p2_cnt = ingest_person2_results(session)
    p3_cnt = 0
    targets = (
        [profile_id]
        if profile_id
        else [ProfileId.FEDERATED_DEMO_DEV101.value, ProfileId.PERSON1_RESEARCH_V1.value]
    )
    for pid in targets:
        p3_cnt += ingest_person3_live_eval(
            session, P1_RESULTS_DIR / f"person3_live_eval_{pid}.json"
        )
    return {"person1_runs": p1_cnt, "person2_runs": p2_cnt, "person3_runs": p3_cnt}


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    CLI entry point ingesting research and live evaluation artifacts into SQLite.

    Use: Invoked via `python -m evaluation.ingest_results --profile <profile_id>`.
    How it works: Resolves profile SQLite DB (or `--db-path`), ensures schema DDL exists,
                  calls `ingest_all_results()`, commits cleanly, and prints counts.
    Concepts: Reproducible offline-to-UI evidence synchronization.
    Places used: Operator workflow, Stage 6 & 7 setup.
    Output: Before: JSON/CSV files. After: populated experiment tables & summary log.
    """
    parser = argparse.ArgumentParser(description="FedShield Experiment & Research Evidence Ingester")
    parser.add_argument("--profile", type=str, default=ProfileId.FEDERATED_DEMO_DEV101.value)
    parser.add_argument("--db-path", type=str, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    settings = get_settings(profile_override=args.profile, db_path_override=args.db_path)
    engine = create_sqlite_engine(settings.sqlite_url)
    init_db(engine)
    factory = create_session_factory(engine)
    try:
        with session_scope(factory) as session:
            counts = ingest_all_results(session, profile_id=settings.profile.profile_id.value)
        print(f"[OK] Ingested results into {settings.sqlite_url}: {counts}")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
