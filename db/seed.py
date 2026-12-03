"""
seed.py — Idempotent profile-scoped SQLite account seeding CLI and helpers.

What this file does:
    Loads `accounts.csv` from the active profile's raw `v1` dataset directory
    (`20,000` `DEV101_*` accounts or `10,000` `{BANK}_{6digits}` accounts) and
    populates `accounts` in SQLite idempotently with deterministic initial segment
    balances and `ACTIVE` standing.

Overall design:
    - Enforces strict profile binding via `ProfileSpec` so `DEV101` accounts and
      `dataset_v1` accounts never mix in one SQLite database.
    - Reads CSV rows in streaming fashion, skips any already-present `account_id`,
      and bulk-inserts missing accounts safely inside one transaction.

Elements:
    seed_accounts_for_profile(session, profile) -> dict[str, int]
    main(argv=None) -> None

Final output:
    Seeded `accounts` rows inside the profile-specific SQLite DB and summary counts.
"""

import argparse
import csv
from typing import Optional, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import ProfileSpec, SEGMENT_DEFAULT_BALANCES, get_settings
from db.database import create_session_factory, create_sqlite_engine, init_db, session_scope
from shared.db_models import Account, utc_now_naive
from shared.schemas import AccountStatus


def seed_accounts_for_profile(
    session: Session,
    profile: ProfileSpec,
    batch_size: int = 2000,
) -> dict[str, int]:
    """
    Idempotently seed all accounts belonging to `profile` into SQLite.

    Use: Populates initial balances and bank ownership for API validation and mock settlement.
    How it works: Queries existing account IDs, streams `accounts.csv` from
                  `profile.raw_dataset_dir`, creates ORM `Account` rows for new IDs with
                  `SEGMENT_DEFAULT_BALANCES`, and flushes in `batch_size` chunks.
    Concepts: Idempotent deterministic reference-data seeding.
    Places used: `db/seed.py` CLI `main()`, test fixtures, `evaluation/live_eval.py`.
    Output: Before: empty or partially seeded DB. After: counts dict `{total_csv_accounts, inserted, existing_skipped}`.
    """
    csv_path = profile.resolve_path(profile.raw_dataset_dir) / "accounts.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Profile accounts.csv not found: {csv_path}")

    existing_ids = set(session.scalars(select(Account.account_id)).all())
    now = utc_now_naive()
    inserted = 0
    existing_skipped = 0
    total_csv = 0
    batch: list[Account] = []

    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            total_csv += 1
            acct_id = str(row["account_id"]).strip()
            bank_id = str(row["bank_id"]).strip()
            seg = str(row["customer_segment"]).strip()
            if acct_id in existing_ids:
                existing_skipped += 1
                continue
            existing_ids.add(acct_id)
            batch.append(
                Account(
                    account_id=acct_id,
                    bank_id=bank_id,
                    customer_segment=seg,
                    balance=float(SEGMENT_DEFAULT_BALANCES.get(seg, 100_000.0)),
                    status=AccountStatus.ACTIVE.value,
                    created_at=now,
                    updated_at=now,
                )
            )
            inserted += 1
            if len(batch) >= batch_size:
                session.add_all(batch)
                session.flush()
                batch.clear()

    if batch:
        session.add_all(batch)
        session.flush()

    return {
        "total_csv_accounts": total_csv,
        "inserted": inserted,
        "existing_skipped": existing_skipped,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    CLI entry point for initializing and seeding a profile-scoped SQLite database.

    Use: Invoked via `python -m db.seed --profile <profile_id>`.
    How it works: Parses `--profile` and optional `--db-path`, builds engine & schema, runs
                  `seed_accounts_for_profile()`, and prints summary counts.
    Concepts: CLI reproducible database bootstrap.
    Places used: Operator runbook and automated verification.
    Output: Before: target DB path. After: initialized & seeded SQLite DB with logged summary.
    """
    parser = argparse.ArgumentParser(description="FedShield Profile Account Seeder")
    parser.add_argument(
        "--profile",
        type=str,
        default="federated_demo_dev101",
        help="Target profile identifier (federated_demo_dev101 | person1_research_v1)",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=None,
        help="Optional override path for SQLite DB file",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    settings = get_settings(profile_override=args.profile, db_path_override=args.db_path)
    engine = create_sqlite_engine(settings.sqlite_url)
    init_db(engine)
    factory = create_session_factory(engine)
    with session_scope(factory) as session:
        summary = seed_accounts_for_profile(session, settings.profile)
    print(f"[OK] Seeded profile={settings.profile.profile_id.value} db={settings.sqlite_url}: {summary}")


if __name__ == "__main__":
    main()
