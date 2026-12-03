"""
feature_history.py — Bank-local causal SQLite history retriever for 33-feature extraction.

What this file does:
    Queries prior `ORIGINATED` transactions strictly within the authenticated bank silo
    (`ledger_bank_id == origin_bank_id == auth_bank`), enforces profile-specific equal-second
    causality rules (`strict_lt` for DEV101; lexicographic `(timestamp, transaction_id)` for
    `person1_research_v1`), and delegates to `engineer_single_transaction()` for 100%
    train-serving numerical parity.

Overall design:
    - Never reads any row where `ledger_bank_id != auth_bank` or `origin_bank_id != auth_bank`
      or `entry_role != "ORIGINATED"`, ensuring zero cross-bank raw transaction visibility.
    - Excludes ground-truth labels and metadata completely (`EvaluationMetadata` is absent from DB).
    - Maps equal-timestamp violations cleanly to ValueError tags (`same_second_ambiguous` or
      `same_second_order_conflict`) for HTTP 422 responses and accounting breakdown.

Elements:
    FeatureHistoryService (fetch_causal_history_df, extract_features_for_tx)

Final output:
    Exact 33-element `dict[str, float]` matching offline `engineer_features` to `<= 1e-12`.
"""

import pandas as pd
from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from backend.app.config import ProfileSpec
from shared.db_models import Transaction
from shared.schemas import BankId, LedgerEntryRole, RawTransactionIn
from src.fraud_ml.features.feature_engineering import (
    FEATURE_COLUMNS,
    REQUIRED_INPUT_COLUMNS,
    engineer_single_transaction,
)


class FeatureHistoryService:
    """
    Bank-isolated causal feature history service enforcing strict temporal ordering.

    Use: Supplies Stage 4 time-safe 33-feature extraction for `/transactions/score`.
    What this class contains: Query and causal tie-checking methods over SQLite `Transaction`.
    Technologies used and why: SQLAlchemy 2.0 ORM queries + `engineer_single_transaction`.
    Key design and overall design: Guarantees zero future leakage and zero cross-bank ledger access.
    """

    def fetch_causal_history_df(
        self,
        db: Session,
        profile: ProfileSpec,
        auth_bank: BankId,
        payload: RawTransactionIn,
    ) -> pd.DataFrame:
        """
        Retrieve strictly prior bank-local `ORIGINATED` transactions relevant to `payload`.

        Use: Feeds `engineer_single_transaction()` for sender stats, bursts, novelty, and local fan-in.
        How it works: Restricts query to `ledger_bank_id == origin_bank_id == auth_bank`,
                      `entry_role == ORIGINATED`, and rows matching sender or receiver entity keys,
                      then applies either strict `< timestamp` (`DEV101`) or lexicographic
                      `(timestamp, transaction_id)` precedence (`person1_research_v1`).
        Concepts: Bank-silo causal partitioning + total ordering against same-second leaks.
        Places used: `FeatureHistoryService.extract_features_for_tx()`, privacy spy tests.
        Output: Before: DB session + validated transaction. After: causal `pd.DataFrame`.
        """
        bank_str = auth_bank.value
        entity_scope = and_(
            Transaction.ledger_bank_id == bank_str,
            Transaction.origin_bank_id == bank_str,
            Transaction.entry_role == LedgerEntryRole.ORIGINATED.value,
            Transaction.transaction_id != payload.transaction_id,
        )

        # Two index-backed lookups avoid SQLite OR full-silo scans over large warmup histories
        for entity_col, entity_val in (
            (Transaction.sender_account_id, payload.sender_account_id),
            (Transaction.receiver_account_id, payload.receiver_account_id),
        ):
            same_ts_ids = db.scalars(
                select(Transaction.transaction_id).where(
                    entity_scope,
                    entity_col == entity_val,
                    Transaction.timestamp == payload.timestamp,
                )
            ).all()
            if same_ts_ids:
                if profile.timestamp_tie_mode == "strict_lt":
                    raise ValueError(
                        "same_second_ambiguous: DEV101 demo profile requires strictly earlier whole-second history."
                    )
                for hist_tid in same_ts_ids:
                    if str(hist_tid) >= payload.transaction_id:
                        raise ValueError(
                            "same_second_order_conflict: equal-second history contains transaction_id >= current."
                        )

        if profile.timestamp_tie_mode == "strict_lt":
            causal_filter = Transaction.timestamp < payload.timestamp
        else:
            causal_filter = or_(
                Transaction.timestamp < payload.timestamp,
                and_(
                    Transaction.timestamp == payload.timestamp,
                    Transaction.transaction_id < payload.transaction_id,
                ),
            )

        deduped_rows: dict[str, tuple] = {}
        for entity_col, entity_val in (
            (Transaction.sender_account_id, payload.sender_account_id),
            (Transaction.receiver_account_id, payload.receiver_account_id),
        ):
            stmt = (
                select(
                    Transaction.transaction_id,
                    Transaction.timestamp,
                    Transaction.sender_account_id,
                    Transaction.receiver_account_id,
                    Transaction.amount,
                    Transaction.transaction_type,
                    Transaction.merchant_category,
                )
                .where(entity_scope, entity_col == entity_val, causal_filter)
                .order_by(Transaction.timestamp.asc(), Transaction.transaction_id.asc())
            )
            for r in db.execute(stmt).all():
                deduped_rows[str(r.transaction_id)] = r

        if not deduped_rows:
            return pd.DataFrame(columns=["transaction_id", *REQUIRED_INPUT_COLUMNS])

        ordered_rows = sorted(deduped_rows.values(), key=lambda r: (r.timestamp, str(r.transaction_id)))
        records = [
            {
                "transaction_id": r.transaction_id,
                "timestamp": r.timestamp,
                "sender_account_id": r.sender_account_id,
                "receiver_account_id": r.receiver_account_id,
                "amount": float(r.amount),
                "transaction_type": r.transaction_type,
                "merchant_category": r.merchant_category,
            }
            for r in ordered_rows
        ]
        return pd.DataFrame(records)

    def extract_features_for_tx(
        self,
        db: Session,
        profile: ProfileSpec,
        auth_bank: BankId,
        payload: RawTransactionIn,
    ) -> dict[str, float]:
        """
        Compute the exact 33 causal features for `payload` using bank-local SQLite history.

        Use: Called by `/transactions/score` before CPU model evaluation.
        How it works: Calls `fetch_causal_history_df()`, formats `payload`, runs Person 1's shared
                      `engineer_single_transaction()`, and extracts `FEATURE_COLUMNS` floats.
        Concepts: Zero-divergence train-serving feature parity.
        Places used: `transactions.py` (`POST /transactions/score`), Stage 4 tests.
        Output: Before: raw TX + DB history. After: ordered 33-float dict.
        """
        hist_df = self.fetch_causal_history_df(db, profile, auth_bank, payload)
        tx_dict = {
            "transaction_id": payload.transaction_id,
            "timestamp": payload.timestamp,
            "sender_account_id": payload.sender_account_id,
            "receiver_account_id": payload.receiver_account_id,
            "amount": float(payload.amount),
            "transaction_type": payload.transaction_type.value,
            "merchant_category": payload.merchant_category.value,
        }
        feat_df = engineer_single_transaction(
            tx_dict,
            prior_history_df=hist_df if not hist_df.empty else None,
        )
        row = feat_df.iloc[0]
        return {col: float(row[col]) for col in FEATURE_COLUMNS}
