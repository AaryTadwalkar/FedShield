"""
alerts.py — Authenticated cross-bank alert token verification, persistence, holds, and pub/sub.

What this file does:
    Validates incoming `CrossBankAlertMessage` tokens (HMAC signature + 300s expiry +
    `UNIQUE(alert_id, target_bank)` anti-replay), filters target accounts strictly to the
    receiving bank's owned `accounts`, applies precautionary `CROSS_BANK_ALERT` `HELD` holds,
    publishes notifications over ephemeral in-process pub/sub (plus optional `REDIS_URL`),
    and provides bank-redacted alert listing and resolution routes.

Overall design:
    - SQLite `cross_bank_alerts` is the durable audit truth; in-process pub/sub and optional
      Redis Pub/Sub (`fedshield:cross_bank_alerts`) are strictly non-durable notifications.
    - Guarantees cross-bank redaction: `GET /alerts` returns ONLY alerts addressed to
      `auth_bank` with `target_account_ids` filtered strictly to `auth_bank`-owned accounts.

Elements:
    AlertService (verify_token, dispatch_alert_tokens, list_alerts_for_bank, resolve_alert)

Final output:
    Verified cross-bank alert orchestration service attached to `app.state.alert_service`.
"""

from datetime import datetime
import hmac
import json
import queue
import threading
from typing import Optional

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.config import AppSettings
from backend.app.services.graph_engine import sign_cross_bank_alert_mac
from backend.app.services.mock_bank import MockBankService
from shared.db_models import Account, CrossBankAlert, utc_now_naive
from shared.schemas import (
    AccountStatus,
    AlertOut,
    AlertPatternType,
    BankId,
    CrossBankAlertMessage,
    PrivacyScope,
    RiskLevel,
)


class AlertService:
    """
    Inter-bank alert verifier, persistent store, Contract-N holder, and ephemeral publisher.

    Use: Enforces security, anti-replay, hold precedence, and redaction on cross-bank alerts.
    What this class contains: Thread-safe subscriber queue set, MAC/TTL verifiers, resolve logic.
    Technologies used and why: HMAC-SHA256, SQLite `CrossBankAlert`, stdlib `queue.SimpleQueue`, optional Redis.
    Key design and overall design: Fails closed on invalid MAC/expiry; deduplicates replay safely.
    """

    def __init__(self, settings: AppSettings, mock_bank: MockBankService) -> None:
        """
        Initialize alert coordinator with settings keys, mock-bank holder, and pub/sub queues.

        Use: Created once inside `create_app()` and attached to `app.state.alert_service`.
        How it works: Stores `settings`, `mock_bank`, thread lock, and in-process subscriber list.
        Concepts: Lightweight in-process observer registry + optional Redis stretch integration.
        Places used: `backend/app/main.py`, Stage 5/8 tests.
        Output: Before: runtime config + `MockBankService`. After: ready `AlertService`.
        """
        self.settings = settings
        self.mock_bank = mock_bank
        self._lock = threading.RLock()
        self._subscribers: list[queue.SimpleQueue[str]] = []

    def subscribe_in_process(self) -> queue.SimpleQueue[str]:
        """
        Register an ephemeral in-process subscriber queue for live alert JSON notifications.

        Use: Lets local listeners/tests observe cross-bank alert broadcasts without Redis.
        How it works: Appends a new `queue.SimpleQueue` under thread lock and returns it.
        Concepts: Ephemeral single-process publish/subscribe.
        Places used: Stage 5 integration tests.
        Output: Before: subscriber list. After: newly registered `SimpleQueue[str]`.
        """
        q: queue.SimpleQueue[str] = queue.SimpleQueue()
        with self._lock:
            self._subscribers.append(q)
        return q

    def verify_token(
        self,
        token: CrossBankAlertMessage,
        *,
        as_of_time: Optional[datetime] = None,
    ) -> None:
        """
        Authenticate `token_mac` and enforce strict TTL expiration on an incoming alert token.

        Use: Blocks forged or expired cross-bank tokens before touching local DB or account holds.
        How it works: Recomputes canonical HMAC-SHA256 with `source_bank`'s key, compares via
                      constant-time `hmac.compare_digest`, and asserts `now <= token.expires_at`.
        Concepts: Constant-time MAC verification + bounded replay window enforcement.
        Places used: `AlertService.ingest_token()`, Stage 5 security tests.
        Output: Before: `CrossBankAlertMessage`. After: `None` (valid) or raises `ValueError`.
        """
        hmac_secret = self.settings.interbank_hmac_keys.get(token.source_bank)
        if not hmac_secret:
            raise ValueError(f"invalid_token_mac: unknown source bank HMAC key '{token.source_bank.value}'.")
        fields = {
            "alert_id": token.alert_id,
            "pattern_type": token.pattern_type.value,
            "source_bank": token.source_bank.value,
            "target_bank": token.target_bank.value,
            "target_account_ids": sorted(set(token.target_account_ids)),
            "hop_index": token.hop_index,
            "issued_at": token.issued_at.strftime("%Y-%m-%d %H:%M:%S"),
            "expires_at": token.expires_at.strftime("%Y-%m-%d %H:%M:%S"),
            "alert_floor_inr": token.alert_floor_inr,
            "correlation_token_id": token.correlation_token_id,
        }
        expected_mac = sign_cross_bank_alert_mac(hmac_secret, fields)
        if not hmac.compare_digest(expected_mac, token.token_mac):
            raise ValueError("invalid_token_mac: HMAC verification failed.")

        now = as_of_time or token.issued_at
        if now > token.expires_at:
            raise ValueError("expired_alert_token: alert TTL has expired.")

    def _publish_ephemeral(self, token: CrossBankAlertMessage) -> None:
        """
        Publish serialized minimal alert payload to in-process queues and optional `REDIS_URL`.

        Use: Delivers best-effort notifications after SQLite persistence is staged.
        How it works: Pushes JSON onto all local `SimpleQueue` listeners and optionally calls Redis
                      `PUBLISH fedshield:cross_bank_alerts` (safely catching offline Redis errors).
        Concepts: Ephemeral pub/sub separated cleanly from SQLite source of truth.
        Places used: `AlertService.ingest_token()`.
        Output: Before: validated token. After: non-blocking broadcast to subscribers.
        """
        msg_json = token.model_dump_json()
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            q.put(msg_json)

        if self.settings.redis_url:
            try:
                import redis

                client = redis.from_url(self.settings.redis_url, socket_connect_timeout=0.25)
                client.publish("fedshield:cross_bank_alerts", msg_json)
            except Exception:
                # Documented Stretch ephemeral channel: never block SQLite truth if Redis is offline
                pass

    def ingest_token(
        self,
        db: Session,
        token: CrossBankAlertMessage,
        *,
        privacy_scope: PrivacyScope,
        as_of_time: Optional[datetime] = None,
    ) -> dict[str, object]:
        """
        Verify, deduplicate, persist, and apply Contract N precautionary holds for one alert token.

        Use: Executes receiving-bank local alert acceptance without exposing cross-bank ledgers.
        How it works: Validates MAC & expiry via `verify_token()`, checks replay `(alert_id, target_bank)`,
                      filters `target_account_ids` strictly to accounts owned by `target_bank`, inserts
                      `CrossBankAlert`, adds `CROSS_BANK_ALERT` `HELD` holds, and broadcasts message.
        Concepts: Replay-protected minimal cross-bank hold propagation (`FROZEN > HELD > ACTIVE`).
        Places used: `AlertService.dispatch_alert_tokens()`, Stage 5/8 security tests.
        Output: Before: signed `CrossBankAlertMessage`. After: status dict (`persisted` vs `duplicate_replay_ignored`).
        """
        self.verify_token(token, as_of_time=as_of_time)

        existing = db.scalars(
            select(CrossBankAlert).where(
                CrossBankAlert.alert_id == token.alert_id,
                CrossBankAlert.target_bank == token.target_bank.value,
            )
        ).first()
        if existing is not None:
            return {"alert_id": token.alert_id, "status": "duplicate_replay_ignored"}

        owned_accts = db.scalars(
            select(Account).where(
                Account.bank_id == token.target_bank.value,
                Account.account_id.in_(set(token.target_account_ids)),
            )
        ).all()
        owned_ids = sorted(a.account_id for a in owned_accts)
        if not owned_ids:
            raise ValueError(f"No owned accounts at target_bank '{token.target_bank.value}' for alert.")

        row = CrossBankAlert(
            alert_id=token.alert_id,
            pattern_type=token.pattern_type.value,
            source_bank=token.source_bank.value,
            target_bank=token.target_bank.value,
            target_account_ids_json=json.dumps(owned_ids),
            hop_index=token.hop_index,
            issued_at=token.issued_at,
            expires_at=token.expires_at,
            alert_floor_inr=token.alert_floor_inr,
            severity=token.severity.value,
            correlation_token_id=token.correlation_token_id,
            token_mac=token.token_mac,
            privacy_scope=privacy_scope.value,
            status="ACTIVE",
        )
        db.add(row)
        db.flush()

        for acct in owned_accts:
            self.mock_bank.add_hold_reason(
                db,
                acct,
                reason_type="CROSS_BANK_ALERT",
                target_status=AccountStatus.HELD,
                source_ref=token.alert_id,
                now=as_of_time or token.issued_at,
            )
        self._publish_ephemeral(token)
        return {"alert_id": token.alert_id, "status": "persisted", "held_accounts": owned_ids}

    def dispatch_alert_tokens(
        self,
        db: Session,
        tokens: list[CrossBankAlertMessage],
        *,
        privacy_scope: PrivacyScope,
    ) -> list[str]:
        """
        Verify and ingest all outbound tokens emitted during `/transactions/score`.

        Use: Called post-scoring before DB commit in `transactions.py`.
        How it works: Iterates over `tokens`, invokes `ingest_token()`, and returns accepted alert IDs.
        Concepts: Atomic multi-target alert dispatch.
        Places used: `transactions.py` (`POST /transactions/score`).
        Output: Before: list of `CrossBankAlertMessage`. After: list of dispatched alert ID strings.
        """
        dispatched: list[str] = []
        for tok in tokens:
            res = self.ingest_token(db, tok, privacy_scope=privacy_scope, as_of_time=tok.issued_at)
            dispatched.append(str(res["alert_id"]))
        return dispatched

    def expire_overdue_alerts(
        self,
        db: Session,
        *,
        target_bank: BankId,
        as_of_time: Optional[datetime] = None,
    ) -> int:
        """
        Expire overdue `ACTIVE` alerts addressed to `target_bank` and release their alert holds.

        Use: Prevents stale alert holds past the `300s` TTL from lingering on accounts.
        How it works: Queries `ACTIVE` alerts with `expires_at < ts`, marks `"EXPIRED"`,
                      and resolves their `CROSS_BANK_ALERT` `AccountHoldReason` rows cleanly.
        Concepts: Time-bounded alert lifecycle (`FROZEN > HELD > ACTIVE` preserved).
        Places used: `list_alerts_for_bank()`, Stage 5 tests.
        Output: Before: active alerts. After: integer count of newly expired alerts.
        """
        ts = as_of_time or utc_now_naive()
        overdue = db.scalars(
            select(CrossBankAlert).where(
                CrossBankAlert.target_bank == target_bank.value,
                CrossBankAlert.status == "ACTIVE",
                CrossBankAlert.expires_at < ts,
            )
        ).all()
        count = 0
        for row in overdue:
            row.status = "EXPIRED"
            for acct_id in json.loads(row.target_account_ids_json):
                self.mock_bank.resolve_hold_reasons(
                    db,
                    str(acct_id),
                    source_ref=row.alert_id,
                    resolved_by="ALERT_TTL_REAPER",
                    reason_type="CROSS_BANK_ALERT",
                    now=ts,
                )
            count += 1
        db.flush()
        return count

    def list_alerts_for_bank(
        self,
        db: Session,
        auth_bank: BankId,
        *,
        status_filter: Optional[str] = None,
        as_of_time: Optional[datetime] = None,
    ) -> list[AlertOut]:
        """
        List cross-bank alerts addressed strictly to `auth_bank` with redaction guaranteed.

        Use: Backs bank-scoped `GET /alerts` without exposing unrelated external accounts.
        How it works: Optionally expires overdue alerts when `as_of_time` is provided, queries
                      `target_bank == auth_bank.value`, double-filters account ownership, returns `AlertOut`.
        Concepts: Mandatory cross-bank output redaction.
        Places used: `accounts_alerts.py` (`GET /alerts`), Dashboard Alerts view.
        Output: Before: bank identity + optional filter. After: list of redacted `AlertOut`.
        """
        if as_of_time is not None:
            if self.expire_overdue_alerts(db, target_bank=auth_bank, as_of_time=as_of_time) > 0:
                db.commit()

        stmt = (
            select(CrossBankAlert)
            .where(CrossBankAlert.target_bank == auth_bank.value)
            .order_by(desc(CrossBankAlert.issued_at), desc(CrossBankAlert.id))
        )
        if status_filter is not None:
            stmt = stmt.where(CrossBankAlert.status == status_filter)
        rows = db.scalars(stmt).all()

        out: list[AlertOut] = []
        for r in rows:
            raw_targets = json.loads(r.target_account_ids_json)
            owned_targets = sorted(
                set(
                    db.scalars(
                        select(Account.account_id).where(
                            Account.bank_id == auth_bank.value,
                            Account.account_id.in_(set(raw_targets)),
                        )
                    ).all()
                )
            )
            out.append(
                AlertOut(
                    alert_id=r.alert_id,
                    pattern_type=AlertPatternType(r.pattern_type),
                    source_bank=BankId(r.source_bank),
                    target_bank=BankId(r.target_bank),
                    target_account_ids=owned_targets,
                    hop_index=r.hop_index,
                    issued_at=r.issued_at.strftime("%Y-%m-%d %H:%M:%S"),
                    expires_at=r.expires_at.strftime("%Y-%m-%d %H:%M:%S"),
                    alert_floor_inr=r.alert_floor_inr,
                    severity=RiskLevel(r.severity),
                    correlation_token_id=r.correlation_token_id,
                    status=r.status,
                    privacy_scope=PrivacyScope(r.privacy_scope),
                )
            )
        return out

    def resolve_alert(
        self,
        db: Session,
        auth_bank: BankId,
        alert_id: str,
        *,
        resolved_by: str,
        confirm_fraud: bool = False,
        note: Optional[str] = None,
        as_of_time: Optional[datetime] = None,
    ) -> dict[str, object]:
        """
        Resolve a `target_bank` alert and release or escalate precautionary account holds.

        Use: Backs `POST /alerts/{alert_id}/resolve`.
        How it works: Finds alert for `(alert_id, auth_bank)`, raises 403/404 cleanly if missing
                      or owned by another bank, releases `CROSS_BANK_ALERT` hold reason, optionally
                      applies `CONFIRMED_FRAUD_FREEZE` `FROZEN`, and recomputes account statuses.
        Concepts: Bank-scoped alert resolution preserving concurrent holds (`FROZEN > HELD > ACTIVE`).
        Places used: `accounts_alerts.py` (`POST /alerts/{id}/resolve`), Stage 5 tests.
        Output: Before: active alert row. After: resolution summary dict.
        """
        from fastapi import HTTPException, status

        ts = as_of_time or utc_now_naive()
        target_row = db.scalars(
            select(CrossBankAlert).where(
                CrossBankAlert.alert_id == alert_id,
                CrossBankAlert.target_bank == auth_bank.value,
            )
        ).first()
        if target_row is None:
            any_row = db.scalars(select(CrossBankAlert).where(CrossBankAlert.alert_id == alert_id)).first()
            if any_row is not None:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Cross-bank access denied: alert is addressed to another bank.",
                )
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found.")

        if target_row.status != "ACTIVE":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Alert '{alert_id}' is already in status '{target_row.status}'.",
            )

        target_row.status = "RESOLVED_CONFIRMED_FRAUD" if confirm_fraud else "RESOLVED_FALSE_POSITIVE"
        target_row.resolved_by = resolved_by
        target_row.resolved_at = ts
        target_row.resolution_note = note

        updated_accounts: dict[str, str] = {}
        for acct_id in json.loads(target_row.target_account_ids_json):
            acct = db.get(Account, str(acct_id))
            if acct is None or acct.bank_id != auth_bank.value:
                continue
            new_st = self.mock_bank.resolve_hold_reasons(
                db,
                acct.account_id,
                source_ref=alert_id,
                resolved_by=resolved_by,
                reason_type="CROSS_BANK_ALERT",
                now=ts,
            )
            if confirm_fraud:
                new_st = self.mock_bank.add_hold_reason(
                    db,
                    acct,
                    reason_type="CONFIRMED_FRAUD_FREEZE",
                    target_status=AccountStatus.FROZEN,
                    source_ref=alert_id,
                    now=ts,
                )
            updated_accounts[acct.account_id] = new_st.value

        db.commit()
        return {
            "alert_id": alert_id,
            "target_bank": auth_bank.value,
            "status": target_row.status,
            "account_statuses": updated_accounts,
        }
