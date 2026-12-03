"""
graph_engine.py — Bounded NetworkX sliding-window graph detection and minimal token generator.

What this file does:
    Evaluates structural fraud patterns (`CROSS_BANK_FAN_OUT`, `LOCAL_FAN_IN`, `MULE_CHAIN_HOP`
    in `bank_local_alert_relay` mode, or `GLOBAL_FAN_IN_SIM`/`MULE_CHAIN_SIM` in explicit
    opt-in `centralized_graph_sim` mode), returning bounded `graph_signal in [0.0, 1.0]`,
    rule-derived indicators, and HMAC-signed minimized `CrossBankAlertMessage` tokens.

Overall design:
    - In `bank_local_alert_relay` mode (default), inspects strictly `ledger_bank_id == auth_bank`
      300s transactions plus incoming unexpired `CrossBankAlert` rows addressed to `auth_bank`,
      plus routing directory `(account_id -> bank_id)` lookups only. Zero cross-bank raw TX reads.
    - Temporarily adds the candidate transaction edge pre-commit so 3rd/4th fan-out legs and
      pass-through mule hops trigger immediately upon arrival.
    - Computes mule pass-through retention strictly using `max(alert_floor_inr, local_settled_inflow)`
      and `>= 0.80` ratio, never placing exact external rupee amounts into cross-bank tokens.

Elements:
    GraphEvaluationResult
    compute_correlation_token_id, sign_cross_bank_alert_mac
    GraphEngineService (evaluate_candidate)

Final output:
    `GraphEvaluationResult` consumed by `transactions.py` and `alerts.py`.
"""

from dataclasses import dataclass, field
from datetime import timedelta
import hashlib
import hmac
import json
from typing import Optional
import uuid

import networkx as nx
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import AppSettings
from shared.db_models import Account, CrossBankAlert, Transaction
from shared.schemas import (
    AlertPatternType,
    BankId,
    CrossBankAlertMessage,
    GraphMode,
    LedgerEntryRole,
    PrivacyScope,
    RawTransactionIn,
    RiskLevel,
    select_alert_floor_inr,
)


def compute_correlation_token_id(secret_key: str, source_bank: BankId, alert_id: str, trigger_tx_id: str) -> str:
    """
    Generate an opaque keyed correlation token ID hiding raw originating transaction IDs.

    Use: Preserves audit linkability at `source_bank` without exposing raw TX IDs externally.
    How it works: Computes HMAC-SHA256 over `(source_bank, alert_id, trigger_tx_id)` using
                  the source bank's secret key.
    Concepts: Cryptographic pseudonymization for cross-bank data minimization.
    Places used: `GraphEngineService.evaluate_candidate()`.
    Output: Before: alert + trigger TX identifiers. After: hex digest correlation ID string.
    """
    msg = f"{source_bank.value}|{alert_id}|{trigger_tx_id}".encode("utf-8")
    return "corr-" + hmac.new(secret_key.encode("utf-8"), msg, hashlib.sha256).hexdigest()[:32]


def sign_cross_bank_alert_mac(secret_key: str, token_fields: dict[str, object]) -> str:
    """
    Compute HMAC-SHA256 integrity signature over minimized `CrossBankAlertMessage` payload fields.

    Use: Authenticates inter-bank alert origin and detects tampered tokens on arrival.
    How it works: Serializes canonical fields (`alert_id`, `pattern_type`, banks, sorted
                  `target_account_ids`, `hop_index`, ISO timestamps, `alert_floor_inr`,
                  `correlation_token_id`) into HMAC-SHA256.
    Concepts: Symmetric message authentication code for inter-bank alert tokens.
    Places used: `GraphEngineService` (signing) and `AlertService` (verification).
    Output: Before: dict of alert fields + bank HMAC secret. After: 64-char SHA-256 hex digest.
    """
    accts = ",".join(sorted(str(a) for a in token_fields["target_account_ids"]))  # type: ignore[arg-type]
    canonical = "|".join(
        [
            str(token_fields["alert_id"]),
            str(token_fields["pattern_type"]),
            str(token_fields["source_bank"]),
            str(token_fields["target_bank"]),
            accts,
            str(token_fields["hop_index"]),
            str(token_fields["issued_at"]),
            str(token_fields["expires_at"]),
            str(token_fields["alert_floor_inr"]),
            str(token_fields["correlation_token_id"]),
        ]
    ).encode("utf-8")
    return hmac.new(secret_key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class GraphEvaluationResult:
    """
    Bounded rule/graph signal, observed indicators, and outbound alert tokens for one TX.

    Use: Separates structural graph signals from ML `fraud_risk_score`.
    What this class contains: Clamped `graph_signal`, indicator tags, `CrossBankAlertMessage` list, scope.
    Technologies used and why: Frozen `@dataclass` guaranteeing immutable stage outputs.
    Key design and overall design: Caps `graph_signal` in `[0.0, 1.0]`.
    """

    graph_signal: float
    observed_indicators: list[str] = field(default_factory=list)
    alert_tokens: list[CrossBankAlertMessage] = field(default_factory=list)
    privacy_scope: PrivacyScope = PrivacyScope.BANK_LOCAL


class GraphEngineService:
    """
    Sliding-window NetworkX structural detector supporting bank-local relay and pooled simulation.

    Use: Replaces Stage 3 `graph_signal=0.0` stub for fan-out, local fan-in, and mule relays.
    What this class contains: Mode-dispatched 300s graph builders (`bank_local` vs. `centralized_sim`).
    Technologies used and why: NetworkX `MultiDiGraph` over local 300s sliding windows.
    Key design and overall design: Never reads cross-bank raw TX rows in `bank_local_alert_relay` mode.
    """

    def _build_signed_token(
        self,
        settings: AppSettings,
        *,
        pattern_type: AlertPatternType,
        source_bank: BankId,
        target_bank: BankId,
        target_account_ids: list[str],
        hop_index: int,
        payload: RawTransactionIn,
        alert_floor_inr: int,
        severity: RiskLevel,
    ) -> CrossBankAlertMessage:
        """
        Construct and HMAC-sign a minimized `CrossBankAlertMessage` token.

        Use: Centralizes correlation ID pseudonymization, 300s expiry, and MAC signing.
        How it works: Builds UUID alert ID, computes `expires_at = issued_at + ttl`, signs
                      `correlation_token_id` and `token_mac` with `source_bank`'s HMAC secret.
        Concepts: Minimal token construction adhering to Section 2.3 invariants.
        Places used: `GraphEngineService._eval_bank_local_relay()` and `_eval_centralized_sim()`.
        Output: Before: alert attributes. After: signed `CrossBankAlertMessage`.
        """
        alert_id = f"ALT-{uuid.uuid4().hex[:12]}"
        issued_at = payload.timestamp
        expires_at = issued_at + timedelta(seconds=settings.policy.alert_ttl_seconds)
        hmac_secret = settings.interbank_hmac_keys[source_bank]
        corr_id = compute_correlation_token_id(
            hmac_secret, source_bank, alert_id, payload.transaction_id
        )
        sorted_targets = sorted(set(target_account_ids))
        token_fields = {
            "alert_id": alert_id,
            "pattern_type": pattern_type.value,
            "source_bank": source_bank.value,
            "target_bank": target_bank.value,
            "target_account_ids": sorted_targets,
            "hop_index": hop_index,
            "issued_at": issued_at.strftime("%Y-%m-%d %H:%M:%S"),
            "expires_at": expires_at.strftime("%Y-%m-%d %H:%M:%S"),
            "alert_floor_inr": alert_floor_inr,
            "correlation_token_id": corr_id,
        }
        mac = sign_cross_bank_alert_mac(hmac_secret, token_fields)
        return CrossBankAlertMessage(
            alert_id=alert_id,
            pattern_type=pattern_type,
            source_bank=source_bank,
            target_bank=target_bank,
            target_account_ids=sorted_targets,
            hop_index=hop_index,
            issued_at=issued_at,
            expires_at=expires_at,
            alert_floor_inr=alert_floor_inr,
            severity=severity,
            correlation_token_id=corr_id,
            token_mac=mac,
        )

    def _lookup_account_banks(self, db: Session, account_ids: list[str]) -> dict[str, BankId]:
        """
        Query strictly the routing directory mapping (`account_id -> bank_id`) with zero PII/balance reads.

        Use: Routes cross-bank alert tokens only to verified target-bank accounts.
        How it works: Executes `SELECT Account.account_id, Account.bank_id` over `account_ids`.
        Concepts: Minimal routing-directory lookup permitted by Section 2.1 table.
        Places used: `GraphEngineService.evaluate_candidate()`.
        Output: Before: account ID list. After: dict mapping account ID to `BankId`.
        """
        if not account_ids:
            return {}
        rows = db.execute(
            select(Account.account_id, Account.bank_id).where(Account.account_id.in_(set(account_ids)))
        ).all()
        return {str(aid): BankId(str(bid)) for aid, bid in rows}

    def _eval_bank_local_relay(
        self,
        db: Session,
        settings: AppSettings,
        auth_bank: BankId,
        payload: RawTransactionIn,
        receiver_bank_id: BankId,
    ) -> GraphEvaluationResult:
        """
        Evaluate privacy-preserving bank-local 300s graph and alert relay without cross-bank TX reads.

        Use: Implements `M3_POLICY_BANK_LOCAL_GRAPH` (`PrivacyScope.BANK_LOCAL`).
        How it works: Queries strictly `ledger_bank_id == auth_bank` rows in `[ts - 300s, ts]`
                      plus active incoming `CrossBankAlert` rows for `target_bank == auth_bank`,
                      detects bank-local fan-out (>=3 receivers, >=10k INR, >=1 external receiver),
                      local fan-in (>=3 visible local senders -> receiver), and bucketed `MULE_CHAIN_HOP`
                      (>=0.80 * max(alert_floor_inr, local_settled_inflow)), emitting signed tokens.
        Concepts: Zero cross-bank raw transaction access + temporary candidate edge injection.
        Places used: `GraphEngineService.evaluate_candidate()`.
        Output: Before: candidate TX + bank silo DB state. After: `GraphEvaluationResult`.
        """
        ts_end = payload.timestamp
        ts_start = ts_end - timedelta(seconds=settings.policy.graph_window_seconds)
        bank_str = auth_bank.value

        # Strictly local ledger query: ledger_bank_id == bank_str (ORIGINATED or RECEIVED_SETTLED_LOCAL)
        local_stmt = select(
            Transaction.transaction_id,
            Transaction.sender_account_id,
            Transaction.receiver_account_id,
            Transaction.amount,
            Transaction.entry_role,
            Transaction.timestamp,
        ).where(
            Transaction.ledger_bank_id == bank_str,
            Transaction.timestamp >= ts_start,
            Transaction.timestamp <= ts_end,
            Transaction.transaction_id != payload.transaction_id,
        )
        local_rows = db.execute(local_stmt).all()

        graph = nx.MultiDiGraph()
        settled_local_inflow = 0.0
        for row in local_rows:
            if row.entry_role == LedgerEntryRole.ORIGINATED.value:
                graph.add_edge(
                    row.sender_account_id,
                    row.receiver_account_id,
                    amount=float(row.amount),
                    timestamp=row.timestamp,
                )
            elif (
                row.entry_role == LedgerEntryRole.RECEIVED_SETTLED_LOCAL.value
                and row.receiver_account_id == payload.sender_account_id
            ):
                settled_local_inflow += float(row.amount)

        # Temporarily insert candidate outgoing edge pre-commit
        graph.add_edge(
            payload.sender_account_id,
            payload.receiver_account_id,
            amount=float(payload.amount),
            timestamp=payload.timestamp,
        )

        signal = 0.0
        indicators: list[str] = []
        emitted_tokens: list[CrossBankAlertMessage] = []

        # 1) Bank-local Fan-Out with external cross-bank alert relay
        out_edges = list(graph.out_edges(payload.sender_account_id, data=True))
        distinct_receivers = {v for _u, v, _d in out_edges}
        total_out = sum(float(d["amount"]) for _u, _v, d in out_edges)
        if len(distinct_receivers) >= 3 and total_out >= 10_000.0:
            routing = self._lookup_account_banks(db, list(distinct_receivers))
            by_ext_bank: dict[BankId, list[str]] = {}
            amount_by_ext_bank: dict[BankId, float] = {}
            for _u, recv_id, edata in out_edges:
                rb = routing.get(recv_id)
                if rb is not None and rb != auth_bank:
                    by_ext_bank.setdefault(rb, []).append(recv_id)
                    amount_by_ext_bank[rb] = amount_by_ext_bank.get(rb, 0.0) + float(edata["amount"])
            if by_ext_bank:
                signal += settings.policy.graph_signal_fan_out
                indicators.append(
                    f"CROSS_BANK_FAN_OUT(receivers={len(distinct_receivers)},total_inr={int(total_out)})"
                )
                for target_b, accts in sorted(by_ext_bank.items(), key=lambda x: x[0].value):
                    target_sum = max(10_000.0, amount_by_ext_bank[target_b])
                    emitted_tokens.append(
                        self._build_signed_token(
                            settings,
                            pattern_type=AlertPatternType.CROSS_BANK_FAN_OUT,
                            source_bank=auth_bank,
                            target_bank=target_b,
                            target_account_ids=accts,
                            hop_index=1,
                            payload=payload,
                            alert_floor_inr=select_alert_floor_inr(target_sum),
                            severity=RiskLevel.HIGH,
                        )
                    )

        # 2) Local Fan-In strictly over visible local edges at auth_bank
        in_edges = list(graph.in_edges(payload.receiver_account_id, data=True))
        distinct_local_senders = {u for u, _v, _d in in_edges}
        if len(distinct_local_senders) >= 3:
            signal += settings.policy.graph_signal_local_fan_in
            indicators.append(f"LOCAL_FAN_IN(senders={len(distinct_local_senders)})")

        # 3) Decentralized Mule Chain Relay (using active incoming alerts addressed to auth_bank + bucket rule)
        if receiver_bank_id != auth_bank:
            active_alerts = db.scalars(
                select(CrossBankAlert).where(
                    CrossBankAlert.target_bank == bank_str,
                    CrossBankAlert.status == "ACTIVE",
                    CrossBankAlert.issued_at <= ts_end,
                    CrossBankAlert.expires_at >= ts_end,
                    CrossBankAlert.hop_index < 3,
                )
            ).all()
            matching_alerts = [
                a for a in active_alerts if payload.sender_account_id in a.target_account_ids_json
            ]
            # Parse JSON cleanly to prevent substring false-match!
            verified_alerts: list[CrossBankAlert] = []
            for alert_row in matching_alerts:
                accts_list = json.loads(alert_row.target_account_ids_json)
                if payload.sender_account_id in accts_list:
                    verified_alerts.append(alert_row)

            for alert_row in verified_alerts:
                ref_inflow = max(float(alert_row.alert_floor_inr), settled_local_inflow)
                if payload.amount >= settings.policy.mule_retention_ratio * ref_inflow:
                    signal += settings.policy.graph_signal_mule_hop
                    next_hop = alert_row.hop_index + 1
                    indicators.append(
                        f"MULE_CHAIN_HOP(hop={next_hop},alert_floor={alert_row.alert_floor_inr})"
                    )
                    emitted_tokens.append(
                        self._build_signed_token(
                            settings,
                            pattern_type=AlertPatternType.MULE_CHAIN_HOP,
                            source_bank=auth_bank,
                            target_bank=receiver_bank_id,
                            target_account_ids=[payload.receiver_account_id],
                            hop_index=next_hop,
                            payload=payload,
                            alert_floor_inr=select_alert_floor_inr(max(10_000.0, float(payload.amount))),
                            severity=RiskLevel.CRITICAL if next_hop >= 2 else RiskLevel.HIGH,
                        )
                    )
                    break

        clamped = min(settings.policy.graph_signal_max, max(0.0, signal))
        return GraphEvaluationResult(
            graph_signal=clamped,
            observed_indicators=indicators,
            alert_tokens=emitted_tokens,
            privacy_scope=PrivacyScope.BANK_LOCAL,
        )

    def _eval_centralized_sim(
        self,
        db: Session,
        settings: AppSettings,
        auth_bank: BankId,
        payload: RawTransactionIn,
        receiver_bank_id: BankId,
    ) -> GraphEvaluationResult:
        """
        Opt-in non-private centralized simulation across all 5 banks (`M4_POLICY_CENTRALIZED_GRAPH_SIM`).

        Use: Experimental upper-bound simulation benchmark explicitly tagged `NON_PRIVATE_CENTRALIZED_SIMULATION`.
        How it works: Pools `ORIGINATED` edges across all banks over 300s + candidate edge, checks
                      global multi-bank fan-in (>=3 senders across >=2 banks) and multi-hop mule chains
                      (`Victim -> Mule A -> Mule B -> Consolidator` preserving Contract N victim safety).
        Concepts: Explicit non-private centralized graph comparison (`[Stretch]`).
        Places used: `GraphEngineService.evaluate_candidate()` when `graph_mode == CENTRALIZED_GRAPH_SIM`.
        Output: Before: pooled 300s edges. After: `GraphEvaluationResult` tagged non-private.
        """
        ts_end = payload.timestamp
        ts_start = ts_end - timedelta(seconds=settings.policy.graph_window_seconds)
        rows = db.execute(
            select(
                Transaction.origin_bank_id,
                Transaction.sender_account_id,
                Transaction.receiver_account_id,
                Transaction.amount,
                Transaction.timestamp,
            ).where(
                Transaction.entry_role == LedgerEntryRole.ORIGINATED.value,
                Transaction.timestamp >= ts_start,
                Transaction.timestamp <= ts_end,
                Transaction.transaction_id != payload.transaction_id,
            )
        ).all()

        graph = nx.MultiDiGraph()
        for r in rows:
            graph.add_edge(
                r.sender_account_id,
                r.receiver_account_id,
                amount=float(r.amount),
                timestamp=r.timestamp,
                origin_bank=r.origin_bank_id,
            )
        graph.add_edge(
            payload.sender_account_id,
            payload.receiver_account_id,
            amount=float(payload.amount),
            timestamp=payload.timestamp,
            origin_bank=auth_bank.value,
        )

        signal = 0.0
        indicators: list[str] = []
        emitted_tokens: list[CrossBankAlertMessage] = []

        # Pooled Global Fan-In -> receiver (excluding victim senders)
        in_edges = list(graph.in_edges(payload.receiver_account_id, data=True))
        sender_banks = {d["origin_bank"] for _u, _v, d in in_edges}
        distinct_senders = {u for u, _v, _d in in_edges}
        if len(distinct_senders) >= 3 and len(sender_banks) >= 2:
            signal += settings.policy.graph_signal_local_fan_in
            indicators.append(f"GLOBAL_FAN_IN_SIM(senders={len(distinct_senders)},banks={len(sender_banks)})")
            if receiver_bank_id != auth_bank:
                total_in = max(10_000.0, sum(float(d["amount"]) for _u, _v, d in in_edges))
                emitted_tokens.append(
                    self._build_signed_token(
                        settings,
                        pattern_type=AlertPatternType.GLOBAL_FAN_IN_SIM,
                        source_bank=auth_bank,
                        target_bank=receiver_bank_id,
                        target_account_ids=[payload.receiver_account_id],
                        hop_index=1,
                        payload=payload,
                        alert_floor_inr=select_alert_floor_inr(total_in),
                        severity=RiskLevel.HIGH,
                    )
                )

        # Pooled multi-hop pass-through detection targeting downstream mules/consolidator only (never origin victim)
        prior_in_edges = [
            (u, d)
            for u, _v, d in graph.in_edges(payload.sender_account_id, data=True)
            if d["timestamp"] <= payload.timestamp
            and payload.amount >= settings.policy.mule_retention_ratio * float(d["amount"])
        ]
        if prior_in_edges and receiver_bank_id != auth_bank:
            signal += settings.policy.graph_signal_mule_hop
            indicators.append("MULE_CHAIN_SIM(downstream_pass_through=true)")
            emitted_tokens.append(
                self._build_signed_token(
                    settings,
                    pattern_type=AlertPatternType.MULE_CHAIN_SIM,
                    source_bank=auth_bank,
                    target_bank=receiver_bank_id,
                    target_account_ids=[payload.receiver_account_id],
                    hop_index=2,
                    payload=payload,
                    alert_floor_inr=select_alert_floor_inr(max(10_000.0, float(payload.amount))),
                    severity=RiskLevel.CRITICAL,
                )
            )

        clamped = min(settings.policy.graph_signal_max, max(0.0, signal))
        return GraphEvaluationResult(
            graph_signal=clamped,
            observed_indicators=indicators,
            alert_tokens=emitted_tokens,
            privacy_scope=PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION,
        )

    def evaluate_candidate(
        self,
        db: Session,
        settings: AppSettings,
        auth_bank: BankId,
        payload: RawTransactionIn,
        receiver_bank_id: BankId,
        *,
        mode_override: Optional[GraphMode] = None,
    ) -> GraphEvaluationResult:
        """
        Dispatch candidate transaction through active graph evaluation mode cleanly.

        Use: Single entrypoint called by `/transactions/score` and `live_eval.py` ablations.
        How it works: Selects `disabled`, `bank_local_alert_relay`, or `centralized_graph_sim`.
        Concepts: Clean separation between privacy-preserving default and opt-in simulation mode.
        Places used: `transactions.py`, `live_eval.py`, Stage 5/6 tests.
        Output: Before: transaction + DB silo state. After: bounded `GraphEvaluationResult`.
        """
        mode = mode_override or settings.graph_mode
        if mode == GraphMode.DISABLED:
            return GraphEvaluationResult(
                graph_signal=0.0,
                observed_indicators=[],
                alert_tokens=[],
                privacy_scope=PrivacyScope.BANK_LOCAL,
            )
        if mode == GraphMode.BANK_LOCAL_ALERT_RELAY:
            return self._eval_bank_local_relay(db, settings, auth_bank, payload, receiver_bank_id)
        return self._eval_centralized_sim(db, settings, auth_bank, payload, receiver_bank_id)
