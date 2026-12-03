"""
decision_policy.py — Operational decision policy separated from immutable model thresholds.

What this file does:
    Evaluates application operational actions (`APPROVE`, `STEP_UP`, `HOLD`, `BLOCK`)
    and `TransactionStatus` from the ML sigmoid ranking score combined with bounded
    `graph_signal` (`[0.0, 1.0]`), keeping `policy-v1.0.0` explicitly distinct from
    validation-calibrated model thresholds.

Overall design:
    - Enforces `graph_signal in [0.0, 1.0]` and `fraud_risk_score in [0.0, 1.0]`
      before computing `risk_score = min(1.0, fraud_risk_score + graph_weight * graph_signal)`.
    - Documents that the `0.40 / 0.70 / 0.90` policy bands are unvalidated demo heuristics
      separately evaluated in `evaluation/live_eval.py` ablations (`M1`..`M4`).

Elements:
    PolicyEvaluationResult
    DecisionPolicyService (evaluate_policy)

Final output:
    `PolicyEvaluationResult` dataclass passed into persistence and `TransactionDecisionOut`.
"""

from dataclasses import dataclass

from backend.app.config import DecisionPolicyConfig
from shared.schemas import DecisionType, RiskLevel, TransactionStatus


@dataclass(frozen=True)
class PolicyEvaluationResult:
    """
    Immutable output of the application decision policy layer.

    Use: Carries bounded graph score, combined risk score, action band, and TX status.
    What this class contains: Scalar scores, `DecisionType`, `RiskLevel`, `TransactionStatus`.
    Technologies used and why: Frozen `@dataclass` for deterministic test assertions.
    Key design and overall design: Kept strictly distinct from `ModelOutputBlock`.
    """

    fraud_risk_score: float
    graph_signal: float
    graph_weight: float
    risk_score: float
    decision: DecisionType
    risk_level: RiskLevel
    initial_transaction_status: TransactionStatus
    decision_policy_version: str


class DecisionPolicyService:
    """
    Deterministic policy-band evaluator applying operational rules after model scoring.

    Use: Maps `(fraud_risk_score, graph_signal, graph_weight)` into `APPROVE/STEP_UP/HOLD/BLOCK`.
    What this class contains: Immutable `DecisionPolicyConfig` threshold cutoffs (`0.40/0.70/0.90`).
    Technologies used and why: Pure Python comparisons over bounded finite floats.
    Key design and overall design: Explicit clamping prevents score overflow past `1.0`.
    """

    def __init__(self, policy_config: DecisionPolicyConfig) -> None:
        """
        Store versioned policy cutoffs for consistent operational mapping.

        Use: Instantiated once during app startup and injected on `app.state`.
        How it works: Binds `self.config = policy_config`.
        Concepts: Explicit policy versioning separated from ML calibration.
        Places used: `backend/app/main.py`, `backend/app/routers/transactions.py`, tests.
        Output: Before: `DecisionPolicyConfig`. After: ready `DecisionPolicyService`.
        """
        self.config = policy_config

    def evaluate_policy(
        self,
        fraud_risk_score: float,
        *,
        graph_signal: float = 0.0,
        graph_weight: float = 0.0,
    ) -> PolicyEvaluationResult:
        """
        Combine calibrated ML ranking score with bounded graph signal and classify band.

        Use: Produces operational action (`APPROVE`/`STEP_UP`/`HOLD`/`BLOCK`) and initial TX status.
        How it works: Validates `fraud_risk_score` and `graph_weight`, clamps `graph_signal` to
                      `[0.0, 1.0]`, computes `risk_score = min(1.0, fraud_risk_score + w * g)`,
                      and selects the operational tier using `[0.40, 0.70, 0.90)` boundaries.
        Concepts: Bounded linear policy lifting (`risk_score <= 1.0`) over discrete heuristics.
        Places used: `transactions.py` (`POST /transactions/score`, `score-features`), tests.
        Output: Before: float scores + weight. After: `PolicyEvaluationResult`.
        """
        if not 0.0 <= fraud_risk_score <= 1.0:
            raise ValueError(f"fraud_risk_score out of [0, 1]: {fraud_risk_score}")
        if not 0.0 <= graph_weight <= 1.0:
            raise ValueError(f"graph_weight out of [0, 1]: {graph_weight}")
        clamped_graph = max(0.0, min(self.config.graph_signal_max, float(graph_signal)))
        combined = min(1.0, float(fraud_risk_score) + float(graph_weight) * clamped_graph)

        if combined < self.config.approve_upper:
            decision = DecisionType.APPROVE
            risk_level = RiskLevel.LOW
            tx_status = TransactionStatus.COMPLETED
        elif combined < self.config.step_up_upper:
            decision = DecisionType.STEP_UP
            risk_level = RiskLevel.MEDIUM
            tx_status = TransactionStatus.STEP_UP_PENDING
        elif combined < self.config.hold_upper:
            decision = DecisionType.HOLD
            risk_level = RiskLevel.HIGH
            tx_status = TransactionStatus.HELD
        else:
            decision = DecisionType.BLOCK
            risk_level = RiskLevel.CRITICAL
            tx_status = TransactionStatus.REJECTED

        return PolicyEvaluationResult(
            fraud_risk_score=float(fraud_risk_score),
            graph_signal=clamped_graph,
            graph_weight=float(graph_weight),
            risk_score=combined,
            decision=decision,
            risk_level=risk_level,
            initial_transaction_status=tx_status,
            decision_policy_version=self.config.decision_policy_version,
        )
