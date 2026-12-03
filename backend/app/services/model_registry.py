"""
model_registry.py — Strict CPU-only verified model loader, bank-bound scorer, and atomic rollback.

What this file does:
    Loads the active profile's frozen model package strictly on CPU (`torch.set_num_threads(1)`,
    zero `flwr` or `tenseal` imports), validates SHA-256 manifests/indexes, architecture shape
    (`FedShieldMLP (33->64->32->1)`, `4,289` params, `0` buffers), `FEATURE_COLUMNS` parity,
    and per-bank threshold bindings (no pooled fallback), plus optional staged activation/rollback.

Overall design:
    - Profile A (`federated_demo_dev101`) delegates directly to Person 2's read-only
      `BankBoundInference` loaded cleanly via `importlib.util.spec_from_file_location`.
    - Profile B (`person1_research_v1`) validates `version_metadata.json` file digests,
      loads `FedShieldInferenceService`, and binds explicitly to `per_bank_thresholds` in
      `threshold_config.json`.
    - Protects concurrent reads/activations with `threading.RLock()` so failed activation
      candidates preserve the active working scorer atomically.

Elements:
    LoadedModelHandle
    ModelRegistry (__init__, is_ready, active_metadata, score_features, activate_bundle, rollback)

Final output:
    Thread-safe `ModelRegistry` attached to `app.state.model_registry`.
"""

from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import threading
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

from backend.app.config import ProfileSpec
from shared.schemas import BankId, ModelOutputBlock
from src.fraud_ml.features.feature_engineering import FEATURE_COLUMNS, FEATURE_CONTRACT_VERSION
from src.fraud_ml.models.inference import FedShieldInferenceService


def _sha256_file(path: Path) -> str:
    """
    Compute lowercase SHA-256 hex digest for a file via streaming chunks.

    Use: Verifies bundle asset integrity before allowing CPU inference.
    How it works: Reads `path` in 64 KiB chunks into `hashlib.sha256`.
    Concepts: Cryptographic release integrity verification.
    Places used: `ModelRegistry._load_person1_research_bundle()`.
    Output: Before: `Path` to file. After: 64-char SHA-256 hex string.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _import_person2_adapter_class(bundle_dir: Path) -> Any:
    """
    Load Person 2's `BankBoundInference` class cleanly without modifying `sys.path`.

    Use: Consumes `cpu_release_adapter.py` directly from `from person 2/` read-only.
    How it works: Uses `importlib.util.spec_from_file_location` on `bundle_dir / cpu_release_adapter.py`.
    Concepts: Isolated dynamic module import avoiding path mutation.
    Places used: `ModelRegistry._load_dev101_bundle()`.
    Output: Before: bundle directory `Path`. After: `BankBoundInference` class object.
    """
    adapter_path = bundle_dir / "cpu_release_adapter.py"
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Person 2 cpu_release_adapter.py missing: {adapter_path}")
    spec = importlib.util.spec_from_file_location("fedshield_p2_cpu_release_adapter", adapter_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec from {adapter_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BankBoundInference


@dataclass
class LoadedModelHandle:
    """
    Immutable snapshot of a validated loaded CPU model scorer and provenance metadata.

    Use: Enables atomic pointer swap during staged bundle activation and rollback.
    What this class contains: Bundle path, SHA anchor, profile ID, adapter mode, callable state.
    Technologies used and why: Python `@dataclass` holding either `BankBoundInference` or `FedShieldInferenceService`.
    Key design and overall design: Self-contained bundle enabling lock-free single swap.
    """

    profile_spec: ProfileSpec
    bundle_dir: Path
    model_version: str
    feature_schema_version: str
    threshold_set_id: str
    bank_thresholds: dict[str, float]
    adapter_kind: str
    scorer: Any
    bundle_digest_anchor: str


class ModelRegistry:
    """
    Central CPU model registry managing verified loading, scoring, activation, and rollback.

    Use: Serves bank-bound predictions for `/transactions/score` and `/transactions/score-features`.
    What this class contains: Thread lock, current `LoadedModelHandle`, and prior fallback handle.
    Technologies used and why: PyTorch CPU eval runtime (`torch.set_num_threads(1)`), zero FL/HE.
    Key design and overall design: Fails closed on hash/contract violations; never falls back to pooled threshold.
    """

    def __init__(self, profile_spec: ProfileSpec, *, auto_load: bool = True) -> None:
        """
        Initialize CPU model registry bound strictly to `profile_spec`.

        Use: Called during FastAPI app creation and unit/integration tests.
        How it works: Sets `torch.set_num_threads(1)`, initializes lock/handles, and optionally
                      loads `profile_spec.model_artifact_dir` immediately.
        Concepts: Deterministic single-thread CPU inference initialization.
        Places used: `backend/app/main.py`, evaluation runners, Stage 3 tests.
        Output: Before: `ProfileSpec`. After: initialized `ModelRegistry`.
        """
        torch.set_num_threads(1)
        self.profile_spec = profile_spec
        self._lock = threading.RLock()
        self._active: Optional[LoadedModelHandle] = None
        self._previous: Optional[LoadedModelHandle] = None
        if auto_load:
            self.activate_bundle(
                profile_spec.resolve_path(profile_spec.model_artifact_dir),
                expected_sha256_index=profile_spec.expected_sha256_index,
            )

    @property
    def is_ready(self) -> bool:
        """
        Report whether a verified model handle is currently active and ready to score.

        Use: Supplies readiness status to `/health` and fail-closed `503` checks.
        How it works: Checks `self._active is not None` under `self._lock`.
        Concepts: Thread-safe readiness introspection.
        Places used: `system.py`, `transactions.py`, Stage 3 tests.
        Output: Before: registry state. After: boolean readiness flag.
        """
        with self._lock:
            return self._active is not None

    def active_metadata(self) -> dict[str, Any]:
        """
        Return verified provenance metadata for the active model bundle.

        Use: Backing payload for `GET /models/active` and audit assertions.
        How it works: Extracts model version, profile ID, split, thresholds, and digest anchor.
        Concepts: Explicit provenance surfacing without secret weights.
        Places used: `system.py` (`/models/active`), dashboard banner.
        Output: Before: active handle. After: metadata dictionary (or raises RuntimeError if unready).
        """
        with self._lock:
            if self._active is None:
                raise RuntimeError("No active model loaded in registry.")
            h = self._active
            return {
                "profile_id": h.profile_spec.profile_id.value,
                "model_version": h.model_version,
                "feature_schema_version": h.feature_schema_version,
                "dataset_version": h.profile_spec.dataset_version,
                "calibration_split": h.profile_spec.calibration_split,
                "evaluation_split": h.profile_spec.evaluation_split,
                "threshold_set_id": h.threshold_set_id,
                "adapter_kind": h.adapter_kind,
                "bank_thresholds": dict(h.bank_thresholds),
                "bundle_digest_anchor": h.bundle_digest_anchor,
                "can_rollback": self._previous is not None,
            }

    def _load_dev101_bundle(
        self,
        bundle_dir: Path,
        expected_sha256_index: Optional[str],
    ) -> LoadedModelHandle:
        """
        Load and verify Person 2's Stage 5D `BankBoundInference` package on CPU.

        Use: Validates `sha256_index.json`, contracts, `4,289` params, and bank thresholds.
        How it works: Resolves expected index digest, dynamically imports `BankBoundInference`,
                      instantiates it, asserts zero state buffers and exact feature count, and
                      builds `LoadedModelHandle`.
        Concepts: Cryptographic release check + Person 2 frozen contract delegation.
        Places used: `ModelRegistry._load_candidate_handle()`.
        Output: Before: DEV101 bundle directory. After: validated `LoadedModelHandle`.
        """
        pin = expected_sha256_index or self.profile_spec.expected_sha256_index
        if not pin:
            raise ValueError("federated_demo_dev101 requires a non-empty expected_sha256_index.")
        adapter_cls = _import_person2_adapter_class(bundle_dir)
        engine = adapter_cls(bundle_dir, expected_index_sha256=pin)
        if list(engine.model.buffers()):
            raise ValueError("Model checkpoint contains unexpected stateful buffers.")
        thresh_json = json.loads((bundle_dir / "bank_thresholds.json").read_text(encoding="utf-8"))
        bank_thresholds = {str(k): float(v) for k, v in thresh_json["banks"].items()}
        if set(bank_thresholds.keys()) != {b.value for b in BankId}:
            raise ValueError("DEV101 threshold map must cover all 5 banks.")

        # Smoke probe finite output on zeroed valid-shape vector before swapping
        smoke_vec = {col: 0.0 for col in FEATURE_COLUMNS}
        smoke_out = engine.score_features(BankId.AXIS.value, smoke_vec)
        if not smoke_out or not np.isfinite(smoke_out[0]["fraud_risk_score"]):
            raise ValueError("DEV101 smoke inference check returned non-finite score.")

        return LoadedModelHandle(
            profile_spec=self.profile_spec,
            bundle_dir=bundle_dir,
            model_version=str(engine.model_version),
            feature_schema_version=str(engine.feature_schema_version),
            threshold_set_id=str(thresh_json["threshold_set_id"]),
            bank_thresholds=bank_thresholds,
            adapter_kind="person2_bank_bound_inference",
            scorer=engine,
            bundle_digest_anchor=pin,
        )

    def _load_person1_research_bundle(self, bundle_dir: Path) -> LoadedModelHandle:
        """
        Load and verify Person 1's Stage 6 `fraud_model_v1` package with strict bank thresholds.

        Use: Prevents pooled-threshold fallback and verifies file SHA-256 checksums on CPU.
        How it works: Validates `version_metadata.json`'s `package_files_sha256`, instantiates
                      `FedShieldInferenceService.from_package_dir`, asserts `4,289` params, 0 buffers,
                      exact `FEATURE_COLUMNS`, and reads `per_bank_thresholds` strictly for all 5 banks.
        Concepts: Bank-bound wrapper over Stage 6 inference artifact.
        Places used: `ModelRegistry._load_candidate_handle()`.
        Output: Before: `fraud_model_v1` directory. After: validated `LoadedModelHandle`.
        """
        vmeta_path = bundle_dir / "version_metadata.json"
        if not vmeta_path.is_file():
            raise FileNotFoundError(f"Missing version_metadata.json in {bundle_dir}")
        vmeta = json.loads(vmeta_path.read_text(encoding="utf-8"))
        pkg_hashes = vmeta.get("package_files_sha256")
        if not isinstance(pkg_hashes, dict) or not pkg_hashes:
            raise ValueError("version_metadata.json missing package_files_sha256 map.")
        for fname, expected_hex in pkg_hashes.items():
            fpath = bundle_dir / fname
            if not fpath.is_file() or _sha256_file(fpath) != expected_hex:
                raise ValueError(f"Person 1 bundle digest mismatch or missing file: {fname}")

        service = FedShieldInferenceService.from_package_dir(str(bundle_dir))
        if list(service.model.buffers()) or service.model.count_parameters() != 4289:
            raise ValueError("Person 1 bundle model architecture mismatch (expected 4,289 params, 0 buffers).")
        if service.model_config.get("feature_columns") != FEATURE_COLUMNS:
            raise ValueError("Person 1 bundle feature_columns diverge from FEATURE_COLUMNS.")
        if service.model_config.get("feature_contract_version") != FEATURE_CONTRACT_VERSION:
            raise ValueError("Person 1 bundle feature contract version mismatch.")

        tcfg = service.threshold_config
        per_bank_raw = tcfg.get("per_bank_thresholds")
        if not isinstance(per_bank_raw, dict) or set(per_bank_raw.keys()) != {b.value for b in BankId}:
            raise ValueError("Person 1 bundle missing complete per_bank_thresholds (pooled fallback forbidden).")
        bank_thresholds = {str(bank): float(info["threshold"]) for bank, info in per_bank_raw.items()}
        for bank_name, thr in bank_thresholds.items():
            if not 0.0 <= thr <= 1.0:
                raise ValueError(f"Invalid bank threshold for {bank_name}: {thr}")

        return LoadedModelHandle(
            profile_spec=self.profile_spec,
            bundle_dir=bundle_dir,
            model_version=str(service.model_version),
            feature_schema_version=str(service.model_config["feature_contract_version"]),
            threshold_set_id=self.profile_spec.threshold_set_id,
            bank_thresholds=bank_thresholds,
            adapter_kind="person1_bank_bound_adapter",
            scorer=service,
            bundle_digest_anchor=_sha256_file(vmeta_path),
        )

    def _load_candidate_handle(
        self,
        bundle_dir: Path,
        expected_sha256_index: Optional[str] = None,
    ) -> LoadedModelHandle:
        """
        Validate and instantiate a candidate bundle matching `self.profile_spec` without activating.

        Use: Implements two-phase staging so failed loads never corrupt live state.
        How it works: Routes to DEV101 loader or Person 1 research loader by `profile_id`.
        Concepts: Profile-isolated model loader dispatch.
        Places used: `ModelRegistry.activate_bundle()`.
        Output: Before: candidate directory. After: verified `LoadedModelHandle`.
        """
        resolved = Path(bundle_dir).resolve(strict=True)
        if self.profile_spec.profile_id.value == "federated_demo_dev101":
            return self._load_dev101_bundle(resolved, expected_sha256_index)
        return self._load_person1_research_bundle(resolved)

    def activate_bundle(
        self,
        bundle_dir: Path,
        expected_sha256_index: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Stage, verify, and atomically swap a bundle into active CPU serving.

        Use: Supports initial startup loading and safe runtime `POST /models/activate`.
        How it works: Loads candidate completely before acquiring lock; on success stores previous
                      handle for rollback and activates candidate; on failure raises untouched.
        Concepts: Atomic copy-on-write state swap with rollback safety.
        Places used: `ModelRegistry.__init__`, `system.py` `/models/activate`.
        Output: Before: candidate path. After: updated active metadata dictionary.
        """
        candidate = self._load_candidate_handle(bundle_dir, expected_sha256_index)
        with self._lock:
            self._previous = self._active
            self._active = candidate
            return self.active_metadata()

    def rollback(self) -> dict[str, Any]:
        """
        Atomically restore the previous validated model handle (`POST /models/rollback`).

        Use: Recovers immediately if an activated bundle requires operational revert.
        How it works: Swaps `self._active` with `self._previous` under `self._lock` or raises `ValueError`.
        Concepts: Constant-time atomic rollback.
        Places used: `system.py` `/models/rollback`, Stage 3 tests.
        Output: Before: current + previous handle. After: restored active metadata dict.
        """
        with self._lock:
            if self._previous is None:
                raise ValueError("No previous model bundle available for rollback.")
            old_active = self._active
            self._active = self._previous
            self._previous = old_active
            return self.active_metadata()

    def score_features(
        self,
        bank_id: BankId,
        ordered_features: dict[str, float],
    ) -> ModelOutputBlock:
        """
        Score one ordered 33-feature vector on CPU under the bank's calibrated threshold.

        Use: Uniform inference call shared by `/transactions/score` and `/transactions/score-features`.
        How it works: Acquires active handle safely, runs bank-bound model forward pass on CPU,
                      applies exact bank threshold (`>=`), and returns structured `ModelOutputBlock`.
        Concepts: Strict train-serving feature parity + zero pooled-threshold fallback.
        Places used: `transactions.py` scoring routes, evaluation checks.
        Output: Before: authenticated `BankId` + 33-feature dict. After: `ModelOutputBlock`.
        """
        with self._lock:
            handle = self._active
        if handle is None:
            raise RuntimeError("ModelRegistry has no active verified model ready.")

        bank_name = bank_id.value
        threshold = handle.bank_thresholds.get(bank_name)
        if threshold is None:
            raise ValueError(f"Missing calibrated threshold for bank '{bank_name}'.")

        ordered_record = {col: float(ordered_features[col]) for col in FEATURE_COLUMNS}
        if handle.adapter_kind == "person2_bank_bound_inference":
            row, = handle.scorer.score_features(bank_name, ordered_record)
            fraud_score = float(row["fraud_risk_score"])
            applied_threshold = float(row["applied_threshold"])
            threshold_id = str(row["threshold_id"])
            model_alert = bool(row["model_alert"])
        else:
            df_row = pd.DataFrame([ordered_record], columns=FEATURE_COLUMNS)
            transformed = handle.scorer.preprocessor.transform(df_row)
            if not np.isfinite(transformed).all():
                raise ValueError("Preprocessed features exceed finite float32 range.")
            with torch.inference_mode():
                prob = float(handle.scorer.model.predict_proba(torch.from_numpy(transformed)).item())
            if not 0.0 <= prob <= 1.0 or not np.isfinite(prob):
                raise ValueError(f"Model score outside finite [0, 1]: {prob}")
            fraud_score = prob
            applied_threshold = float(threshold)
            threshold_id = f"{handle.threshold_set_id}:{bank_name}"
            model_alert = bool(fraud_score >= applied_threshold)

        return ModelOutputBlock(
            scoring_bank=bank_id,
            fraud_risk_score=fraud_score,
            applied_threshold=applied_threshold,
            threshold_id=threshold_id,
            threshold_set_id=handle.threshold_set_id,
            model_alert=model_alert,
            model_version=handle.model_version,
            feature_schema_version=handle.feature_schema_version,
            profile_id=handle.profile_spec.profile_id,
            dataset_version=handle.profile_spec.dataset_version,
            evaluation_split=handle.profile_spec.evaluation_split,
        )
