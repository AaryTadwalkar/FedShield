# Person 2 research implementation

This source snapshot is from FedShield-Person2 commit `972aaf47bb29c070d9d40ce01388485f0e351bf3`. The application serves the separate fixed DEV101 CPU model. Its inference path requires neither this directory nor a federated learning or encryption runtime.

| Component | Entry points |
|---|---|
| Canonical weighted aggregation | [Arithmetic specification](docs/person2_canonical_aggregation_v1.md), [implementation](canonical_aggregation_v1.py), [plaintext runner](evaluate_canonical_v1.py) |
| Signed-limb BFV | [Protocol specification](docs/person2_bfv_signed_limb_v1.md), [implementation](secure_bfv_v1.py), [historical verifier](verify_secure_bfv_v1.py) |
| Historical CKKS comparison | [Round runner](stage4_ckks.py), [numerical investigation](diagnose_ckks_feedback.py) |
| Final evaluation | [Pre-access specification](docs/person2_stage5c_final_evaluation_v1.md), [evaluation runner](stage5c_evaluate.py), [summary generator](stage5c_summary.py) |

The final runner, model and feature contracts, configuration and Windows Python 3.11 lockfile retain the exact bytes in the [Stage 5C source pins](docs/person2_stage5c_pins_v1.json). The original pre-access checkpoint was `aca1bea` in FedShield-Person2. The unified repository has a different Git history and cannot satisfy that original checkout gate. The final population was evaluated once at that freeze. Audit the results using the archived evidence.

Run the arithmetic-only unit tests from this directory in an isolated environment with the [original dependency lock](requirements-person2-win311.lock):

```powershell
python -B -m pytest -p no:cacheprovider tests/unit/test_person2_canonical_v1.py
```

The [evidence guide](../../from%20person%202/fedshield_person2_research_evidence_v1/REPRODUCIBILITY.md) records original checkpoints, artifact paths, dependencies and historical commands. Generated data, training checkpoints and keys are external to this source snapshot.
