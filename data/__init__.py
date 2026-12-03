"""
data/__init__.py — FedShield Stage 1 synthetic data package root.

What this file does:
    Marks the top-level `data` directory as a Python package housing Stage 1
    synthetic transaction generators (`data.generators`), JSON schemas
    (`data/schemas/`), raw developer dumps, and versioned immutable releases.

Overall design:
    Lightweight package marker with zero import-time side effects.

Elements:
    Subpackages: generators.

Final output:
    Importable `data` Python package namespace.
"""
