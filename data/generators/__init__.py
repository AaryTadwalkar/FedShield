"""
data/generators/__init__.py — FedShield Stage 1 synthetic transaction generator package.

What this file does:
    Marks `data/generators/` as an importable package providing configuration,
    account partitioning, genuine/hard-negative synthesis, 6-pattern fraud
    scenarios, Contract J overlap checks, SVG profiling, and the CLI pipeline.

Overall design:
    Keeps package import lightweight; execution enters via `python -m data.generators`.

Elements:
    Modules: config, partition, genuine, fraud_scenarios, overlap, profiling, __main__.

Final output:
    Importable `data.generators` Python package namespace.
"""
