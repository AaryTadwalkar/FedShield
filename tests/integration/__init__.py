"""
integration — End-to-end integration test package for FedShield Person 3 verification.

What this file does:
    Marks `tests/integration/` as an importable pytest package covering multi-bank graph
    workflows, cross-bank alert relay security, and full profile E2E regressions.

Overall design:
    Runs real ASGI HTTP cycles against profile-isolated temporary SQLite databases.

Elements:
    Test modules: test_p3_graph_and_alerts, test_p3_e2e_scenarios

Final output:
    Importable integration test suite package.
"""
