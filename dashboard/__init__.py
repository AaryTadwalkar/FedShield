"""
__init__.py — FedShield Streamlit investigative dashboard package initializer.

What this file does:
    Marks `dashboard/` as an importable Python package housing query helpers,
    Streamlit UI views (`views/`), and the multi-tab application entrypoint (`app.py`).

Overall design:
    Separates pure DB/API data adapters (`queries.py`) cleanly from Streamlit rendering
    components (`views/*.py`) so business logic and privacy filters remain unit-testable.

Elements:
    Package namespace for `dashboard.queries`, `dashboard.views`, and `dashboard.app`.

Final output:
    Importable `dashboard` package.
"""
