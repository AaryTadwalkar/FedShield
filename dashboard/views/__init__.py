"""
__init__.py — Modular Streamlit tab renderers subpackage for FedShield dashboard.

What this file does:
    Exposes clean view modules for the 5 dashboard tabs: Overview, Simulator & Replay,
    Investigation & Review Queue, Cross-Bank Alerts & Graph, and Research Lab.

Overall design:
    Each view receives structured dictionaries/DataFrames from `dashboard/queries.py`
    and renders Plotly/Streamlit UI cleanly without direct SQL string construction.

Elements:
    overview, simulator, investigation, alerts_graph, research_lab

Final output:
    Importable `dashboard.views` subpackage.
"""
