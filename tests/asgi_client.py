"""
asgi_client.py — Test-suite alias re-exporting `shared.asgi_client`.

What this file does:
    Re-exports `ASGIResponse` and `ASGITestClient` from `shared/asgi_client.py` so
    existing Stage 2–5 imports remain unchanged without duplicating transport code.

Overall design:
    Thin re-export alias preserving DRY architecture.

Elements:
    ASGIResponse, ASGITestClient

Final output:
    Re-exported synchronous ASGI client classes.
"""

from shared.asgi_client import ASGIResponse, ASGITestClient

__all__ = ["ASGIResponse", "ASGITestClient"]
