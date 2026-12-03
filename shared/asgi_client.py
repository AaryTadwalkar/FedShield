"""
asgi_client.py — Shared dependency-free synchronous ASGI 3.0 client over FastAPI apps.

What this file does:
    Provides `ASGIResponse` and `ASGITestClient` (using only Python stdlib `asyncio`,
    `threading`, `urllib.parse`, and `json`) to execute real FastAPI HTTP requests and
    lifespan startup/shutdown hooks cleanly in `.venv` without external `httpx`/`httpx2`.

Overall design:
    - Spawns a dedicated daemon event-loop thread driving ASGI `lifespan` and `http` scopes.
    - Shared cleanly across test suites (`tests/`) and offline/live evaluation scripts
      (`evaluation/`) so there is one single transport implementation.

Elements:
    ASGIResponse, ASGITestClient

Final output:
    Reusable synchronous ASGI HTTP client supporting `.get()`, `.post()`, and `.request()`.
"""

import asyncio
from concurrent.futures import Future
from dataclasses import dataclass
import json
import threading
from typing import Any, Optional
from urllib.parse import urlencode


@dataclass
class ASGIResponse:
    """
    HTTP response value object returned by `ASGITestClient`.

    Use: Mirrors `.status_code`, `.headers`, `.text`, and `.json()` for clean assertions.
    What this class contains: Status code integer, lowercased header map, and raw bytes body.
    Technologies used and why: Standard `@dataclass` + `json` module.
    Key design and overall design: Immutable view of one completed ASGI HTTP cycle.
    """

    status_code: int
    headers: dict[str, str]
    content: bytes

    @property
    def text(self) -> str:
        """
        Decode response bytes as UTF-8 text.

        Use: Simplifies asserting plain-text error messages and accounting tags.
        How it works: Calls `self.content.decode("utf-8", errors="replace")`.
        Concepts: UTF-8 HTTP payload decoding.
        Places used: Test suites and evaluation API callers.
        Output: Before: raw bytes. After: UTF-8 string.
        """
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        """
        Parse the UTF-8 response payload as JSON.

        Use: Matches `requests.Response.json()` / `TestClient` ergonomics.
        How it works: Calls `json.loads(self.text)`.
        Concepts: JSON deserialization of FastAPI payloads.
        Places used: Test assertions, replay runner, and live evaluation runner.
        Output: Before: JSON response bytes. After: parsed Python object.
        """
        return json.loads(self.text)


class ASGITestClient:
    """
    Synchronous in-process ASGI 3.0 HTTP + lifespan client using only Python stdlib.

    Use: Drives FastAPI apps inside tests and local evaluation scripts without `httpx`.
    What this class contains: Background asyncio loop thread, ASGI app reference, lifespan futures.
    Technologies used and why: Python stdlib `asyncio`, `threading`, `urllib.parse`.
    Key design and overall design: Executes real FastAPI ASGI routing, auth, validation, and DB persistence.
    """

    def __init__(self, app: Any) -> None:
        """
        Bind an ASGI 3.0 callable (`FastAPI`) to this client.

        Use: Instantiated via `with ASGITestClient(app) as client:`.
        How it works: Stores app reference and initializes thread/loop placeholders.
        Concepts: Context-managed ASGI harness setup.
        Places used: `tests/`, `evaluation/replay_runner.py`, `evaluation/live_eval.py`.
        Output: Before: FastAPI instance. After: ready `ASGITestClient`.
        """
        self.app = app
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._shutdown_event: Optional[asyncio.Event] = None
        self._lifespan_done: Optional[Future[None]] = None

    def __enter__(self) -> "ASGITestClient":
        """
        Start background event loop and complete ASGI `lifespan.startup`.

        Use: Activates application startup hooks cleanly in `with ASGITestClient(app):`.
        How it works: Spawns a daemon thread running `asyncio.EventLoop`, sends `lifespan.startup`,
                      and blocks until `lifespan.startup.complete`.
        Concepts: ASGI 3.0 lifespan handshake.
        Places used: Context manager entry.
        Output: Before: idle client. After: active started ASGI client.
        """
        ready_ev = threading.Event()
        startup_fut: Future[None] = Future()
        self._lifespan_done = Future()

        def _thread_main() -> None:
            """
            Run dedicated background asyncio event loop for ASGI lifespan and HTTP scopes.

            Use: Hosts asyncio event loop cleanly off the main synchronous test/eval thread.
            How it works: Creates new event loop, initializes shutdown event, signals `ready_ev`,
                          and runs `_run_lifespan()` until shutdown completes.
            Concepts: Dedicated event-loop thread isolation.
            Places used: `ASGITestClient.__enter__()`.
            Output: Before: idle worker thread. After: cleanly terminated event loop.
            """
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)
            self._shutdown_event = asyncio.Event()
            ready_ev.set()

            async def _run_lifespan() -> None:
                """
                Drive ASGI 3.0 lifespan startup and shutdown messages with `self.app`.

                Use: Triggers FastAPI startup initialization and clean `engine.dispose()` teardown.
                How it works: Invokes `self.app(scope, _receive, _send)` inside try/finally updating
                              `startup_fut` and `self._lifespan_done`.
                Concepts: ASGI 3.0 lifespan protocol execution.
                Places used: `ASGITestClient.__enter__() -> _thread_main()`.
                Output: Before: uninitialized app. After: completed lifespan handshake.
                """
                sent_startup = False
                scope = {"type": "lifespan", "asgi": {"version": "3.0"}}

                async def _receive() -> dict[str, Any]:
                    """
                    Yield `lifespan.startup` first and wait until shutdown to yield `lifespan.shutdown`.

                    Use: Feeds ASGI lifespan input events to FastAPI.
                    How it works: Uses boolean latch for startup then awaits `self._shutdown_event`.
                    Concepts: Async producer queue for ASGI lifespan.
                    Places used: `_run_lifespan()`.
                    Output: Before: call from ASGI framework. After: ASGI lifespan dict event.
                    """
                    nonlocal sent_startup
                    if not sent_startup:
                        sent_startup = True
                        return {"type": "lifespan.startup"}
                    assert self._shutdown_event is not None
                    await self._shutdown_event.wait()
                    return {"type": "lifespan.shutdown"}

                async def _send(message: dict[str, Any]) -> None:
                    """
                    Resolve or fail `startup_fut` when FastAPI acknowledges lifespan events.

                    Use: Signals synchronous caller once FastAPI startup succeeds or raises.
                    How it works: Checks `message["type"]` for `startup.complete` or `startup.failed`.
                    Concepts: Future bridging across threads for ASGI acks.
                    Places used: `_run_lifespan()`.
                    Output: Before: ASGI outbound event dict. After: resolved `startup_fut`.
                    """
                    mtype = message["type"]
                    if mtype == "lifespan.startup.complete":
                        if not startup_fut.done():
                            startup_fut.set_result(None)
                    elif mtype == "lifespan.startup.failed":
                        if not startup_fut.done():
                            startup_fut.set_exception(RuntimeError(message.get("message", "startup failed")))

                try:
                    await self.app(scope, _receive, _send)
                except BaseException as exc:
                    if not startup_fut.done():
                        startup_fut.set_exception(exc)
                finally:
                    if self._lifespan_done and not self._lifespan_done.done():
                        self._lifespan_done.set_result(None)

            loop.run_until_complete(_run_lifespan())
            loop.close()

        self._thread = threading.Thread(target=_thread_main, daemon=True)
        self._thread.start()
        ready_ev.wait()
        startup_fut.result(timeout=10.0)
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        """
        Signal ASGI `lifespan.shutdown` and wait for thread exit.

        Use: Triggers engine disposal and clean teardown at context exit.
        How it works: Sets asyncio shutdown event thread-safely and joins worker thread.
        Concepts: Clean ASGI resource teardown.
        Places used: Context manager exit.
        Output: Before: running ASGI loop. After: closed loop and disposed resources.
        """
        if self._loop and self._shutdown_event:
            self._loop.call_soon_threadsafe(self._shutdown_event.set)
        if self._lifespan_done:
            self._lifespan_done.result(timeout=10.0)
        if self._thread:
            self._thread.join(timeout=5.0)

    def request(
        self,
        method: str,
        path: str,
        *,
        headers: Optional[dict[str, str]] = None,
        params: Optional[dict[str, Any]] = None,
        json_body: Any = None,
    ) -> ASGIResponse:
        """
        Execute one synchronous HTTP request against the ASGI app and return `ASGIResponse`.

        Use: Core dispatcher for `.get()` and `.post()`.
        How it works: Builds ASGI HTTP scope, serializes optional JSON payload, invokes `self.app`
                      on the managed background event loop, and collects response start + body frames.
        Concepts: Synchronous wrapper over ASGI 3.0 HTTP scope.
        Places used: `ASGITestClient.get()`, `ASGITestClient.post()`.
        Output: Before: request args. After: completed `ASGIResponse`.
        """
        assert self._loop is not None, "ASGITestClient must be used inside a `with` context."
        raw_path, _, raw_query = path.partition("?")
        if params:
            extra_q = urlencode(params)
            raw_query = f"{raw_query}&{extra_q}" if raw_query else extra_q

        body_bytes = b""
        req_headers: list[tuple[bytes, bytes]] = []
        if json_body is not None:
            body_bytes = json.dumps(json_body).encode("utf-8")
            req_headers.append((b"content-type", b"application/json"))
            req_headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))
        for k, v in (headers or {}).items():
            req_headers.append((k.lower().encode("latin-1"), str(v).encode("latin-1")))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": raw_path,
            "raw_path": raw_path.encode("latin-1"),
            "query_string": raw_query.encode("latin-1"),
            "headers": req_headers,
            "client": ("127.0.0.1", 0),
            "server": ("testserver", 80),
        }

        async def _dispatch() -> ASGIResponse:
            """
            Deliver one ASGI HTTP scope into `self.app` and assemble `ASGIResponse`.

            Use: Executes async FastAPI call on background loop and gathers status/headers/body.
            How it works: Feeds request bytes via `_receive()`, accumulates frames via `_send()`,
                          and returns assembled `ASGIResponse`.
            Concepts: ASGI 3.0 HTTP scope roundtrip.
            Places used: `ASGITestClient.request()`.
            Output: Before: HTTP ASGI scope. After: completed `ASGIResponse`.
            """
            sent_body = False
            status_code = 500
            resp_headers: dict[str, str] = {}
            chunks: list[bytes] = []

            async def _receive() -> dict[str, Any]:
                """
                Deliver JSON request payload once, then emit `http.disconnect`.

                Use: Supplies ASGI HTTP request frames.
                How it works: Tracks `sent_body` flag across consecutive calls.
                Concepts: Single-shot ASGI body receiver.
                Places used: `_dispatch()`.
                Output: Before: ASGI receive call. After: `http.request` or `http.disconnect` dict.
                """
                nonlocal sent_body
                if not sent_body:
                    sent_body = True
                    return {"type": "http.request", "body": body_bytes, "more_body": False}
                return {"type": "http.disconnect"}

            async def _send(message: dict[str, Any]) -> None:
                """
                Collect response status code, lowercased headers, and response body chunks.

                Use: Captures outbound ASGI response frames from FastAPI.
                How it works: Handles `http.response.start` and `http.response.body` message types.
                Concepts: Buffered ASGI response accumulator.
                Places used: `_dispatch()`.
                Output: Before: ASGI outbound frame. After: populated status/header/body accumulators.
                """
                nonlocal status_code, resp_headers
                if message["type"] == "http.response.start":
                    status_code = int(message["status"])
                    resp_headers = {
                        k.decode("latin-1").lower(): v.decode("latin-1")
                        for k, v in message.get("headers", [])
                    }
                elif message["type"] == "http.response.body":
                    chunks.append(message.get("body", b""))

            await self.app(scope, _receive, _send)
            return ASGIResponse(status_code=status_code, headers=resp_headers, content=b"".join(chunks))

        return asyncio.run_coroutine_threadsafe(_dispatch(), self._loop).result(timeout=30.0)

    def get(
        self,
        path: str,
        *,
        headers: Optional[dict[str, str]] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> ASGIResponse:
        """
        Issue an HTTP GET request to the FastAPI app.

        Use: Mirrors `TestClient.get()` signature cleanly.
        How it works: Delegates to `self.request("GET", path, ...)`.
        Concepts: HTTP GET helper.
        Places used: Test suites and evaluation callers.
        Output: Before: URL path & headers/params. After: `ASGIResponse`.
        """
        return self.request("GET", path, headers=headers, params=params)

    def post(
        self,
        path: str,
        *,
        headers: Optional[dict[str, str]] = None,
        json: Any = None,
    ) -> ASGIResponse:
        """
        Issue an HTTP POST request with optional JSON body to the FastAPI app.

        Use: Mirrors `TestClient.post(..., json=...)` signature across scoring/review flows.
        How it works: Delegates to `self.request("POST", path, headers=headers, json_body=json)`.
        Concepts: HTTP POST JSON helper.
        Places used: Test suites, replay runner, live evaluation.
        Output: Before: URL path, headers & JSON body. After: `ASGIResponse`.
        """
        return self.request("POST", path, headers=headers, json_body=json)
