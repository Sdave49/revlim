"""FastAPI ASGI application factory and lifespan lifecycle for RevLim."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from revlim.config import RevLimSettings, get_settings, scrub_secrets
from revlim.detector import DetectorConfig, Embedder, RevLimDetector
from revlim.proxy.capabilities import CapabilityMode, classify_capability, detect_provider
from revlim.proxy.orchestrator import ProxyOrchestrator
from revlim.proxy.providers import resolve_provider_prefix
from revlim.proxy.seatbelt import (
    SeatbeltConfig,
    SeatbeltPipeline,
    seatbelt_config_from_env,
)
from revlim.proxy.seatbelt_routes import (
    VALID_RECEIPT_WINDOWS,
    handle_protocol_passthrough,
    handle_transparent_passthrough,
    serialize_receipt_summary,
    short_circuit_response,
    wrap_chat_response_with_seatbelt,
)
from revlim.proxy.security import (
    LoopbackHostMiddleware,
    MaxBodySizeMiddleware,
    UpstreamSecurityError,
    extract_session_token,
    is_allowed_localhost_origin,
    sanitize_error_detail,
    validate_upstream_url,
    verify_token,
    verify_websocket_auth,
)
from revlim.proxy.telemetry import (
    SCHEMA_VERSION,
    TelemetryHub,
    TraceStore,
    build_session_status_envelope,
)
from revlim.routing import FailoverRouter

_UI_STATIC_EXTS: frozenset[str] = frozenset(
    {".svg", ".png", ".ico", ".webmanifest", ".txt", ".json", ".woff2", ".js", ".css"}
)


def resolve_ui_dist_dir(explicit: Path | None = None) -> Path | None:
    """Locate bundled wheel UI (_ui_dist) or repo frontend/dist if built."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.append(Path(__file__).resolve().parent.parent / "_ui_dist")
    candidates.append(Path(__file__).resolve().parents[3] / "frontend" / "dist")
    for cand in candidates:
        if (cand / "index.html").is_file():
            return cand.resolve()
    return None


def create_app(
    settings: RevLimSettings | None = None,
    *,
    upstream_transport: httpx.AsyncBaseTransport | None = None,
    detector_factory: Callable[[DetectorConfig, Embedder], RevLimDetector] | None = None,
    seatbelt_config: SeatbeltConfig | None = None,
    failover_router: FailoverRouter | None = None,
    ui_dist_dir: Path | None = None,
) -> FastAPI:
    """Create configured pure-ASGI FastAPI proxy application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        embedder = Embedder(
            offline_tier0=cfg.offline_tier0,
            backend_preference=cfg.embedder,
        )
        embedder.preload(allow_network=not cfg.offline_tier0)
        logging.getLogger("revlim.proxy").info(
            "embedder_initialized %s",
            embedder.status(),
        )
        # Warm up regex/NumPy paths at startup to avoid step-0 hard-budget fail-opens.
        try:
            warmup_detector = RevLimDetector(embedder=embedder)
            for w_idx in range(4):
                warmup_detector.evaluate_step(
                    f"Warmup step {w_idx}: solving x + {w_idx} = 5 so x = {5 - w_idx}."
                )
        except Exception:
            pass

        http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=cfg.upstream_connect_timeout_s,
                read=cfg.upstream_read_timeout_s,
                write=cfg.upstream_write_timeout_s,
                pool=cfg.upstream_connect_timeout_s,
            ),
            follow_redirects=False,
            transport=upstream_transport,
        )
        telemetry_hub = TelemetryHub(queue_maxsize=cfg.telemetry_queue_maxsize)
        trace_store = TraceStore(cfg)
        orchestrator = ProxyOrchestrator(
            settings=cfg,
            http_client=http_client,
            embedder=embedder,
            telemetry_hub=telemetry_hub,
            trace_store=trace_store,
            detector_factory=detector_factory,
        )

        app.state.settings = cfg
        app.state.embedder = embedder
        app.state.http_client = http_client
        app.state.telemetry_hub = telemetry_hub
        app.state.trace_store = trace_store
        app.state.orchestrator = orchestrator
        sb_cfg = (
            seatbelt_config
            if seatbelt_config is not None
            else seatbelt_config_from_env()
        )
        seatbelt = SeatbeltPipeline(
            sb_cfg, failover_router=failover_router
        )
        app.state.seatbelt = seatbelt

        telemetry_hub.emit(
            build_session_status_envelope(
                settings=cfg,
                embedder_backend=embedder.backend_mode,
                capability_mode=(
                    CapabilityMode.WATCHDOG_ONLY
                    if cfg.mode == "observe"
                    else CapabilityMode.FULL_ACTIVE
                ),
            )
        )

        try:
            yield
        finally:
            await http_client.aclose()
            seatbelt.close()

    app = FastAPI(
        title="RevLim Local Proxy",
        version="0.4.0",
        lifespan=lifespan,
        max_body_size=None,
    )

    # Registered innermost -> outermost so outside-in order is:
    # 1. LoopbackHostMiddleware -> 2. CORSMiddleware -> 3. MaxBodySizeMiddleware.
    app.add_middleware(MaxBodySizeMiddleware, max_bytes=cfg.max_request_body_bytes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_allowed_origins),
        allow_origin_regex=cfg.cors_origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            "Authorization",
            "X-RevLim-Token",
            "X-RevLim-Upstream",
            "X-RevLim-Mode",
            "X-RevLim-Provider",
            "X-RevLim-Session",
            "X-Api-Key",
        ],
    )
    app.add_middleware(LoopbackHostMiddleware, allowed_hosts=cfg.allowed_hosts)

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        embedder: Embedder = request.app.state.embedder
        orchestrator: ProxyOrchestrator = request.app.state.orchestrator
        trace_store: TraceStore = request.app.state.trace_store
        return JSONResponse(
            content={
                "status": "ok",
                "mode": cfg.mode,
                "embedder_backend": embedder.backend_mode,
                "embedder_status": embedder.status(),
                "offline_tier0": cfg.offline_tier0,
                "record_traces": cfg.record_traces,
                "active_requests": orchestrator.active_requests,
                "trace_count": len(trace_store),
                "schema_version": SCHEMA_VERSION,
                "seatbelt_enabled": True,
                "seatbelt_mode": request.app.state.seatbelt.config.default_mode,
                "intervention_policy": cfg.intervention_policy,
                "enforce_breakeven_gate": cfg.enforce_breakeven_gate,
                "allow_non_streaming_upgrade": cfg.allow_non_streaming_upgrade,
                "abstain_on_fallback_embedder": cfg.abstain_on_fallback_embedder,
                "abstain_on_uncalibrated_format": cfg.abstain_on_uncalibrated_format,
            }
        )

    @app.get("/api/capabilities")
    async def capabilities(
        request: Request,
        model: str = Query(..., min_length=1),
        upstream: str | None = Query(default=None),
    ) -> JSONResponse:
        target = upstream or cfg.upstream_base_url
        try:
            validated = validate_upstream_url(target, cfg)
        except UpstreamSecurityError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": sanitize_error_detail(str(exc), cfg)},
            )
        provider = detect_provider(validated, request.headers)
        decision = classify_capability(provider=provider, model=model, mode=cfg.mode)
        return JSONResponse(
            content={
                "provider": str(decision.provider),
                "model": scrub_secrets(decision.model, extra_secrets=(cfg.session_token,)),
                "capability_mode": str(decision.capability_mode),
                "can_intervene_converged": decision.can_intervene_converged,
                "can_intervene_loop_breaker": decision.can_intervene_loop_breaker,
                "reason": decision.reason,
            }
        )

    @app.get("/api/traces")
    async def get_traces(request: Request) -> JSONResponse:
        if "origin" in request.headers:
            origin = request.headers.get("origin")
            if not is_allowed_localhost_origin(origin):
                return JSONResponse(status_code=403, content={"detail": "Origin not allowed"})
        token = extract_session_token(query_params=request.query_params, headers=request.headers)
        if not verify_token(token, cfg.session_token):
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
        trace_store: TraceStore = request.app.state.trace_store
        return JSONResponse(
            content={
                "count": len(trace_store),
                "total_bytes": trace_store.total_bytes,
                "traces": trace_store.list_traces(),
            }
        )

    _app_log = logging.getLogger(__name__)

    async def _dispatch_chat(
        request: Request, *, upstream_override: str | None = None
    ) -> Any:
        raw_body = await request.body()
        if not raw_body:
            raise HTTPException(status_code=400, detail="Request body must not be empty")
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")

        seatbelt: SeatbeltPipeline = request.app.state.seatbelt
        orchestrator: ProxyOrchestrator = request.app.state.orchestrator
        try:
            preflight = seatbelt.preflight(
                payload, path="/v1/chat/completions", headers=request.headers
            )
        except Exception as exc:
            _app_log.warning("Seatbelt chat preflight fail-open: %s", type(exc).__name__)
            resp = await orchestrator.handle_chat_completions(
                payload=payload,
                incoming_headers=request.headers,
                upstream_override=upstream_override,
                raw_body=raw_body,
            )
            resp.headers["X-RevLim-Fail-Open"] = "preflight"
            return resp

        if preflight.short_circuit:
            return short_circuit_response(preflight)
        payload_unmodified = (
            (preflight.noise_result is None or preflight.noise_result.chars_saved == 0)
            and preflight.forward_payload == payload
        )
        response = await orchestrator.handle_chat_completions(
            payload=preflight.forward_payload,
            incoming_headers=request.headers,
            upstream_override=upstream_override,
            raw_body=raw_body if payload_unmodified else None,
        )
        return wrap_chat_response_with_seatbelt(
            response, seatbelt=seatbelt, preflight=preflight
        )

    async def _dispatch_protocol(
        request: Request,
        *,
        path: str,
        upstream_override: str | None = None,
    ) -> Any:
        raw_body = await request.body()
        if not raw_body:
            raise HTTPException(status_code=400, detail="Request body must not be empty")
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        seatbelt: SeatbeltPipeline = request.app.state.seatbelt
        http_client: httpx.AsyncClient = request.app.state.http_client
        return await handle_protocol_passthrough(
            request=request,
            payload=payload,
            path=path,
            settings=cfg,
            http_client=http_client,
            seatbelt=seatbelt,
            raw_body=raw_body,
            upstream_override=upstream_override,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        return await _dispatch_chat(request)

    def _check_control_auth(request: Request) -> JSONResponse | None:
        if "origin" in request.headers:
            origin = request.headers.get("origin")
            if not is_allowed_localhost_origin(origin):
                return JSONResponse(
                    status_code=403, content={"detail": "Origin not allowed"}
                )
        token = extract_session_token(
            query_params=request.query_params, headers=request.headers
        )
        if not verify_token(token, cfg.session_token):
            return JSONResponse(
                status_code=401, content={"detail": "Unauthorized"}
            )
        return None

    @app.get("/api/v2/seatbelt/status")
    async def seatbelt_status(request: Request) -> JSONResponse:
        denied = _check_control_auth(request)
        if denied is not None:
            return denied
        seatbelt: SeatbeltPipeline = request.app.state.seatbelt
        return JSONResponse(content=seatbelt.status_snapshot())

    @app.get("/api/v2/receipt")
    async def seatbelt_receipt(
        request: Request,
        window: str = Query(default="today"),
        session_id: str | None = Query(default=None),
    ) -> JSONResponse:
        denied = _check_control_auth(request)
        if denied is not None:
            return denied
        if window not in VALID_RECEIPT_WINDOWS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid window; expected one of {VALID_RECEIPT_WINDOWS}",
            )
        seatbelt: SeatbeltPipeline = request.app.state.seatbelt
        summary = seatbelt.receipt_summary(window=window, session_id=session_id)
        return JSONResponse(
            content={
                **serialize_receipt_summary(summary),
                "formatted": seatbelt.format_receipt(
                    window=window, session_id=session_id
                ),
            }
        )

    @app.get("/api/v2/receipt/recent")
    async def seatbelt_receipt_recent(
        request: Request,
        limit: int = Query(default=25, ge=1, le=200),
        session_id: str | None = Query(default=None),
    ) -> JSONResponse:
        denied = _check_control_auth(request)
        if denied is not None:
            return denied
        seatbelt: SeatbeltPipeline = request.app.state.seatbelt
        rows = seatbelt.ledger.recent(limit=limit, session_id=session_id)
        return JSONResponse(content={"count": len(rows), "events": rows})

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request) -> Any:
        return await _dispatch_protocol(request, path="/v1/messages")

    @app.post("/v1/responses")
    async def openai_responses(request: Request) -> Any:
        return await _dispatch_protocol(request, path="/v1/responses")

    # Universal provider-prefix inference routes (e.g. /gemini/v1/chat/completions)
    def _require_provider(provider: str) -> str:
        spec = resolve_provider_prefix(provider)
        if spec is None:
            raise HTTPException(status_code=404, detail="Not Found")
        return spec.api_root

    @app.post("/{provider}/v1/chat/completions")
    @app.post("/{provider}/chat/completions")
    async def provider_chat_completions(provider: str, request: Request) -> Any:
        return await _dispatch_chat(request, upstream_override=_require_provider(provider))

    @app.post("/{provider}/v1/messages")
    @app.post("/{provider}/messages")
    async def provider_anthropic_messages(provider: str, request: Request) -> Any:
        return await _dispatch_protocol(
            request,
            path="/v1/messages",
            upstream_override=_require_provider(provider),
        )

    @app.post("/{provider}/v1/responses")
    @app.post("/{provider}/responses")
    async def provider_openai_responses(provider: str, request: Request) -> Any:
        return await _dispatch_protocol(
            request,
            path="/v1/responses",
            upstream_override=_require_provider(provider),
        )

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        if not verify_websocket_auth(websocket, cfg):
            await websocket.close(code=1008)
            return

        await websocket.accept()
        telemetry_hub: TelemetryHub = websocket.app.state.telemetry_hub
        embedder: Embedder = websocket.app.state.embedder
        queue = telemetry_hub.subscribe()

        recv_task: asyncio.Task[Any] | None = None
        queue_task: asyncio.Task[dict[str, Any]] | None = None
        try:
            status_env = build_session_status_envelope(
                settings=cfg,
                embedder_backend=embedder.backend_mode,
                capability_mode=(
                    CapabilityMode.WATCHDOG_ONLY
                    if cfg.mode == "observe"
                    else CapabilityMode.FULL_ACTIVE
                ),
            )
            await websocket.send_text(json.dumps(status_env, ensure_ascii=False))

            recv_task = asyncio.create_task(websocket.receive())
            queue_task = asyncio.create_task(queue.get())

            while True:
                done, _ = await asyncio.wait(
                    {recv_task, queue_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if recv_task in done:
                    msg = recv_task.result()
                    if msg.get("type") == "websocket.disconnect":
                        break
                    recv_task = asyncio.create_task(websocket.receive())

                if queue_task in done:
                    envelope = queue_task.result()
                    await websocket.send_text(json.dumps(envelope, ensure_ascii=False))
                    queue_task = asyncio.create_task(queue.get())
        except (WebSocketDisconnect, RuntimeError, ConnectionResetError, BrokenPipeError, OSError):
            return
        finally:
            for task in (recv_task, queue_task):
                if task is not None and not task.done():
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await task
            telemetry_hub.unsubscribe(queue)

    # Transparent passthrough for non-chat endpoints (/v1/models, /count_tokens, /embeddings)
    @app.api_route(
        "/v1/{subpath:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"],
    )
    async def v1_transparent_passthrough(subpath: str, request: Request) -> Any:
        clean = subpath.strip("/")
        if clean in ("chat/completions", "messages", "responses"):
            raise HTTPException(status_code=405, detail="Method Not Allowed")
        http_client: httpx.AsyncClient = request.app.state.http_client
        return await handle_transparent_passthrough(
            request=request,
            subpath=f"v1/{clean}",
            settings=cfg,
            http_client=http_client,
        )

    # Built-in Control Room UI (mounted before /{provider}/... catch-all)
    resolved_ui = resolve_ui_dist_dir(ui_dist_dir)
    if resolved_ui is not None:
        assets_dir = resolved_ui / "assets"
        if assets_dir.is_dir():
            app.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="revlim_ui_assets",
            )

        @app.get("/", include_in_schema=False)
        @app.get("/index.html", include_in_schema=False)
        async def serve_ui_index() -> FileResponse:
            return FileResponse(
                resolved_ui / "index.html",
                headers={
                    "Cache-Control": "no-store",
                    "Referrer-Policy": "no-referrer",
                },
            )

        @app.get("/{filename}", include_in_schema=False)
        async def serve_ui_root_asset(filename: str) -> FileResponse:
            target = (resolved_ui / filename).resolve()
            if (
                not target.is_relative_to(resolved_ui)
                or not target.is_file()
                or target.suffix.lower() not in _UI_STATIC_EXTS
            ):
                raise HTTPException(status_code=404, detail="Not Found")
            return FileResponse(
                target,
                headers={"Referrer-Policy": "no-referrer"},
            )
    else:

        @app.get("/", include_in_schema=False)
        async def serve_ui_missing() -> JSONResponse:
            return JSONResponse(
                content={
                    "service": "revlim",
                    "status": "ok",
                    "ui": "not_built",
                    "hint": "Run `npm run build` in frontend/ to enable the Control Room UI.",
                }
            )

    @app.api_route(
        "/{provider}/{subpath:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"],
    )
    async def provider_transparent_passthrough(
        provider: str, subpath: str, request: Request
    ) -> Any:
        api_root = _require_provider(provider)
        clean = subpath.strip("/")
        if clean in (
            "chat/completions",
            "v1/chat/completions",
            "messages",
            "v1/messages",
            "responses",
            "v1/responses",
        ):
            raise HTTPException(status_code=405, detail="Method Not Allowed")
        http_client: httpx.AsyncClient = request.app.state.http_client
        return await handle_transparent_passthrough(
            request=request,
            subpath=clean,
            settings=cfg,
            http_client=http_client,
            upstream_override=api_root,
        )

    return app
