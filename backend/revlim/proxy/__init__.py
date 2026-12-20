"""RevLim local streaming proxy, adapters, security guardrails, and telemetry."""

from revlim.proxy.adapters import (
    NormalizedChunk,
    OllamaAdapter,
    OpenRouterAdapter,
    ProviderAdapter,
    VLLMLlamaCppAdapter,
    get_adapter,
    request_has_tools,
)
from revlim.proxy.app import create_app
from revlim.proxy.capabilities import (
    CapabilityDecision,
    CapabilityMode,
    HeadroomStatus,
    ProviderKind,
    classify_capability,
    detect_provider,
    is_restricted_or_encrypted_model,
)
from revlim.proxy.orchestrator import ProxyOrchestrator
from revlim.proxy.security import (
    LoopbackHostMiddleware,
    MaxBodySizeMiddleware,
    UpstreamSecurityError,
    extract_caller_secrets,
    is_allowed_localhost_origin,
    sanitize_error_detail,
    scrub_text_with_secrets,
    strip_hop_by_hop_headers,
    validate_upstream_url,
    verify_websocket_auth,
)
from revlim.proxy.sse import IncrementalSSEParser, SSEFrame, StreamReassembler
from revlim.proxy.telemetry import TelemetryHub, TraceStore

__all__ = [
    "CapabilityDecision",
    "CapabilityMode",
    "HeadroomStatus",
    "IncrementalSSEParser",
    "LoopbackHostMiddleware",
    "MaxBodySizeMiddleware",
    "NormalizedChunk",
    "OllamaAdapter",
    "OpenRouterAdapter",
    "ProviderAdapter",
    "ProviderKind",
    "ProxyOrchestrator",
    "SSEFrame",
    "StreamReassembler",
    "TelemetryHub",
    "TraceStore",
    "UpstreamSecurityError",
    "VLLMLlamaCppAdapter",
    "classify_capability",
    "create_app",
    "detect_provider",
    "extract_caller_secrets",
    "get_adapter",
    "is_allowed_localhost_origin",
    "is_restricted_or_encrypted_model",
    "request_has_tools",
    "sanitize_error_detail",
    "scrub_text_with_secrets",
    "strip_hop_by_hop_headers",
    "validate_upstream_url",
    "verify_websocket_auth",
]
