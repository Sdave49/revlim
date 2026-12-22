"""Pure-ASGI security middlewares, SSRF URL validator, header scrubbing, and WebSocket auth."""

from __future__ import annotations

import ipaddress
import json
import re
import secrets
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from fastapi import HTTPException, WebSocket
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from revlim.config import (
    DEFAULT_ALLOWED_HOSTS,
    RevLimSettings,
    is_loopback_host,
    scrub_secrets,
)

HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "host",
        "connection",
        "keep-alive",
        "transfer-encoding",
        "content-length",
        "te",
        "trailer",
        "upgrade",
        "proxy-authorization",
        "proxy-connection",
    }
)

_METADATA_HOSTNAMES: frozenset[str] = frozenset(
    {
        "metadata.google.internal",
        "metadata",
        "instance-data",
        "169.254.169.254",
    }
)

_IPV6_HOST_RE = re.compile(r"^\[::1\](?::([0-9]{1,5}))?$")
_IPV4_OR_NAME_HOST_RE = re.compile(r"^(127\.0\.0\.1|localhost)(?::([0-9]{1,5}))?$", re.IGNORECASE)
_STRICT_PORT_RE = re.compile(r"^[1-9][0-9]{0,4}$")
_NUMERIC_LABEL_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0[bB][01]+|0[0-7]*|[1-9][0-9]*)$")
_CANONICAL_DEC_OCTET_RE = re.compile(r"^(?:0|[1-9][0-9]{0,2})$")
_AUTH_SCHEME_RE = re.compile(r"^(?:Bearer|Basic|Token)\s+(.+)$", re.IGNORECASE)
_REDACTION_MARKER_RE = re.compile(r"\[REDACTED(?:_[A-Z0-9_]+)?\]")
_LOCALHOST_ORIGIN_RE = re.compile(
    r"^https?://(127\.0\.0\.1|localhost|\[::1\])(?::([0-9]{1,5}))?$",
    re.IGNORECASE,
)


class UpstreamSecurityError(ValueError):
    """Raised when an upstream URL or redirect violates SSRF/security policy."""

    def __init__(self, message: str, *, status_code: int = 403) -> None:
        super().__init__(message)
        self.status_code = status_code


def _is_valid_port(port_text: str | None) -> bool:
    if port_text is None:
        return True
    if not _STRICT_PORT_RE.match(port_text):
        return False
    return 1 <= int(port_text) <= 65535


def _parse_loopback_host_header(raw_host: str, allowed_hosts: frozenset[str]) -> bool:
    """Validate Host header strictly per RFC 3986 with optional valid numeric port."""
    if not raw_host or any(ch.isspace() for ch in raw_host):
        return False

    if raw_host.startswith("["):
        match = _IPV6_HOST_RE.match(raw_host)
        if not match or not _is_valid_port(match.group(1)):
            return False
        return "[::1]" in allowed_hosts or "::1" in allowed_hosts

    if "]" in raw_host:
        return False

    match = _IPV4_OR_NAME_HOST_RE.match(raw_host)
    if not match or not _is_valid_port(match.group(2)):
        return False
    host_only = match.group(1).lower()
    return host_only in allowed_hosts


async def _send_json_error(send: Send, status_code: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


class LoopbackHostMiddleware:
    """Pure-ASGI Host header guard accepting exact loopback RFC 3986 hosts."""

    def __init__(
        self,
        app: ASGIApp,
        allowed_hosts: Iterable[str] = DEFAULT_ALLOWED_HOSTS,
    ) -> None:
        self.app = app
        self.allowed_hosts = frozenset(h.strip().lower() for h in allowed_hosts if h.strip())

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope.get("type")
        if scope_type not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        host_headers = [
            value for name, value in scope.get("headers", ()) if name.lower() == b"host"
        ]
        valid = False
        if len(host_headers) == 1:
            try:
                raw_host = host_headers[0].decode("latin-1")
            except UnicodeDecodeError:
                raw_host = ""
            valid = _parse_loopback_host_header(raw_host, self.allowed_hosts)

        if not valid:
            if scope_type == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await _send_json_error(send, 400, "Invalid host header")
            return

        await self.app(scope, receive, send)


class MaxBodySizeMiddleware:
    """Pure-ASGI inbound request body cap for both Content-Length and chunked streams."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be >= 1")
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        content_lengths = [
            value for name, value in scope.get("headers", ()) if name.lower() == b"content-length"
        ]
        if len(content_lengths) > 1:
            await _send_json_error(send, 400, "Duplicate Content-Length header")
            return
        if len(content_lengths) == 1:
            raw_len = content_lengths[0].decode("latin-1").strip()
            if not raw_len or not raw_len.isascii() or not raw_len.isdigit():
                await _send_json_error(send, 400, "Invalid Content-Length header")
                return
            if int(raw_len) > self.max_bytes:
                await _send_json_error(send, 413, "Request body too large")
                return

        cumulative_bytes = 0
        response_started = False

        async def wrapped_receive() -> Message:
            nonlocal cumulative_bytes
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                cumulative_bytes += len(body)
                if not response_started and cumulative_bytes > self.max_bytes:
                    raise HTTPException(status_code=413, detail="Request body too large")
            return message

        async def wrapped_send(message: Message) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, wrapped_receive, wrapped_send)
        except HTTPException as exc:
            if response_started or exc.status_code != 413:
                raise
            await _send_json_error(send, 413, str(exc.detail))


def strip_hop_by_hop_headers(
    headers: Mapping[str, str] | Iterable[tuple[str, str]],
    *,
    extra_strip: Iterable[str] = (),
    strip_revlim_internal: bool = True,
) -> dict[str, str]:
    """Return headers with RFC 9110 hop-by-hop, Connection-named, and internal headers removed."""
    items = list(headers.items()) if isinstance(headers, Mapping) else list(headers)
    connection_tokens: set[str] = set()
    for name, value in items:
        if name.lower() == "connection":
            for token in value.split(","):
                cleaned = token.strip().lower()
                if cleaned:
                    connection_tokens.add(cleaned)

    blocked = HOP_BY_HOP_HEADERS | connection_tokens | {h.lower() for h in extra_strip}
    cleaned_headers: dict[str, str] = {}
    for name, value in items:
        lowered = name.lower()
        if lowered in blocked:
            continue
        if strip_revlim_internal and lowered.startswith("x-revlim-"):
            continue
        cleaned_headers[name] = value
    return cleaned_headers


def _extract_authority_host(netloc: str) -> str:
    """Extract raw host string from netloc without port, handling IPv6 brackets."""
    if netloc.startswith("["):
        end_idx = netloc.find("]")
        if end_idx == -1:
            raise UpstreamSecurityError("Malformed IPv6 host in upstream URL", status_code=400)
        rest = netloc[end_idx + 1 :]
        if rest and not rest.startswith(":"):
            raise UpstreamSecurityError("Malformed authority in upstream URL", status_code=400)
        return netloc[1:end_idx]
    if "]" in netloc:
        raise UpstreamSecurityError("Malformed bracket in upstream URL", status_code=400)
    if ":" in netloc:
        host_part, _, _ = netloc.partition(":")
        return host_part
    return netloc


def _reject_obfuscated_ipv4(host: str) -> None:
    """Reject decimal integer, octal, hex, or shorthand IPv4 notations (SSRF bypasses)."""
    if not host:
        return
    if _NUMERIC_LABEL_RE.match(host):
        raise UpstreamSecurityError(
            "Non-canonical numeric host literals are disallowed", status_code=403
        )
    labels = host.split(".")
    if all(_NUMERIC_LABEL_RE.match(label) for label in labels):
        if len(labels) != 4 or not all(_CANONICAL_DEC_OCTET_RE.match(label) for label in labels):
            raise UpstreamSecurityError(
                "Non-canonical or obfuscated IPv4 literals are disallowed", status_code=403
            )
        try:
            ipaddress.IPv4Address(host)
        except ValueError as exc:
            raise UpstreamSecurityError(
                "Invalid IPv4 literal in upstream URL", status_code=400
            ) from exc


def _validate_ip_address(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
    """Reject unspecified, link-local/metadata, multicast, reserved, and non-loopback private."""
    targets: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip_obj]
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        targets.append(ip_obj.ipv4_mapped)

    for candidate in targets:
        if candidate.is_unspecified:
            raise UpstreamSecurityError("Unspecified IP target is disallowed", status_code=403)
        if candidate.is_link_local:
            raise UpstreamSecurityError(
                "Link-local or cloud metadata IP target is disallowed", status_code=403
            )
        if candidate.is_multicast or (candidate.is_reserved and not candidate.is_loopback):
            raise UpstreamSecurityError(
                "Multicast or reserved IP target is disallowed", status_code=403
            )
        if candidate.is_private and not candidate.is_loopback:
            raise UpstreamSecurityError(
                "Non-loopback private IP target is disallowed", status_code=403
            )


def _normalize_allowlist_entry(entry: str) -> str:
    cleaned = entry.strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    return cleaned.rstrip(".")


def validate_upstream_url(raw_url: str, settings: RevLimSettings) -> str:
    """Validate upstream base URL against scheme, credential, SSRF IP, and host allowlist."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise UpstreamSecurityError("Upstream URL must not be empty", status_code=400)
    candidate = raw_url.strip()
    if any(ord(ch) <= 32 for ch in candidate):
        raise UpstreamSecurityError(
            "Upstream URL contains invalid whitespace or control characters", status_code=400
        )
    if "\\" in candidate or "%5c" in candidate.lower():
        raise UpstreamSecurityError(
            "Backslashes are disallowed in upstream URL", status_code=400
        )

    parsed = urlsplit(candidate)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise UpstreamSecurityError(
            f"Disallowed upstream URL scheme: {scheme or '<missing>'}", status_code=403
        )
    if parsed.query:
        raise UpstreamSecurityError("Upstream URL query parameters are disallowed", status_code=400)
    if parsed.fragment:
        raise UpstreamSecurityError("Upstream URL fragments are disallowed", status_code=400)
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise UpstreamSecurityError(
            "Embedded credentials in upstream URL are disallowed", status_code=403
        )
    if not parsed.netloc:
        raise UpstreamSecurityError("Upstream URL missing host", status_code=400)

    try:
        port = parsed.port
    except ValueError as exc:
        raise UpstreamSecurityError("Invalid port in upstream URL", status_code=400) from exc
    if port is not None and not (1 <= port <= 65535):
        raise UpstreamSecurityError("Out-of-range port in upstream URL", status_code=400)

    authority_host = _extract_authority_host(parsed.netloc)
    if authority_host.endswith("..") or ".." in authority_host:
        raise UpstreamSecurityError("Malformed host dots in upstream URL", status_code=400)
    if authority_host.endswith("."):
        authority_host = authority_host[:-1]
    normalized_host = authority_host.lower()
    if not normalized_host:
        raise UpstreamSecurityError("Upstream URL missing hostname", status_code=400)

    _reject_obfuscated_ipv4(normalized_host)

    if normalized_host in _METADATA_HOSTNAMES:
        raise UpstreamSecurityError("Cloud metadata hostname is disallowed", status_code=403)

    try:
        ip_obj = ipaddress.ip_address(normalized_host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        _validate_ip_address(ip_obj)

    allowlist = {
        _normalize_allowlist_entry(h)
        for h in (*settings.allowed_upstream_hosts, *settings.extra_upstream_hosts)
        if h.strip()
    }
    if normalized_host not in allowlist:
        raise UpstreamSecurityError(
            f"Upstream host {normalized_host!r} is not in allowed_upstream_hosts",
            status_code=403,
        )

    if (
        scheme == "http"
        and not is_loopback_host(normalized_host)
        and not settings.allow_insecure_http_non_loopback
    ):
        raise UpstreamSecurityError(
            "Plaintext HTTP upstream is only permitted for loopback hosts", status_code=403
        )

    path_segments = [seg for seg in parsed.path.split("/") if seg]
    for raw_seg in path_segments:
        decoded = raw_seg
        for _ in range(5):
            next_decoded = unquote(decoded)
            if next_decoded == decoded:
                break
            decoded = next_decoded
        else:
            if unquote(decoded) != decoded:
                raise UpstreamSecurityError(
                    "Excessive percent-encoding in upstream URL path", status_code=400
                )
        if decoded in (".", "..") or "/" in decoded or "\\" in decoded or "\x00" in decoded:
            raise UpstreamSecurityError("Path traversal segments are disallowed", status_code=400)

    rebuilt_host = f"[{normalized_host}]" if ":" in normalized_host else normalized_host
    rebuilt_netloc = f"{rebuilt_host}:{port}" if port is not None else rebuilt_host
    clean_path = parsed.path.rstrip("/")
    return urlunsplit((scheme, rebuilt_netloc, clean_path, "", ""))


def is_allowed_localhost_origin(origin: str | None) -> bool:
    """Return True only if Origin matches strict localhost http/https pattern with valid port."""
    if not origin or not isinstance(origin, str):
        return False
    match = _LOCALHOST_ORIGIN_RE.match(origin.strip())
    if not match:
        return False
    return _is_valid_port(match.group(2))


def extract_session_token(
    *,
    query_params: Mapping[str, str],
    headers: Mapping[str, str],
) -> str | None:
    """Extract session token from ?token=, X-RevLim-Token, or Authorization: Bearer."""
    token = query_params.get("token")
    if token:
        return token.strip()
    header_token = headers.get("x-revlim-token")
    if header_token:
        return header_token.strip()
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def verify_token(candidate: str | None, expected_token: str) -> bool:
    """Constant-time validation of the 256-bit RevLim session token."""
    if not candidate or not expected_token:
        return False
    try:
        cand_bytes = candidate.encode("utf-8")
        exp_bytes = expected_token.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return secrets.compare_digest(cand_bytes, exp_bytes)


def verify_websocket_auth(websocket: WebSocket, settings: RevLimSettings) -> bool:
    """Enforce strict localhost Origin AND valid session_token on WebSocket connections."""
    origin = websocket.headers.get("origin")
    if not is_allowed_localhost_origin(origin):
        return False
    token = extract_session_token(query_params=websocket.query_params, headers=websocket.headers)
    return verify_token(token, settings.session_token)


def extract_caller_secrets(
    headers: Mapping[str, str] | Iterable[tuple[str, str]],
) -> tuple[str, ...]:
    """Extract request-local credential values and URL-encoded variants for redaction."""
    items = list(headers.items()) if isinstance(headers, Mapping) else list(headers)
    candidates: list[str] = []

    def add_candidate(raw_secret: str, *, min_len: int) -> None:
        cleaned = raw_secret.strip()
        if len(cleaned) < min_len:
            return
        candidates.append(cleaned)
        encoded = quote(cleaned, safe="")
        if encoded != cleaned:
            candidates.append(encoded)

    for name, value in items:
        lowered = name.lower()
        if lowered in ("authorization", "proxy-authorization"):
            stripped = value.strip()
            match = _AUTH_SCHEME_RE.match(stripped)
            if match:
                add_candidate(match.group(1), min_len=6)
            else:
                add_candidate(stripped, min_len=6)
        elif lowered == "x-api-key":
            add_candidate(value, min_len=6)
        elif lowered == "cookie":
            for pair in value.split(";"):
                if "=" not in pair:
                    continue
                _, _, cookie_val = pair.partition("=")
                add_candidate(cookie_val, min_len=8)

    unique = dict.fromkeys(candidates)
    return tuple(sorted(unique.keys(), key=len, reverse=True))


def scrub_text_with_secrets(
    text: str,
    settings: RevLimSettings,
    *,
    extra_secrets: Iterable[str] = (),
) -> str:
    """Scrub env secrets, session token, and request-local caller credentials safely."""
    ordered_secrets = sorted(
        {s for s in extra_secrets if isinstance(s, str) and len(s) >= 6},
        key=len,
        reverse=True,
    )
    scrubbed = scrub_secrets(text, extra_secrets=(settings.session_token, *ordered_secrets))
    if not ordered_secrets:
        return scrubbed

    secret_re = re.compile("|".join(re.escape(s) for s in ordered_secrets))

    def _replace_segment(segment: str) -> str:
        return secret_re.sub("[REDACTED]", segment)

    parts: list[str] = []
    last_idx = 0
    for marker in _REDACTION_MARKER_RE.finditer(scrubbed):
        if marker.start() > last_idx:
            parts.append(_replace_segment(scrubbed[last_idx : marker.start()]))
        parts.append(marker.group(0))
        last_idx = marker.end()
    if last_idx < len(scrubbed):
        parts.append(_replace_segment(scrubbed[last_idx:]))
    return "".join(parts)


def sanitize_error_detail(
    detail: Any,
    settings: RevLimSettings,
    *,
    max_len: int = 512,
    extra_secrets: Iterable[str] = (),
) -> str:
    """Scrub secrets, auth headers, query tokens, and caller credentials from errors."""
    raw = str(detail)
    scrubbed = scrub_text_with_secrets(raw, settings, extra_secrets=extra_secrets)
    if len(scrubbed) > max_len:
        return scrubbed[:max_len] + "...[TRUNCATED]"
    return scrubbed
