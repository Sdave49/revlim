export type LoopbackValidationResult =
  | {
      ok: true;
      httpUrl: string;
      wsUrl: string;
      normalizedOrigin: string;
      hostname: string;
      port: string;
    }
  | {
      ok: false;
      error: string;
    };

const STRICT_LOOPBACK_AUTHORITY_RE =
  /^(https?):\/\/(\[::1\]|127\.0\.0\.1|localhost)(?::([1-9][0-9]{0,4}))?\/?$/i;

const ALLOWED_LOOPBACK_HOSTNAMES = new Set(["127.0.0.1", "localhost", "[::1]"]);

export function validateLoopbackProxyUrl(raw: string): LoopbackValidationResult {
  if (typeof raw !== "string") {
    return { ok: false, error: "Proxy URL must be a string." };
  }
  const candidate = raw.trim();
  if (!candidate) {
    return { ok: false, error: "Proxy URL is required." };
  }
  if (/[\u0000-\u0020\u007f]/.test(candidate)) {
    return {
      ok: false,
      error: "Proxy URL cannot contain whitespace or control characters.",
    };
  }
  if (candidate.includes("\\") || candidate.toLowerCase().includes("%5c")) {
    return { ok: false, error: "Backslashes are not allowed in proxy URL." };
  }
  if (candidate.includes("@")) {
    return {
      ok: false,
      error: "Embedded credentials are not allowed in proxy URL.",
    };
  }

  const authorityMatch = STRICT_LOOPBACK_AUTHORITY_RE.exec(candidate);
  if (!authorityMatch) {
    return {
      ok: false,
      error:
        "Proxy URL must target loopback only: http(s)://127.0.0.1[:port], localhost[:port], or [::1][:port].",
    };
  }

  const portText = authorityMatch[3];
  if (portText !== undefined) {
    const portNum = Number(portText);
    if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
      return {
        ok: false,
        error: "Proxy URL port must be an integer between 1 and 65535.",
      };
    }
  }

  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    return { ok: false, error: "Malformed proxy URL." };
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return { ok: false, error: "Proxy URL scheme must be http: or https:." };
  }
  if (parsed.username !== "" || parsed.password !== "") {
    return { ok: false, error: "Credentials in proxy URL are disallowed." };
  }
  if (parsed.search !== "" || parsed.hash !== "") {
    return {
      ok: false,
      error: "Query parameters and URL fragments are not allowed in proxy URL.",
    };
  }
  if (parsed.pathname !== "/") {
    return { ok: false, error: "Proxy base URL must not include a subpath." };
  }

  const hostnameLower = parsed.hostname.toLowerCase();
  if (!ALLOWED_LOOPBACK_HOSTNAMES.has(hostnameLower)) {
    return {
      ok: false,
      error: `Non-loopback host ${parsed.hostname} is disallowed for token security.`,
    };
  }

  const portSuffix = parsed.port ? `:${parsed.port}` : "";
  const canonicalHost = `${hostnameLower}${portSuffix}`;
  const httpScheme = parsed.protocol;
  const wsScheme = httpScheme === "https:" ? "wss:" : "ws:";

  return {
    ok: true,
    httpUrl: `${httpScheme}//${canonicalHost}`,
    wsUrl: `${wsScheme}//${canonicalHost}`,
    normalizedOrigin: `${httpScheme}//${canonicalHost}`,
    hostname: hostnameLower,
    port: parsed.port,
  };
}

export function buildWebSocketTelemetryUrl(wsBaseUrl: string, token: string): string {
  const cleanBase = wsBaseUrl.replace(/\/+$/, "");
  const trimmedToken = token.trim();
  return `${cleanBase}/ws/telemetry?token=${encodeURIComponent(trimmedToken)}`;
}

export function scrubErrorText(text: string, rawToken?: string): string {
  if (typeof text !== "string" || !text) {
    return "";
  }
  let cleaned = text;
  const trimmedToken = typeof rawToken === "string" ? rawToken.trim() : "";
  if (trimmedToken.length >= 4) {
    cleaned = cleaned.split(trimmedToken).join("[REDACTED]");
    const encoded = encodeURIComponent(trimmedToken);
    if (encoded && encoded !== trimmedToken) {
      cleaned = cleaned.split(encoded).join("[REDACTED]");
    }
  }
  cleaned = cleaned.replace(/sk-or-v1-[A-Za-z0-9._-]+/g, "[REDACTED_OPENROUTER_KEY]");
  cleaned = cleaned.replace(/\bsk-[A-Za-z0-9._-]{12,}/g, "[REDACTED_API_KEY]");
  cleaned = cleaned.replace(/(Bearer\s+)[A-Za-z0-9._~+/-]+=*/gi, "$1[REDACTED]");
  cleaned = cleaned.replace(
    /([?&](?:token|api_key|key|access_token|session_token)=)[^&\s"'#]+/gi,
    "$1[REDACTED]",
  );
  cleaned = cleaned.replace(
    /\b(Authorization|x-api-key|Cookie|Proxy-Authorization|x-revlim-token)\s*([:=])\s*[^\r\n]+/gim,
    "$1$2 [REDACTED]",
  );
  return cleaned;
}
