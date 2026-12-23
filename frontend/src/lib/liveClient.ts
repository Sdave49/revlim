import { IS_DEMO_MODE } from "./mode";
import {
  buildWebSocketTelemetryUrl,
  scrubErrorText,
  validateLoopbackProxyUrl,
} from "./security";
import {
  type CapabilityProbeResult,
  type LiveHealthStatus,
  type ParsedTelemetryEnvelope,
  isPlainObject,
  parseTelemetryEnvelope,
} from "../types/telemetry";
import type { HydratedTraceRecord } from "../state/telemetryStore";

export type LiveConnectionState =
  | "idle"
  | "connecting"
  | "connected"
  | "reconnecting"
  | "auth_error"
  | "error";

const FETCH_TIMEOUT_MS = 5000;
const MAX_WS_PAYLOAD_BYTES = 256_000;
const RECONNECT_BACKOFF_MS = [500, 1000, 2000, 4000, 8000] as const;

function assertLiveEnabled(): void {
  if (IS_DEMO_MODE) {
    throw new Error("Live proxy client cannot run while Demo Mode is active.");
  }
}

async function fetchJsonWithTimeout(
  url: string,
  init: RequestInit,
  rawToken?: string,
  externalSignal?: AbortSignal,
): Promise<{ status: number; ok: boolean; data: unknown }> {
  assertLiveEnabled();
  const controller = new AbortController();
  const timeoutId = globalThis.setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);

  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  try {
    const response = await globalThis.fetch(url, {
      ...init,
      signal: controller.signal,
    });
    const text = await response.text();
    let parsed: unknown = null;
    if (text.trim()) {
      try {
        parsed = JSON.parse(text);
      } catch {
        parsed = { detail: scrubErrorText(text.slice(0, 256), rawToken) };
      }
    }
    return { status: response.status, ok: response.ok, data: parsed };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(scrubErrorText(msg, rawToken));
  } finally {
    globalThis.clearTimeout(timeoutId);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }
}

export async function probeLiveHealth(
  proxyUrl: string,
  signal?: AbortSignal,
): Promise<LiveHealthStatus> {
  assertLiveEnabled();
  const validated = validateLoopbackProxyUrl(proxyUrl);
  if (!validated.ok) {
    throw new Error(validated.error);
  }
  const res = await fetchJsonWithTimeout(`${validated.httpUrl}/health`, { method: "GET" }, undefined, signal);
  if (!res.ok || !isPlainObject(res.data)) {
    throw new Error(`Health probe failed (HTTP ${res.status}).`);
  }
  const d = res.data;
  return {
    status: typeof d.status === "string" ? d.status : "unknown",
    mode: typeof d.mode === "string" ? d.mode : "active",
    embedder_backend: typeof d.embedder_backend === "string" ? d.embedder_backend : "unknown",
    offline_tier0: Boolean(d.offline_tier0),
    record_traces: Boolean(d.record_traces),
    active_requests: typeof d.active_requests === "number" ? d.active_requests : 0,
    trace_count: typeof d.trace_count === "number" ? d.trace_count : 0,
    schema_version: typeof d.schema_version === "string" ? d.schema_version : "2.0.0",
  };
}

export async function probeLiveCapabilities(
  proxyUrl: string,
  model: string,
  upstream?: string,
  signal?: AbortSignal,
): Promise<CapabilityProbeResult> {
  assertLiveEnabled();
  const validated = validateLoopbackProxyUrl(proxyUrl);
  if (!validated.ok) {
    throw new Error(validated.error);
  }
  const cleanModel = model.trim();
  if (!cleanModel) {
    throw new Error("Model identifier is required for capability check.");
  }
  const params = new URLSearchParams({ model: cleanModel });
  if (upstream && upstream.trim()) {
    params.set("upstream", upstream.trim());
  }
  const res = await fetchJsonWithTimeout(
    `${validated.httpUrl}/api/capabilities?${params.toString()}`,
    { method: "GET" },
    undefined,
    signal,
  );
  if (!res.ok || !isPlainObject(res.data)) {
    const detail =
      isPlainObject(res.data) && typeof res.data.detail === "string"
        ? scrubErrorText(res.data.detail)
        : `Capability check failed (HTTP ${res.status}).`;
    throw new Error(detail);
  }
  const d = res.data;
  return {
    provider: typeof d.provider === "string" ? d.provider : "unknown",
    model: typeof d.model === "string" ? d.model : cleanModel,
    capability_mode: (typeof d.capability_mode === "string"
      ? d.capability_mode
      : "WATCHDOG_ONLY") as CapabilityProbeResult["capability_mode"],
    can_intervene_converged: Boolean(d.can_intervene_converged),
    can_intervene_loop_breaker: Boolean(d.can_intervene_loop_breaker),
    reason: typeof d.reason === "string" ? d.reason : "",
  };
}

export async function fetchLiveTraces(
  proxyUrl: string,
  sessionToken: string,
  signal?: AbortSignal,
): Promise<{ status: number; traces: HydratedTraceRecord[] }> {
  assertLiveEnabled();
  const validated = validateLoopbackProxyUrl(proxyUrl);
  if (!validated.ok) {
    throw new Error(validated.error);
  }
  const token = sessionToken.trim();
  const res = await fetchJsonWithTimeout(
    `${validated.httpUrl}/api/traces`,
    {
      method: "GET",
      headers: {
        "X-RevLim-Token": token,
      },
    },
    token,
    signal,
  );
  if (res.status === 401 || res.status === 403) {
    return { status: res.status, traces: [] };
  }
  if (!res.ok || !isPlainObject(res.data) || !Array.isArray(res.data.traces)) {
    throw new Error(scrubErrorText(`Trace fetch failed (HTTP ${res.status}).`, token));
  }
  return {
    status: res.status,
    traces: res.data.traces as HydratedTraceRecord[],
  };
}

export interface LiveTelemetryCallbacks {
  onStatusChange: (status: LiveConnectionState, message: string | null) => void;
  onEnvelope: (envelope: ParsedTelemetryEnvelope) => void;
  onHydrateTraces: (traces: HydratedTraceRecord[]) => void;
  onMalformedFrame: () => void;
  onHealthUpdate: (health: LiveHealthStatus) => void;
}

export class LiveTelemetryClient {
  private readonly httpUrl: string;
  private readonly wsUrl: string;
  private readonly token: string;
  private readonly callbacks: LiveTelemetryCallbacks;

  private disposed = false;
  private connectionId = 0;
  private ws: WebSocket | null = null;
  private reconnectAttempt = 0;
  private reconnectTimer: ReturnType<typeof globalThis.setTimeout> | null = null;
  private abortController: AbortController | null = null;
  private hydratedForConnection = false;

  constructor(proxyUrl: string, sessionToken: string, callbacks: LiveTelemetryCallbacks) {
    assertLiveEnabled();
    const validated = validateLoopbackProxyUrl(proxyUrl);
    if (!validated.ok) {
      throw new Error(validated.error);
    }
    const cleanToken = sessionToken.trim();
    if (!cleanToken) {
      throw new Error("Session token is required.");
    }
    this.httpUrl = validated.httpUrl;
    this.wsUrl = validated.wsUrl;
    this.token = cleanToken;
    this.callbacks = callbacks;
  }

  start(): void {
    assertLiveEnabled();
    if (this.disposed) {
      return;
    }
    this.openSocket(false);
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.connectionId += 1;
    if (this.reconnectTimer !== null) {
      globalThis.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.abortController !== null) {
      this.abortController.abort();
      this.abortController = null;
    }
    if (this.ws !== null) {
      try {
        this.ws.close(1000, "client_disconnect");
      } catch {
        // Ignore teardown socket state errors.
      }
      this.ws = null;
    }
  }

  private openSocket(isRetry: boolean): void {
    if (this.disposed) {
      return;
    }
    this.connectionId += 1;
    const seq = this.connectionId;
    this.hydratedForConnection = false;

    if (this.abortController !== null) {
      this.abortController.abort();
    }
    this.abortController = new AbortController();
    const signal = this.abortController.signal;

    this.callbacks.onStatusChange(
      isRetry ? "reconnecting" : "connecting",
      isRetry
        ? `Reconnecting to ${this.httpUrl} (attempt ${this.reconnectAttempt}/${RECONNECT_BACKOFF_MS.length})...`
        : `Connecting to ${this.httpUrl}...`,
    );

    void probeLiveHealth(this.httpUrl, signal)
      .then((health) => {
        if (!this.disposed && seq === this.connectionId) {
          this.callbacks.onHealthUpdate(health);
        }
      })
      .catch(() => {
        // Health failure is surfaced via WebSocket close/error status.
      });

    let socket: WebSocket;
    try {
      socket = new WebSocket(buildWebSocketTelemetryUrl(this.wsUrl, this.token));
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.callbacks.onStatusChange("error", scrubErrorText(msg, this.token));
      return;
    }
    this.ws = socket;

    socket.onopen = () => {
      if (this.disposed || seq !== this.connectionId) {
        try {
          socket.close(1000, "stale");
        } catch {
          // Ignore stale close.
        }
      }
    };

    socket.onmessage = (event: MessageEvent) => {
      if (this.disposed || seq !== this.connectionId) {
        return;
      }
      if (typeof event.data !== "string" || event.data.length > MAX_WS_PAYLOAD_BYTES) {
        this.callbacks.onMalformedFrame();
        return;
      }
      let decoded: unknown;
      try {
        decoded = JSON.parse(event.data);
      } catch {
        this.callbacks.onMalformedFrame();
        return;
      }
      const envelope = parseTelemetryEnvelope(decoded);
      if (!envelope) {
        this.callbacks.onMalformedFrame();
        return;
      }

      if (envelope.event_type === "session_status") {
        // Reset backoff ONLY after receiving a schema-valid session_status frame.
        this.reconnectAttempt = 0;
        this.callbacks.onStatusChange("connected", `Connected to ${this.httpUrl}`);
        if (!this.hydratedForConnection) {
          this.hydratedForConnection = true;
          void fetchLiveTraces(this.httpUrl, this.token, signal)
            .then((res) => {
              if (this.disposed || seq !== this.connectionId) {
                return;
              }
              if (res.status === 401 || res.status === 403) {
                this.callbacks.onStatusChange(
                  "auth_error",
                  `Authorization rejected (HTTP ${res.status}). Check session_token.`,
                );
                this.dispose();
                return;
              }
              this.callbacks.onHydrateTraces(res.traces);
            })
            .catch(() => {
              // Non-fatal; live WS telemetry continues streaming.
            });
        }
      }

      this.callbacks.onEnvelope(envelope);
    };

    socket.onerror = () => {
      if (this.disposed || seq !== this.connectionId) {
        return;
      }
      // Browser fires onclose immediately after onerror; let onclose handle backoff/auth.
    };

    socket.onclose = (closeEvent: CloseEvent) => {
      if (this.disposed || seq !== this.connectionId) {
        return;
      }
      this.ws = null;

      if (closeEvent.code === 1008) {
        this.callbacks.onStatusChange(
          "auth_error",
          "WebSocket rejected (1008): verify localhost Origin and 256-bit session_token.",
        );
        this.disposed = true;
        return;
      }

      if (closeEvent.code === 1000) {
        this.callbacks.onStatusChange("idle", "Disconnected.");
        return;
      }

      if (this.reconnectAttempt >= RECONNECT_BACKOFF_MS.length) {
        this.callbacks.onStatusChange(
          "error",
          `Connection lost after ${RECONNECT_BACKOFF_MS.length} reconnect attempts. Check revlim serve and retry.`,
        );
        return;
      }

      const delay = RECONNECT_BACKOFF_MS[this.reconnectAttempt];
      this.reconnectAttempt += 1;
      this.callbacks.onStatusChange(
        "reconnecting",
        `Socket closed (${closeEvent.code || "network"}). Retrying in ${delay} ms (${this.reconnectAttempt}/${RECONNECT_BACKOFF_MS.length})...`,
      );
      this.reconnectTimer = globalThis.setTimeout(() => {
        this.reconnectTimer = null;
        this.openSocket(true);
      }, delay);
    };
  }
}


export interface LiveSeatbeltStatus {
  mode: string;
  active_sessions: number;
  spend: {
    hourly_usd: number;
    daily_usd: number;
    session_cap_usd: number | null;
    hourly_cap_usd: number | null;
    daily_cap_usd: number | null;
  };
  receipt_today: {
    requests_total: number;
    shadow_requests: number;
    active_requests: number;
    actual_spend_usd: number;
    saved_usd: number;
    shadow_would_save_usd: number;
    saved_tokens: number;
    shadow_would_save_tokens: number;
    reasoning_loops_caught: number;
    agent_doom_loops_caught: number;
    output_loops_caught: number;
    noise_chars_trimmed: number;
    cache_hits: number;
    cache_busts: number;
    failovers: number;
    budget_blocks: number;
  };
}

function asNumber(value: unknown, fallback = 0): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function asOptNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export async function fetchLiveSeatbeltStatus(
  proxyUrl: string,
  sessionToken: string,
  signal?: AbortSignal,
): Promise<LiveSeatbeltStatus> {
  assertLiveEnabled();
  const validated = validateLoopbackProxyUrl(proxyUrl);
  if (!validated.ok) {
    throw new Error(validated.error);
  }
  const token = sessionToken.trim();
  const res = await fetchJsonWithTimeout(
    `${validated.httpUrl}/api/v2/seatbelt/status`,
    {
      method: "GET",
      headers: {
        "X-RevLim-Token": token,
      },
    },
    token,
    signal,
  );
  if (!res.ok || !isPlainObject(res.data)) {
    throw new Error(`Seatbelt status failed (HTTP ${res.status}).`);
  }
  const d = res.data;
  const spend = isPlainObject(d.spend) ? d.spend : {};
  const rec = isPlainObject(d.receipt_today) ? d.receipt_today : {};
  return {
    mode: typeof d.mode === "string" ? d.mode : "shadow",
    active_sessions: asNumber(d.active_sessions),
    spend: {
      hourly_usd: asNumber(spend.hourly_usd),
      daily_usd: asNumber(spend.daily_usd),
      session_cap_usd: asOptNumber(spend.session_cap_usd),
      hourly_cap_usd: asOptNumber(spend.hourly_cap_usd),
      daily_cap_usd: asOptNumber(spend.daily_cap_usd),
    },
    receipt_today: {
      requests_total: asNumber(rec.requests_total),
      shadow_requests: asNumber(rec.shadow_requests),
      active_requests: asNumber(rec.active_requests),
      actual_spend_usd: asNumber(rec.actual_spend_usd),
      saved_usd: asNumber(rec.saved_usd),
      shadow_would_save_usd: asNumber(rec.shadow_would_save_usd),
      saved_tokens: asNumber(rec.saved_tokens),
      shadow_would_save_tokens: asNumber(rec.shadow_would_save_tokens),
      reasoning_loops_caught: asNumber(rec.reasoning_loops_caught),
      agent_doom_loops_caught: asNumber(rec.agent_doom_loops_caught),
      output_loops_caught: asNumber(rec.output_loops_caught),
      noise_chars_trimmed: asNumber(rec.noise_chars_trimmed),
      cache_hits: asNumber(rec.cache_hits),
      cache_busts: asNumber(rec.cache_busts),
      failovers: asNumber(rec.failovers),
      budget_blocks: asNumber(rec.budget_blocks),
    },
  };
}
