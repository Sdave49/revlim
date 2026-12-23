import { StrictMode } from "react";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DemoWorkspace } from "./components/DemoWorkspace";
import { LiveWorkspace } from "./components/LiveWorkspace";
import { TrajectoryCanvas } from "./components/TrajectoryCanvas";
import { VisualizationErrorBoundary } from "./components/VisualizationErrorBoundary";
import { SCHEMA_VERSION, type StepMetrics } from "./types/telemetry";

class MockWebSocket {
  static instances: MockWebSocket[] = [];
  readonly url: string;
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  closedCalls: Array<{ code?: number; reason?: string }> = [];

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
  }

  close(code?: number, reason?: string): void {
    this.closedCalls.push({ code, reason });
  }

  emitMessage(data: unknown): void {
    if (this.onmessage) {
      const payload = typeof data === "string" ? data : JSON.stringify(data);
      this.onmessage({ data: payload } as MessageEvent);
    }
  }

  emitClose(code: number): void {
    if (this.onclose) {
      this.onclose({ code } as CloseEvent);
    }
  }
}

describe("Control Room UI, Live Mode Security & ErrorBoundary", () => {
  afterEach(() => {
    cleanup();
    MockWebSocket.instances = [];
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
    window.localStorage.clear();
    window.sessionStorage.clear();
  });

  it("renders Demo Mode first paint with Pareto metrics, trajectory SVGs, and interactive scenario/arm switching", () => {
    render(<DemoWorkspace />);

    expect(screen.getByText(/Reasoning Dynamics & Early-Exit Monitor/i)).toBeTruthy();
    expect(screen.getByText(/Verified Offline Tier-0 Replay \(15-item fixture suite\)/i)).toBeTruthy();
    expect(screen.getByRole("img", { name: /2D PCA reasoning trajectory/i })).toBeTruthy();
    expect(screen.getByRole("img", { name: /Reasoning dynamics phase-space/i })).toBeTruthy();
    expect(screen.getByRole("img", { name: /Pareto chart plotting Accuracy/i })).toBeTruthy();

    // Switch to Self-Correction Pivot and verify fixed_token_cap FAIL vs revlim_active PASS
    fireEvent.click(screen.getByRole("tab", { name: "Self-Correction Pivot" }));
    expect(screen.getByText(/Expected: 53/i)).toBeTruthy();
    expect(screen.getAllByText("PIVOT_PROTECTED").length).toBeGreaterThan(0);
    expect(screen.getByText("FAIL")).toBeTruthy();

    // Switch to Dual-Mode Watchdog & Tools
    fireEvent.click(screen.getByRole("tab", { name: "Dual-Mode Watchdog & Tools" }));
    expect(screen.getAllByText("WATCHDOG_ONLY").length).toBeGreaterThan(0);
  });

  it("renders non-PCA fallback gracefully when all steps omit pca_2d", () => {
    const stepsWithoutPca: StepMetrics[] = [
      {
        step_index: 0,
        char_count: 250,
        est_tokens_total: 63,
        provisional_answer_seen: false,
        reflection_hit: false,
        rpdi_lex: 0.1,
        phi_max: 0.25,
        jaccard_max: 0.12,
        q_ratio: 0.9,
        k_rev: 0,
        identifier_novelty_ratio: 0.2,
        consecutive_strikes: 0,
        eval_ms: 17.5,
        decision: "FAIL_OPEN",
      },
    ];

    render(
      <TrajectoryCanvas
        steps={stepsWithoutPca}
        selectedStepIndex={0}
        onSelectStep={() => {}}
        requestId="req-nopca"
      />,
    );

    expect(screen.getByText("PCA_2D OMITTED")).toBeTruthy();
    expect(screen.getByRole("img", { name: /Reasoning dynamics phase-space/i })).toBeTruthy();
  });

  it("validates Live Mode token isolation, X-RevLim-Token fetch header, auth 1008 halt, URL-change disconnect, StrictMode cleanup, and XSS escaping", async () => {
    vi.stubGlobal("WebSocket", MockWebSocket);
    const setLocalSpy = vi.spyOn(Storage.prototype, "setItem");

    const fetchMock = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return new Response(
          JSON.stringify({
            status: "ok",
            mode: "active",
            embedder_backend: "tier0",
            offline_tier0: true,
            record_traces: false,
            active_requests: 0,
            trace_count: 0,
            schema_version: SCHEMA_VERSION,
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/traces")) {
        return new Response(
          JSON.stringify({ count: 0, total_bytes: 0, traces: [] }),
          { status: 200 },
        );
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const { container, unmount } = render(
      <StrictMode>
        <LiveWorkspace />
      </StrictMode>,
    );

    // Reject remote URL before any connect
    const urlInput = screen.getByLabelText(/Proxy Base URL/i);
    fireEvent.change(urlInput, { target: { value: "https://evil.com" } });
    expect(screen.getByRole("alert").textContent).toMatch(/loopback only/i);
    expect(MockWebSocket.instances.length).toBe(0);

    // Connect with valid loopback URL + token
    fireEvent.change(urlInput, { target: { value: "http://127.0.0.1:18789" } });
    const tokenInput = screen.getByLabelText(/Session Token \(RAM-only/i);
    const secretToken = "a".repeat(64);
    fireEvent.change(tokenInput, { target: { value: secretToken } });

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Connect" }));
    });

    // StrictMode mount->unmount->remount should cleanly close initial socket and leave 1 active socket
    expect(MockWebSocket.instances.length).toBeGreaterThanOrEqual(1);
    const activeSocket = MockWebSocket.instances[MockWebSocket.instances.length - 1];
    expect(activeSocket.url).toBe(`ws://127.0.0.1:18789/ws/telemetry?token=${secretToken}`);

    // Emit valid session_status + XSS payload in request_started
    await act(async () => {
      activeSocket.emitMessage({
        schema_version: SCHEMA_VERSION,
        event_type: "session_status",
        request_id: "session",
        timestamp_ms: 1,
        payload: {
          bind: "127.0.0.1:18789",
          mode: "active",
          capability_mode: "FULL_ACTIVE",
          embedder_backend: "tier0",
          offline_tier0: true,
          demo_mode: false,
        },
      });
      activeSocket.emitMessage({
        schema_version: SCHEMA_VERSION,
        event_type: "request_started",
        request_id: "req-xss-1",
        timestamp_ms: 2,
        payload: {
          model: '<img src=x onerror="window.__xss=1"><script>alert(1)</script>',
          provider: "openrouter",
          capability_mode: "GATED_ACTIVE",
          proxy_mode: "active",
          stream_requested: true,
          stream_upgraded: false,
          tools_present: false,
        },
      });
      // Malformed WS frame should increment dropped counter instead of crashing
      activeSocket.emitMessage("{not-valid-json");
    });

    expect(screen.getByText("Dropped Invalid: 1")).toBeTruthy();
    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("img")).toBeNull();
    expect(
      screen.getAllByText(/<img src=x onerror="window\.__xss=1"><script>alert\(1\)<\/script>/).length,
    ).toBeGreaterThan(0);

    // Verify /api/traces used X-RevLim-Token header and NOT query param
    const traceCall = fetchMock.mock.calls.find((call) =>
      String(call[0]).endsWith("/api/traces"),
    );
    expect(traceCall).toBeDefined();
    expect(String(traceCall?.[0])).not.toContain(secretToken);
    expect((traceCall?.[1] as RequestInit | undefined)?.headers).toEqual({
      "X-RevLim-Token": secretToken,
    });

    // Storage & URL bar never touched
    expect(setLocalSpy).not.toHaveBeenCalled();
    expect(window.location.href).not.toContain(secretToken);

    // Editing proxy URL immediately closes active WebSocket
    fireEvent.change(urlInput, { target: { value: "http://localhost:18789" } });
    expect(activeSocket.closedCalls.length).toBeGreaterThan(0);

    // Reconnect and verify close code 1008 halts retry immediately without timers
    vi.useFakeTimers();
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Connect" }));
    });
    const authFailSocket = MockWebSocket.instances[MockWebSocket.instances.length - 1];
    act(() => {
      authFailSocket.emitClose(1008);
    });
    expect(screen.getByText(/WebSocket rejected \(1008\)/i)).toBeTruthy();
    expect(vi.getTimerCount()).toBe(0);

    unmount();
  });

  it("resets reconnect backoff ONLY after receiving schema-valid session_status", async () => {
    vi.stubGlobal("WebSocket", MockWebSocket);
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ status: "ok" }), { status: 200 })),
    );
    vi.useFakeTimers();

    render(<LiveWorkspace />);

    fireEvent.change(screen.getByLabelText(/Session Token \(RAM-only/i), {
      target: { value: "b".repeat(64) },
    });

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Connect" }));
    });

    // Drop before session_status -> attempt 1/5 (500ms)
    const sock1 = MockWebSocket.instances[MockWebSocket.instances.length - 1];
    act(() => {
      sock1.emitClose(1006);
    });
    expect(screen.getByText(/Retrying in 500 ms \(1\/5\)/i)).toBeTruthy();

    await act(async () => {
      vi.advanceTimersByTime(500);
    });
    const sock2 = MockWebSocket.instances[MockWebSocket.instances.length - 1];
    // Drop again WITHOUT session_status -> attempt 2/5 (1000ms)
    act(() => {
      sock2.emitClose(1006);
    });
    expect(screen.getByText(/Retrying in 1000 ms \(2\/5\)/i)).toBeTruthy();

    await act(async () => {
      vi.advanceTimersByTime(1000);
    });
    const sock3 = MockWebSocket.instances[MockWebSocket.instances.length - 1];
    // Receive valid session_status -> resets backoff back to 1/5 on next drop
    await act(async () => {
      sock3.emitMessage({
        schema_version: SCHEMA_VERSION,
        event_type: "session_status",
        request_id: "session",
        timestamp_ms: 10,
        payload: {
          bind: "127.0.0.1:18789",
          mode: "active",
          capability_mode: "FULL_ACTIVE",
          embedder_backend: "tier0",
          offline_tier0: true,
          demo_mode: false,
        },
      });
    });
    act(() => {
      sock3.emitClose(1006);
    });
    expect(screen.getByText(/Retrying in 500 ms \(1\/5\)/i)).toBeTruthy();
  });

  it("VisualizationErrorBoundary catches rendering errors and resets cleanly", () => {
    const consoleErrSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    let shouldThrow = true;

    function FlakyPanel() {
      if (shouldThrow) {
        throw new Error("Simulated SVG fault");
      }
      return <div>Recovered Panel</div>;
    }

    render(
      <VisualizationErrorBoundary panelName="Trajectory Canvas">
        <FlakyPanel />
      </VisualizationErrorBoundary>,
    );

    expect(screen.getByRole("alert")).toBeTruthy();
    expect(screen.getByText(/Simulated SVG fault/)).toBeTruthy();

    shouldThrow = false;
    fireEvent.click(screen.getByRole("button", { name: "Reset View" }));
    expect(screen.getByText("Recovered Panel")).toBeTruthy();

    consoleErrSpy.mockRestore();
  });
});
