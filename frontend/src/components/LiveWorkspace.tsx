import { useCallback, useEffect, useReducer, useState } from "react";
import {
  LiveTelemetryClient,
  type LiveConnectionState,
  type LiveSeatbeltStatus,
  fetchLiveSeatbeltStatus,
  probeLiveCapabilities,
} from "../lib/liveClient";
import { scrubErrorText, validateLoopbackProxyUrl } from "../lib/security";
import {
  createInitialTelemetryState,
  telemetryReducer,
} from "../state/telemetryStore";
import type { CapabilityProbeResult, LiveHealthStatus } from "../types/telemetry";
import { ControlRoomHeader } from "./ControlRoomHeader";
import { KpiStrip } from "./KpiStrip";
import { LiveConnectionPanel } from "./LiveConnectionPanel";
import { RequestSwitcher } from "./RequestSwitcher";
import { SavingsReceiptCard } from "./SavingsReceiptCard";
import { TelemetryInspector } from "./TelemetryInspector";
import { TrajectoryCanvas } from "./TrajectoryCanvas";
import { VisualizationErrorBoundary } from "./VisualizationErrorBoundary";

interface ActiveLiveSession {
  proxyUrl: string;
  token: string;
  nonce: number;
}

interface InitialHashAuth {
  proxyUrl: string;
  token: string;
  autoConnect: boolean;
}

function readInitialHashAuth(): InitialHashAuth {
  const fallbackUrl = "http://127.0.0.1:18789";
  if (typeof window === "undefined") {
    return { proxyUrl: fallbackUrl, token: "", autoConnect: false };
  }
  const rawHash = window.location.hash.startsWith("#")
    ? window.location.hash.slice(1)
    : window.location.hash;
  const params = new URLSearchParams(rawHash);
  const token = (params.get("token") ?? "").trim();
  const proxyOverride = (params.get("proxy") ?? "").trim();

  let proxyUrl = fallbackUrl;
  if (proxyOverride) {
    const validated = validateLoopbackProxyUrl(proxyOverride);
    if (validated.ok) {
      proxyUrl = validated.httpUrl;
    }
  } else if (token.length > 0) {
    const originCheck = validateLoopbackProxyUrl(window.location.origin);
    if (originCheck.ok) {
      proxyUrl = originCheck.httpUrl;
    }
  }
  return { proxyUrl, token, autoConnect: token.length > 0 };
}

export function LiveWorkspace() {
  const [initialAuth] = useState<InitialHashAuth>(() => readInitialHashAuth());
  const [proxyUrlInput, setProxyUrlInput] = useState(initialAuth.proxyUrl);
  const [sessionTokenInput, setSessionTokenInput] = useState(initialAuth.token);
  const [activeSession, setActiveSession] = useState<ActiveLiveSession | null>(() =>
    initialAuth.autoConnect
      ? { proxyUrl: initialAuth.proxyUrl, token: initialAuth.token, nonce: Date.now() }
      : null,
  );

  useEffect(() => {
    if (!initialAuth.autoConnect || typeof window === "undefined") {
      return;
    }
    const rawHash = window.location.hash.startsWith("#")
      ? window.location.hash.slice(1)
      : window.location.hash;
    const params = new URLSearchParams(rawHash);
    if (params.has("token")) {
      params.delete("token");
      const rest = params.toString();
      window.history.replaceState(
        null,
        "",
        window.location.pathname + window.location.search + (rest ? `#${rest}` : ""),
      );
    }
  }, [initialAuth.autoConnect]);
  const [connectionState, setConnectionState] = useState<LiveConnectionState>("idle");
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [healthStatus, setHealthStatus] = useState<LiveHealthStatus | null>(null);
  const [selectedStepIndex, setSelectedStepIndex] = useState<number | null>(null);
  const [seatbeltStatus, setSeatbeltStatus] = useState<LiveSeatbeltStatus | null>(null);

  const [store, dispatch] = useReducer(telemetryReducer, undefined, () =>
    createInitialTelemetryState(null),
  );

  useEffect(() => {
    if (!activeSession) {
      return;
    }

    let isDisposed = false;
    const client = new LiveTelemetryClient(activeSession.proxyUrl, activeSession.token, {
      onStatusChange: (nextState, msg) => {
        if (!isDisposed) {
          setConnectionState(nextState);
          setStatusMessage(msg);
        }
      },
      onEnvelope: (envelope) => {
        if (!isDisposed) {
          dispatch({ type: "INGEST_ENVELOPE", envelope });
        }
      },
      onHydrateTraces: (traces) => {
        if (!isDisposed) {
          dispatch({ type: "HYDRATE_TRACES", traces });
        }
      },
      onMalformedFrame: () => {
        if (!isDisposed) {
          dispatch({ type: "RECORD_MALFORMED_FRAME" });
        }
      },
      onHealthUpdate: (health) => {
        if (!isDisposed) {
          setHealthStatus(health);
        }
      },
    });

    client.start();

    return () => {
      isDisposed = true;
      client.dispose();
    };
  }, [activeSession]);

  useEffect(() => {
    if (!activeSession || connectionState !== "connected") {
      if (!activeSession || connectionState === "auth_error") {
        setSeatbeltStatus(null);
      }
      return;
    }
    let disposed = false;
    const controller = new AbortController();
    const poll = () => {
      fetchLiveSeatbeltStatus(
        activeSession.proxyUrl,
        activeSession.token,
        controller.signal,
      )
        .then((next) => {
          if (!disposed) {
            setSeatbeltStatus(next);
          }
        })
        .catch(() => {
          // Non-fatal: keep HUD responsive if v2 status poll momentarily fails.
        });
    };
    poll();
    const timerId = globalThis.setInterval(poll, 5000);
    return () => {
      disposed = true;
      controller.abort();
      globalThis.clearInterval(timerId);
    };
  }, [activeSession, connectionState]);

  const handleProxyUrlChange = useCallback(
    (nextUrl: string) => {
      setProxyUrlInput(nextUrl);
      // Immediately drop active connection if proxy URL is edited so tokens never cross targets.
      if (activeSession !== null) {
        setActiveSession(null);
        setConnectionState("idle");
        setStatusMessage("Disconnected because proxy URL changed.");
      }
    },
    [activeSession],
  );

  const handleConnect = useCallback(() => {
    const validated = validateLoopbackProxyUrl(proxyUrlInput);
    const trimmedToken = sessionTokenInput.trim();
    if (!validated.ok || !trimmedToken) {
      return;
    }
    setActiveSession({
      proxyUrl: validated.httpUrl,
      token: trimmedToken,
      nonce: Date.now(),
    });
  }, [proxyUrlInput, sessionTokenInput]);

  const handleDisconnect = useCallback(() => {
    setActiveSession(null);
    setSessionTokenInput("");
    setConnectionState("idle");
    setStatusMessage("Disconnected and cleared session token from memory.");
  }, []);

  const handleProbeCapabilities = useCallback(
    (model: string, upstream: string): Promise<CapabilityProbeResult> =>
      probeLiveCapabilities(proxyUrlInput, model, upstream),
    [proxyUrlInput],
  );

  const handleSelectRequest = useCallback((requestId: string) => {
    dispatch({ type: "SELECT_REQUEST", requestId });
    setSelectedStepIndex(null);
  }, []);

  const activeRequest =
    store.selectedRequestId && store.requestsById[store.selectedRequestId]
      ? store.requestsById[store.selectedRequestId]
      : null;

  return (
    <main className="control-room">
      <ControlRoomHeader
        isDemoMode={false}
        modeLabel={
          store.sessionStatus?.mode ?? healthStatus?.mode ?? "active"
        }
        capabilityMode={
          activeRequest?.capabilityMode ??
          store.sessionStatus?.capability_mode ??
          "FULL_ACTIVE"
        }
        embedderBackend={
          store.sessionStatus?.embedder_backend ??
          healthStatus?.embedder_backend ??
          "tier0"
        }
        connectionState={connectionState}
        malformedFramesDropped={store.malformedFramesDropped}
        activeRequestsCount={healthStatus?.active_requests}
      />

      <LiveConnectionPanel
        proxyUrlInput={proxyUrlInput}
        onProxyUrlChange={handleProxyUrlChange}
        sessionTokenInput={sessionTokenInput}
        onSessionTokenChange={setSessionTokenInput}
        isConnectedOrConnecting={activeSession !== null}
        connectionState={connectionState}
        statusMessage={statusMessage}
        healthStatus={healthStatus}
        onConnect={handleConnect}
        onDisconnect={handleDisconnect}
        onProbeCapabilities={handleProbeCapabilities}
      />

      {seatbeltStatus ? (
        <SavingsReceiptCard status={seatbeltStatus} />
      ) : null}

      <KpiStrip request={activeRequest} />

      <RequestSwitcher
        requestOrder={store.requestOrder}
        requestsById={store.requestsById}
        selectedRequestId={store.selectedRequestId}
        onSelectRequest={handleSelectRequest}
      />

      <VisualizationErrorBoundary
        panelName="Reasoning Trajectory & Dynamics"
        sanitizeMessage={scrubErrorText}
      >
        <TrajectoryCanvas
          steps={activeRequest ? activeRequest.steps : []}
          selectedStepIndex={selectedStepIndex}
          onSelectStep={setSelectedStepIndex}
          requestId={activeRequest ? activeRequest.requestId : null}
        />
      </VisualizationErrorBoundary>

      <TelemetryInspector
        request={activeRequest}
        selectedStepIndex={selectedStepIndex}
      />
    </main>
  );
}
