import { SCHEMA_VERSION, type CapabilityMode } from "../types/telemetry";
import type { LiveConnectionState } from "../lib/liveClient";

interface ControlRoomHeaderProps {
  isDemoMode: boolean;
  modeLabel: string;
  capabilityMode: CapabilityMode | "UNKNOWN";
  embedderBackend: string;
  connectionState?: LiveConnectionState;
  malformedFramesDropped: number;
  activeRequestsCount?: number;
}

function capabilityPillClass(mode: CapabilityMode | "UNKNOWN"): string {
  switch (mode) {
    case "FULL_ACTIVE":
      return "mode-pill mode-live";
    case "GATED_ACTIVE":
      return "mode-pill mode-amber";
    case "WATCHDOG_LOOP_BREAKER":
      return "mode-pill mode-purple";
    case "WATCHDOG_ONLY":
      return "mode-pill mode-neutral";
    default:
      return "mode-pill mode-neutral";
  }
}

function connectionPillMeta(state: LiveConnectionState | undefined): {
  label: string;
  cls: string;
} {
  switch (state) {
    case "connected":
      return { label: "WS CONNECTED", cls: "mode-pill mode-live" };
    case "connecting":
    case "reconnecting":
      return { label: state.toUpperCase(), cls: "mode-pill mode-amber" };
    case "auth_error":
    case "error":
      return { label: state === "auth_error" ? "AUTH REJECTED" : "DISCONNECTED", cls: "mode-pill mode-danger" };
    default:
      return { label: "STANDBY", cls: "mode-pill mode-neutral" };
  }
}

export function ControlRoomHeader({
  isDemoMode,
  modeLabel,
  capabilityMode,
  embedderBackend,
  connectionState,
  malformedFramesDropped,
  activeRequestsCount,
}: ControlRoomHeaderProps) {
  const connMeta = connectionPillMeta(connectionState);

  return (
    <header className="header-bar">
      <div className="header-brand">
        <div className="brand-mark" aria-hidden="true">
          <svg
            className="brand-glyph"
            viewBox="0 0 20 20"
            width="18"
            height="18"
            fill="none"
            focusable="false"
          >
            <path
              d="M3.4 10h7.3"
              stroke="#F59E0B"
              strokeWidth="1.8"
              strokeLinecap="round"
            />
            <path
              d="M7.9 6.3 11.6 10l-3.7 3.7"
              stroke="#F59E0B"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <path
              d="M15.9 4.6v10.8"
              stroke="#A855F7"
              strokeWidth="1.8"
              strokeLinecap="round"
            />
          </svg>
        </div>
        <div className="brand-text">
          <div className="brand-line">
            <h1 className="brand-title">RevLim</h1>
            <span className="brand-sep" aria-hidden="true" />
            <span className="brand-subtitle">
              Reasoning Dynamics &amp; Early-Exit Monitor
            </span>
          </div>
          <p className="brand-meta mono-tabular">
            Embedder: {embedderBackend} · Telemetry Schema v{SCHEMA_VERSION} · Mode: {modeLabel}
          </p>
        </div>
      </div>

      <div className="header-status-cluster">
        <span className={capabilityPillClass(capabilityMode)}>{capabilityMode}</span>
        {typeof activeRequestsCount === "number" && (
          <span className="mode-pill mode-neutral">
            Active: {activeRequestsCount}
          </span>
        )}
        {malformedFramesDropped > 0 && (
          <span
            className="badge badge-danger"
            title="Untrusted or schema-invalid telemetry frames dropped safely"
          >
            Dropped Invalid: {malformedFramesDropped}
          </span>
        )}
        {isDemoMode ? (
          <span className="mode-pill mode-demo">
            VERIFIED OFFLINE REPLAY · ZERO NETWORK
          </span>
        ) : (
          <span className={connMeta.cls}>{connMeta.label}</span>
        )}
      </div>
    </header>
  );
}