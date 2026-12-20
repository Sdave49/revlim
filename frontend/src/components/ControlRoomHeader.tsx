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

function capabilityBadgeClass(mode: CapabilityMode | "UNKNOWN"): string {
  switch (mode) {
    case "FULL_ACTIVE":
      return "badge badge-emerald";
    case "GATED_ACTIVE":
      return "badge badge-amber";
    case "WATCHDOG_LOOP_BREAKER":
      return "badge badge-purple";
    case "WATCHDOG_ONLY":
      return "badge badge-neutral";
    default:
      return "badge badge-neutral";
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
    <header className="glass-panel header-panel">
      <div className="header-brand">
        <div className="brand-mark" aria-hidden="true">
          <span className="brand-dot" />
        </div>
        <div>
          <p className="eyebrow">
            RevLim Control Room · Telemetry Schema v{SCHEMA_VERSION}
          </p>
          <h1>Reasoning Dynamics &amp; Early-Exit Monitor</h1>
        </div>
      </div>

      <div className="header-status-cluster">
        <span className="badge badge-neutral mono-tabular">
          Mode: {modeLabel}
        </span>
        <span className={capabilityBadgeClass(capabilityMode)}>{capabilityMode}</span>
        <span className="badge badge-neutral mono-tabular">
          Embedder: {embedderBackend}
        </span>
        {typeof activeRequestsCount === "number" && (
          <span className="badge badge-neutral mono-tabular">
            Active: {activeRequestsCount}
          </span>
        )}
        {malformedFramesDropped > 0 && (
          <span
            className="badge badge-danger mono-tabular"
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
