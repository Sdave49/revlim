import { useState, type FormEvent } from "react";
import type { LiveConnectionState } from "../lib/liveClient";
import { validateLoopbackProxyUrl } from "../lib/security";
import type { CapabilityProbeResult, LiveHealthStatus } from "../types/telemetry";

interface LiveConnectionPanelProps {
  proxyUrlInput: string;
  onProxyUrlChange: (value: string) => void;
  sessionTokenInput: string;
  onSessionTokenChange: (value: string) => void;
  isConnectedOrConnecting: boolean;
  connectionState: LiveConnectionState;
  statusMessage: string | null;
  healthStatus: LiveHealthStatus | null;
  onConnect: () => void;
  onDisconnect: () => void;
  onProbeCapabilities: (model: string, upstream: string) => Promise<CapabilityProbeResult>;
}

export function LiveConnectionPanel({
  proxyUrlInput,
  onProxyUrlChange,
  sessionTokenInput,
  onSessionTokenChange,
  isConnectedOrConnecting,
  connectionState,
  statusMessage,
  healthStatus,
  onConnect,
  onDisconnect,
  onProbeCapabilities,
}: LiveConnectionPanelProps) {
  const [showToken, setShowToken] = useState(false);
  const [capModel, setCapModel] = useState("deepseek/deepseek-r1");
  const [capUpstream, setCapUpstream] = useState("");
  const [capResult, setCapResult] = useState<CapabilityProbeResult | null>(null);
  const [capError, setCapError] = useState<string | null>(null);
  const [capLoading, setCapLoading] = useState(false);

  const urlCheck = validateLoopbackProxyUrl(proxyUrlInput);
  const canSubmit = urlCheck.ok && sessionTokenInput.trim().length > 0;

  const handleConnectSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (!canSubmit) {
      return;
    }
    onConnect();
  };

  const handleCapabilitySubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (!urlCheck.ok) {
      setCapError(urlCheck.error);
      return;
    }
    setCapLoading(true);
    setCapError(null);
    try {
      const result = await onProbeCapabilities(capModel, capUpstream);
      setCapResult(result);
    } catch (err) {
      setCapResult(null);
      setCapError(err instanceof Error ? err.message : "Capability probe failed.");
    } finally {
      setCapLoading(false);
    }
  };

  return (
    <section className="live-control-grid" aria-label="Live Proxy Connection and Capability Probe">
      <form className="glass-panel live-form-card" onSubmit={handleConnectSubmit}>
        <div className="panel-head">
          <div>
            <p className="eyebrow">Loopback-Only WebSocket &amp; Trace Auth</p>
            <h2>Connect to Local Proxy</h2>
          </div>
          {healthStatus && (
            <span className="badge badge-emerald mono-tabular">
              /health OK · {healthStatus.trace_count} RAM traces
            </span>
          )}
        </div>

        <div className="form-row">
          <label className="field-label">
            <span>Proxy Base URL (127.0.0.1 / localhost / [::1] only)</span>
            <input
              type="url"
              className="text-input mono-tabular"
              value={proxyUrlInput}
              onChange={(e) => onProxyUrlChange(e.target.value)}
              placeholder="http://127.0.0.1:18789"
              autoComplete="off"
              spellCheck={false}
              aria-invalid={!urlCheck.ok}
            />
          </label>

          <div className="field-label">
            <label htmlFor="revlim-session-token">
              Session Token (RAM-only · REVLIM_SESSION_TOKEN)
            </label>
            <div className="token-input-wrap">
              <input
                id="revlim-session-token"
                type={showToken ? "text" : "password"}
                className="text-input mono-tabular"
                value={sessionTokenInput}
                onChange={(e) => onSessionTokenChange(e.target.value)}
                placeholder="Paste 256-bit hex session token"
                autoComplete="off"
                spellCheck={false}
              />
              <button
                type="button"
                className="btn btn-secondary btn-compact"
                aria-label={showToken ? "Hide session token" : "Show session token"}
                onClick={() => setShowToken((prev) => !prev)}
              >
                {showToken ? "Hide" : "Show"}
              </button>
            </div>
          </div>
        </div>

        {!urlCheck.ok && (
          <p className="inline-alert inline-alert-danger" role="alert">
            {urlCheck.error}
          </p>
        )}

        {statusMessage && (
          <p
            className={`inline-alert ${
              connectionState === "auth_error" || connectionState === "error"
                ? "inline-alert-danger"
                : connectionState === "connected"
                  ? "inline-alert-emerald"
                  : "inline-alert-amber"
            }`}
            role="status"
            aria-live="polite"
          >
            {statusMessage}
          </p>
        )}

        <div className="form-actions">
          <button
            type="submit"
            className="btn btn-primary"
            disabled={!canSubmit}
          >
            {isConnectedOrConnecting ? "Reconnect" : "Connect"}
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={onDisconnect}
          >
            Disconnect &amp; Clear Token
          </button>
          <span className="muted-copy">
            Token stays strictly in React memory (never localStorage, cookies, or URL).
          </span>
        </div>
      </form>

      <form className="glass-panel live-form-card" onSubmit={handleCapabilitySubmit}>
        <div className="panel-head">
          <div>
            <p className="eyebrow">Dual-Mode Honesty Probe (/api/capabilities)</p>
            <h2>Model Capability Check</h2>
          </div>
          {capResult && (
            <span className="badge badge-amber mono-tabular">
              {capResult.capability_mode}
            </span>
          )}
        </div>

        <div className="form-row">
          <label className="field-label">
            <span>Model Identifier</span>
            <input
              type="text"
              className="text-input mono-tabular"
              value={capModel}
              onChange={(e) => setCapModel(e.target.value)}
              placeholder="deepseek/deepseek-r1"
              autoComplete="off"
            />
          </label>
          <label className="field-label">
            <span>Optional Upstream URL</span>
            <input
              type="text"
              className="text-input mono-tabular"
              value={capUpstream}
              onChange={(e) => setCapUpstream(e.target.value)}
              placeholder="Default proxy upstream"
              autoComplete="off"
            />
          </label>
        </div>

        {capError && (
          <p className="inline-alert inline-alert-danger" role="alert">
            {capError}
          </p>
        )}

        {capResult && (
          <div className="cap-result-box mono-tabular">
            <span>
              Provider: <strong>{capResult.provider}</strong>
            </span>
            <span>
              Converged Cut:{" "}
              <strong>{capResult.can_intervene_converged ? "YES" : "NO"}</strong>
            </span>
            <span>
              Loop Breaker:{" "}
              <strong>{capResult.can_intervene_loop_breaker ? "YES" : "NO"}</strong>
            </span>
            <span>
              Reason: <strong>{capResult.reason}</strong>
            </span>
          </div>
        )}

        <div className="form-actions">
          <button
            type="submit"
            className="btn btn-secondary"
            disabled={!urlCheck.ok || capLoading}
          >
            {capLoading ? "Checking..." : "Check Capability"}
          </button>
        </div>
      </form>
    </section>
  );
}
