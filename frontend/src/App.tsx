import "./index.css";
import {
  SCHEMA_VERSION,
  type CapabilityMode,
  type StepDecision,
  type TelemetryEnvelope,
} from "./types/telemetry";

const CAPABILITY_MODES: readonly CapabilityMode[] = [
  "FULL_ACTIVE",
  "GATED_ACTIVE",
  "WATCHDOG_LOOP_BREAKER",
  "WATCHDOG_ONLY",
];

const DECISION_BADGES: readonly StepDecision[] = [
  "CONTINUE",
  "PIVOT_PROTECTED",
  "STRIKE_RECORDED",
  "CONVERGED_EXIT",
  "LOOP_BREAKER_EXIT",
  "FAIL_OPEN",
];

export function App() {
  const isDemoMode = import.meta.env.MODE === "demo";

  const statusEvent: TelemetryEnvelope<{
    bind: string;
    capability_mode: CapabilityMode;
    demo_mode: boolean;
  }> = {
    schema_version: SCHEMA_VERSION,
    event_type: "session_status",
    request_id: "phase0-scaffold",
    timestamp_ms: 0,
    payload: {
      bind: "127.0.0.1:18789",
      capability_mode: isDemoMode ? "GATED_ACTIVE" : "FULL_ACTIVE",
      demo_mode: isDemoMode,
    },
  };

  return (
    <main className="control-room">
      <header className="glass-panel header-panel">
        <div>
          <p className="eyebrow">RevLim Control Room · Schema v{statusEvent.schema_version}</p>
          <h1>The rev limiter for overthinking AI</h1>
        </div>
        <span className={`mode-pill ${isDemoMode ? "mode-demo" : "mode-live"}`}>
          {isDemoMode ? "DEMO MODE (OFFLINE)" : "LIVE PROXY TARGET"}
        </span>
      </header>

      <section className="grid-panels">
        <article className="glass-panel">
          <h2>Phase 0 Scaffold Status</h2>
          <dl className="kv-list">
            <div>
              <dt>Bind Target</dt>
              <dd>{statusEvent.payload.bind}</dd>
            </div>
            <div>
              <dt>Active Mode</dt>
              <dd>{statusEvent.payload.capability_mode}</dd>
            </div>
            <div>
              <dt>Event Contract</dt>
              <dd>{statusEvent.event_type}</dd>
            </div>
          </dl>
        </article>

        <article className="glass-panel">
          <h2>Capability Modes</h2>
          <div className="badge-row">
            {CAPABILITY_MODES.map((mode) => (
              <span key={mode} className="badge badge-capability">
                {mode}
              </span>
            ))}
          </div>
          <h2>Decision States</h2>
          <div className="badge-row">
            {DECISION_BADGES.map((decision) => (
              <span key={decision} className="badge badge-decision">
                {decision}
              </span>
            ))}
          </div>
        </article>
      </section>
    </main>
  );
}

export default App;
