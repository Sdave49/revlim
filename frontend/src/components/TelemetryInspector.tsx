import { useState } from "react";
import { formatMs } from "../lib/math";
import type { RequestTraceState } from "../state/telemetryStore";
import type { StepMetrics } from "../types/telemetry";

interface TelemetryInspectorProps {
  request: RequestTraceState | null;
  selectedStepIndex: number | null;
}

function decisionBadgeClass(decision: string): string {
  switch (decision) {
    case "PIVOT_PROTECTED":
      return "badge badge-purple";
    case "STRIKE_RECORDED":
    case "CONVERGED_EXIT":
    case "LOOP_BREAKER_EXIT":
      return "badge badge-amber";
    case "FAIL_OPEN":
      return "badge badge-danger";
    default:
      return "badge badge-emerald";
  }
}

function decisionDotClass(badgeClass: string): string {
  if (badgeClass.includes("purple")) return "event-dot-purple";
  if (badgeClass.includes("amber")) return "event-dot-amber";
  if (badgeClass.includes("danger")) return "event-dot-danger";
  return "event-dot-emerald";
}

function StepDetailGrid({ step }: { step: StepMetrics }) {
  return (
    <div className="step-detail-box">
      <div className="step-detail-header">
        <span className="mono-tabular step-detail-id">
          Step #{step.step_index} · {step.char_count} chars ·{" "}
          {step.est_tokens_total} est tok
        </span>
        <span className={decisionBadgeClass(step.decision)}>{step.decision}</span>
      </div>

      <div className="gate-flags-row">
        <span
          className={`badge ${
            step.provisional_answer_seen ? "badge-emerald" : "badge-neutral"
          }`}
        >
          Provisional Answer: {step.provisional_answer_seen ? "YES" : "NO"}
        </span>
        <span
          className={`badge ${
            step.reflection_hit ? "badge-amber" : "badge-neutral"
          }`}
        >
          Reflection Hit: {step.reflection_hit ? "YES" : "NO"}
        </span>
        <span className="badge badge-neutral">
          Strikes: <span className="mono-tabular">{step.consecutive_strikes}</span>
        </span>
        <span className="badge badge-neutral">
          k_rev: <span className="mono-tabular">{step.k_rev}</span>
        </span>
      </div>

      <dl className="metrics-grid">
        <div>
          <dt>phi_max</dt>
          <dd className="mono-tabular">{step.phi_max.toFixed(4)}</dd>
        </div>
        <div>
          <dt>q_ratio</dt>
          <dd className="mono-tabular">{step.q_ratio.toFixed(4)}</dd>
        </div>
        <div>
          <dt>jaccard_max</dt>
          <dd className="mono-tabular">{step.jaccard_max.toFixed(4)}</dd>
        </div>
        <div>
          <dt>identifier_novelty_ratio</dt>
          <dd className="mono-tabular">{step.identifier_novelty_ratio.toFixed(4)}</dd>
        </div>
        <div>
          <dt>rpdi_lex</dt>
          <dd className="mono-tabular">{step.rpdi_lex.toFixed(4)}</dd>
        </div>
        <div>
          <dt>eval_ms</dt>
          <dd className="mono-tabular">{formatMs(step.eval_ms, 3)}</dd>
        </div>
        <div>
          <dt>pca_2d</dt>
          <dd className="mono-tabular">
            {step.pca_2d
              ? `[${step.pca_2d[0].toFixed(3)}, ${step.pca_2d[1].toFixed(3)}]`
              : "omitted"}
          </dd>
        </div>
        <div>
          <dt>est_tokens</dt>
          <dd className="mono-tabular">{step.est_tokens_total}</dd>
        </div>
      </dl>
    </div>
  );
}

export function TelemetryInspector({
  request,
  selectedStepIndex,
}: TelemetryInspectorProps) {
  const [isOpen, setIsOpen] = useState(false);

  const step: StepMetrics | null =
    request && request.steps.length > 0
      ? request.steps.find((s) => s.step_index === selectedStepIndex) ??
        request.steps[request.steps.length - 1]
      : null;

  const events = request ? [...request.events].reverse() : [];

  const summaryChip = step
    ? `Step #${step.step_index} · phi ${step.phi_max.toFixed(2)} · q ${step.q_ratio.toFixed(2)}`
    : "No step at cursor";

  return (
    <section className="glass-panel inspector-shell" aria-label="Engineer Inspector">
      <button
        type="button"
        className="inspector-toggle"
        aria-expanded={isOpen}
        aria-controls="engineer-inspector-body"
        onClick={() => setIsOpen((prev) => !prev)}
      >
        <span className="inspector-toggle-left">
          <svg
            className={`inspector-chevron ${isOpen ? "inspector-chevron-open" : ""}`}
            viewBox="0 0 12 12"
            width="12"
            height="12"
            aria-hidden="true"
            focusable="false"
          >
            <path
              d="M4 2.5 8 6l-4 3.5"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
          <span className="inspector-title">Engineer Inspector</span>
          <span className="inspector-cue">
            {isOpen ? "Collapse telemetry & raw event log" : "Expand telemetry & raw event log"}
          </span>
        </span>
        <span className="inspector-chips">
          <span className="inspector-chip mono-tabular">{summaryChip}</span>
          <span className="inspector-chip mono-tabular">{events.length} events</span>
        </span>
      </button>

      {isOpen && (
        <div id="engineer-inspector-body" className="inspector-body">
          <div className="inspector-grid">
            <article className="inspector-card">
              <div className="panel-head">
                <div>
                  <p className="eyebrow">Step Telemetry Inspector</p>
                  <h2>Active Step Telemetry</h2>
                </div>
                {request && (
                  <span className="badge badge-neutral mono-tabular inspector-request-id">
                    {request.requestId}
                  </span>
                )}
              </div>

              {step ? (
                <StepDetailGrid step={step} />
              ) : (
                <p className="muted-copy">
                  No evaluated reasoning steps at the current cursor position. Advance playback or stream a reasoning request.
                </p>
              )}
            </article>

            <article className="inspector-card event-log-card">
              <div className="panel-head">
                <div>
                  <p className="eyebrow">Chronological Event Feed</p>
                  <h2>Event Log</h2>
                </div>
                <span className="badge badge-neutral mono-tabular">
                  {events.length} events
                </span>
              </div>

              {events.length === 0 ? (
                <p className="muted-copy">No events recorded for this trace yet.</p>
              ) : (
                <ul className="event-log-list">
                  {events.map((ev, idx) => {
                    let summary = "";
                    let pillClass = "badge badge-neutral";
                    let dotClass = "event-dot-neutral";
                    if (ev.event_type === "request_started") {
                      summary = `${ev.payload.model} · ${ev.payload.capability_mode} · tools=${String(ev.payload.tools_present)}`;
                    } else if (ev.event_type === "stream_complete") {
                      summary = `${ev.payload.outcome} · exit=${ev.payload.exit_decision ?? "none"} · tok=${ev.payload.est_reasoning_tokens}`;
                      pillClass = ev.payload.intervened
                        ? "badge badge-amber"
                        : ev.payload.outcome === "fail_open"
                          ? "badge badge-danger"
                          : "badge badge-emerald";
                      dotClass = decisionDotClass(pillClass);
                    } else if (ev.event_type === "session_status") {
                      summary = `bind=${ev.payload.bind}`;
                    } else {
                      const m = ev.payload;
                      summary = `S${m.step_index} · ${m.decision} · phi=${m.phi_max.toFixed(3)} · q=${m.q_ratio.toFixed(3)} · id_nov=${m.identifier_novelty_ratio.toFixed(3)} · ${m.eval_ms.toFixed(2)}ms`;
                      pillClass = decisionBadgeClass(m.decision);
                      dotClass = decisionDotClass(pillClass);
                    }

                    return (
                      <li
                        key={`${ev.event_type}-${ev.timestamp_ms}-${idx}`}
                        className="event-log-row"
                      >
                        <span className={`event-dot ${dotClass}`} aria-hidden="true" />
                        <span className={pillClass}>{ev.event_type}</span>
                        <span className="event-log-detail mono-tabular">{summary}</span>
                      </li>
                    );
                  })}
                </ul>
              )}
            </article>
          </div>
        </div>
      )}
    </section>
  );
}