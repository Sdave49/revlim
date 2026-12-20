import { formatMs } from "../lib/math";
import type { RequestTraceState } from "../state/telemetryStore";
import type { ArmName, DemoScenario, StepMetrics } from "../types/telemetry";

interface TelemetryInspectorProps {
  request: RequestTraceState | null;
  selectedStepIndex: number | null;
  demoScenario?: DemoScenario | null;
  activeArm?: ArmName;
}

const ARM_LABELS: Record<ArmName, string> = {
  observe_baseline: "Observe Baseline",
  revlim_active: "RevLim Active",
  fixed_token_cap: "Fixed Token Cap",
};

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

function StepDetailGrid({ step }: { step: StepMetrics }) {
  return (
    <div className="step-detail-box">
      <div className="step-detail-header">
        <span className="mono-tabular">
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
        <span className="badge badge-neutral mono-tabular">
          Strikes: {step.consecutive_strikes}
        </span>
        <span className="badge badge-neutral mono-tabular">
          k_rev: {step.k_rev}
        </span>
      </div>

      <dl className="metrics-grid mono-tabular">
        <div>
          <dt>phi_max</dt>
          <dd>{step.phi_max.toFixed(4)}</dd>
        </div>
        <div>
          <dt>q_ratio</dt>
          <dd>{step.q_ratio.toFixed(4)}</dd>
        </div>
        <div>
          <dt>jaccard_max</dt>
          <dd>{step.jaccard_max.toFixed(4)}</dd>
        </div>
        <div>
          <dt>ner_ratio</dt>
          <dd>{step.ner_ratio.toFixed(4)}</dd>
        </div>
        <div>
          <dt>rpdi_lex</dt>
          <dd>{step.rpdi_lex.toFixed(4)}</dd>
        </div>
        <div>
          <dt>eval_ms</dt>
          <dd>{formatMs(step.eval_ms, 3)}</dd>
        </div>
        <div>
          <dt>pca_2d</dt>
          <dd>
            {step.pca_2d
              ? `[${step.pca_2d[0].toFixed(3)}, ${step.pca_2d[1].toFixed(3)}]`
              : "omitted"}
          </dd>
        </div>
        <div>
          <dt>est_tokens</dt>
          <dd>{step.est_tokens_total}</dd>
        </div>
      </dl>
    </div>
  );
}

export function TelemetryInspector({
  request,
  selectedStepIndex,
  demoScenario,
  activeArm,
}: TelemetryInspectorProps) {
  const step: StepMetrics | null =
    request && request.steps.length > 0
      ? request.steps.find((s) => s.step_index === selectedStepIndex) ??
        request.steps[request.steps.length - 1]
      : null;

  const events = request ? [...request.events].reverse() : [];

  return (
    <section className="inspector-grid" aria-label="Telemetry and Event Inspector">
      <article className="glass-panel">
        <div className="panel-head">
          <div>
            <p className="eyebrow">$defs.step_metrics Inspector</p>
            <h2>Active Step Telemetry</h2>
          </div>
          {request && (
            <span className="badge badge-neutral mono-tabular">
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

        {demoScenario && (
          <div className="scenario-context-box">
            <div className="scenario-context-head">
              <span className="eyebrow">Scenario Prompt &amp; Ground Truth</span>
              <span className="badge badge-neutral mono-tabular">
                Expected: {demoScenario.expected_answer}
              </span>
            </div>
            <p className="prompt-preview">{demoScenario.prompt}</p>
            <p className="muted-copy">{demoScenario.note}</p>

            <div className="arm-compare-grid">
              {(["observe_baseline", "revlim_active", "fixed_token_cap"] as const).map(
                (armKey) => {
                  const armExec = demoScenario.arms[armKey];
                  const isCurrent = armKey === activeArm;
                  return (
                    <div
                      key={armKey}
                      className={`arm-compare-card ${
                        isCurrent ? "arm-compare-card-active" : ""
                      }`}
                    >
                      <div className="arm-compare-top">
                        <strong>{ARM_LABELS[armKey]}</strong>
                        <span
                          className={`badge ${
                            armExec.correct ? "badge-emerald" : "badge-danger"
                          }`}
                        >
                          {armExec.correct ? "PASS" : "FAIL"}
                        </span>
                      </div>
                      <div className="arm-compare-metrics mono-tabular">
                        <span>{armExec.reasoning_tokens} tok</span>
                        <span>{armExec.steps_evaluated} steps</span>
                      </div>
                      <div className="arm-compare-sub mono-tabular">
                        {armExec.exit_decision ?? armExec.outcome} ·{" "}
                        {armExec.capability_mode}
                      </div>
                    </div>
                  );
                },
              )}
            </div>
          </div>
        )}
      </article>

      <article className="glass-panel">
        <div className="panel-head">
          <div>
            <p className="eyebrow">Validated Envelope Stream</p>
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
              if (ev.event_type === "request_started") {
                summary = `${ev.payload.model} · ${ev.payload.capability_mode} · tools=${String(ev.payload.tools_present)}`;
              } else if (ev.event_type === "stream_complete") {
                summary = `${ev.payload.outcome} · exit=${ev.payload.exit_decision ?? "none"} · tok=${ev.payload.est_reasoning_tokens}`;
                pillClass = ev.payload.intervened
                  ? "badge badge-amber"
                  : ev.payload.outcome === "fail_open"
                    ? "badge badge-danger"
                    : "badge badge-emerald";
              } else if (ev.event_type === "session_status") {
                summary = `bind=${ev.payload.bind}`;
              } else {
                const m = ev.payload;
                summary = `S${m.step_index} · ${m.decision} · phi=${m.phi_max.toFixed(3)} · q=${m.q_ratio.toFixed(3)} · ner=${m.ner_ratio.toFixed(3)} · ${m.eval_ms.toFixed(2)}ms`;
                pillClass = decisionBadgeClass(m.decision);
              }

              return (
                <li
                  key={`${ev.event_type}-${ev.timestamp_ms}-${idx}`}
                  className="event-log-row"
                >
                  <span className={pillClass}>{ev.event_type}</span>
                  <span className="event-log-detail mono-tabular">{summary}</span>
                </li>
              );
            })}
          </ul>
        )}
      </article>
    </section>
  );
}
