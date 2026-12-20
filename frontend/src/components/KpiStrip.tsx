import { formatMs } from "../lib/math";
import type { RequestTraceState } from "../state/telemetryStore";

interface KpiStripProps {
  request: RequestTraceState | null;
  baselineTokens?: number | null;
}

function decisionPillTone(decision: string | null | undefined, outcome: string): string {
  if (outcome === "fail_open" || decision === "FAIL_OPEN") {
    return "kpi-value tone-danger";
  }
  if (decision === "PIVOT_PROTECTED") {
    return "kpi-value tone-purple";
  }
  if (decision === "CONVERGED_EXIT" || decision === "LOOP_BREAKER_EXIT") {
    return "kpi-value tone-amber";
  }
  if (outcome === "completed") {
    return "kpi-value tone-emerald";
  }
  return "kpi-value";
}

export function KpiStrip({ request, baselineTokens }: KpiStripProps) {
  const latestStep =
    request && request.steps.length > 0
      ? request.steps[request.steps.length - 1]
      : null;

  const evalValues = request ? request.steps.map((s) => s.eval_ms) : [];
  const sortedEval = [...evalValues].sort((a, b) => a - b);
  const p50EvalMs =
    sortedEval.length > 0
      ? sortedEval[Math.floor((sortedEval.length - 1) * 0.5)]
      : 0;

  const currentTokens = request ? request.estReasoningTokens : 0;
  const hasTokenDelta =
    typeof baselineTokens === "number" &&
    baselineTokens > 0 &&
    request !== null;
  const savedTokens = hasTokenDelta ? baselineTokens - currentTokens : 0;
  const savedPct =
    hasTokenDelta && baselineTokens > 0
      ? (savedTokens / baselineTokens) * 100
      : 0;

  const outcomeLabel = request
    ? request.exitDecision
      ? `${request.outcome} (${request.exitDecision})`
      : request.outcome
    : "no_trace";

  return (
    <section className="kpi-grid" aria-label="Active request key metrics">
      <article className="glass-panel kpi-card">
        <span className="kpi-label">Evaluated Steps</span>
        <strong className="kpi-value mono-tabular">
          {request ? request.steps.length : 0}
        </strong>
        <span className="kpi-sub mono-tabular">
          {latestStep ? `Latest index #${latestStep.step_index}` : "Awaiting segments"}
        </span>
      </article>

      <article className="glass-panel kpi-card">
        <span className="kpi-label">Est. Reasoning Tokens</span>
        <strong className="kpi-value mono-tabular">{currentTokens}</strong>
        <span className="kpi-sub mono-tabular">
          {hasTokenDelta
            ? savedTokens > 0
              ? `-${savedTokens} tok (${savedPct.toFixed(1)}% vs observe)`
              : `0 tok delta vs observe`
            : request?.streamUpgraded
              ? "Non-stream upgraded to SSE"
              : "Streaming estimate"}
        </span>
      </article>

      <article className="glass-panel kpi-card">
        <span className="kpi-label">Detector CPU Latency</span>
        <strong className="kpi-value mono-tabular">
          {latestStep ? formatMs(latestStep.eval_ms) : "0.00 ms"}
        </strong>
        <span className="kpi-sub mono-tabular">
          P50 {formatMs(p50EvalMs)} · budget 15/25 ms
        </span>
      </article>

      <article className="glass-panel kpi-card">
        <span className="kpi-label">Strikes &amp; Pivots</span>
        <strong className="kpi-value mono-tabular">
          {latestStep ? latestStep.consecutive_strikes : 0} strikes
        </strong>
        <span className="kpi-sub mono-tabular">
          {request ? `${request.pivotProtectedCount} pivots protected` : "0 pivots"}
        </span>
      </article>

      <article className="glass-panel kpi-card">
        <span className="kpi-label">Capability Mode</span>
        <strong className="kpi-value mono-tabular kpi-compact">
          {request ? request.capabilityMode : "UNKNOWN"}
        </strong>
        <span className="kpi-sub mono-tabular">
          {request
            ? `${request.provider} · ${request.toolsPresent ? "tools=true" : "tools=false"}`
            : "No request selected"}
        </span>
      </article>

      <article className="glass-panel kpi-card">
        <span className="kpi-label">Outcome / Exit</span>
        <strong
          className={`${decisionPillTone(
            request?.exitDecision ?? latestStep?.decision,
            request?.outcome ?? "",
          )} mono-tabular kpi-compact`}
        >
          {outcomeLabel}
        </strong>
        <span className="kpi-sub mono-tabular">
          {request?.intervened
            ? "Active Call-2 cut applied"
            : request?.capabilityMode === "WATCHDOG_ONLY"
              ? "Non-intervening watchdog"
              : "No early cut applied"}
        </span>
      </article>
    </section>
  );
}
