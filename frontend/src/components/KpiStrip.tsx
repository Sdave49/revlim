import { formatMs } from "../lib/math";
import type { RequestTraceState } from "../state/telemetryStore";

interface KpiStripProps {
  request: RequestTraceState | null;
  baselineTokens?: number | null;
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

  const pivotProtected = request
    ? request.pivotProtectedCount > 0 ||
      request.steps.some((s) => s.decision === "PIVOT_PROTECTED")
    : false;
  const exitTag = request?.exitDecision ?? null;

  let outcomeHuman = "In Progress";
  let outcomeTone = "";
  if (!request) {
    outcomeHuman = "No Trace";
  } else if (request.outcome === "fail_open" || latestStep?.decision === "FAIL_OPEN") {
    outcomeHuman = "Fail-Open";
    outcomeTone = "tone-danger";
  } else if (exitTag === "CONVERGED_EXIT") {
    outcomeHuman = "Early Exit";
    outcomeTone = "tone-amber";
  } else if (exitTag === "LOOP_BREAKER_EXIT") {
    outcomeHuman = "Loop Breaker";
    outcomeTone = "tone-amber";
  } else if (pivotProtected) {
    outcomeHuman = "Protected";
    outcomeTone = "tone-purple";
  } else if (request.completed) {
    outcomeHuman = "Completed";
    outcomeTone = "tone-emerald";
  }

  return (
    <section className="kpi-ribbon glass-panel" aria-label="Active request key metrics">
      <article className="kpi-card">
        <span className="kpi-label">Reasoning Tokens</span>
        <strong className="kpi-value mono-tabular">{currentTokens}</strong>
        {hasTokenDelta && savedTokens > 0 ? (
          <span className="kpi-delta kpi-delta-positive mono-tabular">
            -{savedPct.toFixed(1)}% · -{savedTokens} tok vs baseline
          </span>
        ) : (
          <span className="kpi-sub mono-tabular">
            {hasTokenDelta
              ? "0 tok delta vs baseline"
              : request?.streamUpgraded
                ? "Non-stream upgraded to SSE"
                : "Streaming estimate"}
          </span>
        )}
      </article>

      <article className="kpi-card">
        <span className="kpi-label">Outcome</span>
        <strong className={`kpi-value kpi-outcome-value ${outcomeTone}`}>
          {outcomeHuman}
        </strong>
        <span className="outcome-tags">
          {exitTag && (
            <span className="badge badge-amber mono-tabular outcome-tag">{exitTag}</span>
          )}
          {pivotProtected && (
            <span className="badge badge-purple mono-tabular outcome-tag">
              PIVOT_PROTECTED
            </span>
          )}
          {!exitTag && !pivotProtected && (
            <span className="kpi-sub mono-tabular">
              {request?.intervened
                ? "Active Call-2 cut applied"
                : request?.capabilityMode === "WATCHDOG_ONLY"
                  ? "Non-intervening watchdog"
                  : "No early cut applied"}
            </span>
          )}
        </span>
      </article>

      <article className="kpi-card">
        <span className="kpi-label">Reasoning Steps &amp; Signals</span>
        <strong className="kpi-value mono-tabular">
          {request ? request.steps.length : 0} steps
        </strong>
        <span className="kpi-sub mono-tabular">
          {latestStep ? latestStep.consecutive_strikes : 0} strikes ·{" "}
          {request ? request.pivotProtectedCount : 0} pivots protected
        </span>
      </article>

      <article className="kpi-card">
        <span className="kpi-label">Detector Overhead</span>
        <strong className="kpi-value mono-tabular">
          {latestStep ? formatMs(latestStep.eval_ms) : "0.00 ms"}
        </strong>
        <span className="kpi-sub mono-tabular">
          P50 {formatMs(p50EvalMs)} · &lt;15 ms CPU budget
        </span>
      </article>
    </section>
  );
}