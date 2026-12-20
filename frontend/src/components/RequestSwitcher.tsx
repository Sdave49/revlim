import type { RequestTraceState } from "../state/telemetryStore";

interface RequestSwitcherProps {
  requestOrder: readonly string[];
  requestsById: Record<string, RequestTraceState>;
  selectedRequestId: string | null;
  onSelectRequest: (requestId: string) => void;
  title?: string;
}

function outcomeBadgeClass(req: RequestTraceState): string {
  if (req.outcome === "fail_open" || req.failOpenCount > 0) {
    return "badge badge-danger";
  }
  if (req.intervened) {
    return "badge badge-amber";
  }
  if (req.pivotProtectedCount > 0) {
    return "badge badge-purple";
  }
  if (req.completed) {
    return "badge badge-emerald";
  }
  return "badge badge-neutral";
}

export function RequestSwitcher({
  requestOrder,
  requestsById,
  selectedRequestId,
  onSelectRequest,
  title = "Tracked Requests",
}: RequestSwitcherProps) {
  const ordered = [...requestOrder].reverse();

  return (
    <aside className="glass-panel request-switcher" aria-label={title}>
      <div className="panel-head">
        <div>
          <p className="eyebrow">Ring Buffer (max 100)</p>
          <h2>{title}</h2>
        </div>
        <span className="badge badge-neutral mono-tabular">{ordered.length}</span>
      </div>

      {ordered.length === 0 ? (
        <p className="muted-copy">
          No telemetry traces captured yet. Send a chat completion through the local proxy or replay a verified demo trace.
        </p>
      ) : (
        <ul className="request-list" role="listbox" aria-label="Tracked request traces">
          {ordered.map((reqId) => {
            const req = requestsById[reqId];
            if (!req) {
              return null;
            }
            const isSelected = req.requestId === selectedRequestId;
            return (
              <li key={req.requestId}>
                <button
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  className={`request-item ${isSelected ? "request-item-selected" : ""}`}
                  onClick={() => onSelectRequest(req.requestId)}
                >
                  <div className="request-item-top">
                    <span className="mono-tabular request-id-text">{req.requestId}</span>
                    <span className={outcomeBadgeClass(req)}>
                      {req.exitDecision ?? req.outcome}
                    </span>
                  </div>
                  <div className="request-item-meta mono-tabular">
                    <span>{req.model}</span>
                    <span>
                      {req.steps.length} steps · {req.estReasoningTokens} tok
                    </span>
                  </div>
                  <div className="request-item-meta mono-tabular">
                    <span>{req.capabilityMode}</span>
                    <span>
                      {req.pivotProtectedCount > 0
                        ? `${req.pivotProtectedCount} pivot`
                        : req.intervened
                          ? "cut"
                          : req.completed
                            ? "done"
                            : "live"}
                    </span>
                  </div>
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </aside>
  );
}
