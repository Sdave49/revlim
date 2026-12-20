import {
  type CapabilityMode,
  type ParsedTelemetryEnvelope,
  type SessionStatusPayload,
  type StepMetrics,
  parseTelemetryEnvelope,
} from "../types/telemetry";

export const MAX_REQUESTS = 100;
export const MAX_STEPS_PER_REQUEST = 500;
export const MAX_FEED_EVENTS = 200;

export interface RequestTraceState {
  requestId: string;
  model: string;
  provider: string;
  capabilityMode: CapabilityMode | "UNKNOWN";
  proxyMode: string;
  streamRequested: boolean;
  streamUpgraded: boolean;
  toolsPresent: boolean;
  startedAtMs: number;
  lastUpdatedMs: number;
  steps: StepMetrics[];
  events: ParsedTelemetryEnvelope[];
  pivotProtectedCount: number;
  strikeCount: number;
  exitTriggeredCount: number;
  failOpenCount: number;
  completed: boolean;
  outcome: string;
  intervened: boolean;
  exitDecision: string | null;
  failOpenReason: string | null;
  headroomBlocked: boolean;
  estReasoningTokens: number;
  call2Attempts: number;
  finishReason: string | null;
  usage: Record<string, unknown> | null;
}

export interface TelemetryStoreState {
  sessionStatus: SessionStatusPayload | null;
  requestOrder: string[];
  requestsById: Record<string, RequestTraceState>;
  selectedRequestId: string | null;
  globalFeed: ParsedTelemetryEnvelope[];
  malformedFramesDropped: number;
  totalValidEvents: number;
}

export interface HydratedTraceRecord {
  request_id?: string;
  events?: unknown[];
}

export type TelemetryStoreAction =
  | { type: "INGEST_ENVELOPE"; envelope: ParsedTelemetryEnvelope }
  | { type: "HYDRATE_TRACES"; traces: readonly HydratedTraceRecord[] }
  | { type: "RECORD_MALFORMED_FRAME" }
  | { type: "SELECT_REQUEST"; requestId: string }
  | { type: "RESET_STORE"; initialSessionStatus?: SessionStatusPayload | null };

export function createInitialTelemetryState(
  initialSessionStatus: SessionStatusPayload | null = null,
): TelemetryStoreState {
  return {
    sessionStatus: initialSessionStatus,
    requestOrder: [],
    requestsById: {},
    selectedRequestId: null,
    globalFeed: [],
    malformedFramesDropped: 0,
    totalValidEvents: 0,
  };
}

function createEmptyRequest(requestId: string, timestampMs: number): RequestTraceState {
  return {
    requestId,
    model: "unknown",
    provider: "unknown",
    capabilityMode: "UNKNOWN",
    proxyMode: "active",
    streamRequested: true,
    streamUpgraded: false,
    toolsPresent: false,
    startedAtMs: timestampMs,
    lastUpdatedMs: timestampMs,
    steps: [],
    events: [],
    pivotProtectedCount: 0,
    strikeCount: 0,
    exitTriggeredCount: 0,
    failOpenCount: 0,
    completed: false,
    outcome: "streaming",
    intervened: false,
    exitDecision: null,
    failOpenReason: null,
    headroomBlocked: false,
    estReasoningTokens: 0,
    call2Attempts: 0,
    finishReason: null,
    usage: null,
  };
}

function upsertOrderedStep(steps: readonly StepMetrics[], nextStep: StepMetrics): StepMetrics[] {
  const existingIdx = steps.findIndex((s) => s.step_index === nextStep.step_index);
  let merged: StepMetrics[];
  if (existingIdx >= 0) {
    merged = [...steps.slice(0, existingIdx), nextStep, ...steps.slice(existingIdx + 1)];
  } else {
    merged = [...steps, nextStep];
    if (merged.length >= 2 && merged[merged.length - 2].step_index > nextStep.step_index) {
      merged.sort((a, b) => a.step_index - b.step_index);
    }
  }
  if (merged.length > MAX_STEPS_PER_REQUEST) {
    return merged.slice(merged.length - MAX_STEPS_PER_REQUEST);
  }
  return merged;
}

function recomputeCounters(steps: readonly StepMetrics[]): {
  pivotProtectedCount: number;
  strikeCount: number;
  exitTriggeredCount: number;
  failOpenCount: number;
} {
  let pivotProtectedCount = 0;
  let strikeCount = 0;
  let exitTriggeredCount = 0;
  let failOpenCount = 0;

  for (const step of steps) {
    if (step.decision === "PIVOT_PROTECTED") {
      pivotProtectedCount += 1;
    } else if (step.decision === "STRIKE_RECORDED") {
      strikeCount += 1;
    } else if (
      step.decision === "CONVERGED_EXIT" ||
      step.decision === "LOOP_BREAKER_EXIT"
    ) {
      exitTriggeredCount += 1;
    } else if (step.decision === "FAIL_OPEN") {
      failOpenCount += 1;
    }
  }

  return {
    pivotProtectedCount,
    strikeCount,
    exitTriggeredCount,
    failOpenCount,
  };
}

function applyEnvelopeToRequest(
  current: RequestTraceState,
  envelope: ParsedTelemetryEnvelope,
): RequestTraceState {
  const nextEvents =
    current.events.length >= MAX_STEPS_PER_REQUEST
      ? [...current.events.slice(current.events.length - MAX_STEPS_PER_REQUEST + 1), envelope]
      : [...current.events, envelope];

  const base: RequestTraceState = {
    ...current,
    lastUpdatedMs: Math.max(current.lastUpdatedMs, envelope.timestamp_ms),
    events: nextEvents,
  };

  if (envelope.event_type === "request_started") {
    const p = envelope.payload;
    return {
      ...base,
      model: p.model,
      provider: p.provider,
      capabilityMode: p.capability_mode,
      proxyMode: p.proxy_mode,
      streamRequested: p.stream_requested,
      streamUpgraded: p.stream_upgraded,
      toolsPresent: p.tools_present,
      startedAtMs: envelope.timestamp_ms,
    };
  }

  if (
    envelope.event_type === "step_evaluated" ||
    envelope.event_type === "pivot_protected" ||
    envelope.event_type === "exit_triggered" ||
    envelope.event_type === "fail_open"
  ) {
    const nextSteps = upsertOrderedStep(current.steps, envelope.payload);
    const counters = recomputeCounters(nextSteps);
    const latestStep = nextSteps[nextSteps.length - 1];
    return {
      ...base,
      steps: nextSteps,
      ...counters,
      estReasoningTokens: Math.max(
        current.estReasoningTokens,
        latestStep ? latestStep.est_tokens_total : 0,
      ),
      ...(envelope.event_type === "fail_open"
        ? {
            failOpenReason: current.failOpenReason ?? "detector_fail_open",
          }
        : {}),
    };
  }

  if (envelope.event_type === "stream_complete") {
    const p = envelope.payload;
    return {
      ...base,
      completed: true,
      outcome: p.outcome,
      capabilityMode: p.capability_mode,
      proxyMode: p.proxy_mode,
      intervened: p.intervened,
      exitDecision: p.exit_decision,
      failOpenReason: p.fail_open_reason,
      headroomBlocked: p.headroom_blocked,
      estReasoningTokens: Math.max(current.estReasoningTokens, p.est_reasoning_tokens),
      call2Attempts: p.call2_attempts,
      finishReason: p.finish_reason,
      usage: p.usage,
    };
  }

  return base;
}

function evictOverflowRequest(
  requestOrder: string[],
  requestsById: Record<string, RequestTraceState>,
): { requestOrder: string[]; requestsById: Record<string, RequestTraceState>; evictedId: string } {
  const completedIdx = requestOrder.findIndex((id) => requestsById[id]?.completed);
  const victimIdx = completedIdx >= 0 ? completedIdx : 0;
  const evictedId = requestOrder[victimIdx];
  const nextOrder = [
    ...requestOrder.slice(0, victimIdx),
    ...requestOrder.slice(victimIdx + 1),
  ];
  const { [evictedId]: _removed, ...restById } = requestsById;
  return {
    requestOrder: nextOrder,
    requestsById: restById,
    evictedId,
  };
}

function ingestEnvelope(
  state: TelemetryStoreState,
  envelope: ParsedTelemetryEnvelope,
): TelemetryStoreState {
  const nextFeed =
    state.globalFeed.length >= MAX_FEED_EVENTS
      ? [...state.globalFeed.slice(state.globalFeed.length - MAX_FEED_EVENTS + 1), envelope]
      : [...state.globalFeed, envelope];

  if (envelope.event_type === "session_status") {
    return {
      ...state,
      sessionStatus: envelope.payload,
      globalFeed: nextFeed,
      totalValidEvents: state.totalValidEvents + 1,
    };
  }

  const reqId = envelope.request_id;
  const existing = state.requestsById[reqId];
  let nextOrder = existing ? state.requestOrder : [...state.requestOrder, reqId];
  let nextById: Record<string, RequestTraceState> = {
    ...state.requestsById,
    [reqId]: applyEnvelopeToRequest(
      existing ?? createEmptyRequest(reqId, envelope.timestamp_ms),
      envelope,
    ),
  };

  let nextSelected = state.selectedRequestId ?? reqId;
  if (!existing && nextOrder.length > MAX_REQUESTS) {
    const evicted = evictOverflowRequest(nextOrder, nextById);
    nextOrder = evicted.requestOrder;
    nextById = evicted.requestsById;
    if (nextSelected === evicted.evictedId) {
      nextSelected = nextOrder[nextOrder.length - 1] ?? null;
    }
  }

  return {
    ...state,
    requestOrder: nextOrder,
    requestsById: nextById,
    selectedRequestId: nextSelected,
    globalFeed: nextFeed,
    totalValidEvents: state.totalValidEvents + 1,
  };
}

export function telemetryReducer(
  state: TelemetryStoreState,
  action: TelemetryStoreAction,
): TelemetryStoreState {
  switch (action.type) {
    case "INGEST_ENVELOPE":
      return ingestEnvelope(state, action.envelope);

    case "HYDRATE_TRACES": {
      let next = state;
      for (const trace of action.traces) {
        if (!trace || !Array.isArray(trace.events)) {
          continue;
        }
        const traceReqId = typeof trace.request_id === "string" ? trace.request_id : "";
        if (traceReqId && Object.hasOwn(next.requestsById, traceReqId)) {
          continue;
        }
        for (const rawEv of trace.events) {
          const parsed = parseTelemetryEnvelope(rawEv);
          if (parsed) {
            next = ingestEnvelope(next, parsed);
          } else {
            next = {
              ...next,
              malformedFramesDropped: next.malformedFramesDropped + 1,
            };
          }
        }
      }
      return next;
    }

    case "RECORD_MALFORMED_FRAME":
      return {
        ...state,
        malformedFramesDropped: state.malformedFramesDropped + 1,
      };

    case "SELECT_REQUEST":
      if (!Object.hasOwn(state.requestsById, action.requestId)) {
        return state;
      }
      return {
        ...state,
        selectedRequestId: action.requestId,
      };

    case "RESET_STORE":
      return createInitialTelemetryState(action.initialSessionStatus ?? null);
  }
}

export function buildReplayState(
  events: readonly unknown[],
  cursor: number,
  initialSessionStatus: SessionStatusPayload | null = null,
): TelemetryStoreState {
  const safeCursor = Math.max(0, Math.min(events.length, Math.floor(cursor)));
  let state = createInitialTelemetryState(initialSessionStatus);
  for (let i = 0; i < safeCursor; i += 1) {
    const parsed = parseTelemetryEnvelope(events[i]);
    if (parsed) {
      state = telemetryReducer(state, { type: "INGEST_ENVELOPE", envelope: parsed });
    } else {
      state = telemetryReducer(state, { type: "RECORD_MALFORMED_FRAME" });
    }
  }
  return state;
}
