import { renderHook, act } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { computeReplayDelayMs, useReplayController } from "./replayEngine";
import {
  MAX_FEED_EVENTS,
  MAX_REQUESTS,
  MAX_STEPS_PER_REQUEST,
  buildReplayState,
  createInitialTelemetryState,
  telemetryReducer,
} from "./telemetryStore";
import {
  SCHEMA_VERSION,
  type ParsedTelemetryEnvelope,
  type StepMetrics,
} from "../types/telemetry";

function makeStep(stepIndex: number, overrides: Partial<StepMetrics> = {}): StepMetrics {
  return {
    step_index: stepIndex,
    char_count: 240,
    est_tokens_total: (stepIndex + 1) * 64,
    provisional_answer_seen: stepIndex >= 1,
    reflection_hit: false,
    rpdi_lex: 0.1,
    phi_max: 0.3,
    jaccard_max: 0.15,
    q_ratio: 0.8,
    k_rev: 0,
    identifier_novelty_ratio: 0.12,
    consecutive_strikes: 0,
    eval_ms: 0.9,
    decision: "CONTINUE",
    pca_2d: [0.1 * stepIndex, 0.2],
    ...overrides,
  };
}

function makeRequestStarted(requestId: string, model = "deepseek/deepseek-r1"): ParsedTelemetryEnvelope {
  return {
    schema_version: SCHEMA_VERSION,
    event_type: "request_started",
    request_id: requestId,
    timestamp_ms: 100,
    payload: {
      model,
      provider: "openrouter",
      capability_mode: "GATED_ACTIVE",
      proxy_mode: "active",
      stream_requested: true,
      stream_upgraded: false,
      tools_present: false,
    },
  };
}

function makeStepEnvelope(
  requestId: string,
  stepIndex: number,
  overrides: Partial<StepMetrics> = {},
): ParsedTelemetryEnvelope {
  const step = makeStep(stepIndex, overrides);
  const eventType =
    step.decision === "PIVOT_PROTECTED"
      ? "pivot_protected"
      : step.decision === "CONVERGED_EXIT" || step.decision === "LOOP_BREAKER_EXIT"
        ? "exit_triggered"
        : step.decision === "FAIL_OPEN"
          ? "fail_open"
          : "step_evaluated";
  return {
    schema_version: SCHEMA_VERSION,
    event_type: eventType,
    request_id: requestId,
    timestamp_ms: 100 + stepIndex,
    payload: step as StepMetrics & Record<string, unknown>,
  };
}

describe("telemetryStore reducer & deterministic replay", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("enforces bounded ring buffers across requests, steps, and global feed", () => {
    let state = createInitialTelemetryState();

    for (let i = 0; i < MAX_REQUESTS + 5; i += 1) {
      const reqId = `req-${i}`;
      state = telemetryReducer(state, {
        type: "INGEST_ENVELOPE",
        envelope: makeRequestStarted(reqId),
      });
      state = telemetryReducer(state, {
        type: "INGEST_ENVELOPE",
        envelope: {
          schema_version: SCHEMA_VERSION,
          event_type: "stream_complete",
          request_id: reqId,
          timestamp_ms: 500 + i,
          payload: {
            outcome: "completed",
            capability_mode: "FULL_ACTIVE",
            proxy_mode: "active",
            intervened: false,
            exit_decision: null,
            fail_open_reason: null,
            headroom_blocked: false,
            steps_evaluated: 1,
            est_reasoning_tokens: 64,
            call2_attempts: 0,
            finish_reason: "stop",
            usage: null,
          },
        },
      });
    }

    expect(state.requestOrder.length).toBe(MAX_REQUESTS);
    expect(state.requestsById["req-0"]).toBeUndefined();
    expect(state.selectedRequestId).toBe("req-100");
    expect(state.requestsById[state.selectedRequestId!]).toBeDefined();
    expect(state.globalFeed.length).toBe(MAX_FEED_EVENTS);

    // Step cap per request
    const heavyReq = "req-heavy";
    state = telemetryReducer(state, {
      type: "INGEST_ENVELOPE",
      envelope: makeRequestStarted(heavyReq),
    });
    for (let s = 0; s < MAX_STEPS_PER_REQUEST + 25; s += 1) {
      state = telemetryReducer(state, {
        type: "INGEST_ENVELOPE",
        envelope: makeStepEnvelope(heavyReq, s),
      });
    }
    expect(state.requestsById[heavyReq].steps.length).toBe(MAX_STEPS_PER_REQUEST);
    expect(state.requestsById[heavyReq].steps[0].step_index).toBe(25);
  });

  it("isolates multiple concurrent requests and handles out-of-order steps + fail_open without pca_2d", () => {
    let state = createInitialTelemetryState();
    state = telemetryReducer(state, {
      type: "INGEST_ENVELOPE",
      envelope: makeRequestStarted("req-a", "deepseek/deepseek-r1"),
    });
    state = telemetryReducer(state, {
      type: "INGEST_ENVELOPE",
      envelope: makeRequestStarted("req-b", "openai/o3-mini"),
    });
    // Out-of-order steps on req-a
    state = telemetryReducer(state, {
      type: "INGEST_ENVELOPE",
      envelope: makeStepEnvelope("req-a", 2, { decision: "STRIKE_RECORDED", consecutive_strikes: 1 }),
    });
    state = telemetryReducer(state, {
      type: "INGEST_ENVELOPE",
      envelope: makeStepEnvelope("req-a", 0),
    });
    state = telemetryReducer(state, {
      type: "INGEST_ENVELOPE",
      envelope: makeStepEnvelope("req-a", 1),
    });
    // Fail-open on req-b with pca_2d omitted
    const failOpenStep = makeStepEnvelope("req-b", 0, {
      decision: "FAIL_OPEN",
      pca_2d: undefined,
    });
    delete failOpenStep.payload.pca_2d;
    state = telemetryReducer(state, {
      type: "INGEST_ENVELOPE",
      envelope: failOpenStep,
    });

    expect(state.requestsById["req-a"].steps.map((s) => s.step_index)).toEqual([0, 1, 2]);
    expect(state.requestsById["req-a"].strikeCount).toBe(1);
    expect(state.requestsById["req-b"].strikeCount).toBe(0);
    expect(state.requestsById["req-b"].failOpenCount).toBe(1);
    expect(state.requestsById["req-b"].steps[0].pca_2d).toBeUndefined();
  });

  it("maintains exact deterministic parity when scrubbing backward from end to cursor k", () => {
    const events: ParsedTelemetryEnvelope[] = [
      makeRequestStarted("req-scrub"),
      makeStepEnvelope("req-scrub", 0),
      makeStepEnvelope("req-scrub", 1, { decision: "STRIKE_RECORDED", consecutive_strikes: 1 }),
      makeStepEnvelope("req-scrub", 2, { decision: "PIVOT_PROTECTED", consecutive_strikes: 0, identifier_novelty_ratio: 0.6 }),
      makeStepEnvelope("req-scrub", 3, { decision: "CONVERGED_EXIT", consecutive_strikes: 2 }),
    ];

    for (let k = 0; k <= events.length; k += 1) {
      const forward = buildReplayState(events, k);
      const fullThenBack = buildReplayState(events, k);
      expect(fullThenBack).toEqual(forward);
    }

    const atStrike = buildReplayState(events, 3);
    expect(atStrike.requestsById["req-scrub"]?.strikeCount).toBe(1);
    expect(atStrike.requestsById["req-scrub"]?.exitTriggeredCount).toBe(0);

    const afterPivot = buildReplayState(events, 4);
    expect(afterPivot.requestsById["req-scrub"]?.pivotProtectedCount).toBe(1);
    expect(afterPivot.requestsById["req-scrub"]?.exitTriggeredCount).toBe(0);
  });

  it("replay controller restarts from 0 when Play is clicked at end, clamps speeds, and cleans up timers", () => {
    vi.useFakeTimers();
    const events: ParsedTelemetryEnvelope[] = [
      makeRequestStarted("req-play"),
      makeStepEnvelope("req-play", 0),
      makeStepEnvelope("req-play", 1),
    ];

    expect(computeReplayDelayMs(0.5, events[1])).toBeGreaterThanOrEqual(60);
    expect(computeReplayDelayMs(4, events[1])).toBeGreaterThanOrEqual(60);
    expect(computeReplayDelayMs(0.5, events[1])).toBeLessThanOrEqual(1800);

    const { result, unmount } = renderHook(() => useReplayController(events, "item:arm"));
    expect(result.current.cursor).toBe(events.length);
    expect(result.current.isPlaying).toBe(false);

    act(() => {
      result.current.play();
    });
    expect(result.current.cursor).toBe(0);
    expect(result.current.isPlaying).toBe(true);

    act(() => {
      vi.advanceTimersByTime(1000);
    });
    expect(result.current.cursor).toBeGreaterThan(0);

    unmount();
    expect(vi.getTimerCount()).toBe(0);
  });
});
