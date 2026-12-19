export const SCHEMA_VERSION = "1.0.0" as const;

export type TelemetryEventType =
  | "session_status"
  | "request_started"
  | "step_evaluated"
  | "pivot_protected"
  | "exit_triggered"
  | "fail_open"
  | "stream_complete";

export type StepDecision =
  | "CONTINUE"
  | "PIVOT_PROTECTED"
  | "STRIKE_RECORDED"
  | "CONVERGED_EXIT"
  | "LOOP_BREAKER_EXIT"
  | "FAIL_OPEN";

export type CapabilityMode =
  | "FULL_ACTIVE"
  | "GATED_ACTIVE"
  | "WATCHDOG_LOOP_BREAKER"
  | "WATCHDOG_ONLY";

export interface StepMetrics {
  step_index: number;
  char_count: number;
  est_tokens_total: number;
  provisional_answer_seen: boolean;
  reflection_hit: boolean;
  rpdi_lex: number;
  phi_max: number;
  jaccard_max: number;
  q_ratio: number;
  k_rev: number;
  ner_ratio: number;
  consecutive_strikes: number;
  eval_ms: number;
  decision: StepDecision;
  pca_2d?: [number, number];
}

export interface TelemetryEnvelope<
  TPayload extends Record<string, unknown> = Record<string, unknown>,
> {
  schema_version: typeof SCHEMA_VERSION;
  event_type: TelemetryEventType;
  request_id: string;
  timestamp_ms: number;
  payload: TPayload;
}
