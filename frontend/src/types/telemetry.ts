import { isFiniteNumber } from "../lib/math";

export const SCHEMA_VERSION = "2.0.0" as const;

export const TELEMETRY_EVENT_TYPES = [
  "session_status",
  "request_started",
  "step_evaluated",
  "pivot_protected",
  "exit_triggered",
  "fail_open",
  "stream_complete",
] as const;

export type TelemetryEventType = (typeof TELEMETRY_EVENT_TYPES)[number];

export const STEP_DECISIONS = [
  "CONTINUE",
  "PIVOT_PROTECTED",
  "STRIKE_RECORDED",
  "CONVERGED_EXIT",
  "LOOP_BREAKER_EXIT",
  "FAIL_OPEN",
] as const;

export type StepDecision = (typeof STEP_DECISIONS)[number];

export const CAPABILITY_MODES = [
  "FULL_ACTIVE",
  "GATED_ACTIVE",
  "WATCHDOG_LOOP_BREAKER",
  "WATCHDOG_ONLY",
] as const;

export type CapabilityMode = (typeof CAPABILITY_MODES)[number];

export type ArmName = "observe_baseline" | "revlim_active" | "fixed_token_cap";

export type BenchmarkCategory =
  | "oscillation_loop"
  | "pivot_self_correction"
  | "clean_reasoning"
  | "watchdog_or_tool";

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
  identifier_novelty_ratio: number;
  consecutive_strikes: number;
  eval_ms: number;
  decision: StepDecision;
  pca_2d?: [number, number];
}

export interface SessionStatusPayload {
  bind: string;
  mode?: "active" | "observe" | string;
  capability_mode?: CapabilityMode;
  embedder_backend?: string;
  offline_tier0?: boolean;
  demo_mode?: boolean;
  [key: string]: unknown;
}

export interface RequestStartedPayload {
  model: string;
  provider: string;
  capability_mode: CapabilityMode;
  proxy_mode: string;
  stream_requested: boolean;
  stream_upgraded: boolean;
  tools_present: boolean;
  [key: string]: unknown;
}

export interface StreamCompletePayload {
  outcome: string;
  capability_mode: CapabilityMode;
  proxy_mode: string;
  intervened: boolean;
  exit_decision: string | null;
  fail_open_reason: string | null;
  headroom_blocked: boolean;
  steps_evaluated: number;
  est_reasoning_tokens: number;
  call2_attempts: number;
  finish_reason: string | null;
  usage: Record<string, unknown> | null;
  [key: string]: unknown;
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

export type ParsedTelemetryEnvelope =
  | (TelemetryEnvelope<SessionStatusPayload> & { event_type: "session_status" })
  | (TelemetryEnvelope<RequestStartedPayload> & { event_type: "request_started" })
  | (TelemetryEnvelope<StepMetrics & Record<string, unknown>> & {
      event_type: "step_evaluated" | "pivot_protected" | "exit_triggered" | "fail_open";
    })
  | (TelemetryEnvelope<StreamCompletePayload> & { event_type: "stream_complete" });

export interface CategoryBreakdown {
  category: BenchmarkCategory | string;
  total_items: number;
  completed_items: number;
  error_count: number;
  correct_count: number;
  accuracy: number;
  completed_accuracy: number;
  mean_reasoning_tokens: number;
  median_reasoning_tokens: number;
  reasoning_tokens_saved_pct: number;
  intervened_count: number;
  pivot_protected_count: number;
  exit_triggered_count: number;
  false_exit_rate: number;
  harmful_exit_count: number;
}

export interface ArmParetoStats {
  arm: ArmName | string;
  total_items: number;
  completed_items: number;
  error_count: number;
  correct_count: number;
  accuracy: number;
  completed_accuracy: number;
  accuracy_delta: number;
  mean_reasoning_tokens: number;
  median_reasoning_tokens: number;
  reasoning_tokens_saved_pct: number;
  wall_latency_ms_p50: number;
  wall_latency_ms_p95: number;
  detector_eval_ms_p50: number;
  detector_eval_ms_p99: number;
  false_exit_rate: number;
  harmful_exit_count: number;
  pivot_protected_count: number;
  exit_triggered_count: number;
  intervened_count: number;
  fail_open_count: number;
  iso_budget_cap_tokens: number | null;
  categories: Record<string, CategoryBreakdown>;
  mean_total_billed_tokens?: number;
  net_billed_tokens_saved_pct?: number;
  net_economic_verdict?: "net_savings" | "net_loss" | "break_even" | string;
}

export interface BenchmarkSummary {
  schema_version: string;
  run_id: string;
  mode: "offline" | "live" | string;
  suite: string;
  dataset_path: string;
  item_count: number;
  arms_executed: ArmName[];
  baseline_arm: ArmName;
  iso_budget_cap_tokens: number | null;
  telemetry_event_count: number;
  telemetry_schema_validated: boolean;
  allow_code_exec: boolean;
  arms: Record<string, ArmParetoStats>;
  pareto_table_markdown: string;
}

export interface DemoArmExecution {
  request_id: string;
  status: "ok" | "error";
  outcome: string;
  capability_mode: CapabilityMode;
  intervened: boolean;
  exit_decision: string | null;
  pivot_protected_count: number;
  exit_triggered_count: number;
  fail_open_count: number;
  steps_evaluated: number;
  reasoning_tokens: number;
  reasoning_tokens_source: string;
  completion_tokens: number;
  prompt_tokens: number;
  wall_latency_ms: number;
  extracted_prediction: string | null;
  correct: boolean;
  grade_reason: string;
  events: ParsedTelemetryEnvelope[];
}

export interface DemoScenario {
  item_id: string;
  title: string;
  note: string;
  featured: boolean;
  category: BenchmarkCategory;
  model: string;
  prompt: string;
  expected_answer: string;
  answer_type: string;
  stream_requested: boolean;
  arms: Record<ArmName, DemoArmExecution>;
}

export interface VerifiedDemoBundle {
  schema_version: string;
  source_label: string;
  verification: {
    verified: boolean;
    items_checked: number;
    telemetry_events_checked: number;
  };
  summary: BenchmarkSummary;
  scenarios: DemoScenario[];
}

export interface LiveHealthStatus {
  status: string;
  mode: string;
  embedder_backend: string;
  offline_tier0: boolean;
  record_traces: boolean;
  active_requests: number;
  trace_count: number;
  schema_version: string;
  intervention_policy?: string;
  enforce_breakeven_gate?: boolean;
  allow_non_streaming_upgrade?: boolean;
  abstain_on_fallback_embedder?: boolean;
  abstain_on_uncalibrated_format?: boolean;
}

export interface CapabilityProbeResult {
  provider: string;
  model: string;
  capability_mode: CapabilityMode;
  can_intervene_converged: boolean;
  can_intervene_loop_breaker: boolean;
  reason: string;
}

const ROOT_ALLOWED_KEYS = new Set<string>([
  "schema_version",
  "event_type",
  "request_id",
  "timestamp_ms",
  "payload",
]);
const ROOT_REQUIRED_KEYS = [
  "schema_version",
  "event_type",
  "request_id",
  "timestamp_ms",
  "payload",
] as const;

const EVENT_TYPE_SET = new Set<string>(TELEMETRY_EVENT_TYPES);
const STEP_DECISION_SET = new Set<string>(STEP_DECISIONS);
const CAPABILITY_MODE_SET = new Set<string>(CAPABILITY_MODES);

const STEP_METRICS_REQUIRED_KEYS = [
  "step_index",
  "char_count",
  "est_tokens_total",
  "provisional_answer_seen",
  "reflection_hit",
  "rpdi_lex",
  "phi_max",
  "jaccard_max",
  "q_ratio",
  "k_rev",
  "identifier_novelty_ratio",
  "consecutive_strikes",
  "eval_ms",
  "decision",
] as const;

const STEP_METRICS_ALLOWED_KEYS = new Set<string>([
  ...STEP_METRICS_REQUIRED_KEYS,
  "pca_2d",
]);

export function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return false;
  }
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function isNonNegInt(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= 0;
}

function hasExactAllowedKeys(
  obj: Record<string, unknown>,
  allowed: Set<string>,
  required: readonly string[],
): boolean {
  const keys = Object.keys(obj);
  for (const key of keys) {
    if (!allowed.has(key)) {
      return false;
    }
  }
  for (const req of required) {
    if (!Object.hasOwn(obj, req)) {
      return false;
    }
  }
  return true;
}

export function parseStepMetrics(raw: unknown): StepMetrics | null {
  if (!isPlainObject(raw)) {
    return null;
  }
  if (!hasExactAllowedKeys(raw, STEP_METRICS_ALLOWED_KEYS, STEP_METRICS_REQUIRED_KEYS)) {
    return null;
  }

  const step_index = raw.step_index;
  const char_count = raw.char_count;
  const est_tokens_total = raw.est_tokens_total;
  const provisional_answer_seen = raw.provisional_answer_seen;
  const reflection_hit = raw.reflection_hit;
  const rpdi_lex = raw.rpdi_lex;
  const phi_max = raw.phi_max;
  const jaccard_max = raw.jaccard_max;
  const q_ratio = raw.q_ratio;
  const k_rev = raw.k_rev;
  const identifier_novelty_ratio = raw.identifier_novelty_ratio;
  const consecutive_strikes = raw.consecutive_strikes;
  const eval_ms = raw.eval_ms;
  const decision = raw.decision;

  if (
    !isNonNegInt(step_index) ||
    !isNonNegInt(char_count) ||
    !isNonNegInt(est_tokens_total) ||
    typeof provisional_answer_seen !== "boolean" ||
    typeof reflection_hit !== "boolean" ||
    !isFiniteNumber(rpdi_lex) ||
    rpdi_lex < 0 ||
    !isFiniteNumber(phi_max) ||
    phi_max < -1 ||
    phi_max > 1.0001 ||
    !isFiniteNumber(jaccard_max) ||
    jaccard_max < 0 ||
    jaccard_max > 1 ||
    !isFiniteNumber(q_ratio) ||
    q_ratio < 0 ||
    q_ratio > 1.0001 ||
    !isNonNegInt(k_rev) ||
    !isFiniteNumber(identifier_novelty_ratio) ||
    identifier_novelty_ratio < 0 ||
    identifier_novelty_ratio > 1 ||
    !isNonNegInt(consecutive_strikes) ||
    !isFiniteNumber(eval_ms) ||
    eval_ms < 0 ||
    typeof decision !== "string" ||
    !STEP_DECISION_SET.has(decision)
  ) {
    return null;
  }

  let pca_2d: [number, number] | undefined;
  if (Object.hasOwn(raw, "pca_2d")) {
    const rawPca = raw.pca_2d;
    if (
      !Array.isArray(rawPca) ||
      rawPca.length !== 2 ||
      !isFiniteNumber(rawPca[0]) ||
      !isFiniteNumber(rawPca[1])
    ) {
      return null;
    }
    pca_2d = [rawPca[0], rawPca[1]];
  }

  return {
    step_index,
    char_count,
    est_tokens_total,
    provisional_answer_seen,
    reflection_hit,
    rpdi_lex,
    phi_max,
    jaccard_max,
    q_ratio,
    k_rev,
    identifier_novelty_ratio,
    consecutive_strikes,
    eval_ms,
    decision: decision as StepDecision,
    ...(pca_2d !== undefined ? { pca_2d } : {}),
  };
}

function parseSessionStatusPayload(raw: Record<string, unknown>): SessionStatusPayload | null {
  if (Object.hasOwn(raw, "bind") && typeof raw.bind !== "string") {
    return null;
  }
  if (Object.hasOwn(raw, "mode") && typeof raw.mode !== "string") {
    return null;
  }
  if (
    Object.hasOwn(raw, "capability_mode") &&
    (typeof raw.capability_mode !== "string" || !CAPABILITY_MODE_SET.has(raw.capability_mode))
  ) {
    return null;
  }
  if (Object.hasOwn(raw, "embedder_backend") && typeof raw.embedder_backend !== "string") {
    return null;
  }
  if (Object.hasOwn(raw, "offline_tier0") && typeof raw.offline_tier0 !== "boolean") {
    return null;
  }
  if (Object.hasOwn(raw, "demo_mode") && typeof raw.demo_mode !== "boolean") {
    return null;
  }
  return {
    bind: typeof raw.bind === "string" ? raw.bind : "unknown",
    ...(typeof raw.mode === "string" ? { mode: raw.mode } : {}),
    ...(typeof raw.capability_mode === "string"
      ? { capability_mode: raw.capability_mode as CapabilityMode }
      : {}),
    ...(typeof raw.embedder_backend === "string"
      ? { embedder_backend: raw.embedder_backend }
      : {}),
    ...(typeof raw.offline_tier0 === "boolean" ? { offline_tier0: raw.offline_tier0 } : {}),
    ...(typeof raw.demo_mode === "boolean" ? { demo_mode: raw.demo_mode } : {}),
  };
}

function parseRequestStartedPayload(raw: Record<string, unknown>): RequestStartedPayload | null {
  if (
    typeof raw.model !== "string" ||
    typeof raw.provider !== "string" ||
    typeof raw.capability_mode !== "string" ||
    !CAPABILITY_MODE_SET.has(raw.capability_mode) ||
    typeof raw.proxy_mode !== "string" ||
    typeof raw.stream_requested !== "boolean" ||
    typeof raw.stream_upgraded !== "boolean" ||
    typeof raw.tools_present !== "boolean"
  ) {
    return null;
  }
  return {
    model: raw.model,
    provider: raw.provider,
    capability_mode: raw.capability_mode as CapabilityMode,
    proxy_mode: raw.proxy_mode,
    stream_requested: raw.stream_requested,
    stream_upgraded: raw.stream_upgraded,
    tools_present: raw.tools_present,
  };
}

function parseStreamCompletePayload(raw: Record<string, unknown>): StreamCompletePayload | null {
  if (
    typeof raw.outcome !== "string" ||
    typeof raw.capability_mode !== "string" ||
    !CAPABILITY_MODE_SET.has(raw.capability_mode) ||
    typeof raw.proxy_mode !== "string" ||
    typeof raw.intervened !== "boolean" ||
    (raw.exit_decision !== null && typeof raw.exit_decision !== "string") ||
    (raw.fail_open_reason !== null && typeof raw.fail_open_reason !== "string") ||
    typeof raw.headroom_blocked !== "boolean" ||
    !isNonNegInt(raw.steps_evaluated) ||
    !isNonNegInt(raw.est_reasoning_tokens) ||
    !isNonNegInt(raw.call2_attempts) ||
    (raw.finish_reason !== null && typeof raw.finish_reason !== "string")
  ) {
    return null;
  }
  let usage: Record<string, unknown> | null = null;
  if (raw.usage !== null && raw.usage !== undefined) {
    if (!isPlainObject(raw.usage)) {
      return null;
    }
    usage = raw.usage;
  }
  return {
    outcome: raw.outcome,
    capability_mode: raw.capability_mode as CapabilityMode,
    proxy_mode: raw.proxy_mode,
    intervened: raw.intervened,
    exit_decision: raw.exit_decision,
    fail_open_reason: raw.fail_open_reason,
    headroom_blocked: raw.headroom_blocked,
    steps_evaluated: raw.steps_evaluated,
    est_reasoning_tokens: raw.est_reasoning_tokens,
    call2_attempts: raw.call2_attempts,
    finish_reason: raw.finish_reason,
    usage,
  };
}

export function parseTelemetryEnvelope(raw: unknown): ParsedTelemetryEnvelope | null {
  if (!isPlainObject(raw)) {
    return null;
  }
  if (!hasExactAllowedKeys(raw, ROOT_ALLOWED_KEYS, ROOT_REQUIRED_KEYS)) {
    return null;
  }
  if (raw.schema_version !== SCHEMA_VERSION) {
    return null;
  }
  if (typeof raw.event_type !== "string" || !EVENT_TYPE_SET.has(raw.event_type)) {
    return null;
  }
  if (typeof raw.request_id !== "string" || raw.request_id.length === 0) {
    return null;
  }
  if (!isNonNegInt(raw.timestamp_ms)) {
    return null;
  }
  if (!isPlainObject(raw.payload)) {
    return null;
  }

  const eventType = raw.event_type as TelemetryEventType;
  const base = {
    schema_version: SCHEMA_VERSION,
    request_id: raw.request_id,
    timestamp_ms: raw.timestamp_ms,
  };

  if (
    eventType === "step_evaluated" ||
    eventType === "pivot_protected" ||
    eventType === "exit_triggered" ||
    eventType === "fail_open"
  ) {
    const metrics = parseStepMetrics(raw.payload);
    if (!metrics) {
      return null;
    }
    return {
      ...base,
      event_type: eventType,
      payload: metrics as StepMetrics & Record<string, unknown>,
    };
  }

  if (eventType === "session_status") {
    const payload = parseSessionStatusPayload(raw.payload);
    if (!payload) {
      return null;
    }
    return {
      ...base,
      event_type: "session_status",
      payload,
    };
  }

  if (eventType === "request_started") {
    const payload = parseRequestStartedPayload(raw.payload);
    if (!payload) {
      return null;
    }
    return {
      ...base,
      event_type: "request_started",
      payload,
    };
  }

  const payload = parseStreamCompletePayload(raw.payload);
  if (!payload) {
    return null;
  }
  return {
    ...base,
    event_type: "stream_complete",
    payload,
  };
}
