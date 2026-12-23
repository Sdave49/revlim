import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import Ajv2020 from "ajv/dist/2020";
import { describe, expect, it } from "vitest";
import {
  SCHEMA_VERSION,
  type StepMetrics,
  type TelemetryEnvelope,
  parseStepMetrics,
  parseTelemetryEnvelope,
} from "./telemetry";

const frontendDir = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);
const schemaPath = path.resolve(frontendDir, "../docs/TELEMETRY_SCHEMA.json");
const telemetrySchema = JSON.parse(readFileSync(schemaPath, "utf-8"));
const stepSubschema = {
  $schema: telemetrySchema.$schema,
  ...telemetrySchema.$defs.step_metrics,
};

describe("TELEMETRY_SCHEMA.json contract & runtime parser", () => {
  const ajv = new Ajv2020({ allErrors: true });
  const validateEnvelope = ajv.compile(telemetrySchema);
  const validateStep = ajv.compile(stepSubschema);

  const validStepPayload: StepMetrics & Record<string, unknown> = {
    step_index: 0,
    char_count: 240,
    est_tokens_total: 64,
    provisional_answer_seen: false,
    reflection_hit: false,
    rpdi_lex: 0.12,
    phi_max: 0.45,
    jaccard_max: 0.18,
    q_ratio: 0.25,
    k_rev: 0,
    identifier_novelty_ratio: 0.1,
    consecutive_strikes: 0,
    eval_ms: 1.4,
    decision: "CONTINUE",
    pca_2d: [0.21, -0.34],
  };

  it("accepts valid envelopes with and without optional pca_2d", () => {
    const withPca: TelemetryEnvelope<typeof validStepPayload> = {
      schema_version: SCHEMA_VERSION,
      event_type: "step_evaluated",
      request_id: "req-phase4-001",
      timestamp_ms: 1700000000000,
      payload: validStepPayload,
    };
    expect(validateEnvelope(withPca)).toBe(true);
    expect(validateStep(withPca.payload)).toBe(true);
    expect(parseTelemetryEnvelope(withPca)).not.toBeNull();

    const { pca_2d: _omitted, ...withoutPcaPayload } = validStepPayload;
    const withoutPca = {
      ...withPca,
      event_type: "fail_open",
      payload: { ...withoutPcaPayload, decision: "FAIL_OPEN" },
    };
    expect(validateEnvelope(withoutPca)).toBe(true);
    expect(validateStep(withoutPca.payload)).toBe(true);
    const parsedWithoutPca = parseTelemetryEnvelope(withoutPca);
    expect(parsedWithoutPca).not.toBeNull();
    if (parsedWithoutPca && parsedWithoutPca.event_type === "fail_open") {
      expect(parsedWithoutPca.payload.pca_2d).toBeUndefined();
    }
  });

  it("accepts all 7 schema event_types cleanly", () => {
    const envelopes: unknown[] = [
      {
        schema_version: "2.0.0",
        event_type: "session_status",
        request_id: "session",
        timestamp_ms: 1,
        payload: {
          bind: "127.0.0.1:18789",
          mode: "active",
          capability_mode: "FULL_ACTIVE",
          embedder_backend: "tier0",
          offline_tier0: true,
          demo_mode: false,
        },
      },
      {
        schema_version: "2.0.0",
        event_type: "request_started",
        request_id: "req-1",
        timestamp_ms: 2,
        payload: {
          model: "deepseek/deepseek-r1",
          provider: "openrouter",
          capability_mode: "GATED_ACTIVE",
          proxy_mode: "active",
          stream_requested: true,
          stream_upgraded: false,
          tools_present: false,
        },
      },
      {
        schema_version: "2.0.0",
        event_type: "pivot_protected",
        request_id: "req-1",
        timestamp_ms: 3,
        payload: { ...validStepPayload, decision: "PIVOT_PROTECTED", identifier_novelty_ratio: 0.5 },
      },
      {
        schema_version: "2.0.0",
        event_type: "exit_triggered",
        request_id: "req-1",
        timestamp_ms: 4,
        payload: { ...validStepPayload, decision: "CONVERGED_EXIT", consecutive_strikes: 2 },
      },
      {
        schema_version: "2.0.0",
        event_type: "stream_complete",
        request_id: "req-1",
        timestamp_ms: 5,
        payload: {
          outcome: "active_exit",
          capability_mode: "GATED_ACTIVE",
          proxy_mode: "active",
          intervened: true,
          exit_decision: "CONVERGED_EXIT",
          fail_open_reason: null,
          headroom_blocked: false,
          steps_evaluated: 4,
          est_reasoning_tokens: 320,
          call2_attempts: 1,
          finish_reason: "stop",
          usage: { prompt_tokens: 12, completion_tokens: 30, total_tokens: 42 },
        },
      },
    ];

    for (const env of envelopes) {
      expect(validateEnvelope(env)).toBe(true);
      expect(parseTelemetryEnvelope(env)).not.toBeNull();
    }
  });

  it("rejects malformed frames, additionalProperties, null pca_2d, non-finite numbers, and prototype pollution", () => {
    const pollutedJson = JSON.parse('{"__proto__":{"polluted":true}}');
    expect(parseTelemetryEnvelope(pollutedJson)).toBeNull();
    expect(parseTelemetryEnvelope(null)).toBeNull();
    expect(parseTelemetryEnvelope([])).toBeNull();
    expect(parseTelemetryEnvelope("string")).toBeNull();

    expect(
      parseTelemetryEnvelope({
        schema_version: "1.0.0",
        event_type: "step_evaluated",
        request_id: "req-1",
        timestamp_ms: 0,
        payload: validStepPayload,
      }),
    ).toBeNull();

    expect(
      parseTelemetryEnvelope({
        schema_version: "2.0.0",
        event_type: "step_evaluated",
        request_id: "req-1",
        timestamp_ms: 0,
        payload: validStepPayload,
        extra_field: true,
      }),
    ).toBeNull();

    expect(
      parseStepMetrics({
        ...validStepPayload,
        extra_metric: 1,
      }),
    ).toBeNull();

    expect(
      parseStepMetrics({
        ...validStepPayload,
        pca_2d: null,
      }),
    ).toBeNull();

    expect(
      parseStepMetrics({
        ...validStepPayload,
        pca_2d: [Number.NaN, 0.2],
      }),
    ).toBeNull();

    expect(
      parseStepMetrics({
        ...validStepPayload,
        phi_max: 2.5,
      }),
    ).toBeNull();

    expect(
      parseStepMetrics({
        ...validStepPayload,
        identifier_novelty_ratio: -0.01,
      }),
    ).toBeNull();

    expect(
      parseTelemetryEnvelope({
        schema_version: "2.0.0",
        event_type: "step_evaluated",
        request_id: "",
        timestamp_ms: -1,
        payload: validStepPayload,
      }),
    ).toBeNull();
  });
});
