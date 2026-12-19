import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import Ajv2020 from "ajv/dist/2020";
import { describe, expect, it } from "vitest";
import {
  SCHEMA_VERSION,
  type StepMetrics,
  type TelemetryEnvelope,
} from "./telemetry";

const frontendDir = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);
const schemaPath = path.resolve(frontendDir, "../docs/TELEMETRY_SCHEMA.json");
const telemetrySchema = JSON.parse(readFileSync(schemaPath, "utf-8"));

describe("TELEMETRY_SCHEMA.json contract", () => {
  const ajv = new Ajv2020({ allErrors: true });
  const validateEnvelope = ajv.compile(telemetrySchema);

  it("accepts a valid telemetry envelope", () => {
    const stepPayload: StepMetrics & Record<string, unknown> = {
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
      ner_ratio: 0.1,
      consecutive_strikes: 0,
      eval_ms: 1.4,
      decision: "CONTINUE",
      pca_2d: [0.21, -0.34],
    };

    const validEnvelope: TelemetryEnvelope<typeof stepPayload> = {
      schema_version: SCHEMA_VERSION,
      event_type: "step_evaluated",
      request_id: "req-phase0-001",
      timestamp_ms: 1700000000000,
      payload: stepPayload,
    };

    const ok = validateEnvelope(validEnvelope);
    expect(ok).toBe(true);
    expect(validateEnvelope.errors).toBeNull();
  });

  it("rejects an invalid telemetry envelope", () => {
    const invalidEnvelope = {
      schema_version: "2.0.0",
      event_type: "unknown_event",
      request_id: "",
      timestamp_ms: -1,
      payload: {},
      extra_field: "disallowed",
    };

    const ok = validateEnvelope(invalidEnvelope);
    expect(ok).toBe(false);
    expect(validateEnvelope.errors?.length).toBeGreaterThan(0);
  });
});
