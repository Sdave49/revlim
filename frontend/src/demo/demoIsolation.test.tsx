import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import Ajv2020 from "ajv/dist/2020";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DemoWorkspace } from "../components/DemoWorkspace";
import type { VerifiedDemoBundle } from "../types/telemetry";
import demoBundleRaw from "./verifiedDemoBundle.json";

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

function assertAllFinite(val: unknown, currentPath = "$"): void {
  if (typeof val === "number") {
    expect(Number.isFinite(val), `Non-finite number at ${currentPath}`).toBe(true);
    return;
  }
  if (Array.isArray(val)) {
    val.forEach((item, idx) => assertAllFinite(item, `${currentPath}[${idx}]`));
    return;
  }
  if (typeof val === "object" && val !== null) {
    for (const [k, v] of Object.entries(val)) {
      assertAllFinite(v, `${currentPath}.${k}`);
    }
  }
}

describe("Demo Mode zero-network isolation & verified bundle integrity", () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it("never calls fetch or WebSocket during Demo boot, category/arm switching, scrub, and playback", () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const wsSpy = vi.fn();
    vi.stubGlobal("WebSocket", wsSpy);
    vi.useFakeTimers();

    render(<DemoWorkspace />);

    expect(screen.getByText(/VERIFIED OFFLINE REPLAY · ZERO NETWORK/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("tab", { name: "Self-Correction Pivot" }));
    fireEvent.click(screen.getByRole("tab", { name: "Fixed Token Cap" }));
    fireEvent.click(screen.getByRole("tab", { name: "Dual-Mode Watchdog & Tools" }));
    fireEvent.click(screen.getByRole("tab", { name: "RevLim Active" }));

    fireEvent.click(screen.getByRole("button", { name: "Reset replay to start" }));
    fireEvent.click(screen.getByRole("button", { name: "Step forward one event" }));
    fireEvent.click(screen.getByRole("button", { name: "Play replay" }));

    act(() => {
      vi.advanceTimersByTime(3000);
    });

    fireEvent.change(screen.getByLabelText("Replay timeline scrubber"), {
      target: { value: "2" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Jump to end of trace" }));

    expect(fetchSpy).not.toHaveBeenCalled();
    expect(wsSpy).not.toHaveBeenCalled();

    vi.unstubAllGlobals();
  });

  it("verifiedDemoBundle.json covers all 4 behavioral categories across 3 arms with valid schemas and zero secrets/paths", () => {
    const bundle = demoBundleRaw as unknown as VerifiedDemoBundle;
    expect(bundle.verification.verified).toBe(true);
    expect(bundle.verification.items_checked).toBe(45);
    expect(bundle.summary.item_count).toBe(15);
    expect(bundle.summary.arms_executed).toEqual([
      "observe_baseline",
      "revlim_active",
      "fixed_token_cap",
    ]);

    const categories = new Set(bundle.scenarios.map((s) => s.category));
    expect(categories).toEqual(
      new Set([
        "oscillation_loop",
        "pivot_self_correction",
        "clean_reasoning",
        "watchdog_or_tool",
      ]),
    );

    assertAllFinite(bundle);

    const ajv = new Ajv2020({ allErrors: true });
    const validateEnvelope = ajv.compile(telemetrySchema);
    const validateStep = ajv.compile(stepSubschema);

    for (const scenario of bundle.scenarios) {
      for (const armName of ["observe_baseline", "revlim_active", "fixed_token_cap"] as const) {
        const arm = scenario.arms[armName];
        expect(arm.events.length).toBeGreaterThan(0);
        for (const env of arm.events) {
          expect(validateEnvelope(env)).toBe(true);
          if (
            env.event_type === "step_evaluated" ||
            env.event_type === "pivot_protected" ||
            env.event_type === "exit_triggered" ||
            env.event_type === "fail_open"
          ) {
            expect(validateStep(env.payload)).toBe(true);
          }
        }
      }
    }

    const rawText = JSON.stringify(bundle);
    expect(rawText).not.toMatch(/sk-or-v1-/);
    expect(rawText).not.toMatch(/\bsk-[A-Za-z0-9]{16,}/);
    expect(rawText).not.toMatch(/\b[A-Za-z]:\\\\/);
    expect(rawText).not.toMatch(/\/(?:Users|home)\//);
  });
});
