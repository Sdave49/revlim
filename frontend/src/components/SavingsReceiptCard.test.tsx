import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { SavingsReceiptCard } from "./SavingsReceiptCard";
import type { LiveSeatbeltStatus } from "../lib/liveClient";

afterEach(cleanup);

const SAMPLE_STATUS: LiveSeatbeltStatus = {
  mode: "shadow",
  active_sessions: 2,
  spend: {
    hourly_usd: 0.42,
    daily_usd: 1.6,
    session_cap_usd: 1.0,
    hourly_cap_usd: 2.0,
    daily_cap_usd: 2.0,
  },
  receipt_today: {
    requests_total: 18,
    shadow_requests: 18,
    active_requests: 0,
    actual_spend_usd: 1.6,
    saved_usd: 0,
    shadow_would_save_usd: 2.45,
    saved_tokens: 0,
    shadow_would_save_tokens: 32000,
    reasoning_loops_caught: 2,
    agent_doom_loops_caught: 3,
    output_loops_caught: 1,
    noise_chars_trimmed: 48500,
    cache_hits: 14,
    cache_busts: 1,
    failovers: 2,
    budget_blocks: 0,
  },
};

describe("SavingsReceiptCard", () => {
  it("renders shadow receipt metrics and daily spend cap bar", () => {
    render(<SavingsReceiptCard status={SAMPLE_STATUS} />);
    expect(screen.getByText("Shadow")).toBeTruthy();
    expect(screen.getByText("$2.45")).toBeTruthy();
    expect(screen.getByText("$1.60")).toBeTruthy();
    expect(screen.getByText(/48.5K chars/)).toBeTruthy();
    expect(screen.getByText(/\(80%\)/)).toBeTruthy();
  });

  it("renders active mode badge and realized savings", () => {
    render(
      <SavingsReceiptCard
        status={{
          ...SAMPLE_STATUS,
          mode: "active",
          receipt_today: {
            ...SAMPLE_STATUS.receipt_today,
            saved_usd: 3.1,
            shadow_would_save_usd: 0,
          },
        }}
      />,
    );
    expect(screen.getByText("Active")).toBeTruthy();
    expect(screen.getByText("$3.10")).toBeTruthy();
  });
});
