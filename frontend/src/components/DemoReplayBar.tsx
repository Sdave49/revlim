import type { CSSProperties } from "react";
import { REPLAY_SPEEDS, type ReplayController, type ReplaySpeed } from "../state/replayEngine";
import type { ArmName, BenchmarkCategory, DemoScenario } from "../types/telemetry";

interface DemoReplayBarProps {
  scenarios: readonly DemoScenario[];
  selectedCategory: "all" | BenchmarkCategory;
  onSelectCategory: (cat: "all" | BenchmarkCategory) => void;
  selectedItemId: string;
  onSelectItemId: (itemId: string) => void;
  selectedArm: ArmName;
  onSelectArm: (arm: ArmName) => void;
  replay: ReplayController;
}

const CATEGORY_TABS: ReadonlyArray<{ id: "all" | BenchmarkCategory; label: string }> = [
  { id: "all", label: "All Proofs" },
  { id: "oscillation_loop", label: "Oscillation Loop" },
  { id: "pivot_self_correction", label: "Self-Correction Pivot" },
  { id: "clean_reasoning", label: "Clean Reasoning" },
  { id: "watchdog_or_tool", label: "Dual-Mode Watchdog & Tools" },
];

const ARM_TABS: ReadonlyArray<{ id: ArmName; label: string }> = [
  { id: "revlim_active", label: "RevLim Active" },
  { id: "observe_baseline", label: "Observe Baseline" },
  { id: "fixed_token_cap", label: "Fixed Token Cap" },
];

export function DemoReplayBar({
  scenarios,
  selectedCategory,
  onSelectCategory,
  selectedItemId,
  onSelectItemId,
  selectedArm,
  onSelectArm,
  replay,
}: DemoReplayBarProps) {
  const activeScenario =
    scenarios.find((s) => s.item_id === selectedItemId) ?? scenarios[0] ?? null;

  const statusLabel = replay.isPlaying
    ? `Playing ${replay.speed}x`
    : replay.cursor === replay.maxCursor
      ? "Replay complete"
      : "Paused";

  const rawProgress =
    replay.maxCursor > 0 ? (replay.cursor / replay.maxCursor) * 100 : 0;
  const progressPct = Number.isFinite(rawProgress)
    ? Math.min(100, Math.max(0, rawProgress))
    : 0;
  const scrubberStyle = {
    "--scrubber-progress": `${progressPct}%`,
  } as CSSProperties;

  return (
    <section className="glass-panel hero-stage" aria-label="Verified Demo Replay Controls">
      <div className="hero-topbar">
        <div
          className="pill-tabs pill-tabs-category"
          role="tablist"
          aria-label="Behavioral proof categories"
        >
          {CATEGORY_TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={selectedCategory === tab.id}
              className={`pill-tab ${selectedCategory === tab.id ? "pill-tab-active" : ""}`}
              onClick={() => onSelectCategory(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <label className="scenario-select-wrap">
          <span className="sr-only">Scenario Trace</span>
          <select
            aria-label="Select demo scenario"
            className="select-input"
            value={activeScenario ? activeScenario.item_id : ""}
            onChange={(e) => onSelectItemId(e.target.value)}
          >
            {scenarios.map((scenario) => (
              <option key={scenario.item_id} value={scenario.item_id}>
                {scenario.featured ? "★ " : ""}
                {scenario.title} ({scenario.model})
              </option>
            ))}
          </select>
        </label>
      </div>

      {activeScenario && (
        <div className="hero-story">
          <div className="hero-prompt-block">
            <div className="hero-prompt-head">
              <span className="eyebrow">Scenario Prompt &amp; Ground Truth</span>
              <span className="badge badge-neutral mono-tabular">
                Expected: {activeScenario.expected_answer}
              </span>
            </div>
            <p className="prompt-preview hero-prompt">{activeScenario.prompt}</p>
            <p className="muted-copy hero-note">{activeScenario.note}</p>
          </div>

          <div
            className="hero-arm-switcher"
            role="tablist"
            aria-label="Benchmark arm selector"
          >
            {ARM_TABS.map((arm) => {
              const exec = activeScenario.arms[arm.id];
              const isActive = selectedArm === arm.id;
              return (
                <button
                  key={arm.id}
                  type="button"
                  role="tab"
                  aria-label={arm.label}
                  aria-selected={isActive}
                  className={`arm-tab ${isActive ? "arm-tab-active" : ""}`}
                  onClick={() => onSelectArm(arm.id)}
                >
                  <span className="arm-tab-head">
                    <span className="arm-tab-name">{arm.label}</span>
                    <span
                      className={`badge arm-tab-verdict ${
                        exec.correct ? "badge-emerald" : "badge-danger"
                      }`}
                    >
                      {exec.correct ? "PASS" : "FAIL"}
                    </span>
                  </span>
                  <span className="arm-tab-meta mono-tabular">
                    {exec.reasoning_tokens} tok · {exec.steps_evaluated} steps
                  </span>
                  <span className="arm-tab-cap mono-tabular">{exec.capability_mode}</span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      <div className="hero-player">
        <div className="transport-buttons">
          <button
            type="button"
            className="btn btn-ghost"
            aria-label="Reset replay to start"
            onClick={replay.reset}
          >
            Reset
          </button>
          <button
            type="button"
            className="btn btn-ghost"
            aria-label="Step backward one event"
            disabled={replay.cursor <= 0}
            onClick={replay.stepBack}
          >
            Step -1
          </button>
          <button
            type="button"
            className="btn btn-primary btn-play"
            aria-label={replay.isPlaying ? "Pause replay" : "Play replay"}
            onClick={replay.togglePlay}
          >
            <svg
              className="btn-icon"
              viewBox="0 0 12 12"
              width="11"
              height="11"
              aria-hidden="true"
              focusable="false"
            >
              {replay.isPlaying ? (
                <g fill="currentColor">
                  <rect x="2" y="1.5" width="3" height="9" rx="0.8" />
                  <rect x="7" y="1.5" width="3" height="9" rx="0.8" />
                </g>
              ) : (
                <path d="M2.8 1.6 10.4 6l-7.6 4.4z" fill="currentColor" />
              )}
            </svg>
            {replay.isPlaying ? "Pause" : "Play"}
          </button>
          <button
            type="button"
            className="btn btn-ghost"
            aria-label="Step forward one event"
            disabled={replay.cursor >= replay.maxCursor}
            onClick={replay.stepForward}
          >
            Step +1
          </button>
          <button
            type="button"
            className="btn btn-ghost"
            aria-label="Jump to end of trace"
            onClick={replay.jumpToEnd}
          >
            End
          </button>
        </div>

        <div className="scrubber-rail">
          <input
            type="range"
            min={0}
            max={replay.maxCursor}
            step={1}
            value={replay.cursor}
            aria-label="Replay timeline scrubber"
            className="timeline-scrubber"
            style={scrubberStyle}
            onChange={(e) => replay.scrubTo(Number(e.target.value))}
          />
        </div>

        <div className="hero-player-right">
          <div className="speed-group" role="group" aria-label="Replay speed">
            {REPLAY_SPEEDS.map((spd: ReplaySpeed) => (
              <button
                key={spd}
                type="button"
                className={`speed-btn mono-tabular ${
                  replay.speed === spd ? "speed-btn-active" : ""
                }`}
                aria-label={`Set speed ${spd}x`}
                aria-pressed={replay.speed === spd}
                onClick={() => replay.setSpeed(spd)}
              >
                {spd}x
              </button>
            ))}
          </div>
          <span className="mono-tabular scrubber-badge" aria-live="polite" title={statusLabel}>
            {replay.cursor}/{replay.maxCursor}
          </span>
        </div>
      </div>
    </section>
  );
}