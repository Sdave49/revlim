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

  const statusAnnouncement = replay.isPlaying
    ? `Playing at ${replay.speed}x (${replay.cursor} of ${replay.maxCursor})`
    : replay.cursor === replay.maxCursor
      ? `Replay complete (${replay.maxCursor} events)`
      : `Paused at event ${replay.cursor} of ${replay.maxCursor}`;

  return (
    <section className="glass-panel replay-bar" aria-label="Verified Demo Replay Controls">
      <div className="replay-top-row">
        <div className="pill-tabs" role="tablist" aria-label="Behavioral proof categories">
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

        <div className="pill-tabs" role="tablist" aria-label="Benchmark arm selector">
          {ARM_TABS.map((arm) => (
            <button
              key={arm.id}
              type="button"
              role="tab"
              aria-selected={selectedArm === arm.id}
              className={`pill-tab ${selectedArm === arm.id ? "pill-tab-amber" : ""}`}
              onClick={() => onSelectArm(arm.id)}
            >
              {arm.label}
            </button>
          ))}
        </div>
      </div>

      <div className="replay-middle-row">
        <label className="scenario-select-wrap">
          <span className="eyebrow">Scenario Trace</span>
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

        <div className="transport-cluster">
          <div className="transport-buttons">
            <button
              type="button"
              className="btn btn-secondary"
              aria-label="Reset replay to start"
              onClick={replay.reset}
            >
              Reset
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              aria-label="Step backward one event"
              disabled={replay.cursor <= 0}
              onClick={replay.stepBack}
            >
              Step -1
            </button>
            <button
              type="button"
              className="btn btn-primary"
              aria-label={replay.isPlaying ? "Pause replay" : "Play replay"}
              onClick={replay.togglePlay}
            >
              {replay.isPlaying ? "Pause" : "Play"}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              aria-label="Step forward one event"
              disabled={replay.cursor >= replay.maxCursor}
              onClick={replay.stepForward}
            >
              Step +1
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              aria-label="Jump to end of trace"
              onClick={replay.jumpToEnd}
            >
              End
            </button>
          </div>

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
        </div>
      </div>

      <div className="scrubber-row">
        <input
          type="range"
          min={0}
          max={replay.maxCursor}
          step={1}
          value={replay.cursor}
          aria-label="Replay timeline scrubber"
          className="timeline-scrubber"
          onChange={(e) => replay.scrubTo(Number(e.target.value))}
        />
        <span className="mono-tabular scrubber-counter" aria-live="polite">
          {replay.cursor}/{replay.maxCursor} · {statusAnnouncement}
        </span>
      </div>
    </section>
  );
}
