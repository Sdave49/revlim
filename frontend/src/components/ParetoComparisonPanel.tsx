import { useState } from "react";
import {
  buildSafeSvgPath,
  clampNumber,
  formatPct,
  linearScale,
  safeViewBoxDim,
} from "../lib/math";
import type { BenchmarkSummary } from "../types/telemetry";

interface ParetoComparisonPanelProps {
  summary: BenchmarkSummary;
  sourceLabel: string;
  itemsChecked?: number;
  telemetryEventsChecked?: number;
}

const ARM_DISPLAY: Record<string, { label: string; color: string }> = {
  observe_baseline: { label: "Observe Baseline", color: "#38BDF8" },
  revlim_active: { label: "RevLim Active", color: "#10B981" },
  fixed_token_cap: { label: "Fixed Token Cap", color: "#F59E0B" },
};

const CATEGORY_ORDER = [
  "all",
  "oscillation_loop",
  "pivot_self_correction",
  "clean_reasoning",
  "watchdog_or_tool",
] as const;

const CHART_W = safeViewBoxDim(440, 440);
const CHART_H = safeViewBoxDim(240, 240);
const PAD_L = 48;
const PAD_R = 24;
const PAD_T = 22;
const PAD_B = 34;

export function ParetoComparisonPanel({
  summary,
  sourceLabel,
  itemsChecked,
  telemetryEventsChecked,
}: ParetoComparisonPanelProps) {
  const [selectedCategory, setSelectedCategory] = useState<string>("all");

  const arms = summary.arms_executed
    .map((armKey) => summary.arms[armKey])
    .filter((arm): arm is NonNullable<typeof arm> => Boolean(arm));

  const points = arms.map((arm) => {
    const savedPct = arm.reasoning_tokens_saved_pct;
    const accPct = arm.accuracy * 100;
    return { arm, savedPct, accPct };
  });

  const savedValues = points.map((p) => p.savedPct);
  const accValues = points.map((p) => p.accPct);
  const minSaved = Math.min(-5, ...(savedValues.length ? savedValues : [0])) - 4;
  const maxSaved = Math.max(40, ...(savedValues.length ? savedValues : [40])) + 6;
  const minAcc = clampNumber(
    Math.min(72, ...(accValues.length ? accValues : [80])) - 6,
    0,
    95,
  );
  const maxAcc = 104;

  const projectX = (val: number) =>
    linearScale(val, minSaved, maxSaved, PAD_L, CHART_W - PAD_R);
  const projectY = (val: number) =>
    linearScale(val, minAcc, maxAcc, CHART_H - PAD_B, PAD_T);

  const zeroSavedX = projectX(0);
  const fullAccY = projectY(100);

  const revlimPt = points.find((p) => p.arm.arm === "revlim_active");
  const observePt = points.find((p) => p.arm.arm === "observe_baseline");
  const guidePath =
    observePt && revlimPt
      ? buildSafeSvgPath([
          [projectX(observePt.savedPct), projectY(observePt.accPct)],
          [projectX(revlimPt.savedPct), projectY(revlimPt.accPct)],
        ])
      : "";

  const categoryRows = arms.flatMap((arm) => {
    if (selectedCategory === "all") {
      return Object.values(arm.categories).map((cat) => ({
        armName: arm.arm,
        cat,
      }));
    }
    const found = arm.categories[selectedCategory];
    return found ? [{ armName: arm.arm, cat: found }] : [];
  });

  return (
    <section className="glass-panel pareto-panel" aria-label="Verified Benchmark Pareto Comparison">
      <div className="panel-head">
        <div>
          <p className="eyebrow">{sourceLabel}</p>
          <h2>Pareto Frontier &amp; 3-Arm Benchmark Comparison</h2>
        </div>
        <div className="pareto-badges mono-tabular">
          <span className="badge badge-emerald">
            Verified {summary.item_count} items × {arms.length} arms
          </span>
          {typeof itemsChecked === "number" && (
            <span className="badge badge-neutral">
              {itemsChecked} checked · {telemetryEventsChecked ?? summary.telemetry_event_count} events
            </span>
          )}
          {summary.iso_budget_cap_tokens !== null && (
            <span className="badge badge-amber">
              Iso-Budget B={summary.iso_budget_cap_tokens} tok
            </span>
          )}
        </div>
      </div>

      <div className="pareto-layout">
        <div className="pareto-chart-card">
          <svg
            viewBox={`0 0 ${CHART_W} ${CHART_H}`}
            className="viz-svg"
            role="img"
            aria-label="Pareto chart plotting Accuracy versus Reasoning Tokens Saved"
          >
            <line
              x1={PAD_L}
              y1={fullAccY}
              x2={CHART_W - PAD_R}
              y2={fullAccY}
              stroke="rgba(16, 185, 129, 0.35)"
              strokeDasharray="4 4"
            />
            <line
              x1={zeroSavedX}
              y1={PAD_T}
              x2={zeroSavedX}
              y2={CHART_H - PAD_B}
              className="svg-grid-axis"
            />
            <line
              x1={PAD_L}
              y1={CHART_H - PAD_B}
              x2={CHART_W - PAD_R}
              y2={CHART_H - PAD_B}
              className="svg-grid-axis"
            />
            <line
              x1={PAD_L}
              y1={PAD_T}
              x2={PAD_L}
              y2={CHART_H - PAD_B}
              className="svg-grid-axis"
            />

            {guidePath && (
              <path
                d={guidePath}
                fill="none"
                stroke="rgba(16, 185, 129, 0.45)"
                strokeDasharray="3 3"
                strokeWidth={1.6}
              />
            )}

            <text x={8} y={fullAccY + 3} className="svg-axis-label">
              100%
            </text>
            <text x={8} y={projectY(80) + 3} className="svg-axis-label">
              80%
            </text>
            <text x={zeroSavedX - 8} y={CHART_H - 12} className="svg-axis-label">
              0%
            </text>
            <text x={projectX(20) - 10} y={CHART_H - 12} className="svg-axis-label">
              +20%
            </text>
            <text x={projectX(35) - 10} y={CHART_H - 12} className="svg-axis-label">
              +35%
            </text>
            <text x={CHART_W / 2 - 64} y={CHART_H - 2} className="svg-axis-title">
              Reasoning Tokens Saved (%) →
            </text>
            <text
              x={12}
              y={CHART_H / 2 + 24}
              transform={`rotate(-90 12 ${CHART_H / 2 + 24})`}
              className="svg-axis-title"
            >
              Accuracy (%)
            </text>

            {points.map(({ arm, savedPct, accPct }) => {
              const cx = projectX(savedPct);
              const cy = projectY(accPct);
              const meta = ARM_DISPLAY[arm.arm] ?? { label: arm.arm, color: "#E2E8F0" };

              // Offset labels per arm so 100% accuracy points never overlap visually.
              let dx = 10;
              let dy = -10;
              let anchor: "start" | "end" = "start";
              if (arm.arm === "observe_baseline") {
                dx = 10;
                dy = 16;
              } else if (arm.arm === "revlim_active") {
                dx = 10;
                dy = -12;
              } else if (arm.arm === "fixed_token_cap") {
                dx = -10;
                dy = -10;
                anchor = "end";
              }

              return (
                <g key={arm.arm}>
                  <circle
                    cx={cx}
                    cy={cy}
                    r={arm.arm === "revlim_active" ? 7 : 6}
                    fill={meta.color}
                    stroke="#07080B"
                    strokeWidth={1.8}
                  />
                  <text
                    x={cx + dx}
                    y={cy + dy}
                    textAnchor={anchor}
                    className="svg-pareto-label"
                    fill={meta.color}
                  >
                    {meta.label} ({accPct.toFixed(0)}% / {savedPct >= 0 ? "+" : ""}
                    {savedPct.toFixed(1)}%)
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        <div className="pareto-table-wrap">
          <table className="data-table mono-tabular">
            <thead>
              <tr>
                <th>Arm</th>
                <th>Accuracy</th>
                <th>Mean R-Tok</th>
                <th>Saved</th>
                <th>Det P99</th>
                <th>False Exit</th>
                <th>Harmful</th>
                <th>Pivots</th>
              </tr>
            </thead>
            <tbody>
              {arms.map((arm) => {
                const meta = ARM_DISPLAY[arm.arm] ?? { label: arm.arm, color: "#E2E8F0" };
                const isWinner = arm.arm === "revlim_active";
                return (
                  <tr key={arm.arm} className={isWinner ? "row-highlight" : ""}>
                    <td>
                      <span className="arm-cell">
                        <i className="dot" style={{ background: meta.color }} />
                        {meta.label}
                        {arm.iso_budget_cap_tokens !== null
                          ? ` (B=${arm.iso_budget_cap_tokens})`
                          : ""}
                      </span>
                    </td>
                    <td>
                      {formatPct(arm.accuracy * 100)} ({arm.correct_count}/{arm.total_items})
                    </td>
                    <td>{arm.mean_reasoning_tokens.toFixed(1)}</td>
                    <td
                      className={
                        arm.reasoning_tokens_saved_pct > 0 ? "tone-emerald" : ""
                      }
                    >
                      {arm.reasoning_tokens_saved_pct >= 0 ? "+" : ""}
                      {formatPct(arm.reasoning_tokens_saved_pct)}
                    </td>
                    <td>{arm.detector_eval_ms_p99.toFixed(2)} ms</td>
                    <td className={arm.false_exit_rate > 0 ? "tone-danger" : "tone-emerald"}>
                      {formatPct(arm.false_exit_rate * 100)}
                    </td>
                    <td className={arm.harmful_exit_count > 0 ? "tone-danger" : "tone-emerald"}>
                      {arm.harmful_exit_count}
                    </td>
                    <td className={arm.pivot_protected_count > 0 ? "tone-purple" : ""}>
                      {arm.pivot_protected_count}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>

          <div className="category-bar">
            <span className="eyebrow">Per-Category Breakdown</span>
            <div className="pill-tabs" role="tablist" aria-label="Benchmark category filter">
              {CATEGORY_ORDER.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  role="tab"
                  aria-selected={selectedCategory === cat}
                  className={`pill-tab ${
                    selectedCategory === cat ? "pill-tab-active" : ""
                  }`}
                  onClick={() => setSelectedCategory(cat)}
                >
                  {cat === "all" ? "All Categories" : cat}
                </button>
              ))}
            </div>
          </div>

          <table className="data-table data-table-compact mono-tabular">
            <thead>
              <tr>
                <th>Arm</th>
                <th>Category</th>
                <th>Accuracy</th>
                <th>Mean R-Tok</th>
                <th>Saved</th>
                <th>False Exit</th>
                <th>Harmful</th>
              </tr>
            </thead>
            <tbody>
              {categoryRows.map(({ armName, cat }) => (
                <tr key={`${armName}-${cat.category}`}>
                  <td>{ARM_DISPLAY[armName]?.label ?? armName}</td>
                  <td>{cat.category}</td>
                  <td className={cat.accuracy < 1 ? "tone-danger" : ""}>
                    {formatPct(cat.accuracy * 100)} ({cat.correct_count}/{cat.total_items})
                  </td>
                  <td>{cat.mean_reasoning_tokens.toFixed(1)}</td>
                  <td>
                    {cat.reasoning_tokens_saved_pct >= 0 ? "+" : ""}
                    {formatPct(cat.reasoning_tokens_saved_pct)}
                  </td>
                  <td className={cat.false_exit_rate > 0 ? "tone-danger" : ""}>
                    {formatPct(cat.false_exit_rate * 100)}
                  </td>
                  <td className={cat.harmful_exit_count > 0 ? "tone-danger" : ""}>
                    {cat.harmful_exit_count}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
