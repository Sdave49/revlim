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

const CATEGORY_LABELS: Record<string, string> = {
  all: "All Categories",
  oscillation_loop: "Oscillation Loop",
  pivot_self_correction: "Self-Correction Pivot",
  clean_reasoning: "Clean Reasoning",
  watchdog_or_tool: "Watchdog & Tools",
};

const CHART_W = safeViewBoxDim(440, 440);
const CHART_H = safeViewBoxDim(286, 286);
const PAD_L = 54;
const PAD_R = 22;
const PAD_T = 26;
const PAD_B = 66;
const PLOT_RIGHT = CHART_W - PAD_R;
const PLOT_BOTTOM = CHART_H - PAD_B;
const X_TICKS = [0, 10, 20, 30, 40] as const;
const Y_TICKS = [80, 90, 100] as const;

const LABEL_H_OFFSET = 10;
const LABEL_LINE_GAP = 12;
const LABEL_ABOVE_GAP = 8;
const LABEL_BELOW_GAP = 8;

type LabelAnchor = "start" | "end";
type LabelSide = "above" | "below";

interface LabelCandidate {
  side: LabelSide;
  anchor: LabelAnchor;
}

interface LabelBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

const LABEL_PREFERENCES: Record<string, ReadonlyArray<LabelCandidate>> = {
  observe_baseline: [
    { side: "above", anchor: "start" },
    { side: "below", anchor: "start" },
    { side: "above", anchor: "end" },
    { side: "below", anchor: "end" },
  ],
  revlim_active: [
    { side: "below", anchor: "start" },
    { side: "above", anchor: "start" },
    { side: "below", anchor: "end" },
    { side: "above", anchor: "end" },
  ],
  fixed_token_cap: [
    { side: "above", anchor: "end" },
    { side: "below", anchor: "end" },
    { side: "above", anchor: "start" },
    { side: "below", anchor: "start" },
  ],
};

function finiteOr(value: number, fallback: number): number {
  return Number.isFinite(value) ? value : fallback;
}

function pctText(value: number): string {
  return formatPct(Number.isFinite(value) ? value : 0);
}

export function ParetoComparisonPanel({
  summary,
  sourceLabel,
  itemsChecked,
  telemetryEventsChecked,
}: ParetoComparisonPanelProps) {
  const [selectedCategory, setSelectedCategory] = useState<string>("all");
  const [isBreakdownOpen, setIsBreakdownOpen] = useState(false);

  const arms = summary.arms_executed
    .map((armKey) => summary.arms[armKey])
    .filter((arm): arm is NonNullable<typeof arm> => Boolean(arm));

  const points = arms.map((arm) => {
    const savedPct = finiteOr(arm.reasoning_tokens_saved_pct, 0);
    const accPct = finiteOr(arm.accuracy * 100, 0);
    return { arm, savedPct, accPct };
  });

  const savedValues = points.map((p) => p.savedPct);
  const accValues = points.map((p) => p.accPct);
  const rawMinSaved = Math.min(-5, ...(savedValues.length ? savedValues : [0])) - 4;
  const rawMaxSaved = Math.max(40, ...(savedValues.length ? savedValues : [40])) + 6;
  const minSaved = finiteOr(rawMinSaved, -9);
  const maxSaved = finiteOr(rawMaxSaved, 46) > minSaved ? finiteOr(rawMaxSaved, 46) : minSaved + 1;
  const minAcc = finiteOr(
    clampNumber(Math.min(72, ...(accValues.length ? accValues : [80])) - 6, 0, 95),
    66,
  );
  const maxAcc = 104;

  const projectX = (val: number): number => {
    const mapped = linearScale(finiteOr(val, 0), minSaved, maxSaved, PAD_L, PLOT_RIGHT);
    return finiteOr(mapped, PAD_L);
  };
  const projectY = (val: number): number => {
    const mapped = linearScale(finiteOr(val, 0), minAcc, maxAcc, PLOT_BOTTOM, PAD_T);
    return finiteOr(mapped, PLOT_BOTTOM);
  };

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

  const highlightArm = revlimPt?.arm ?? arms[0] ?? null;
  const takeaway = highlightArm
    ? (() => {
        const label = ARM_DISPLAY[highlightArm.arm]?.label ?? highlightArm.arm;
        const acc = pctText(highlightArm.accuracy * 100);
        const falseExit = pctText(highlightArm.false_exit_rate * 100);
        const saved = finiteOr(highlightArm.reasoning_tokens_saved_pct, 0);
        const savedText = pctText(Math.abs(saved));
        const tokenPhrase =
          saved > 0
            ? `cutting reasoning tokens by ${savedText}`
            : saved < 0
              ? `using ${savedText} more reasoning tokens`
              : "holding reasoning tokens flat";
        return `${label} preserves ${acc} accuracy with ${falseExit} false exits while ${tokenPhrase}.`;
      })()
    : "No benchmark arms were executed in this summary.";

  const pointBoxes = points.map(({ savedPct, accPct }) => {
    const cx = projectX(savedPct);
    const cy = projectY(accPct);
    return { cx, cy, x0: cx - 10, y0: cy - 10, x1: cx + 10, y1: cy + 10 };
  });
  const placedLabelBoxes: LabelBox[] = [];
  const labelPlacements = points.map(({ arm, savedPct, accPct }, index) => {
    const { cx, cy } = pointBoxes[index];
    const meta = ARM_DISPLAY[arm.arm] ?? { label: arm.arm, color: "#E2E8F0" };
    const radius = arm.arm === "revlim_active" ? 7 : 6;
    const nameText = meta.label;
    const metaText = `(${accPct.toFixed(0)}% / ${savedPct >= 0 ? "+" : ""}${savedPct.toFixed(1)}%)`;
    const labelWidth = Math.max(nameText.length * 6.5, metaText.length * 6.2);
    const preferences = LABEL_PREFERENCES[arm.arm] ?? LABEL_PREFERENCES.fixed_token_cap;

    let best = preferences[0] ?? { side: "above" as LabelSide, anchor: "start" as LabelAnchor };
    let bestScore = Number.POSITIVE_INFINITY;
    let bestNameX = cx + LABEL_H_OFFSET;
    let bestMetaX = cx + LABEL_H_OFFSET;
    let bestNameY = cy - radius - LABEL_ABOVE_GAP - 2 - LABEL_LINE_GAP;
    let bestMetaY = bestNameY + LABEL_LINE_GAP;
    let bestBox: LabelBox = { x0: 0, y0: 0, x1: 0, y1: 0 };

    for (const cand of preferences) {
      const rawNameX = cand.anchor === "start" ? cx + LABEL_H_OFFSET : cx - LABEL_H_OFFSET;
      const rawNameY =
        cand.side === "above"
          ? cy - radius - LABEL_ABOVE_GAP - 2 - LABEL_LINE_GAP
          : cy + radius + LABEL_BELOW_GAP + 8;
      const rawMetaY = rawNameY + LABEL_LINE_GAP;
      if (
        !Number.isFinite(rawNameX) ||
        !Number.isFinite(rawNameY) ||
        !Number.isFinite(rawMetaY)
      ) {
        continue;
      }

      const x0 =
        cand.anchor === "start"
          ? rawNameX - 1
          : rawNameX - labelWidth - 1;
      const x1 = x0 + labelWidth + 2;
      const y0 = rawNameY - 9;
      const y1 = rawMetaY + 3;
      let score = 0;
      if (x0 < 4) score += (4 - x0) * 6;
      if (x1 > CHART_W - 4) score += (x1 - (CHART_W - 4)) * 6;
      if (y0 < 4) score += (4 - y0) * 6;
      if (y1 > PLOT_BOTTOM - 2) score += (y1 - (PLOT_BOTTOM - 2)) * 6;

      const box: LabelBox = {
        x0: x0 - 2,
        y0: y0 - 2,
        x1: x1 + 2,
        y1: y1 + 2,
      };
      for (const placed of placedLabelBoxes) {
        const ox = Math.max(0, Math.min(box.x1, placed.x1) - Math.max(box.x0, placed.x0));
        const oy = Math.max(0, Math.min(box.y1, placed.y1) - Math.max(box.y0, placed.y0));
        score += ox * oy * 12;
      }
      for (const pb of pointBoxes) {
        const ox = Math.max(0, Math.min(box.x1, pb.x1) - Math.max(box.x0, pb.x0));
        const oy = Math.max(0, Math.min(box.y1, pb.y1) - Math.max(box.y0, pb.y0));
        if (ox > 0 && oy > 0) score += 1200;
      }

      if (score < bestScore) {
        bestScore = score;
        best = cand;
        bestNameX = rawNameX;
        bestMetaX = rawNameX;
        bestNameY = rawNameY;
        bestMetaY = rawMetaY;
        bestBox = box;
      }
    }

    placedLabelBoxes.push(bestBox);

    let leaderPath = "";
    if (
      Number.isFinite(cx) &&
      Number.isFinite(cy) &&
      Number.isFinite(bestNameX) &&
      Number.isFinite(bestNameY) &&
      Number.isFinite(bestMetaY)
    ) {
      const xEdge = best.anchor === "start" ? bestNameX - 3 : bestNameX + 3;
      if (best.side === "above") {
        const startY = cy - radius - 2;
        const elbowY = bestMetaY + 6;
        leaderPath = `M ${cx} ${startY} V ${elbowY} H ${xEdge}`;
      } else {
        const startY = cy + radius + 2;
        const elbowY = bestNameY - 5;
        leaderPath = `M ${cx} ${startY} V ${elbowY} H ${xEdge}`;
      }
    }

    return {
      armKey: arm.arm,
      cx,
      cy,
      radius,
      meta,
      nameText,
      metaText,
      nameX: finiteOr(bestNameX, cx + LABEL_H_OFFSET),
      nameY: finiteOr(bestNameY, cy - 28),
      metaX: finiteOr(bestMetaX, cx + LABEL_H_OFFSET),
      metaY: finiteOr(bestMetaY, cy - 16),
      anchor: best.anchor,
      leaderPath,
    };
  });

  const winnerX = revlimPt ? projectX(revlimPt.savedPct) : null;
  const winnerY = revlimPt ? projectY(revlimPt.accPct) : null;

  return (
    <section className="glass-panel pareto-panel" aria-label="Verified Benchmark Pareto Comparison">
      <div className="panel-head">
        <div>
          <p className="eyebrow">{sourceLabel}</p>
          <h2>Pareto Frontier &amp; 3-Arm Benchmark</h2>
        </div>
        <div className="pareto-badges">
          <span className="badge badge-emerald mono-tabular">
            {summary.item_count} items &times; {arms.length} arms
          </span>
          {typeof itemsChecked === "number" && (
            <span className="badge badge-neutral mono-tabular">
              {itemsChecked} checked &middot; {telemetryEventsChecked ?? summary.telemetry_event_count} events
            </span>
          )}
          {summary.iso_budget_cap_tokens !== null && (
            <span className="badge badge-amber mono-tabular">
              Iso-Budget B={summary.iso_budget_cap_tokens} tok
            </span>
          )}
        </div>
      </div>

      <div className="pareto-top-band">
        <div className="pareto-chart-card">
          <svg
            viewBox={`0 0 ${CHART_W} ${CHART_H}`}
            className="viz-svg"
            role="img"
            aria-label="Pareto chart plotting Accuracy versus Reasoning Tokens Saved"
          >
            <g aria-hidden="true">
              {Y_TICKS.filter((tick) => tick !== 100).map((tick) => (
                <line
                  key={`gy-${tick}`}
                  x1={PAD_L}
                  y1={projectY(tick)}
                  x2={PLOT_RIGHT}
                  y2={projectY(tick)}
                  className="svg-grid-line"
                />
              ))}
              {X_TICKS.filter((tick) => tick !== 0).map((tick) => (
                <line
                  key={`gx-${tick}`}
                  x1={projectX(tick)}
                  y1={PAD_T}
                  x2={projectX(tick)}
                  y2={PLOT_BOTTOM}
                  className="svg-grid-line"
                />
              ))}
            </g>

            <line
              x1={PAD_L}
              y1={fullAccY}
              x2={PLOT_RIGHT}
              y2={fullAccY}
              stroke="rgba(16, 185, 129, 0.34)"
              strokeDasharray="4 4"
            />
            <line
              x1={zeroSavedX}
              y1={PAD_T}
              x2={zeroSavedX}
              y2={PLOT_BOTTOM}
              className="svg-grid-axis"
            />
            <line
              x1={PAD_L}
              y1={PLOT_BOTTOM}
              x2={PLOT_RIGHT}
              y2={PLOT_BOTTOM}
              className="svg-grid-axis"
            />
            <line
              x1={PAD_L}
              y1={PAD_T}
              x2={PAD_L}
              y2={PLOT_BOTTOM}
              className="svg-grid-axis"
            />

            {guidePath && (
              <path
                d={guidePath}
                fill="none"
                stroke="rgba(16, 185, 129, 0.4)"
                strokeDasharray="3 3"
                strokeWidth={1.6}
              />
            )}

            {winnerX !== null && winnerY !== null && (
              <g aria-hidden="true" className="svg-crosshair">
                <line
                  x1={winnerX}
                  y1={winnerY + 9}
                  x2={winnerX}
                  y2={PLOT_BOTTOM}
                />
                <line
                  x1={PAD_L}
                  y1={winnerY}
                  x2={winnerX - 9}
                  y2={winnerY}
                />
              </g>
            )}

            {X_TICKS.map((tick) => (
              <text
                key={`tx-${tick}`}
                x={projectX(tick)}
                y={PLOT_BOTTOM + 18}
                textAnchor="middle"
                className="svg-axis-label"
              >
                {tick === 0 ? "0%" : `+${tick}%`}
              </text>
            ))}
            {Y_TICKS.map((tick) => (
              <text
                key={`ty-${tick}`}
                x={PAD_L - 8}
                y={projectY(tick) + 3}
                textAnchor="end"
                className="svg-axis-label"
              >
                {tick}%
              </text>
            ))}
            <text
              x={PAD_L + (PLOT_RIGHT - PAD_L) / 2}
              y={CHART_H - 14}
              textAnchor="middle"
              className="svg-axis-title"
            >
              Reasoning Tokens Saved (%) &rarr;
            </text>
            <text
              x={14}
              y={(PAD_T + PLOT_BOTTOM) / 2}
              textAnchor="middle"
              transform={`rotate(-90 14 ${(PAD_T + PLOT_BOTTOM) / 2})`}
              className="svg-axis-title"
            >
              Accuracy (%)
            </text>

            {labelPlacements.map(
              ({
                armKey,
                cx,
                cy,
                radius,
                meta,
                nameText,
                metaText,
                nameX,
                nameY,
                metaX,
                metaY,
                anchor,
                leaderPath,
              }) => (
                <g key={armKey}>
                  {leaderPath && (
                    <path d={leaderPath} className="svg-leader-line" fill="none" />
                  )}
                  <circle
                    cx={cx}
                    cy={cy}
                    r={radius}
                    className={
                      armKey === "revlim_active"
                        ? "svg-pareto-dot svg-pareto-dot-winner"
                        : "svg-pareto-dot"
                    }
                    fill={meta.color}
                    stroke="#06080C"
                    strokeWidth={1.8}
                  />
                  <text
                    x={nameX}
                    y={nameY}
                    textAnchor={anchor}
                    className="svg-pareto-label"
                    fill={meta.color}
                  >
                    {nameText}
                  </text>
                  <text
                    x={metaX}
                    y={metaY}
                    textAnchor={anchor}
                    className="svg-pareto-label svg-pareto-label-meta"
                    fill={meta.color}
                  >
                    {metaText}
                  </text>
                </g>
              ),
            )}
          </svg>
        </div>

        <div className="pareto-summary">
          <div className="pareto-summary-wrap">
            <table className="data-table pareto-summary-table mono-tabular">
              <thead>
                <tr>
                  <th>Arm</th>
                  <th>Accuracy</th>
                  <th>Mean Tok</th>
                  <th>Saved</th>
                  <th>False Exit</th>
                </tr>
              </thead>
              <tbody>
                {arms.map((arm) => {
                  const meta = ARM_DISPLAY[arm.arm] ?? { label: arm.arm, color: "#E2E8F0" };
                  const isWinner = arm.arm === "revlim_active";
                  return (
                    <tr key={arm.arm} className={isWinner ? "row-highlight" : ""}>
                      <td>
                        <div className="arm-cell">
                          <i className="dot" style={{ background: meta.color }} />
                          <div className="arm-cell-text">
                            <span>{meta.label}</span>
                            {arm.iso_budget_cap_tokens !== null && (
                              <span className="cell-sub mono-tabular">
                                B={arm.iso_budget_cap_tokens} tok
                              </span>
                            )}
                          </div>
                        </div>
                      </td>
                      <td>
                        <div>{formatPct(arm.accuracy * 100)}</div>
                        <div className="cell-sub">
                          {arm.correct_count}/{arm.total_items}
                        </div>
                      </td>
                      <td>
                        <div>{arm.mean_reasoning_tokens.toFixed(1)}</div>
                        <div className="cell-sub">
                          P99 {arm.detector_eval_ms_p99.toFixed(2)} ms
                        </div>
                      </td>
                      <td
                        className={
                          arm.reasoning_tokens_saved_pct > 0 ? "tone-emerald" : ""
                        }
                      >
                        <div>
                          {arm.reasoning_tokens_saved_pct >= 0 ? "+" : ""}
                          {formatPct(arm.reasoning_tokens_saved_pct)}
                        </div>
                        {typeof arm.net_billed_tokens_saved_pct === "number" &&
                          typeof arm.mean_total_billed_tokens === "number" &&
                          arm.mean_total_billed_tokens > 0 && (
                            <div
                              className={`cell-sub ${
                                arm.net_billed_tokens_saved_pct < -0.01
                                  ? "tone-danger"
                                  : ""
                              }`}
                            >
                              Net billed:{" "}
                              {arm.net_billed_tokens_saved_pct >= 0 ? "+" : ""}
                              {formatPct(arm.net_billed_tokens_saved_pct)}
                            </div>
                          )}
                      </td>
                      <td className={arm.false_exit_rate > 0 ? "tone-danger" : "tone-emerald"}>
                        <div>{formatPct(arm.false_exit_rate * 100)}</div>
                        <div className="cell-sub">
                          {arm.harmful_exit_count} harmful
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="pareto-takeaway">
            <span className="takeaway-dot" aria-hidden="true" />
            <p>{takeaway}</p>
          </div>
        </div>
      </div>

      <div className="pareto-bottom-band">
        <button
          type="button"
          className="breakdown-toggle"
          aria-expanded={isBreakdownOpen}
          aria-controls="pareto-category-breakdown"
          onClick={() => setIsBreakdownOpen((prev) => !prev)}
        >
          <span className="breakdown-toggle-left">
            <svg
              className={`breakdown-chevron ${
                isBreakdownOpen ? "breakdown-chevron-open" : ""
              }`}
              viewBox="0 0 12 12"
              width="12"
              height="12"
              aria-hidden="true"
              focusable="false"
            >
              <path
                d="M4 2.5 8 6l-4 3.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <span>Per-Category Breakdown</span>
            <span className="muted-copy">
              4 behavioral categories &times; {arms.length} arms
            </span>
          </span>
          <span className="inspector-chip">
            {isBreakdownOpen ? "Hide table" : "View breakdown"}
          </span>
        </button>

        {isBreakdownOpen && (
          <div id="pareto-category-breakdown" className="breakdown-body">
            <div className="category-bar">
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
                    {CATEGORY_LABELS[cat] ?? cat}
                  </button>
                ))}
              </div>
            </div>

            <div className="pareto-table-wrap">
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
                    <tr
                      key={`${armName}-${cat.category}`}
                      className={armName === "revlim_active" ? "row-arm-revlim" : ""}
                    >
                      <td>{ARM_DISPLAY[armName]?.label ?? armName}</td>
                      <td>{CATEGORY_LABELS[cat.category] ?? cat.category}</td>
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
        )}
      </div>
    </section>
  );
}