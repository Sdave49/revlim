import {
  buildSafeSvgPath,
  clampNumber,
  formatMs,
  isFiniteNumber,
  linearScale,
  safeViewBoxDim,
} from "../lib/math";
import type { StepDecision, StepMetrics } from "../types/telemetry";

interface TrajectoryCanvasProps {
  steps: readonly StepMetrics[];
  selectedStepIndex: number | null;
  onSelectStep: (stepIndex: number) => void;
  requestId: string | null;
}

const DECISION_COLOR: Record<StepDecision, string> = {
  CONTINUE: "#38BDF8",
  STRIKE_RECORDED: "#F59E0B",
  PIVOT_PROTECTED: "#A855F7",
  CONVERGED_EXIT: "#FB923C",
  LOOP_BREAKER_EXIT: "#FB923C",
  FAIL_OPEN: "#EF4444",
};

const PCA_W = safeViewBoxDim(420, 420);
const PCA_H = safeViewBoxDim(300, 300);
const PCA_PAD = 34;

const DYN_W = safeViewBoxDim(640, 640);
const DYN_H = safeViewBoxDim(390, 390);
const DYN_LEFT = 44;
const DYN_RIGHT = 98;
const DYN_PLOT_RIGHT = DYN_W - DYN_RIGHT;
const DYN_TOP = 20;
const DYN_METRIC_BOTTOM = 214;
const DYN_LAT_TOP = 264;
const DYN_LAT_BOTTOM = 354;

const PCA_LABEL_DIRECTIONS: ReadonlyArray<{ dx: number; dy: number }> = [
  { dx: 0.72, dy: -0.69 },
  { dx: 0.72, dy: 0.69 },
  { dx: -0.72, dy: -0.69 },
  { dx: -0.72, dy: 0.69 },
  { dx: 0, dy: -1 },
  { dx: 0, dy: 1 },
  { dx: 1, dy: 0 },
  { dx: -1, dy: 0 },
];

interface PcaLabelBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

interface PcaLabelPlacement {
  stepIndex: number;
  lx: number;
  ly: number;
  anchor: "start" | "middle" | "end";
  leader: { x1: number; y1: number; x2: number; y2: number } | null;
}

function finiteOr(value: number, fallback: number): number {
  return Number.isFinite(value) ? value : fallback;
}

function safeUnit(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return clampNumber(value, 0, 1);
}

function safeEvalMs(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return clampNumber(value, 0, 25);
}

export function TrajectoryCanvas({
  steps,
  selectedStepIndex,
  onSelectStep,
  requestId,
}: TrajectoryCanvasProps) {
  const effectiveSelected =
    selectedStepIndex !== null && steps.some((s) => s.step_index === selectedStepIndex)
      ? selectedStepIndex
      : steps.length > 0
        ? steps[steps.length - 1].step_index
        : null;

  const activeStep =
    effectiveSelected !== null
      ? steps.find((s) => s.step_index === effectiveSelected) ?? null
      : null;

  const pcaPoints = steps
    .map((s) => {
      if (
        !s.pca_2d ||
        !isFiniteNumber(s.pca_2d[0]) ||
        !isFiniteNumber(s.pca_2d[1])
      ) {
        return null;
      }
      return { step: s, x: s.pca_2d[0], y: s.pca_2d[1] };
    })
    .filter((item): item is { step: StepMetrics; x: number; y: number } => item !== null);

  const pcaOmittedCount = steps.length - pcaPoints.length;

  let pcaMinX = -1;
  let pcaMaxX = 1;
  let pcaMinY = -1;
  let pcaMaxY = 1;
  if (pcaPoints.length > 0) {
    const xs = pcaPoints.map((p) => p.x);
    const ys = pcaPoints.map((p) => p.y);
    const rawMinX = Math.min(...xs);
    const rawMaxX = Math.max(...xs);
    const rawMinY = Math.min(...ys);
    const rawMaxY = Math.max(...ys);
    const padX = Math.max(0.18, (rawMaxX - rawMinX) * 0.16);
    const padY = Math.max(0.18, (rawMaxY - rawMinY) * 0.16);
    pcaMinX = finiteOr(rawMinX - padX, -1);
    pcaMaxX = finiteOr(rawMaxX + padX, 1);
    pcaMinY = finiteOr(rawMinY - padY, -1);
    pcaMaxY = finiteOr(rawMaxY + padY, 1);
  }
  if (pcaMaxX <= pcaMinX) {
    pcaMinX = -1;
    pcaMaxX = 1;
  }
  if (pcaMaxY <= pcaMinY) {
    pcaMinY = -1;
    pcaMaxY = 1;
  }

  const projectPcaX = (val: number): number => {
    const mapped = linearScale(
      finiteOr(val, 0),
      pcaMinX,
      pcaMaxX,
      PCA_PAD,
      PCA_W - PCA_PAD,
    );
    return finiteOr(mapped, PCA_W / 2);
  };
  const projectPcaY = (val: number): number => {
    const mapped = linearScale(
      finiteOr(val, 0),
      pcaMinY,
      pcaMaxY,
      PCA_H - PCA_PAD,
      PCA_PAD,
    );
    return finiteOr(mapped, PCA_H / 2);
  };

  const pcaSvgCoords = pcaPoints.map((p) => ({
    ...p,
    sx: projectPcaX(p.x),
    sy: projectPcaY(p.y),
  }));
  const pcaPathD = buildSafeSvgPath(pcaSvgCoords.map((p) => [p.sx, p.sy] as const));

  const zeroX = projectPcaX(0);
  const zeroY = projectPcaY(0);

  const pcaCenterX = PCA_W / 2;
  const pcaCenterY = PCA_H / 2;
  const pcaPlotW = PCA_W - PCA_PAD * 2;
  const pcaPlotH = PCA_H - PCA_PAD * 2;
  const pcaRefRadius = Math.max(24, Math.min(pcaPlotW, pcaPlotH) * 0.42);
  const bracket = 10;

  const pcaLabelPlacements = new Map<number, PcaLabelPlacement>();
  const placedLabelBoxes: PcaLabelBox[] = [];
  const pcaPointBoxes: PcaLabelBox[] = pcaSvgCoords.map((p) => ({
    x0: p.sx - 8,
    y0: p.sy - 8,
    x1: p.sx + 8,
    y1: p.sy + 8,
  }));

  pcaSvgCoords.forEach((pt, idx) => {
    const labelText = `S${pt.step.step_index}`;
    const sx = finiteOr(pt.sx, pcaCenterX);
    const sy = finiteOr(pt.sy, pcaCenterY);
    const hasCloseNeighbor = pcaSvgCoords.some((other, j) => {
      if (j === idx) return false;
      const dx = finiteOr(other.sx, sx) - sx;
      const dy = finiteOr(other.sy, sy) - sy;
      const dist = Math.hypot(dx, dy);
      return Number.isFinite(dist) && dist < 20;
    });
    const radius = hasCloseNeighbor ? 17 : 13;
    const labelWidth = labelText.length * 6.4 + 4;

    let bestDir = PCA_LABEL_DIRECTIONS[0];
    let bestScore = Number.POSITIVE_INFINITY;
    let bestLx = sx + radius;
    let bestLy = sy - radius + 3;
    let bestAnchor: "start" | "middle" | "end" = "start";
    let bestBox: PcaLabelBox = { x0: 0, y0: 0, x1: 0, y1: 0 };

    for (const dir of PCA_LABEL_DIRECTIONS) {
      const rawLx = sx + dir.dx * radius;
      const rawLy = sy + dir.dy * radius + 3;
      if (!Number.isFinite(rawLx) || !Number.isFinite(rawLy)) continue;
      const anchor: "start" | "middle" | "end" =
        dir.dx > 0.25 ? "start" : dir.dx < -0.25 ? "end" : "middle";
      const x0 =
        anchor === "start"
          ? rawLx - 1
          : anchor === "end"
            ? rawLx - labelWidth + 1
            : rawLx - labelWidth / 2;
      const x1 = x0 + labelWidth;
      const y0 = rawLy - 10;
      const y1 = rawLy + 3;

      let score = 0;
      if (x0 < 4) score += (4 - x0) * 8;
      if (x1 > PCA_W - 4) score += (x1 - (PCA_W - 4)) * 8;
      if (y0 < 4) score += (4 - y0) * 8;
      if (y1 > PCA_H - 4) score += (y1 - (PCA_H - 4)) * 8;

      for (const placed of placedLabelBoxes) {
        const ox = Math.max(0, Math.min(x1, placed.x1) - Math.max(x0, placed.x0));
        const oy = Math.max(0, Math.min(y1, placed.y1) - Math.max(y0, placed.y0));
        score += ox * oy * 12;
      }
      for (const pb of pcaPointBoxes) {
        const ox = Math.max(0, Math.min(x1, pb.x1) - Math.max(x0, pb.x0));
        const oy = Math.max(0, Math.min(y1, pb.y1) - Math.max(y0, pb.y0));
        if (ox > 0 && oy > 0) score += 900;
      }

      if (score < bestScore) {
        bestScore = score;
        bestDir = dir;
        bestLx = rawLx;
        bestLy = rawLy;
        bestAnchor = anchor;
        bestBox = { x0: x0 - 2, y0: y0 - 2, x1: x1 + 2, y1: y1 + 2 };
      }
    }

    placedLabelBoxes.push(bestBox);

    let leader: PcaLabelPlacement["leader"] = null;
    if (hasCloseNeighbor) {
      const x1 = sx + bestDir.dx * 7;
      const y1 = sy + bestDir.dy * 7;
      const x2 = bestLx - bestDir.dx * 2.5;
      const y2 = bestLy - 3 - bestDir.dy * 2.5;
      if (
        Number.isFinite(x1) &&
        Number.isFinite(y1) &&
        Number.isFinite(x2) &&
        Number.isFinite(y2)
      ) {
        leader = { x1, y1, x2, y2 };
      }
    }

    pcaLabelPlacements.set(pt.step.step_index, {
      stepIndex: pt.step.step_index,
      lx: finiteOr(bestLx, sx + 8),
      ly: finiteOr(bestLy, sy - 7),
      anchor: bestAnchor,
      leader,
    });
  });

  const stepIndices = steps.map((s) => s.step_index);
  const minStepIdx = stepIndices.length > 0 ? Math.min(...stepIndices) : 0;
  const maxStepIdx = stepIndices.length > 0 ? Math.max(...stepIndices) : 1;
  const stepSpan = maxStepIdx - minStepIdx;

  const projectStepX = (stepIndex: number): number => {
    const idx = finiteOr(stepIndex, minStepIdx);
    if (!Number.isFinite(stepSpan) || stepSpan <= 0) {
      return (DYN_LEFT + DYN_PLOT_RIGHT) / 2;
    }
    const mapped = linearScale(idx, minStepIdx, maxStepIdx, DYN_LEFT, DYN_PLOT_RIGHT);
    return finiteOr(mapped, DYN_LEFT);
  };

  const projectUnitY = (val: number): number => {
    const mapped = linearScale(safeUnit(val), 0, 1, DYN_METRIC_BOTTOM, DYN_TOP);
    return finiteOr(mapped, DYN_METRIC_BOTTOM);
  };

  const phiCoords = steps.map(
    (s) => [projectStepX(s.step_index), projectUnitY(s.phi_max)] as const,
  );
  const jaccardCoords = steps.map(
    (s) => [projectStepX(s.step_index), projectUnitY(s.jaccard_max)] as const,
  );
  const qCoords = steps.map(
    (s) => [projectStepX(s.step_index), projectUnitY(s.q_ratio)] as const,
  );
  const noveltyCoords = steps.map(
    (s) => [projectStepX(s.step_index), projectUnitY(s.identifier_novelty_ratio)] as const,
  );

  const phiPathD = buildSafeSvgPath(phiCoords);
  const jaccardPathD = buildSafeSvgPath(jaccardCoords);
  const qPathD = buildSafeSvgPath(qCoords);
  const noveltyPathD = buildSafeSvgPath(noveltyCoords);

  const pivotThresholdY = projectUnitY(0.35);
  const softBudgetY = finiteOr(
    linearScale(15, 0, 25, DYN_LAT_BOTTOM, DYN_LAT_TOP),
    DYN_LAT_BOTTOM,
  );
  const thresholdPillW = 86;
  const thresholdPillH = 18;
  const thresholdPillX = DYN_W - 90;
  const thresholdPillCenterX = thresholdPillX + thresholdPillW / 2;

  const selectedStepSx =
    effectiveSelected !== null ? projectStepX(effectiveSelected) : null;

  return (
    <section className="canvas-grid" aria-label="Reasoning Trajectory and Dynamics">
      <article className="glass-panel canvas-panel">
        <div className="panel-head">
          <div>
            <h2>2D PCA Trajectory</h2>
            <p className="panel-subtitle">
              Maps each thought in 2D space &mdash; loops pull back onto prior points.
            </p>
          </div>
          <span className="badge badge-neutral mono-tabular">
            {pcaPoints.length}/{steps.length} pts
          </span>
        </div>

        {steps.length === 0 ? (
          <div className="empty-visual">
            <p className="muted-copy">
              {requestId
                ? "Waiting for first completed reasoning segment (~200 chars)."
                : "Select or stream a request to inspect trajectory coordinates."}
            </p>
          </div>
        ) : pcaPoints.length === 0 ? (
          <div className="empty-visual" role="status">
            <span className="badge badge-danger">PCA_2D OMITTED</span>
            <p className="muted-copy">
              All {steps.length} step(s) omitted <code className="mono-inline">pca_2d</code>{" "}
              (soft-degraded &gt;15 ms or FAIL_OPEN fallback active). Phase-space metrics remain active.
            </p>
          </div>
        ) : (
          <div className="svg-wrap">
            {pcaOmittedCount > 0 && (
              <p className="canvas-note mono-tabular">
                {pcaOmittedCount} step(s) omitted pca_2d (soft-degraded / fail-open).
              </p>
            )}
            <svg
              viewBox={`0 0 ${PCA_W} ${PCA_H}`}
              className="viz-svg"
              role="img"
              aria-label="Unit-sphere 2D PCA reasoning trajectory"
            >
              <g aria-hidden="true">
                <line
                  x1={PCA_PAD}
                  y1={pcaCenterY}
                  x2={PCA_W - PCA_PAD}
                  y2={pcaCenterY}
                  className="svg-ref-crosshair"
                />
                <line
                  x1={pcaCenterX}
                  y1={PCA_PAD}
                  x2={pcaCenterX}
                  y2={PCA_H - PCA_PAD}
                  className="svg-ref-crosshair"
                />
                <circle
                  cx={pcaCenterX}
                  cy={pcaCenterY}
                  r={pcaRefRadius}
                  className="svg-ref-circle"
                />
                <circle
                  cx={pcaCenterX}
                  cy={pcaCenterY}
                  r={pcaRefRadius * 0.5}
                  className="svg-ref-circle svg-ref-circle-inner"
                />
                <path
                  d={`M ${PCA_PAD} ${PCA_PAD + bracket} V ${PCA_PAD} H ${PCA_PAD + bracket} M ${
                    PCA_W - PCA_PAD - bracket
                  } ${PCA_PAD} H ${PCA_W - PCA_PAD} V ${PCA_PAD + bracket} M ${PCA_PAD} ${
                    PCA_H - PCA_PAD - bracket
                  } V ${PCA_H - PCA_PAD} H ${PCA_PAD + bracket} M ${
                    PCA_W - PCA_PAD - bracket
                  } ${PCA_H - PCA_PAD} H ${PCA_W - PCA_PAD} V ${PCA_H - PCA_PAD - bracket}`}
                  className="svg-ref-bracket"
                />
                {[0.25, 0.5, 0.75].map((frac) => {
                  const gridX = finiteOr(
                    linearScale(frac, 0, 1, PCA_PAD, PCA_W - PCA_PAD),
                    pcaCenterX,
                  );
                  const gridY = finiteOr(
                    linearScale(frac, 0, 1, PCA_H - PCA_PAD, PCA_PAD),
                    pcaCenterY,
                  );
                  return (
                    <g key={frac}>
                      <line
                        x1={gridX}
                        y1={PCA_PAD}
                        x2={gridX}
                        y2={PCA_H - PCA_PAD}
                        className="svg-grid-line"
                      />
                      <line
                        x1={PCA_PAD}
                        y1={gridY}
                        x2={PCA_W - PCA_PAD}
                        y2={gridY}
                        className="svg-grid-line"
                      />
                    </g>
                  );
                })}
              </g>

              <line
                x1={PCA_PAD}
                y1={zeroY}
                x2={PCA_W - PCA_PAD}
                y2={zeroY}
                className="svg-grid-axis"
              />
              <line
                x1={zeroX}
                y1={PCA_PAD}
                x2={zeroX}
                y2={PCA_H - PCA_PAD}
                className="svg-grid-axis"
              />

              {pcaPathD && (
                <path
                  d={pcaPathD}
                  className="svg-series-line svg-series-trajectory"
                  fill="none"
                  stroke="rgba(168, 85, 247, 0.72)"
                  strokeWidth={2}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              )}

              {pcaSvgCoords.map((pt, idx) => {
                const isSelected = pt.step.step_index === effectiveSelected;
                const color = DECISION_COLOR[pt.step.decision];
                const isPivot = pt.step.decision === "PIVOT_PROTECTED";
                const isExit =
                  pt.step.decision === "CONVERGED_EXIT" ||
                  pt.step.decision === "LOOP_BREAKER_EXIT";
                const placement = pcaLabelPlacements.get(pt.step.step_index);
                const sx = finiteOr(pt.sx, pcaCenterX);
                const sy = finiteOr(pt.sy, pcaCenterY);
                const labelX = placement ? placement.lx : sx + 8;
                const labelY = placement ? placement.ly : sy - 7;
                const labelAnchor = placement ? placement.anchor : "start";

                return (
                  <g
                    key={pt.step.step_index}
                    className="svg-node-group"
                    onClick={() => onSelectStep(pt.step.step_index)}
                  >
                    {(isSelected || isPivot || isExit) && (
                      <circle
                        cx={sx}
                        cy={sy}
                        r={isSelected ? 12 : 10}
                        fill="none"
                        stroke={color}
                        strokeWidth={isSelected ? 2 : 1.4}
                        strokeOpacity={0.85}
                      />
                    )}
                    <circle
                      cx={sx}
                      cy={sy}
                      r={idx === 0 ? 6 : 5.5}
                      fill={color}
                      stroke="#06080C"
                      strokeWidth={1.5}
                    />
                    {placement?.leader && (
                      <line
                        x1={placement.leader.x1}
                        y1={placement.leader.y1}
                        x2={placement.leader.x2}
                        y2={placement.leader.y2}
                        className="svg-leader-line"
                      />
                    )}
                    <text
                      x={labelX}
                      y={labelY}
                      textAnchor={labelAnchor}
                      className="svg-node-label"
                    >
                      S{pt.step.step_index}
                    </text>
                  </g>
                );
              })}
            </svg>
            <div className="legend-row">
              <span>
                <i className="dot" style={{ background: "#38BDF8" }} /> Continue
              </span>
              <span>
                <i className="dot" style={{ background: "#F59E0B" }} /> Strike
              </span>
              <span>
                <i className="dot" style={{ background: "#A855F7" }} /> Pivot Protected
              </span>
              <span>
                <i className="dot" style={{ background: "#FB923C" }} /> Exit
              </span>
              <span>
                <i className="dot" style={{ background: "#EF4444" }} /> Fail-Open
              </span>
            </div>
          </div>
        )}
      </article>

      <article className="glass-panel canvas-panel">
        <div className="panel-head">
          <div>
            <h2>Reasoning Dynamics Timeline</h2>
            <p className="panel-subtitle">
              Tracks repetition rising vs. progress stalling &mdash; under 1 ms per step.
            </p>
          </div>
          <span className="badge badge-neutral mono-tabular">
            {steps.length} steps
          </span>
        </div>

        {steps.length === 0 ? (
          <div className="empty-visual">
            <p className="muted-copy">
              Phase-space traces (<code className="mono-inline">phi_max</code>,{" "}
              <code className="mono-inline">q_ratio</code>,{" "}
              <code className="mono-inline">jaccard_max</code>,{" "}
              <code className="mono-inline">identifier_novelty_ratio</code>,{" "}
              <code className="mono-inline">eval_ms</code>) populate as steps evaluate.
            </p>
          </div>
        ) : (
          <div className="svg-wrap">
            <svg
              viewBox={`0 0 ${DYN_W} ${DYN_H}`}
              className="viz-svg"
              role="img"
              aria-label="Reasoning dynamics phase-space and CPU evaluation timeline"
            >
              {[0.25, 0.5, 0.75, 1].map((tick) => {
                const y = projectUnitY(tick);
                return (
                  <line
                    key={`grid-${tick}`}
                    x1={DYN_LEFT}
                    y1={y}
                    x2={DYN_PLOT_RIGHT}
                    y2={y}
                    className="svg-grid-line"
                  />
                );
              })}

              {[0, 0.5, 1].map((tick) => {
                const y = projectUnitY(tick);
                return (
                  <g key={tick}>
                    <line
                      x1={DYN_LEFT}
                      y1={y}
                      x2={DYN_PLOT_RIGHT}
                      y2={y}
                      className={tick === 0 ? "svg-grid-axis" : "svg-grid-line"}
                    />
                    <text
                      x={DYN_LEFT - 8}
                      y={y + 3}
                      textAnchor="end"
                      className="svg-axis-label"
                    >
                      {tick.toFixed(1)}
                    </text>
                  </g>
                );
              })}

              {selectedStepSx !== null && (
                <rect
                  x={selectedStepSx - 13}
                  y={DYN_TOP - 2}
                  width={26}
                  height={DYN_METRIC_BOTTOM - DYN_TOP + 4}
                  rx={4}
                  className="svg-step-band"
                />
              )}

              <line
                x1={DYN_LEFT}
                y1={pivotThresholdY}
                x2={DYN_PLOT_RIGHT}
                y2={pivotThresholdY}
                stroke="rgba(168, 85, 247, 0.42)"
                strokeDasharray="4 4"
                strokeWidth={1.2}
              />
              <g className="svg-threshold-badge">
                <rect
                  x={thresholdPillX}
                  y={pivotThresholdY - thresholdPillH / 2}
                  width={thresholdPillW}
                  height={thresholdPillH}
                  rx={9}
                  className="svg-threshold-pill"
                />
                <text
                  x={thresholdPillCenterX}
                  y={pivotThresholdY + 3.2}
                  textAnchor="middle"
                  className="svg-threshold-label"
                >
                  NER pivot 0.35
                </text>
              </g>

              {steps.map((s) => {
                const sx = projectStepX(s.step_index);
                if (s.decision === "CONTINUE") {
                  return null;
                }
                const color = DECISION_COLOR[s.decision];
                return (
                  <line
                    key={`marker-${s.step_index}`}
                    x1={sx}
                    y1={DYN_TOP}
                    x2={sx}
                    y2={DYN_METRIC_BOTTOM}
                    stroke={color}
                    strokeOpacity={0.42}
                    strokeDasharray={s.decision === "PIVOT_PROTECTED" ? "3 3" : undefined}
                    strokeWidth={1.5}
                  />
                );
              })}

              {phiPathD && (
                <path
                  d={phiPathD}
                  className="svg-series-line"
                  fill="none"
                  stroke="#F59E0B"
                  strokeWidth={2}
                />
              )}
              {jaccardPathD && (
                <path
                  d={jaccardPathD}
                  className="svg-series-line"
                  fill="none"
                  stroke="#38BDF8"
                  strokeWidth={1.6}
                />
              )}
              {qPathD && (
                <path
                  d={qPathD}
                  className="svg-series-line"
                  fill="none"
                  stroke="#10B981"
                  strokeWidth={1.8}
                />
              )}
              {noveltyPathD && (
                <path
                  d={noveltyPathD}
                  className="svg-series-line"
                  fill="none"
                  stroke="#A855F7"
                  strokeWidth={1.8}
                />
              )}

              <g aria-hidden="true">
                <line
                  x1={DYN_LEFT}
                  y1={DYN_LAT_TOP - 28}
                  x2={DYN_PLOT_RIGHT}
                  y2={DYN_LAT_TOP - 28}
                  className="svg-subband-divider"
                />
                <text
                  x={DYN_LEFT + 2}
                  y={DYN_LAT_TOP - 13}
                  className="svg-subband-label"
                >
                  Detector CPU latency
                </text>
                {activeStep && (
                  <text
                    x={DYN_PLOT_RIGHT}
                    y={DYN_LAT_TOP - 13}
                    textAnchor="end"
                    className="svg-subband-readout"
                  >
                    {`S${activeStep.step_index}: ${formatMs(activeStep.eval_ms)}`}
                  </text>
                )}
                <rect
                  x={DYN_LEFT}
                  y={DYN_LAT_TOP - 6}
                  width={DYN_PLOT_RIGHT - DYN_LEFT}
                  height={DYN_LAT_BOTTOM - DYN_LAT_TOP + 12}
                  rx={6}
                  className="svg-subband-bg"
                />
              </g>

              <line
                x1={DYN_LEFT}
                y1={DYN_LAT_TOP}
                x2={DYN_PLOT_RIGHT}
                y2={DYN_LAT_TOP}
                className="svg-budget-line"
              />
              <line
                x1={DYN_LEFT}
                y1={softBudgetY}
                x2={DYN_PLOT_RIGHT}
                y2={softBudgetY}
                stroke="rgba(239, 68, 68, 0.5)"
                strokeDasharray="3 3"
                strokeWidth={1}
              />
              <line
                x1={DYN_LEFT}
                y1={DYN_LAT_BOTTOM}
                x2={DYN_PLOT_RIGHT}
                y2={DYN_LAT_BOTTOM}
                className="svg-grid-axis"
              />
              <text
                x={DYN_LEFT - 8}
                y={DYN_LAT_TOP + 3}
                textAnchor="end"
                className="svg-axis-label"
              >
                25ms
              </text>
              <text
                x={DYN_LEFT - 8}
                y={softBudgetY + 3}
                textAnchor="end"
                className="svg-axis-label"
              >
                15ms
              </text>
              <text
                x={DYN_LEFT - 8}
                y={DYN_LAT_BOTTOM + 3}
                textAnchor="end"
                className="svg-axis-label"
              >
                0ms
              </text>

              {steps.map((s) => {
                const sx = projectStepX(s.step_index);
                const evalMs = finiteOr(s.eval_ms, 0);
                const scaledTop = finiteOr(
                  linearScale(
                    safeEvalMs(evalMs),
                    0,
                    25,
                    DYN_LAT_BOTTOM,
                    DYN_LAT_TOP,
                  ),
                  DYN_LAT_BOTTOM,
                );
                const rawBarH = finiteOr(DYN_LAT_BOTTOM - scaledTop, 0);
                const barH = evalMs > 0 ? Math.max(6, rawBarH) : 0;
                const barTop = finiteOr(DYN_LAT_BOTTOM - barH, DYN_LAT_BOTTOM);
                const isSelected = s.step_index === effectiveSelected;
                const dotColor = DECISION_COLOR[s.decision];
                const phiY = projectUnitY(s.phi_max);
                const phiVal = finiteOr(s.phi_max, 0);
                const qVal = finiteOr(s.q_ratio, 0);
                const noveltyVal = finiteOr(s.identifier_novelty_ratio, 0);

                return (
                  <g
                    key={`step-${s.step_index}`}
                    className="svg-node-group"
                    onClick={() => onSelectStep(s.step_index)}
                  >
                    <rect
                      x={sx - 7}
                      y={barTop}
                      width={14}
                      height={barH}
                      rx={3}
                      fill={
                        evalMs > 15
                          ? "#EF4444"
                          : isSelected
                            ? "#F59E0B"
                            : "rgba(148, 163, 184, 0.58)"
                      }
                    />
                    <circle
                      cx={sx}
                      cy={phiY}
                      r={isSelected ? 5 : 3.5}
                      fill={dotColor}
                      stroke="#06080C"
                      strokeWidth={1.2}
                    />
                    <title>
                      {`Step ${s.step_index} \u00B7 ${s.decision} \u00B7 phi=${phiVal.toFixed(3)} \u00B7 q=${qVal.toFixed(3)} \u00B7 id_nov=${noveltyVal.toFixed(3)} \u00B7 ${formatMs(evalMs)}`}
                    </title>
                  </g>
                );
              })}
            </svg>

            <div className="legend-row">
              <span>
                <i className="dot" style={{ background: "#F59E0B" }} /> phi_max (repetition)
              </span>
              <span>
                <i className="dot" style={{ background: "#10B981" }} /> q_ratio (progress)
              </span>
              <span>
                <i className="dot" style={{ background: "#38BDF8" }} /> jaccard_max
              </span>
              <span>
                <i className="dot" style={{ background: "#A855F7" }} /> identifier_novelty_ratio (pivot)
              </span>
            </div>

            <div className="step-rail-bar">
              <div className="step-chip-rail" aria-label="Step selector pills">
                {steps.map((s) => {
                  const isSelected = s.step_index === effectiveSelected;
                  return (
                    <button
                      key={s.step_index}
                      type="button"
                      aria-pressed={isSelected}
                      className={`step-chip mono-tabular ${
                        isSelected ? "step-chip-active" : ""
                      }`}
                      onClick={() => onSelectStep(s.step_index)}
                    >
                      S{s.step_index}
                    </button>
                  );
                })}
              </div>
              <span className="step-rail-hint">Select a step to inspect</span>
            </div>
          </div>
        )}
      </article>
    </section>
  );
}