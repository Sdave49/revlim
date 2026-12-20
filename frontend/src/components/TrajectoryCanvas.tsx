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
const DYN_H = safeViewBoxDim(300, 300);
const DYN_LEFT = 42;
const DYN_RIGHT = 18;
const DYN_TOP = 18;
const DYN_METRIC_BOTTOM = 200;
const DYN_LAT_TOP = 224;
const DYN_LAT_BOTTOM = 274;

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
    pcaMinX = rawMinX - padX;
    pcaMaxX = rawMaxX + padX;
    pcaMinY = rawMinY - padY;
    pcaMaxY = rawMaxY + padY;
  }

  const pcaSvgCoords = pcaPoints.map((p) => {
    const sx = linearScale(p.x, pcaMinX, pcaMaxX, PCA_PAD, PCA_W - PCA_PAD);
    const sy = linearScale(p.y, pcaMinY, pcaMaxY, PCA_H - PCA_PAD, PCA_PAD);
    return { ...p, sx, sy };
  });
  const pcaPathD = buildSafeSvgPath(pcaSvgCoords.map((p) => [p.sx, p.sy] as const));

  const zeroX = linearScale(0, pcaMinX, pcaMaxX, PCA_PAD, PCA_W - PCA_PAD);
  const zeroY = linearScale(0, pcaMinY, pcaMaxY, PCA_H - PCA_PAD, PCA_PAD);

  const stepIndices = steps.map((s) => s.step_index);
  const minStepIdx = stepIndices.length > 0 ? Math.min(...stepIndices) : 0;
  const maxStepIdx = stepIndices.length > 0 ? Math.max(...stepIndices) : 1;

  const projectStepX = (stepIndex: number): number =>
    linearScale(stepIndex, minStepIdx, maxStepIdx, DYN_LEFT, DYN_W - DYN_RIGHT);

  const projectUnitY = (val: number): number =>
    linearScale(
      clampNumber(val, 0, 1),
      0,
      1,
      DYN_METRIC_BOTTOM,
      DYN_TOP,
    );

  const phiCoords = steps.map((s) => [
    projectStepX(s.step_index),
    projectUnitY(clampNumber(s.phi_max, 0, 1)),
  ] as const);
  const jaccardCoords = steps.map((s) => [
    projectStepX(s.step_index),
    projectUnitY(s.jaccard_max),
  ] as const);
  const qCoords = steps.map((s) => [
    projectStepX(s.step_index),
    projectUnitY(s.q_ratio),
  ] as const);
  const nerCoords = steps.map((s) => [
    projectStepX(s.step_index),
    projectUnitY(s.ner_ratio),
  ] as const);

  const phiPathD = buildSafeSvgPath(phiCoords);
  const jaccardPathD = buildSafeSvgPath(jaccardCoords);
  const qPathD = buildSafeSvgPath(qCoords);
  const nerPathD = buildSafeSvgPath(nerCoords);

  const pivotThresholdY = projectUnitY(0.35);
  const softBudgetY = linearScale(15, 0, 25, DYN_LAT_BOTTOM, DYN_LAT_TOP);

  return (
    <section className="canvas-grid" aria-label="Reasoning Trajectory and Dynamics">
      <article className="glass-panel canvas-panel">
        <div className="panel-head">
          <div>
            <p className="eyebrow">Unit-Sphere Semantic Geometry</p>
            <h2>2D PCA Trajectory</h2>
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
                  fill="none"
                  stroke="rgba(168, 85, 247, 0.55)"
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

                return (
                  <g
                    key={pt.step.step_index}
                    className="svg-node-group"
                    onClick={() => onSelectStep(pt.step.step_index)}
                  >
                    {(isSelected || isPivot || isExit) && (
                      <circle
                        cx={pt.sx}
                        cy={pt.sy}
                        r={isSelected ? 12 : 10}
                        fill="none"
                        stroke={color}
                        strokeWidth={isSelected ? 2 : 1.4}
                        strokeOpacity={0.85}
                      />
                    )}
                    <circle
                      cx={pt.sx}
                      cy={pt.sy}
                      r={idx === 0 ? 6 : 5.5}
                      fill={color}
                      stroke="#07080B"
                      strokeWidth={1.5}
                    />
                    <text
                      x={pt.sx + 8}
                      y={pt.sy - 7}
                      className="svg-node-label"
                    >
                      S{pt.step.step_index}
                    </text>
                  </g>
                );
              })}
            </svg>
            <div className="legend-row mono-tabular">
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
            <p className="eyebrow">Phase-Space &amp; CPU Budget Strip</p>
            <h2>Reasoning Dynamics Timeline</h2>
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
              <code className="mono-inline">ner_ratio</code>,{" "}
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
              {[0, 0.5, 1].map((tick) => {
                const y = projectUnitY(tick);
                return (
                  <g key={tick}>
                    <line
                      x1={DYN_LEFT}
                      y1={y}
                      x2={DYN_W - DYN_RIGHT}
                      y2={y}
                      className="svg-grid-axis"
                    />
                    <text x={6} y={y + 3} className="svg-axis-label">
                      {tick.toFixed(1)}
                    </text>
                  </g>
                );
              })}

              <line
                x1={DYN_LEFT}
                y1={pivotThresholdY}
                x2={DYN_W - DYN_RIGHT}
                y2={pivotThresholdY}
                stroke="rgba(168, 85, 247, 0.45)"
                strokeDasharray="4 4"
                strokeWidth={1.2}
              />
              <text x={DYN_W - 118} y={pivotThresholdY - 5} className="svg-threshold-label">
                NER pivot 0.35
              </text>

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
                    strokeOpacity={0.45}
                    strokeDasharray={s.decision === "PIVOT_PROTECTED" ? "3 3" : undefined}
                    strokeWidth={1.5}
                  />
                );
              })}

              {phiPathD && (
                <path d={phiPathD} fill="none" stroke="#F59E0B" strokeWidth={2} />
              )}
              {jaccardPathD && (
                <path d={jaccardPathD} fill="none" stroke="#38BDF8" strokeWidth={1.6} />
              )}
              {qPathD && (
                <path d={qPathD} fill="none" stroke="#10B981" strokeWidth={1.8} />
              )}
              {nerPathD && (
                <path d={nerPathD} fill="none" stroke="#A855F7" strokeWidth={1.8} />
              )}

              {/* Bottom CPU eval_ms strip */}
              <line
                x1={DYN_LEFT}
                y1={DYN_LAT_BOTTOM}
                x2={DYN_W - DYN_RIGHT}
                y2={DYN_LAT_BOTTOM}
                className="svg-grid-axis"
              />
              <line
                x1={DYN_LEFT}
                y1={softBudgetY}
                x2={DYN_W - DYN_RIGHT}
                y2={softBudgetY}
                stroke="rgba(239, 68, 68, 0.45)"
                strokeDasharray="3 3"
                strokeWidth={1}
              />
              <text x={6} y={DYN_LAT_TOP + 6} className="svg-axis-label">
                25ms
              </text>
              <text x={6} y={softBudgetY + 3} className="svg-axis-label">
                15ms
              </text>
              <text x={6} y={DYN_LAT_BOTTOM} className="svg-axis-label">
                0ms
              </text>

              {steps.map((s) => {
                const sx = projectStepX(s.step_index);
                const barTop = linearScale(
                  clampNumber(s.eval_ms, 0, 25),
                  0,
                  25,
                  DYN_LAT_BOTTOM,
                  DYN_LAT_TOP,
                );
                const barH = Math.max(2, DYN_LAT_BOTTOM - barTop);
                const isSelected = s.step_index === effectiveSelected;
                const dotColor = DECISION_COLOR[s.decision];
                const phiY = projectUnitY(clampNumber(s.phi_max, 0, 1));

                return (
                  <g
                    key={`step-${s.step_index}`}
                    className="svg-node-group"
                    onClick={() => onSelectStep(s.step_index)}
                  >
                    <rect
                      x={sx - 5}
                      y={barTop}
                      width={10}
                      height={barH}
                      rx={2}
                      fill={
                        s.eval_ms > 15
                          ? "#EF4444"
                          : isSelected
                            ? "#F59E0B"
                            : "rgba(148, 163, 184, 0.55)"
                      }
                    />
                    <circle
                      cx={sx}
                      cy={phiY}
                      r={isSelected ? 5 : 3.5}
                      fill={dotColor}
                      stroke="#07080B"
                      strokeWidth={1.2}
                    />
                    <title>
                      {`Step ${s.step_index} · ${s.decision} · phi=${s.phi_max.toFixed(3)} · q=${s.q_ratio.toFixed(3)} · ner=${s.ner_ratio.toFixed(3)} · ${formatMs(s.eval_ms)}`}
                    </title>
                  </g>
                );
              })}
            </svg>

            <div className="legend-row mono-tabular">
              <span>
                <i className="dot" style={{ background: "#F59E0B" }} /> phi_max+
              </span>
              <span>
                <i className="dot" style={{ background: "#10B981" }} /> q_ratio (progress)
              </span>
              <span>
                <i className="dot" style={{ background: "#38BDF8" }} /> jaccard_max
              </span>
              <span>
                <i className="dot" style={{ background: "#A855F7" }} /> ner_ratio
              </span>
              <span className="legend-sep">|</span>
              <span>Click any step node to inspect</span>
            </div>

            <div className="step-chip-rail" aria-label="Step selector pills">
              {steps.map((s) => {
                const isSelected = s.step_index === effectiveSelected;
                return (
                  <button
                    key={s.step_index}
                    type="button"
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
          </div>
        )}
      </article>
    </section>
  );
}
