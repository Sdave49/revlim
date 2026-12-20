export function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

export function clampNumber(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  if (min > max) {
    return min;
  }
  return Math.min(max, Math.max(min, value));
}

export function safeViewBoxDim(value: number, fallback = 100): number {
  if (!Number.isFinite(value) || value <= 0) {
    return fallback;
  }
  return value;
}

export function linearScale(
  value: number,
  domainMin: number,
  domainMax: number,
  rangeMin: number,
  rangeMax: number,
): number {
  if (
    !Number.isFinite(rangeMin) ||
    !Number.isFinite(rangeMax)
  ) {
    return 0;
  }
  const midpoint = (rangeMin + rangeMax) / 2;
  if (
    !Number.isFinite(value) ||
    !Number.isFinite(domainMin) ||
    !Number.isFinite(domainMax)
  ) {
    return midpoint;
  }
  const span = domainMax - domainMin;
  if (Math.abs(span) <= 1e-12) {
    return midpoint;
  }
  const ratio = (value - domainMin) / span;
  const projected = rangeMin + ratio * (rangeMax - rangeMin);
  return Number.isFinite(projected) ? projected : midpoint;
}

export function buildSafeSvgPath(
  points: ReadonlyArray<readonly [number, number] | null | undefined>,
): string {
  const segments: string[] = [];
  let penDown = false;

  for (const pt of points) {
    if (!pt || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {
      penDown = false;
      continue;
    }
    const x = pt[0].toFixed(2);
    const y = pt[1].toFixed(2);
    if (!penDown) {
      segments.push(`M ${x} ${y}`);
      penDown = true;
    } else {
      segments.push(`L ${x} ${y}`);
    }
  }
  return segments.join(" ");
}

export function formatMs(value: number, decimals = 2): string {
  if (!Number.isFinite(value) || value < 0) {
    return "0.00 ms";
  }
  return `${value.toFixed(decimals)} ms`;
}

export function formatPct(value: number, decimals = 1): string {
  if (!Number.isFinite(value)) {
    return "0.0%";
  }
  return `${value.toFixed(decimals)}%`;
}
