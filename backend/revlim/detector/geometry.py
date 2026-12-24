"""Unit-sphere trajectory geometry over sliding window W_g = 4."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

DEFAULT_GEOMETRY_WINDOW = 4


@dataclass(frozen=True, slots=True)
class GeometryMetrics:
    """Geometric loop metrics computed on unit-sphere reasoning embeddings."""

    phi_max: float
    q_ratio: float
    k_rev: int
    pca_2d: tuple[float, float] | None
    valid: bool


class TrajectoryGeometry:
    """Tracks unit-sphere trajectory over W_g = 4 with strict NaN/Inf/zero-norm guards."""

    def __init__(self, *, window_size: int = DEFAULT_GEOMETRY_WINDOW) -> None:
        if window_size < 2:
            raise ValueError("window_size must be >= 2")
        self.window_size = window_size
        self._window: deque[np.ndarray] = deque(maxlen=window_size)
        self._step_diffs: deque[tuple[np.ndarray, float]] = deque(maxlen=window_size - 1)
        self._prev_vec: np.ndarray | None = None
        self._dim: int | None = None
        self._basis_0: np.ndarray | None = None
        self._basis_1: np.ndarray | None = None
        self._basis_1_locked: bool = False

    def reset(self) -> None:
        """Reset all stored trajectory state."""
        self._window.clear()
        self._step_diffs.clear()
        self._prev_vec = None
        self._dim = None
        self._basis_0 = None
        self._basis_1 = None
        self._basis_1_locked = False

    def update(
        self,
        vector: np.ndarray,
        *,
        compute_pca: bool = True,
    ) -> GeometryMetrics:
        """Validate, normalize, and compute (phi_max, Q_t, K_rev, pca_2d) for the next step."""
        unit_vec = self._validate_and_normalize(vector)
        if unit_vec is None:
            return GeometryMetrics(
                phi_max=0.0,
                q_ratio=1.0,
                k_rev=0,
                pca_2d=None,
                valid=False,
            )

        if not self._window:
            phi_max = 0.0
        else:
            raw_max = -2.0
            dot = np.dot
            isfinite = math.isfinite
            for prev in self._window:
                dot_val = float(dot(unit_vec, prev))
                if not isfinite(dot_val):
                    return GeometryMetrics(
                        phi_max=0.0,
                        q_ratio=1.0,
                        k_rev=0,
                        pca_2d=None,
                        valid=False,
                    )
                if dot_val > raw_max:
                    raw_max = dot_val
            phi_max = min(1.0, max(-1.0, raw_max))

        if self._prev_vec is not None:
            diff = unit_vec - self._prev_vec
            diff_norm = math.sqrt(max(0.0, float(np.dot(diff, diff))))
            self._step_diffs.append((diff, diff_norm))
        self._prev_vec = unit_vec
        self._window.append(unit_vec)
        q_ratio, k_rev = self._compute_window_motion()
        pca_2d = self._project_2d(unit_vec) if compute_pca else None

        return GeometryMetrics(
            phi_max=phi_max,
            q_ratio=q_ratio,
            k_rev=k_rev,
            pca_2d=pca_2d,
            valid=True,
        )

    def _validate_and_normalize(self, vector: np.ndarray) -> np.ndarray | None:
        if type(vector) is np.ndarray and vector.dtype == np.float64:
            arr = vector
        else:
            try:
                arr = np.asarray(vector, dtype=np.float64)
            except (TypeError, ValueError):
                return None

        if arr.ndim != 1 or arr.size == 0:
            return None

        if self._dim is not None and int(arr.size) != self._dim:
            return None

        # Fast path for well-scaled finite vectors; falls back to max_abs scaling at extremes.
        with np.errstate(over="ignore", invalid="ignore"):
            sq_norm = float(np.dot(arr, arr))
        if math.isfinite(sq_norm) and 1e-12 < sq_norm < 1e200:
            unit = arr.copy() if abs(sq_norm - 1.0) <= 1e-12 else arr / math.sqrt(sq_norm)
            if self._dim is None:
                self._dim = int(arr.size)
            return unit

        if not bool(np.all(np.isfinite(arr))):
            return None

        # Scale by max_abs before squaring to prevent overflow on 1e200 and underflow on 1e-200.
        max_abs = float(np.max(np.abs(arr)))
        if not math.isfinite(max_abs) or max_abs <= 0.0:
            return None

        scaled = arr / max_abs
        sq_scaled = float(np.dot(scaled, scaled))
        if not math.isfinite(sq_scaled) or sq_scaled <= 0.0:
            return None

        unit = scaled / math.sqrt(sq_scaled)
        if not bool(np.all(np.isfinite(unit))):
            return None

        if self._dim is None:
            self._dim = int(arr.size)
        return unit

    def _compute_window_motion(self) -> tuple[float, int]:
        if len(self._window) < 2 or not self._step_diffs:
            return 1.0, 0

        dot = np.dot
        isfinite = math.isfinite
        path_len = 0.0
        k_rev = 0
        last_nonzero: tuple[np.ndarray, float] | None = None
        for d_cur, n_cur in self._step_diffs:
            path_len += n_cur
            if n_cur <= 1e-9:
                continue
            if last_nonzero is not None:
                d_prev, n_prev = last_nonzero
                cos_turn = float(dot(d_cur, d_prev)) / (n_cur * n_prev)
                if isfinite(cos_turn) and cos_turn < -1e-6:
                    k_rev += 1
            last_nonzero = (d_cur, n_cur)

        # Unit-sphere chord identity: ||u - v||^2 = 2 - 2*(u . v), avoiding vector subtraction.
        net_dot = float(dot(self._window[-1], self._window[0]))
        net_sq = max(0.0, 2.0 - 2.0 * net_dot) if isfinite(net_dot) else math.nan
        net_disp = math.sqrt(net_sq) if isfinite(net_sq) else math.nan

        if not isfinite(path_len) or not isfinite(net_disp):
            return 1.0, 0

        # Identical consecutive vectors imply zero forward progress.
        q_ratio = 0.0 if path_len <= 1e-12 else min(1.0, max(0.0, net_disp / path_len))

        return q_ratio, k_rev

    def _project_2d(self, unit_vec: np.ndarray) -> tuple[float, float] | None:
        if unit_vec.size < 2:
            x = float(unit_vec[0])
            return (round(x, 6), 0.0) if math.isfinite(x) else None

        if self._basis_0 is None:
            self._basis_0 = unit_vec
            self._basis_1 = self._orthogonal_fallback(self._basis_0)
        elif not self._basis_1_locked:
            proj = float(np.dot(unit_vec, self._basis_0))
            orth = unit_vec - proj * self._basis_0
            orth_norm = float(np.linalg.norm(orth))
            if math.isfinite(orth_norm) and orth_norm > 1e-6:
                self._basis_1 = orth / orth_norm
                self._basis_1_locked = True

        assert self._basis_0 is not None
        assert self._basis_1 is not None
        x = float(np.dot(unit_vec, self._basis_0))
        y = float(np.dot(unit_vec, self._basis_1))
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return (round(x, 6), round(y, 6))

    @staticmethod
    def _orthogonal_fallback(basis_0: np.ndarray) -> np.ndarray:
        dim = basis_0.size
        # Pick the coordinate axis least aligned with basis_0 for numerical stability.
        min_idx = int(np.argmin(np.abs(basis_0)))
        candidate = np.zeros(dim, dtype=np.float64)
        candidate[min_idx] = 1.0
        orth = candidate - float(np.dot(candidate, basis_0)) * basis_0
        norm = float(np.linalg.norm(orth))
        if norm <= 1e-12:
            alt = np.zeros(dim, dtype=np.float64)
            alt[(min_idx + 1) % dim] = 1.0
            orth = alt - float(np.dot(alt, basis_0)) * basis_0
            norm = float(np.linalg.norm(orth))
        return orth / norm
