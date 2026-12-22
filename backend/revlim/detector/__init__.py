"""RevLim detector package (v0.1.1 + v2.0 Layer 1 & Layer 2)."""

from __future__ import annotations

from revlim.detector.agent_loop import (
    AgentLoopConfig,
    AgentLoopDecision,
    AgentLoopDetector,
    AgentLoopKind,
    ToolStepRecord,
    build_circuit_breaker_response,
    extract_failure_count,
    fingerprint_error,
)
from revlim.detector.breakeven import (
    BreakEvenConfig,
    BreakEvenDecision,
    BreakEvenInput,
    evaluate_call2_breakeven,
)
from revlim.detector.calibration import (
    CalibrationConfig,
    ModelCalibration,
    TokenCalibrator,
)
from revlim.detector.embedder import (
    DEFAULT_MODEL_NAME,
    DEFAULT_TIER0_DIM,
    Embedder,
    is_offline_tier0_enabled,
    l2_normalize,
)
from revlim.detector.engine import (
    DetectorConfig,
    RevLimDetector,
    StepDecision,
    StepEvaluation,
    StepMetrics,
    build_fail_open_metrics,
)
from revlim.detector.geometry import (
    DEFAULT_GEOMETRY_WINDOW,
    GeometryMetrics,
    TrajectoryGeometry,
)
from revlim.detector.lexical import (
    REFLECTION_LEXICON,
    LexicalAnalyzer,
    LexicalStepMetrics,
    extract_candidate_answer,
    extract_char_4grams,
    extract_entities,
    has_provisional_answer_cue,
)
from revlim.detector.output_guard import (
    OutputGuard,
    OutputGuardConfig,
    OutputGuardEvent,
    OutputLoopKind,
)
from revlim.detector.segmenter import (
    DEFAULT_MAX_CHARS,
    DEFAULT_MIN_CHARS,
    ReasoningSegmenter,
    SegmenterConfig,
)

__all__ = [
    "AgentLoopConfig",
    "AgentLoopDecision",
    "AgentLoopDetector",
    "AgentLoopKind",
    "BreakEvenConfig",
    "BreakEvenDecision",
    "BreakEvenInput",
    "CalibrationConfig",
    "DEFAULT_GEOMETRY_WINDOW",
    "DEFAULT_MAX_CHARS",
    "DEFAULT_MIN_CHARS",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_TIER0_DIM",
    "DetectorConfig",
    "Embedder",
    "GeometryMetrics",
    "LexicalAnalyzer",
    "LexicalStepMetrics",
    "ModelCalibration",
    "OutputGuard",
    "OutputGuardConfig",
    "OutputGuardEvent",
    "OutputLoopKind",
    "REFLECTION_LEXICON",
    "ReasoningSegmenter",
    "RevLimDetector",
    "SegmenterConfig",
    "StepDecision",
    "StepEvaluation",
    "StepMetrics",
    "TokenCalibrator",
    "ToolStepRecord",
    "TrajectoryGeometry",
    "build_circuit_breaker_response",
    "build_fail_open_metrics",
    "evaluate_call2_breakeven",
    "extract_candidate_answer",
    "extract_char_4grams",
    "extract_entities",
    "extract_failure_count",
    "fingerprint_error",
    "has_provisional_answer_cue",
    "is_offline_tier0_enabled",
    "l2_normalize",
]
