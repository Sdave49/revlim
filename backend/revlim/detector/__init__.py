"""RevLim-GSR CPU-only overthinking detector package."""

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
from revlim.detector.segmenter import (
    DEFAULT_MAX_CHARS,
    DEFAULT_MIN_CHARS,
    ReasoningSegmenter,
    SegmenterConfig,
)

__all__ = [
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
    "REFLECTION_LEXICON",
    "ReasoningSegmenter",
    "RevLimDetector",
    "SegmenterConfig",
    "StepDecision",
    "StepEvaluation",
    "StepMetrics",
    "TrajectoryGeometry",
    "build_fail_open_metrics",
    "extract_candidate_answer",
    "extract_char_4grams",
    "extract_entities",
    "has_provisional_answer_cue",
    "is_offline_tier0_enabled",
    "l2_normalize",
]
