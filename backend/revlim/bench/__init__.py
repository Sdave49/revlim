"""Reproducible benchmark runner, hardened grader, and Pareto analytics for RevLim."""

from revlim.bench.checkpoint import CheckpointStore
from revlim.bench.grader import GradeResult, extract_final_answer, grade_answer
from revlim.bench.mock_upstream import ContextConditionedMockTransport
from revlim.bench.runner import (
    FixedTokenCapDetector,
    VerificationReport,
    run_benchmark,
    verify_recorded_artifacts,
)
from revlim.bench.schema import (
    ARM_ORDER,
    CATEGORY_ORDER,
    ArmName,
    BenchmarkCategory,
    BenchmarkItem,
    BenchmarkRunConfig,
    BenchmarkSummary,
    ItemExecutionResult,
    OfflineTraceSpec,
    dump_json_strict,
    dumps_json_strict,
    loads_json_strict,
)
from revlim.bench.stats import (
    ArmParetoStats,
    CategoryBreakdown,
    compute_all_arm_stats,
    compute_arm_stats,
    percentile_linear,
    render_pareto_markdown,
)

__all__ = [
    "ARM_ORDER",
    "ArmName",
    "ArmParetoStats",
    "BenchmarkCategory",
    "BenchmarkItem",
    "BenchmarkRunConfig",
    "BenchmarkSummary",
    "CATEGORY_ORDER",
    "CategoryBreakdown",
    "CheckpointStore",
    "ContextConditionedMockTransport",
    "FixedTokenCapDetector",
    "GradeResult",
    "ItemExecutionResult",
    "OfflineTraceSpec",
    "VerificationReport",
    "compute_all_arm_stats",
    "compute_arm_stats",
    "dump_json_strict",
    "dumps_json_strict",
    "extract_final_answer",
    "grade_answer",
    "loads_json_strict",
    "percentile_linear",
    "render_pareto_markdown",
    "run_benchmark",
    "verify_recorded_artifacts",
]
