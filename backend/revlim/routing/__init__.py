"""RevLim v2.0 Layer 4: local USD spend kill-switch and failover routing."""

from __future__ import annotations

from revlim.routing.budget import (
    BudgetDecision,
    BudgetScope,
    SpendConfig,
    SpendGuard,
    SpendSnapshot,
    build_budget_exceeded_response,
)
from revlim.routing.failover import (
    AttemptResponse,
    FailoverAttemptRecord,
    FailoverConfig,
    FailoverExecutionResult,
    FailoverRouter,
    FailoverTarget,
    MidStreamError,
    TargetHealth,
)

__all__ = [
    "AttemptResponse",
    "BudgetDecision",
    "BudgetScope",
    "FailoverAttemptRecord",
    "FailoverConfig",
    "FailoverExecutionResult",
    "FailoverRouter",
    "FailoverTarget",
    "MidStreamError",
    "SpendConfig",
    "SpendGuard",
    "SpendSnapshot",
    "TargetHealth",
    "build_budget_exceeded_response",
]
