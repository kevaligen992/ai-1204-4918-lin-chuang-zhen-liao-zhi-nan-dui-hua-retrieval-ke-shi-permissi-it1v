"""M8 conflict-clause dose adjudication: versioned ruling caliber, side-by-side panels, and aligned quotes."""

from __future__ import annotations

from typing import Any

from clinical_rag_guard.conflict_adjudication.adjudicator import ConflictAdjudicationService
from clinical_rag_guard.conflict_adjudication.contracts import (
    AdjudicationCalibration,
    AdjudicationPolicy,
    ConflictAdjudicationReport,
    ConflictCandidate,
    ConflictGroup,
    DoseClaim,
    IdempotencyConflictError,
    PrecedenceDimension,
)
from clinical_rag_guard.conflict_adjudication.policy_store import (
    AdjudicationPolicyStore,
    PolicyIntegrityError,
    PolicyVersionInfo,
    PolicyVersionNotFound,
    default_policy_dir,
    default_seed_policy_path,
)

# Convenience aliases for callers that prefer the "adjudicator/resolver" naming.
ConflictAdjudicator = ConflictAdjudicationService
ConflictResolver = ConflictAdjudicationService


def adjudicate_conflicts(
    *,
    policy: AdjudicationPolicy | None = None,
    policy_store: AdjudicationPolicyStore | None = None,
    **kwargs: Any,
) -> ConflictAdjudicationReport:
    """Functional convenience entry point for one-off conflict adjudication."""
    return ConflictAdjudicationService(policy_store=policy_store, policy=policy).adjudicate(**kwargs)


__all__ = [
    "AdjudicationCalibration",
    "AdjudicationPolicy",
    "AdjudicationPolicyStore",
    "ConflictAdjudicationReport",
    "ConflictAdjudicationService",
    "ConflictAdjudicator",
    "ConflictResolver",
    "ConflictCandidate",
    "ConflictGroup",
    "DoseClaim",
    "IdempotencyConflictError",
    "PolicyIntegrityError",
    "PolicyVersionInfo",
    "PolicyVersionNotFound",
    "PrecedenceDimension",
    "adjudicate_conflicts",
    "default_policy_dir",
    "default_seed_policy_path",
]
