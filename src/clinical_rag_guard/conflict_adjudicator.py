"""Compatibility shim for the singular ``conflict_adjudicator`` entry-point name.

The canonical implementation lives in the ``clinical_rag_guard.conflict_adjudication``
package (M8). This module re-exports its public surface so callers/tests using
either naming convention resolve the same classes and functions.
"""

from __future__ import annotations

from clinical_rag_guard.conflict_adjudication import (
    AdjudicationCalibration,
    AdjudicationPolicy,
    AdjudicationPolicyStore,
    ConflictAdjudicationReport,
    ConflictAdjudicationService,
    ConflictAdjudicator,
    ConflictCandidate,
    ConflictGroup,
    ConflictResolver,
    DoseClaim,
    IdempotencyConflictError,
    PolicyIntegrityError,
    PolicyVersionInfo,
    PolicyVersionNotFound,
    PrecedenceDimension,
    adjudicate_conflicts,
    default_policy_dir,
    default_seed_policy_path,
)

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
