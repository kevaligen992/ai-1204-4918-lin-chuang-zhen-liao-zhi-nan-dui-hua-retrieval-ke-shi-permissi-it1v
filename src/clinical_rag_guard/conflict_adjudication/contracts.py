"""Data contracts for M8 conflict-clause dose adjudication and versioned caliber policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from clinical_rag_guard.core.guideline_wal_db import canonical_sha256


@dataclass(frozen=True)
class AdjudicationCalibration:
    """Calibration parameters governing conflict detection margins and quote bounds."""

    dose_value_tolerance_mg_per_day: float = 0.01
    calibrated_prob_margin: float = 0.05
    min_calibrated_prob: float = 0.56
    max_excerpt_chars: int = 180
    max_context_chars: int = 240
    truncate_at_boundary: bool = True
    protect_dosage_spans: bool = True
    require_exact_offset_alignment: bool = True
    present_all_active_candidates: bool = True
    escalate_when_substantive_tie: bool = True
    always_attach_safety_footer: bool = True
    dose_frequency_daily_multiplier: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "AdjudicationCalibration":
        data = raw or {}
        return cls(
            dose_value_tolerance_mg_per_day=float(data.get("dose_value_tolerance_mg_per_day", 0.01)),
            calibrated_prob_margin=float(data.get("calibrated_prob_margin", 0.05)),
            min_calibrated_prob=float(data.get("min_calibrated_prob", 0.56)),
            max_excerpt_chars=max(24, int(data.get("max_excerpt_chars", 180))),
            max_context_chars=max(24, int(data.get("max_context_chars", 240))),
            truncate_at_boundary=bool(data.get("truncate_at_boundary", True)),
            protect_dosage_spans=bool(data.get("protect_dosage_spans", True)),
            require_exact_offset_alignment=bool(data.get("require_exact_offset_alignment", True)),
            present_all_active_candidates=bool(data.get("present_all_active_candidates", True)),
            escalate_when_substantive_tie=bool(data.get("escalate_when_substantive_tie", True)),
            always_attach_safety_footer=bool(data.get("always_attach_safety_footer", True)),
            dose_frequency_daily_multiplier={
                str(k).lower(): int(v)
                for k, v in (data.get("dose_frequency_daily_multiplier") or {}).items()
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PrecedenceDimension:
    """One ordered precedence dimension in the deterministic candidate sort key."""

    key: str
    direction: str  # "asc" (smaller wins) or "desc" (larger wins)
    weight: float
    label: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PrecedenceDimension":
        return cls(
            key=str(raw["key"]),
            direction=str(raw.get("direction", "asc")).lower(),
            weight=float(raw.get("weight", 1.0)),
            label=str(raw.get("label", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AdjudicationPolicy:
    """A versioned, disk-persisted conflict adjudication caliber + calibration bundle."""

    policy_kind: str
    policy_version: str
    policy_sequence: int
    description: str
    calibration: AdjudicationCalibration
    precedence_dimensions: tuple[PrecedenceDimension, ...]
    substantive_tiebreak_excluded_keys: tuple[str, ...]
    authority_keyword_tiers: tuple[dict[str, Any], ...]
    authority_tier_overrides: dict[str, str]
    drug_canonical_aliases: dict[str, str]
    drug_display_names: dict[str, str]
    condition_families: tuple[dict[str, Any], ...]
    drug_condition_map: dict[str, tuple[str, ...]]
    response_caliber: dict[str, Any]
    digest: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AdjudicationPolicy":
        doc = dict(raw)
        digest = str(doc.pop("digest", "") or "")
        cal_raw = doc.get("calibration") or {}
        dims = tuple(PrecedenceDimension.from_dict(d) for d in doc.get("precedence_dimensions", ()))
        policy = cls(
            policy_kind=str(doc.get("policy_kind", "conflict_dose_adjudication")),
            policy_version=str(doc.get("policy_version", "unversioned")),
            policy_sequence=int(doc.get("policy_sequence", 0)),
            description=str(doc.get("description", "")),
            calibration=AdjudicationCalibration.from_dict(cal_raw),
            precedence_dimensions=dims,
            substantive_tiebreak_excluded_keys=tuple(
                str(k) for k in doc.get("substantive_tiebreak_excluded_keys", ("clause_id",))
            ),
            authority_keyword_tiers=tuple(doc.get("authority_keyword_tiers", ())),
            authority_tier_overrides={str(k): str(v) for k, v in (doc.get("authority_tier_overrides") or {}).items()},
            drug_canonical_aliases={str(k).lower(): str(v) for k, v in (doc.get("drug_canonical_aliases") or {}).items()},
            drug_display_names={str(k): str(v) for k, v in (doc.get("drug_display_names") or {}).items()},
            condition_families=tuple(doc.get("condition_families", ())),
            drug_condition_map={
                str(k).lower(): tuple(str(x) for x in v)
                for k, v in (doc.get("drug_condition_map") or {}).items()
            },
            response_caliber=dict(doc.get("response_caliber") or {}),
            digest=digest,
        )
        if not policy.digest:
            object.__setattr__(policy, "digest", policy.content_digest())
        return policy

    def content_dict(self) -> dict[str, Any]:
        """Canonical policy document without the computed digest field."""
        return {
            "policy_kind": self.policy_kind,
            "policy_version": self.policy_version,
            "policy_sequence": self.policy_sequence,
            "description": self.description,
            "calibration": self.calibration.to_dict(),
            "precedence_dimensions": [d.to_dict() for d in self.precedence_dimensions],
            "substantive_tiebreak_excluded_keys": list(self.substantive_tiebreak_excluded_keys),
            "authority_keyword_tiers": list(self.authority_keyword_tiers),
            "authority_tier_overrides": dict(self.authority_tier_overrides),
            "drug_canonical_aliases": dict(self.drug_canonical_aliases),
            "drug_display_names": dict(self.drug_display_names),
            "condition_families": list(self.condition_families),
            "drug_condition_map": dict(self.drug_condition_map),
            "response_caliber": dict(self.response_caliber),
        }

    def content_digest(self) -> str:
        return canonical_sha256(self.content_dict())

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        data = self.content_dict()
        if include_digest:
            data["digest"] = self.digest or self.content_digest()
        return data


@dataclass(frozen=True)
class DoseClaim:
    """One structured dosage statement extracted from a clause with verbatim anchors."""

    drug_key: str
    drug_label: str
    normalized_dose_text: str
    raw_dose_text: str
    dose_value: float | None
    dose_upper: float | None
    unit: str
    frequency: str
    route: str
    daily_dose_mg: float | None
    weight_based: bool
    stratum_metric: str
    stratum_key: str
    stratum_label: str
    adjustment_rule: str
    claim_char_start: int
    claim_char_end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConflictCandidate:
    """One clause participating in a conflict group with its side-by-side verbatim quote."""

    clause_id: str
    edition_id: str
    guideline_code: str
    edition_title: str
    section_tag: str
    department: str
    clearance_level: str
    effective_from: str
    effective_until: str
    authority_tier: str
    authority_rank: int
    quote: dict[str, Any]
    dose_claims: tuple[dict[str, Any], ...]
    primary_claim: dict[str, Any] | None
    features: dict[str, Any]
    precedence_key: list[Any]
    calibrated_prob: float
    raw_logit: float
    lexical_grounding_ratio: float
    dense_cosine: float
    fused_score: float
    is_selected_main: bool
    selection_reasons: tuple[str, ...]
    quote_alignment_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_id": self.clause_id,
            "edition_id": self.edition_id,
            "guideline_code": self.guideline_code,
            "edition_title": self.edition_title,
            "section_tag": self.section_tag,
            "department": self.department,
            "clearance_level": self.clearance_level,
            "effective_from": self.effective_from,
            "effective_until": self.effective_until,
            "authority_tier": self.authority_tier,
            "authority_rank": self.authority_rank,
            "quote": self.quote,
            "dose_claims": list(self.dose_claims),
            "primary_claim": self.primary_claim,
            "features": self.features,
            "precedence_key": self.precedence_key,
            "calibrated_prob": round(self.calibrated_prob, 6),
            "raw_logit": round(self.raw_logit, 6),
            "lexical_grounding_ratio": round(self.lexical_grounding_ratio, 4),
            "dense_cosine": round(self.dense_cosine, 4),
            "fused_score": round(self.fused_score, 6),
            "is_selected_main": self.is_selected_main,
            "selection_reasons": list(self.selection_reasons),
            "quote_alignment_verified": self.quote_alignment_verified,
        }


@dataclass(frozen=True)
class ConflictGroup:
    """A same-condition/same-drug/same-stratum cluster of incompatible dose calibers."""

    group_id: str
    condition_key: str
    condition_label: str
    drug_key: str
    drug_label: str
    stratum_key: str
    stratum_label: str
    conflict_dimensions: tuple[str, ...]
    conflict_detail: str
    candidates: tuple[ConflictCandidate, ...]
    decision: str
    decision_code: str
    selected_clause_id: str
    selected_edition_id: str
    rationale: tuple[str, ...]
    rule_trace: tuple[dict[str, Any], ...]
    safety_guards: tuple[str, ...]
    senior_review_advised: bool
    deterministic: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "condition_key": self.condition_key,
            "condition_label": self.condition_label,
            "drug_key": self.drug_key,
            "drug_label": self.drug_label,
            "stratum_key": self.stratum_key,
            "stratum_label": self.stratum_label,
            "conflict_dimensions": list(self.conflict_dimensions),
            "conflict_detail": self.conflict_detail,
            "candidates": [c.to_dict() for c in self.candidates],
            "candidate_count": len(self.candidates),
            "decision": self.decision,
            "decision_code": self.decision_code,
            "selected_clause_id": self.selected_clause_id,
            "selected_edition_id": self.selected_edition_id,
            "rationale": list(self.rationale),
            "rule_trace": list(self.rule_trace),
            "safety_guards": list(self.safety_guards),
            "senior_review_advised": self.senior_review_advised,
            "deterministic": self.deterministic,
        }


@dataclass(frozen=True)
class ConflictAdjudicationReport:
    """Full system adjudication result attached to a Q&A receipt and reproducible by policy version."""

    query_text: str
    query_fingerprint: str
    policy_version: str
    policy_digest: str
    policy_sequence: int
    calibration_params: dict[str, Any]
    posture: str
    groups: tuple[ConflictGroup, ...]
    summary: str
    receipt_section: str
    reproducibility_key: str
    detected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": self.detected,
            "posture": self.posture,
            "query_text": self.query_text,
            "query_fingerprint": self.query_fingerprint,
            "policy_version": self.policy_version,
            "policy_digest": self.policy_digest,
            "policy_sequence": self.policy_sequence,
            "calibration_params": dict(self.calibration_params),
            "group_count": len(self.groups),
            "groups": [g.to_dict() for g in self.groups],
            "summary": self.summary,
            "receipt_section": self.receipt_section,
            "reproducibility_key": self.reproducibility_key,
        }


class IdempotencyConflictError(RuntimeError):
    """Raised when the same consultation idempotency key is reused with a different request fingerprint."""

    def __init__(self, idempotency_key: str, stored_fingerprint: str, request_fingerprint: str) -> None:
        self.idempotency_key = idempotency_key
        self.stored_fingerprint = stored_fingerprint
        self.request_fingerprint = request_fingerprint
        super().__init__(
            f"Idempotency key {idempotency_key!r} was already used by a different consultation payload "
            f"(stored={stored_fingerprint[:12]}, request={request_fingerprint[:12]})"
        )
