"""M8 conflict-clause adjudication: detect dose conflicts and rule the response caliber.

The adjudicator is a pure deterministic function of (query, authorized active
hits, reranker scores, edition metadata, versioned policy). It never calls the
network or wall clock in the reproducibility fingerprint; the same query under
the same policy version therefore yields the same group ordering, main selection,
rationale codes, and ``reproducibility_key`` across restarts.

Response caliber (per the shipped versioned policy):
* all active, ACL-authorized conflicting clauses are presented side by side with
  verbatim, offset-aligned excerpts;
* a single main recommendation is selected by the policy's deterministic
  precedence total order (authority tier -> stratum specificity -> edition
  recency -> calibrated confidence -> clause id);
* if the substantive dimensions tie, the system does not fabricate a winner: it
  keeps the panel and emits the narrow ``ESCALATE_SENIOR_REVIEW`` caliber.
"""

from __future__ import annotations

from typing import Any, Sequence

from clinical_rag_guard.clinical_hybrid_search.contracts import RetrievedClauseHit
from clinical_rag_guard.conflict_adjudication.contracts import (
    ConflictAdjudicationReport,
    ConflictCandidate,
    ConflictGroup,
    AdjudicationPolicy,
)
from clinical_rag_guard.conflict_adjudication.dose_extraction import (
    PatientStratum,
    condition_family_for_text,
    extract_dose_claims,
    parse_patient_stratum,
    query_condition_keys_from_text,
    query_drug_keys_from_text,
)
from clinical_rag_guard.conflict_adjudication.policy_store import AdjudicationPolicyStore
from clinical_rag_guard.conflict_adjudication.rendering import render_conflict_section
from clinical_rag_guard.core.guideline_wal_db import canonical_sha256, parse_utc_iso
from clinical_rag_guard.core.verbatim_quotes import (
    build_context_quote,
    protected_intervals_from_dosage_tokens,
    verify_quote_offsets,
)
from clinical_rag_guard.dialogue_coref_resolver.contracts import ResolvedClinicalQuery
from clinical_rag_guard.edition_revocation_hub.contracts import GuidelineEditionRecord
from clinical_rag_guard.evidence_cross_reranker.contracts import RerankedEvidenceItem


class ConflictAdjudicationService:
    """Detect same-condition dose conflicts and adjudicate the receipt response caliber."""

    def __init__(
        self,
        policy_store: AdjudicationPolicyStore | None = None,
        *,
        policy: AdjudicationPolicy | None = None,
    ) -> None:
        self._store = policy_store
        self._fixed_policy = policy

    @property
    def policy_store(self) -> AdjudicationPolicyStore | None:
        return self._store

    def load_policy(self) -> AdjudicationPolicy:
        if self._fixed_policy is not None:
            return self._fixed_policy
        if self._store is not None:
            return self._store.load_active()
        return AdjudicationPolicyStore().load_active()

    # ------------------------------------------------------------- public API
    def adjudicate(
        self,
        *,
        query_text: str,
        hits: Sequence[RetrievedClauseHit] = (),
        clauses: Sequence[Any] = (),
        reranked_items: Sequence[RerankedEvidenceItem] = (),
        edition_meta: dict[str, GuidelineEditionRecord] | None = None,
        resolved: ResolvedClinicalQuery | None = None,
    ) -> ConflictAdjudicationReport:
        policy = self.load_policy()
        edition_meta = edition_meta or {}
        hit_list = list(hits)
        if clauses and not hit_list:
            hit_list = [self._hit_from_clause(clause) for clause in clauses]

        patient = parse_patient_stratum(query_text)
        query_drugs = self._query_drug_keys(query_text, resolved, policy)
        query_conditions = self._query_condition_keys(query_text, resolved, policy)
        score_by_clause = {item.clause_id: item for item in reranked_items}

        # topic -> list of (hit, claim, condition_key)
        topic_members: dict[tuple[str, str, str], list[tuple[RetrievedClauseHit, Any, str]]] = {}
        claims_by_clause: dict[str, list[Any]] = {}
        for hit in hit_list:
            clause = hit.clause
            edition = edition_meta.get(clause.edition_id)
            title = edition.title if edition is not None else clause.guideline_code
            topic_text = f"{clause.normalized_text} {title}"
            families_in_clause = {f["key"]: f for f in condition_family_for_text(topic_text, policy)}
            claims = extract_dose_claims(
                clause.raw_text,
                clause.char_start,
                policy,
                query_drug_keys=query_drugs,
            )
            claims_by_clause[clause.clause_id] = claims
            for claim in claims:
                if not claim.drug_key:
                    continue
                condition_key = self._resolve_condition_key(claim, families_in_clause, query_conditions, policy)
                if query_conditions and condition_key not in query_conditions and condition_key != "GENERAL":
                    # Keep only topics relevant to the asked condition.
                    if not any(qc in policy.drug_condition_map.get(claim.drug_key, ()) for qc in query_conditions):
                        continue
                key = (condition_key, claim.drug_key, claim.stratum_key)
                topic_members.setdefault(key, []).append((hit, claim, condition_key))

        groups: list[ConflictGroup] = []
        for (condition_key, drug_key, stratum_key), members in sorted(topic_members.items()):
            clauses_in_topic: dict[str, tuple[RetrievedClauseHit, Any]] = {}
            for hit, claim, _cond in members:
                existing = clauses_in_topic.get(hit.clause.clause_id)
                if existing is None or self._claim_priority(claim, patient) > self._claim_priority(existing[1], patient):
                    clauses_in_topic[hit.clause.clause_id] = (hit, claim)
            if len(clauses_in_topic) < 2:
                continue
            group = self._build_group(
                policy=policy,
                condition_key=condition_key,
                drug_key=drug_key,
                stratum_key=stratum_key,
                clause_claims=list(clauses_in_topic.values()),
                claims_by_clause=claims_by_clause,
                score_by_clause=score_by_clause,
                edition_meta=edition_meta,
                patient=patient,
            )
            if group is not None:
                groups.append(group)

        groups.sort(key=lambda g: g.group_id)
        posture = policy.response_caliber.get("posture_no_conflict", "NO_CONFLICT")
        if groups:
            if any(g.decision == policy.response_caliber.get("decision_escalate", "ESCALATE_SENIOR_REVIEW") for g in groups):
                posture = policy.response_caliber.get("posture_escalate", "CONFLICT_SUBSTANTIVE_TIE_ESCALATE_SENIOR")
            else:
                posture = policy.response_caliber.get("posture_panel_main", "CONFLICT_PANEL_WITH_RULE_BASED_MAIN")

        summary = self._build_summary(policy, groups)
        report = ConflictAdjudicationReport(
            query_text=query_text,
            query_fingerprint=canonical_sha256({"query_text": query_text}),
            policy_version=policy.policy_version,
            policy_digest=policy.digest or policy.content_digest(),
            policy_sequence=policy.policy_sequence,
            calibration_params=policy.calibration.to_dict(),
            posture=posture,
            groups=tuple(groups),
            summary=summary,
            receipt_section="",
            reproducibility_key="",
            detected=bool(groups),
        )
        reproducibility_key = self._reproducibility_key(report)
        object.__setattr__(report, "reproducibility_key", reproducibility_key)
        object.__setattr__(report, "receipt_section", render_conflict_section(report))
        return report

    # ------------------------------------------------------------- internals
    @staticmethod
    def _hit_from_clause(clause: Any) -> RetrievedClauseHit:
        return RetrievedClauseHit(
            clause=clause,
            bm25_score=0.0,
            dense_cosine=0.0,
            lexical_rank=0,
            dense_rank=0,
            rrf_raw_score=0.0,
            ips_weight=1.0,
            fused_score=0.0,
            normalized_relevance=0.0,
        )

    @staticmethod
    def _query_drug_keys(
        query_text: str,
        resolved: ResolvedClinicalQuery | None,
        policy: AdjudicationPolicy,
    ) -> list[str]:
        keys: list[str] = []
        if resolved is not None:
            for name in resolved.extracted_drugs:
                key = policy.drug_canonical_aliases.get(str(name).strip().lower(), str(name).strip().lower())
                if key not in keys:
                    keys.append(key)
        for key in query_drug_keys_from_text(query_text, policy):
            if key not in keys:
                keys.append(key)
        return keys

    @staticmethod
    def _query_condition_keys(
        query_text: str,
        resolved: ResolvedClinicalQuery | None,
        policy: AdjudicationPolicy,
    ) -> list[str]:
        keys: list[str] = []
        family_by_alias = {
            str(alias).lower(): str(family["key"])
            for family in policy.condition_families
            for alias in family.get("aliases", ())
        }
        if resolved is not None:
            for name in resolved.extracted_conditions:
                key = family_by_alias.get(str(name).strip().lower())
                if key and key not in keys:
                    keys.append(key)
        for key in query_condition_keys_from_text(query_text, policy):
            if key not in keys:
                keys.append(key)
        return keys

    @staticmethod
    def _resolve_condition_key(
        claim: Any,
        families_in_clause: dict[str, dict[str, Any]],
        query_conditions: Sequence[str],
        policy: AdjudicationPolicy,
    ) -> str:
        mapped = policy.drug_condition_map.get(claim.drug_key, ())
        for key in mapped:
            if key in families_in_clause:
                return key
        for key in query_conditions:
            if key in mapped or not mapped:
                return key
        for key in families_in_clause:
            return key
        return "GENERAL"

    @staticmethod
    def _claim_priority(claim: Any, patient: PatientStratum) -> int:
        score = 0
        if patient.renal_band_matches(claim.stratum_key):
            score += 100
        if claim.stratum_key != "renal:any":
            score += 10
        if claim.daily_dose_mg is not None:
            score += 5
        return score

    def _authority_tier(self, edition_id: str, title: str, policy: AdjudicationPolicy) -> tuple[str, int]:
        override = policy.authority_tier_overrides.get(edition_id)
        if override:
            for tier in policy.authority_keyword_tiers:
                if tier["tier"] == override:
                    return str(tier["tier"]), int(tier["rank"])
            return override, 5
        haystack = f"{title}".lower()
        for tier in policy.authority_keyword_tiers:
            keywords = tier.get("keywords") or ()
            if not keywords:
                continue
            if any(str(kw).lower() in haystack for kw in keywords):
                return str(tier["tier"]), int(tier["rank"])
        fallback = policy.authority_keyword_tiers[-1]
        return str(fallback["tier"]), int(fallback["rank"])

    @staticmethod
    def _stratum_specificity(clause_text: str, claim: Any, patient: PatientStratum) -> float:
        score = 0.25
        if claim.stratum_key != "renal:any":
            score += 0.35
        if patient.renal_band_matches(claim.stratum_key):
            score += 0.30
        if "年龄" in clause_text and any(ch.isdigit() for ch in clause_text):
            score += 0.05
        if "体重" in clause_text and any(ch.isdigit() for ch in clause_text):
            score += 0.05
        return max(0.0, min(1.0, round(score, 4)))

    def _detect_dimensions(
        self,
        primary_by_clause: dict[str, Any],
        policy: AdjudicationPolicy,
    ) -> tuple[str, ...]:
        dimensions: list[str] = []
        claims = list(primary_by_clause.values())
        tol = policy.calibration.dose_value_tolerance_mg_per_day
        dose_values: list[float] = []
        bases: set[str] = set()
        freqs: set[str] = set()
        routes: set[str] = set()
        rules: set[str] = set()
        for claim in claims:
            if claim.daily_dose_mg is not None and not claim.weight_based:
                dose_values.append(float(claim.daily_dose_mg))
            bases.add("weight_based" if claim.weight_based else "fixed_mass")
            if claim.frequency:
                freqs.add(claim.frequency)
            if claim.route:
                routes.add(claim.route)
            rules.add(claim.adjustment_rule)
        if len(dose_values) >= 2 and (max(dose_values) - min(dose_values) > tol):
            dimensions.append("dose_value")
        if len(bases) > 1:
            dimensions.append("dose_basis")
        if len(freqs) > 1:
            dimensions.append("frequency")
        if len(routes) > 1:
            dimensions.append("route")
        contradictory_rules = {
            "no_age_weight_or_renal_reduction",
            "dose_reduction_adjustment",
            "contraindication",
        }
        if "no_age_weight_or_renal_reduction" in rules and (
            "dose_reduction_adjustment" in rules or "contraindication" in rules
        ):
            dimensions.append("adjustment_rule")
        # Also flag raw wording divergence when structured daily totals are unavailable.
        if not dimensions:
            wordings = {c.normalized_dose_text for c in claims if c.normalized_dose_text}
            if len(wordings) > 1 and any(any(ch.isdigit() for ch in w) for w in wordings):
                dimensions.append("dose_value")
        return tuple(dimensions)

    def _build_group(
        self,
        *,
        policy: AdjudicationPolicy,
        condition_key: str,
        drug_key: str,
        stratum_key: str,
        clause_claims: list[tuple[RetrievedClauseHit, Any]],
        claims_by_clause: dict[str, list[Any]],
        score_by_clause: dict[str, RerankedEvidenceItem],
        edition_meta: dict[str, GuidelineEditionRecord],
        patient: PatientStratum,
    ) -> ConflictGroup | None:
        primary_by_clause = {hit.clause.clause_id: claim for hit, claim in clause_claims}
        dimensions = self._detect_dimensions(primary_by_clause, policy)
        if not dimensions:
            return None

        condition_label = condition_key
        for family in policy.condition_families:
            if family["key"] == condition_key:
                condition_label = str(family.get("label", condition_key))
                break
        drug_label = policy.drug_display_names.get(drug_key, drug_key)
        stratum_label = next(iter(primary_by_clause.values())).stratum_label

        candidates: list[ConflictCandidate] = []
        feature_by_clause: dict[str, dict[str, Any]] = {}
        for hit, claim in clause_claims:
            clause = hit.clause
            edition = edition_meta.get(clause.edition_id)
            title = edition.title if edition is not None else clause.guideline_code
            authority_tier, authority_rank = self._authority_tier(clause.edition_id, title, policy)
            score_item = score_by_clause.get(clause.clause_id)
            cal_prob = float(score_item.calibrated_prob) if score_item is not None else 0.0
            raw_logit = float(score_item.raw_logit) if score_item is not None else 0.0
            grounding = float(score_item.lexical_grounding_ratio) if score_item is not None else 0.0
            dense = float(score_item.dense_cosine) if score_item is not None else 0.0
            try:
                effective_ordinal = parse_utc_iso(edition.effective_from).toordinal() if edition is not None else 0
            except (ValueError, TypeError):
                effective_ordinal = 0
            specificity = self._stratum_specificity(clause.normalized_text + clause.raw_text, claim, patient)

            protected = protected_intervals_from_dosage_tokens(clause.dosage_tokens, clause.char_start)
            focus_local_s = max(0, claim.claim_char_start - clause.char_start)
            focus_local_e = max(focus_local_s, claim.claim_char_end - clause.char_start)
            quote = build_context_quote(
                clause.raw_text,
                clause.char_start,
                focus_local_s,
                focus_local_e,
                max_chars=policy.calibration.max_context_chars,
                protected_local=protected,
                include_lead=True,
            )
            aligned = verify_quote_offsets(
                quoted_excerpt=quote.quoted_excerpt,
                char_start=quote.char_start,
                char_end=quote.char_end,
                clause_raw_text=clause.raw_text,
                clause_char_start=clause.char_start,
            )
            features = {
                "authority_rank": authority_rank,
                "stratum_specificity": specificity,
                "edition_effective_ordinal": effective_ordinal,
                "calibrated_prob": round(cal_prob, 6),
                "clause_id": clause.clause_id,
            }
            feature_by_clause[clause.clause_id] = features
            precedence_key = self._precedence_key(policy, features)
            candidates.append(
                ConflictCandidate(
                    clause_id=clause.clause_id,
                    edition_id=clause.edition_id,
                    guideline_code=clause.guideline_code,
                    edition_title=title,
                    section_tag=clause.section_tag,
                    department=clause.department,
                    clearance_level=clause.clearance_level,
                    effective_from=edition.effective_from if edition is not None else "",
                    effective_until=edition.effective_until if edition is not None else "",
                    authority_tier=authority_tier,
                    authority_rank=authority_rank,
                    quote=quote.to_dict(),
                    dose_claims=tuple(c.to_dict() for c in claims_by_clause.get(clause.clause_id, [])),
                    primary_claim=claim.to_dict(),
                    features=features,
                    precedence_key=precedence_key,
                    calibrated_prob=cal_prob,
                    raw_logit=raw_logit,
                    lexical_grounding_ratio=grounding,
                    dense_cosine=dense,
                    fused_score=float(hit.fused_score),
                    is_selected_main=False,
                    selection_reasons=(),
                    quote_alignment_verified=bool(aligned and policy.calibration.require_exact_offset_alignment),
                )
            )

        candidates.sort(key=lambda c: c.precedence_key)
        winner = candidates[0]
        runner = candidates[1] if len(candidates) > 1 else None
        decisive_dim, tie_reason = self._decisive_dimension(policy, winner, runner)

        escalate = (
            decisive_dim is None
            and policy.calibration.escalate_when_substantive_tie
        ) or (
            decisive_dim == "calibrated_prob"
            and runner is not None
            and abs(winner.calibrated_prob - runner.calibrated_prob) < policy.calibration.calibrated_prob_margin
            and policy.calibration.escalate_when_substantive_tie
        )

        caliber = policy.response_caliber
        rule_trace = self._build_rule_trace(policy, candidates, winner, decisive_dim)
        dimension_labels = caliber.get("conflict_dimension_labels", {})
        detail_parts = []
        for c in candidates:
            pc = c.primary_claim or {}
            detail_parts.append(
                f"{c.edition_id}第{c.section_tag}条={pc.get('normalized_dose_text', '?')}"
            )
        conflict_detail = "；".join(detail_parts)

        safety_guards: list[str] = [
            "全部冲突条款均为当前有效且经科室/密级ACL授权的证据，已并列呈现，未被主推的条款不得脱离分层上下文单独引用。",
            "引文与原文起止偏移逐字对齐；长条款按句界/剂量保护边界截断，摘录即偏移切片，不做省略号拼接改写。",
            "剂量调整属高风险医嘱，最终执行须由高年资医师结合患者完整病历复核。",
        ]
        if policy.calibration.always_attach_safety_footer and caliber.get("safety_footer"):
            safety_guards.append(str(caliber["safety_footer"]))

        if escalate:
            decision = caliber.get("decision_escalate", "ESCALATE_SENIOR_REVIEW")
            code = caliber.get("posture_escalate", "CONFLICT_SUBSTANTIVE_TIE_ESCALATE_SENIOR")
            rationale = self._tie_rationale(policy, group_key=(condition_key, drug_key, stratum_key), candidates=candidates, tie_reason=tie_reason)
            safety_guards.append(str(caliber.get("escalation_message", "转高年资医师复核。")))
            selected_clause_id, selected_edition_id = "", ""
            senior = True
            deterministic = True
        else:
            decision = caliber.get("decision_main", "MAIN_SELECTED_BY_POLICY")
            code = caliber.get("resolved_codes", {}).get(
                decisive_dim or "clause_id",
                "CONFLICT_MAIN_SELECTED",
            )
            selected_clause_id = winner.clause_id
            selected_edition_id = winner.edition_id
            candidates[0] = self._mark_selected(winner, True)
            rationale = self._main_rationale(
                policy=policy,
                condition_label=condition_label,
                drug_label=drug_label,
                stratum_label=stratum_label,
                dimensions=dimensions,
                dimension_labels=dimension_labels,
                candidates=candidates,
                winner=candidates[0],
                runner=runner,
                decisive_dim=decisive_dim or "clause_id",
            )
            senior = False
            deterministic = True

        group_seed = {
            "condition": condition_key,
            "drug": drug_key,
            "stratum": stratum_key,
            "clauses": sorted(c.clause_id for c in candidates),
        }
        group_id = f"G-{canonical_sha256(group_seed)[:12]}"

        return ConflictGroup(
            group_id=group_id,
            condition_key=condition_key,
            condition_label=condition_label,
            drug_key=drug_key,
            drug_label=drug_label,
            stratum_key=stratum_key,
            stratum_label=stratum_label,
            conflict_dimensions=dimensions,
            conflict_detail=conflict_detail,
            candidates=tuple(candidates),
            decision=decision,
            decision_code=code,
            selected_clause_id=selected_clause_id,
            selected_edition_id=selected_edition_id,
            rationale=tuple(rationale),
            rule_trace=tuple(rule_trace),
            safety_guards=tuple(safety_guards),
            senior_review_advised=senior,
            deterministic=deterministic,
        )

    @staticmethod
    def _precedence_key(policy: AdjudicationPolicy, features: dict[str, Any]) -> list[Any]:
        key: list[Any] = []
        for dim in policy.precedence_dimensions:
            value = features.get(dim.key)
            if dim.direction == "desc" and isinstance(value, (int, float)):
                key.append(-float(value))
            else:
                key.append(value)
        return key

    @staticmethod
    def _decisive_dimension(
        policy: AdjudicationPolicy,
        winner: ConflictCandidate,
        runner: ConflictCandidate | None,
    ) -> tuple[str | None, str]:
        if runner is None:
            return None, "single-candidate"
        excluded = set(policy.substantive_tiebreak_excluded_keys)
        for dim in policy.precedence_dimensions:
            if dim.key in excluded:
                continue
            wv = winner.features.get(dim.key)
            rv = runner.features.get(dim.key)
            if isinstance(wv, (int, float)) and isinstance(rv, (int, float)):
                if abs(float(wv) - float(rv)) > 1e-9:
                    return dim.key, ""
            elif wv != rv:
                return dim.key, ""
        return None, "all-substantive-precedence-dimensions-tied"

    @staticmethod
    def _build_rule_trace(
        policy: AdjudicationPolicy,
        candidates: list[ConflictCandidate],
        winner: ConflictCandidate,
        decisive_dim: str | None,
    ) -> list[dict[str, Any]]:
        trace: list[dict[str, Any]] = []
        for dim in policy.precedence_dimensions:
            values = {c.clause_id: c.features.get(dim.key) for c in candidates}
            trace.append(
                {
                    "dimension": dim.key,
                    "label": dim.label,
                    "direction": dim.direction,
                    "weight": dim.weight,
                    "values": values,
                    "sorted_winner": winner.clause_id,
                    "decisive": dim.key == decisive_dim,
                }
            )
        return trace

    @staticmethod
    def _mark_selected(candidate: ConflictCandidate, selected: bool) -> ConflictCandidate:
        import dataclasses

        return dataclasses.replace(candidate, is_selected_main=selected)

    def _main_rationale(
        self,
        *,
        policy: AdjudicationPolicy,
        condition_label: str,
        drug_label: str,
        stratum_label: str,
        dimensions: tuple[str, ...],
        dimension_labels: dict[str, str],
        candidates: list[ConflictCandidate],
        winner: ConflictCandidate,
        runner: ConflictCandidate | None,
        decisive_dim: str,
    ) -> list[str]:
        dim_text = "、".join(dimension_labels.get(d, d) for d in dimensions)
        lines = [
            f"同病症「{condition_label}」在{stratum_label}分层下，{len(candidates)}条有效授权条款的{drug_label}剂量口径不一致（{dim_text}）；"
            "按安全口径不做一律拒答，并列呈现全部条款后由版本化裁决规则给出主推。",
            f"裁决口径版本 {policy.policy_version}（digest {policy.digest[:16]}）的确定性优先级序为："
            + " → ".join(f"{d.label or d.key}({'小优' if d.direction == 'asc' else '大优'})" for d in policy.precedence_dimensions)
            + "。",
        ]
        dim_meta = next((d for d in policy.precedence_dimensions if d.key == decisive_dim), None)
        dim_label = dim_meta.label if dim_meta else decisive_dim
        wv = winner.features.get(decisive_dim)
        if runner is not None:
            rv = runner.features.get(decisive_dim)
            lines.append(
                f"首个决定性维度为「{dim_label}」：主推 {winner.edition_id} 第{winner.section_tag}条"
                f"（{winner.authority_tier}）取值 {wv}，优于对立方 {runner.edition_id} 第{runner.section_tag}条取值 {rv}；"
                f"裁决码 {policy.response_caliber.get('resolved_codes', {}).get(decisive_dim, 'CONFLICT_MAIN_SELECTED')}。"
            )
            if decisive_dim != "edition_effective_ordinal" and runner.effective_from and winner.effective_from:
                if runner.effective_from[:10] > winner.effective_from[:10]:
                    lines.append(
                        f"取舍权衡说明：对立方 {runner.edition_id} 生效日期 {runner.effective_from[:10]} 晚于主推版本 "
                        f"{winner.edition_id} 的 {winner.effective_from[:10]}，但在本版优先级序中权威层级/分层匹配等维度先于版本新近性裁决，"
                        "更新时间不覆盖更高优先级规则；若组织希望以最新生效版本为第一优先，可发布更高 sequence 的新裁决口径版本并回滚比对。"
                    )
        winner_claim = winner.primary_claim or {}
        lines.append(
            f"主推剂量口径：{winner_claim.get('normalized_dose_text', '')}（{winner.edition_id} 第{winner.section_tag}条，"
            f"原文偏移[{winner.quote['char_start']},{winner.quote['char_end']})，摘录与原文逐字对齐）。"
        )
        return lines

    @staticmethod
    def _tie_rationale(
        policy: AdjudicationPolicy,
        *,
        group_key: tuple[str, str, str],
        candidates: list[ConflictCandidate],
        tie_reason: str,
    ) -> list[str]:
        versions = "、".join(f"{c.edition_id}第{c.section_tag}条({c.primary_claim.get('normalized_dose_text', '') if c.primary_claim else '?'})" for c in candidates)
        return [
            f"冲突组 {group_key[0]}/{group_key[1]}/{group_key[2]} 的候选条款在全部实质裁决维度上持平（{tie_reason}）：{versions}。",
            f"裁决口径 {policy.policy_version} 规定：实质不可区分时不得由 clause_id 等兜底键强行指定临床剂量；"
            "系统并列呈现全部逐字条款并触发窄口径升级，转高年资医师复核后再执行。",
        ]

    @staticmethod
    def _build_summary(policy: AdjudicationPolicy, groups: Sequence[ConflictGroup]) -> str:
        if not groups:
            return "未检测到同病症多条款剂量口径冲突。"
        parts: list[str] = []
        for group in groups:
            if group.decision == policy.response_caliber.get("decision_escalate", "ESCALATE_SENIOR_REVIEW"):
                parts.append(f"{group.drug_label}@{group.stratum_label}：实质维度持平，已并列条款并升级高年资复核（{group.decision_code}）")
            else:
                winner = next((c for c in group.candidates if c.is_selected_main), None)
                dose = (winner.primary_claim or {}).get("normalized_dose_text", "") if winner else ""
                parts.append(
                    f"{group.drug_label}@{group.stratum_label}：主推 {group.selected_edition_id} 第{winner.section_tag if winner else '?'}条 {dose}"
                    f"（{group.decision_code}，口径 {policy.policy_version}）；{len(group.candidates)}条冲突条款已并列核验"
                )
        return "；".join(parts) + "。"

    @staticmethod
    def _reproducibility_key(report: ConflictAdjudicationReport) -> str:
        compact_groups = []
        for group in report.groups:
            compact_groups.append(
                {
                    "group_id": group.group_id,
                    "decision": group.decision,
                    "decision_code": group.decision_code,
                    "selected_clause_id": group.selected_clause_id,
                    "candidates": [
                        {
                            "clause_id": c.clause_id,
                            "edition_id": c.edition_id,
                            "quote_span": [c.quote.get("char_start"), c.quote.get("char_end")],
                            "quote_sha256": canonical_sha256(c.quote.get("quoted_excerpt", "")),
                            "primary_dose": (c.primary_claim or {}).get("normalized_dose_text"),
                            "features": c.features,
                            "precedence_key": c.precedence_key,
                        }
                        for c in group.candidates
                    ],
                }
            )
        reproducibility_seed = {
            "policy_version": report.policy_version,
            "policy_digest": report.policy_digest,
            "query_text": report.query_text,
            "groups": compact_groups,
        }
        return f"RC-{canonical_sha256(reproducibility_seed)[:20]}"
