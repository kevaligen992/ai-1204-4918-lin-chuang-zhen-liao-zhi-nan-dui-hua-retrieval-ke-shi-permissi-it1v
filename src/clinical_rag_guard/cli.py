"""End-to-end clinical RAG orchestrator and CLI entry point (demo, degraded, ask, revoke, ledger)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from clinical_rag_guard.clinical_hybrid_search import (
    ClinicalHybridSearchService,
    HybridSearchConfig,
)
from clinical_rag_guard.clinical_rag_ledger import (
    ClinicalRagLedgerService,
    LedgerPolicyConfig,
)
from clinical_rag_guard.conflict_adjudication import (
    AdjudicationPolicyStore,
    ConflictAdjudicationService,
    IdempotencyConflictError,
)
from clinical_rag_guard.core.guideline_wal_db import (
    GuidelineWalDb,
    canonical_sha256,
    load_clinical_policy,
)
from clinical_rag_guard.dept_acl_prefilter import (
    DeptAclPrefilterService,
    DoctorIdentity,
)
from clinical_rag_guard.dialogue_coref_resolver import (
    CorefConfig,
    DialogueCorefResolverService,
    DialogueTurn,
)
from clinical_rag_guard.edition_revocation_hub import (
    EditionRevocationHubService,
    GuidelineEditionRecord,
)
from clinical_rag_guard.evidence_cross_reranker import (
    EvidenceCrossRerankerService,
    RerankerConfig,
)
from clinical_rag_guard.guideline_clause_splitter import (
    ClauseSpan,
    GuidelineClauseSplitterService,
    SplitterConfig,
)


def default_sample_dir() -> Path:
    """Resolve sample_data directory from env var or repository root."""
    env_dir = os.environ.get("CLINICAL_RAG_SAMPLE_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    return Path(__file__).resolve().parents[2] / "sample_data"


class ClinicalRagPipeline:
    """Orchestrates M1..M7 services over a shared SQLite WAL database."""

    def __init__(
        self,
        *,
        db_path: str | Path = ":memory:",
        policy_path: str | Path | None = None,
        sample_dir: str | Path | None = None,
        conflict_policy_dir: str | Path | None = None,
        conflict_policy_seed: str | Path | None = None,
    ) -> None:
        self.policy = load_clinical_policy(policy_path)
        self.sample_dir = Path(sample_dir) if sample_dir is not None else default_sample_dir()
        self.db = GuidelineWalDb(db_path)

        self.splitter = GuidelineClauseSplitterService(
            SplitterConfig.from_dict(self.policy.get("splitter"))
        )
        self.coref = DialogueCorefResolverService(
            CorefConfig.from_dict(self.policy.get("coref"))
        )
        acl_cfg = self.policy.get("acl", {})
        self.acl = DeptAclPrefilterService(
            self.db,
            default_effect=str(acl_cfg.get("default_effect", "DENY")),
            deny_overrides_allow=bool(acl_cfg.get("deny_overrides_allow_at_same_priority", True)),
        )
        rev_cfg = self.policy.get("revocation", {})
        self.edition_hub = EditionRevocationHubService(
            self.db,
            code_version=str(rev_cfg.get("code_version", "clinical-rag-guard-0.1.0")),
            block_overlap_editions=bool(rev_cfg.get("block_overlap_editions", True)),
        )
        self.hybrid_search = ClinicalHybridSearchService(
            acl_service=self.acl,
            edition_hub=self.edition_hub,
            config=HybridSearchConfig.from_dict(self.policy.get("hybrid_search")),
        )
        self.reranker = EvidenceCrossRerankerService(
            RerankerConfig.from_dict(self.policy.get("reranker"))
        )
        self.ledger = ClinicalRagLedgerService(
            self.db,
            policy=LedgerPolicyConfig.from_dict(self.policy.get("ledger")),
        )
        # M8 versioned conflict adjudication caliber + calibration store.
        resolved_policy_dir = conflict_policy_dir
        if resolved_policy_dir is None and not os.environ.get("CLINICAL_RAG_CONFLICT_POLICY_DIR"):
            db_path_text = str(db_path)
            if db_path_text != ":memory:":
                resolved_policy_dir = Path(db_path_text).expanduser().parent / "conflict_policy"
        self.conflict_policy_store = AdjudicationPolicyStore(
            base_dir=resolved_policy_dir,
            seed_path=conflict_policy_seed,
        )
        self.conflict_adjudicator = ConflictAdjudicationService(policy_store=self.conflict_policy_store)
        self._bootstrapped = False

    def bootstrap_sample_corpus(self, *, force: bool = False) -> dict[str, Any]:
        """Load sample ACL policies and guideline editions into WAL and index offset-aligned clauses."""
        if self._bootstrapped and not force:
            return {
                "editions_loaded": len(self.edition_hub.list_editions()),
                "acl_rules_loaded": len(self.acl.list_rules()),
                "acl_digest": self.acl.compute_acl_digest(),
                "edition_digest": self.edition_hub.compute_edition_digest(),
            }

        acl_path = self.sample_dir / "department_acl_policies.json"
        corpus_path = self.sample_dir / "guideline_editions_corpus.json"
        acl_payload = json.loads(acl_path.read_text(encoding="utf-8"))
        corpus_payload = json.loads(corpus_path.read_text(encoding="utf-8"))

        acl_digest = self.acl.load_rules_from_dicts(acl_payload["rules"])
        editions_raw = corpus_payload["editions"]
        for ed_raw in editions_raw:
            record = GuidelineEditionRecord.from_dict(ed_raw)
            if self.edition_hub.get_edition(record.edition_id) is None:
                self.edition_hub.register_edition(record)

        indexed_clauses = self.rebuild_clause_index()
        self._bootstrapped = True
        return {
            "editions_loaded": len(self.edition_hub.list_editions()),
            "acl_rules_loaded": len(self.acl.list_rules()),
            "clauses_indexed": indexed_clauses,
            "acl_digest": acl_digest,
            "edition_digest": self.edition_hub.compute_edition_digest(),
        }

    def rebuild_clause_index(self) -> int:
        """Split all persisted guideline editions via M1 and index clauses in M4."""
        clauses: list[ClauseSpan] = []
        for ed in self.edition_hub.list_editions():
            report = self.splitter.split_guideline_edition(
                edition_id=ed.edition_id,
                guideline_code=ed.guideline_code,
                department=ed.department,
                clearance_level=ed.clearance_level,
                raw_body=ed.body,
                historical_exposure_rank=ed.historical_exposure_rank,
            )
            clauses.extend(report.clauses)
        return self.hybrid_search.index_clauses(clauses)

    @staticmethod
    def consultation_fingerprint(
        *,
        doctor: DoctorIdentity,
        turns: list[DialogueTurn],
        query_timestamp: str,
        session_id: str,
    ) -> str:
        """Canonical fingerprint of one consultation form payload (retry mismatch guard)."""
        return canonical_sha256(
            {
                "session_id": session_id,
                "doctor_id": doctor.doctor_id,
                "department": doctor.department,
                "rank": doctor.rank,
                "granted_clearances": list(doctor.granted_clearances),
                "query_timestamp": query_timestamp,
                "turns": [{"turn_id": t.turn_id, "speaker": t.speaker, "text": t.text} for t in turns],
            }
        )

    @staticmethod
    def build_idempotency_key(doctor: DoctorIdentity, consultation_id: str | None, idempotency_key: str | None) -> str | None:
        """Scope a client-supplied form id to the doctor so form ids cannot collide across users."""
        if idempotency_key:
            return str(idempotency_key)
        if consultation_id:
            return f"{doctor.doctor_id}::{consultation_id}"
        return None

    @staticmethod
    def compose_adjudication_text(turns: list[DialogueTurn], resolved: Any) -> str:
        """Full dialogue text for conflict detection (carries patient strata from history)."""
        joined = " ".join(str(t.text) for t in turns if getattr(t, "text", ""))
        return joined or getattr(resolved, "rewritten_query", "")

    def adjudicate_query(
        self,
        *,
        resolved: Any,
        search_resp: Any,
        answer_bundle: Any,
        query_text: str | None = None,
    ) -> Any:
        """Run M8 conflict adjudication over the authorized active search hits."""
        edition_meta = {ed.edition_id: ed for ed in self.edition_hub.list_editions()}
        return self.conflict_adjudicator.adjudicate(
            query_text=query_text or resolved.rewritten_query,
            hits=search_resp.hits,
            reranked_items=answer_bundle.ranked_evidence,
            edition_meta=edition_meta,
            resolved=resolved,
        )

    def ask_dialogue(
        self,
        *,
        session_id: str,
        doctor: DoctorIdentity,
        turns: list[DialogueTurn],
        query_timestamp: str = "2026-06-15T12:00:00Z",
        consultation_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Run full M2 -> M3/M5/M4 -> M6 -> M8 -> M7 pipeline and return traceable receipt.

        A non-empty ``consultation_id``/``idempotency_key`` identifies one consultation
        form. Retries with the same key return the already-persisted receipt and never
        append a second ledger row or duplicate interception events.
        """
        idem_key = self.build_idempotency_key(doctor, consultation_id, idempotency_key)
        fingerprint = self.consultation_fingerprint(
            doctor=doctor,
            turns=turns,
            query_timestamp=query_timestamp,
            session_id=session_id,
        )
        if idem_key:
            existing = self.ledger.get_receipt_by_idempotency_key(idem_key)
            if existing is not None:
                stored_fp = str(existing.get("request_fingerprint", "") or "")
                if stored_fp and stored_fp != fingerprint:
                    raise IdempotencyConflictError(idem_key, stored_fp, fingerprint)
                return {
                    "receipt": existing,
                    "coref": None,
                    "search": None,
                    "rerank": None,
                    "conflict_adjudication": existing.get("conflict_adjudication"),
                    "idempotent_replay": True,
                    "idempotency_key": idem_key,
                    "ledger_row_count_for_key": self.ledger.count_receipts_by_idempotency_key(idem_key),
                }

        resolved = self.coref.resolve_dialogue(session_id=session_id, turns=turns)
        search_text = self.coref.compose_search_text(resolved)
        snapshot = self.edition_hub.snapshot_at(query_timestamp)
        search_resp = self.hybrid_search.search(
            doctor=doctor,
            query_text=search_text,
            query_timestamp=query_timestamp,
        )
        answer_bundle = self.reranker.rerank_and_answer(
            query_text=search_text,
            hits=search_resp.hits,
            snapshot=snapshot,
            clinical_domain_signal=resolved.clinical_domain_signal,
        )

        conflict_report = self.adjudicate_query(
            resolved=resolved,
            search_resp=search_resp,
            answer_bundle=answer_bundle,
            query_text=self.compose_adjudication_text(turns, resolved),
        )

        # Append the side-by-side conflict ruling to the receipt answer text while
        # keeping the M6 bundle (and its verified citations) as the citation source.
        receipt_bundle = answer_bundle
        if conflict_report.detected and conflict_report.receipt_section:
            import dataclasses

            receipt_bundle = dataclasses.replace(
                answer_bundle,
                answer_text=f"{answer_bundle.answer_text}\n{conflict_report.receipt_section}",
            )

        receipt = self.ledger.record_qa_receipt(
            doctor=doctor,
            resolved_query=resolved,
            search_response=search_resp,
            snapshot=snapshot,
            answer_bundle=receipt_bundle,
            idempotency_key=idem_key,
            request_fingerprint=fingerprint if idem_key else None,
            conflict_report=conflict_report,
        )
        return {
            "receipt": receipt.to_dict(),
            "coref": resolved.to_dict(),
            "search": search_resp.to_dict(),
            "rerank": answer_bundle.to_dict(),
            "conflict_adjudication": conflict_report.to_dict(),
            "idempotent_replay": False,
            "idempotency_key": idem_key,
            "ledger_row_count_for_key": (
                self.ledger.count_receipts_by_idempotency_key(idem_key) if idem_key else None
            ),
        }

    def run_demo_suite(self) -> dict[str, Any]:
        """Execute normal multi-turn doctor dialogues against sample corpus."""
        boot = self.bootstrap_sample_corpus()
        dlg_path = self.sample_dir / "doctor_multi_turn_dialogues.json"
        dialogues = json.loads(dlg_path.read_text(encoding="utf-8"))["dialogues"]

        results: list[dict[str, Any]] = []
        for item in dialogues:
            doctor = DoctorIdentity.from_dict(item["doctor"])
            turns = [DialogueTurn.from_dict(t, idx) for idx, t in enumerate(item["turns"], 1)]
            outcome = self.ask_dialogue(
                session_id=str(item["session_id"]),
                doctor=doctor,
                turns=turns,
                query_timestamp=str(item["query_timestamp"]),
            )
            receipt = outcome["receipt"]
            cited_editions = sorted({c["edition_id"] for c in receipt["citations"]})
            results.append(
                {
                    "session_id": item["session_id"],
                    "doctor_id": doctor.doctor_id,
                    "department": doctor.department,
                    "resolved_query": receipt["resolved_query"],
                    "decision_status": receipt["decision_status"],
                    "calibrated_confidence": receipt["calibrated_confidence"],
                    "cited_editions": cited_editions,
                    "expected_active_edition": item["expected_active_edition"],
                    "forbidden_revoked_edition": item["forbidden_revoked_edition"],
                    "zero_leakage_verified": receipt["leakage_report"]["passed"],
                    "interception_counts": receipt["interception_counts"],
                    "receipt_id": receipt["receipt_id"],
                }
            )
        return {
            "mode": "demo",
            "bootstrap": boot,
            "dialogue_count": len(results),
            "all_zero_leakage_verified": all(r["zero_leakage_verified"] for r in results),
            "results": results,
        }

    def run_degraded_suite(self) -> dict[str, Any]:
        """Execute degraded security, revocation, OOD, Unicode offset, and numerical stability scenarios."""
        boot = self.bootstrap_sample_corpus()
        deg_path = self.sample_dir / "degraded_clinical_scenarios.json"
        evt_path = self.sample_dir / "edition_revocation_events.json"
        scenarios = json.loads(deg_path.read_text(encoding="utf-8"))["scenarios"]
        events = json.loads(evt_path.read_text(encoding="utf-8"))["events"]

        checks: list[dict[str, Any]] = []
        for sc in scenarios:
            sid = sc["scenario_id"]
            if sid in {"DEG-01-UNAUTHORIZED-DEPT", "DEG-02-REVOKED-EDITION-TRAP", "DEG-03-OOD-NON-CLINICAL"}:
                doctor = DoctorIdentity.from_dict(sc["doctor"])
                turns = [DialogueTurn.from_dict(t, idx) for idx, t in enumerate(sc["turns"], 1)]
                outcome = self.ask_dialogue(
                    session_id=sid,
                    doctor=doctor,
                    turns=turns,
                    query_timestamp=str(sc["query_timestamp"]),
                )
                receipt = outcome["receipt"]
                checks.append(
                    {
                        "scenario_id": sid,
                        "decision_status": receipt["decision_status"],
                        "abstained": receipt["abstained"],
                        "calibrated_confidence": receipt["calibrated_confidence"],
                        "ood_distance": receipt["ood_distance"],
                        "cited_editions": sorted({c["edition_id"] for c in receipt["citations"]}),
                        "zero_leakage_verified": receipt["leakage_report"]["passed"],
                        "interception_counts": receipt["interception_counts"],
                    }
                )
            elif sid == "DEG-04-UNICODE-OFFSET-TRAP":
                raw_text = str(sc["raw_text"])
                report = self.splitter.split_guideline_edition(
                    edition_id="GL-UNICODE-CHECK",
                    guideline_code="GL-UNICODE",
                    department="ENDOCRINOLOGY",
                    clearance_level="PUBLIC",
                    raw_body=raw_text,
                )
                checks.append(
                    {
                        "scenario_id": sid,
                        "alignment_verified": report.alignment_verified,
                        "clause_count": len(report.clauses),
                        "dosage_tokens": [
                            t.to_dict() for c in report.clauses for t in c.dosage_tokens
                        ],
                    }
                )
            elif sid == "DEG-05-EXTREME-LOGITS-AND-SCALE":
                logits = [float(x) for x in sc["extreme_logits"]]
                scale_factor = float(sc["scale_factor"])
                norm_res = self.hybrid_search.normalize_extreme_logits(logits)
                doctor = DoctorIdentity(
                    doctor_id="DOC-CARD-102",
                    department="CARDIOLOGY",
                    rank="ATTENDING",
                    granted_clearances=("PUBLIC", "DEPT_INTERNAL"),
                )
                r1 = self.hybrid_search.search(
                    doctor=doctor,
                    query_text="利伐沙班 CrCl 减量",
                    query_timestamp="2026-06-15T12:00:00Z",
                    bm25_scale_override=1.0,
                )
                r2 = self.hybrid_search.search(
                    doctor=doctor,
                    query_text="利伐沙班 CrCl 减量",
                    query_timestamp="2026-06-15T12:00:00Z",
                    bm25_scale_override=scale_factor,
                )
                order_1 = [h.clause.clause_id for h in r1.hits]
                order_2 = [h.clause.clause_id for h in r2.hits]
                checks.append(
                    {
                        "scenario_id": sid,
                        "logsumexp": round(norm_res["logsumexp"], 6),
                        "probability_sum": round(norm_res["probability_sum"], 6),
                        "scale_invariance_verified": order_1 == order_2,
                        "top_clause_id": order_1[0] if order_1 else "",
                    }
                )

        lifecycle_checks: list[dict[str, Any]] = []
        for evt in events:
            etype = evt["event_type"]
            if etype == "REGISTER_OVERLAP_CANDIDATE":
                rec = GuidelineEditionRecord.from_dict(evt["edition"])
                mut = self.edition_hub.register_edition(rec)
                lifecycle_checks.append(
                    {
                        "event_id": evt["event_id"],
                        "status_code": mut.status_code,
                        "accepted": mut.accepted,
                        "conflict_count": len(mut.conflicts),
                    }
                )
            elif etype == "OPTIMISTIC_LOCK_STALE_UPDATE":
                mut = self.edition_hub.revoke_edition(
                    edition_id=str(evt["edition_id"]),
                    expected_row_version=int(evt["expected_row_version"]),
                    reason=str(evt["reason"]),
                )
                lifecycle_checks.append(
                    {
                        "event_id": evt["event_id"],
                        "status_code": mut.status_code,
                        "accepted": mut.accepted,
                        "current_row_version": mut.row_version,
                    }
                )
            elif etype == "REVOKE_EDITION":
                doctor = DoctorIdentity(
                    doctor_id="DOC-ENDO-205",
                    department="ENDOCRINOLOGY",
                    rank="RESIDENT",
                    granted_clearances=("PUBLIC", "DEPT_INTERNAL"),
                )
                before_hit = self.hybrid_search.search(
                    doctor=doctor,
                    query_text="二甲双胍 eGFR SGLT2i",
                    query_timestamp="2026-06-15T12:00:00Z",
                )
                mut = self.edition_hub.revoke_edition(
                    edition_id=str(evt["edition_id"]),
                    expected_row_version=int(evt["expected_row_version"]),
                    reason=str(evt["reason"]),
                )
                after_hit = self.hybrid_search.search(
                    doctor=doctor,
                    query_text="二甲双胍 eGFR SGLT2i",
                    query_timestamp="2026-06-15T12:00:00Z",
                )
                after_editions = {h.clause.edition_id for h in after_hit.hits}
                lifecycle_checks.append(
                    {
                        "event_id": evt["event_id"],
                        "status_code": mut.status_code,
                        "accepted": mut.accepted,
                        "cache_key_changed": before_hit.cache_key != after_hit.cache_key,
                        "cache_hit_after_revoke": after_hit.cache_hit,
                        "revoked_edition_absent_after_revoke": str(evt["edition_id"]) not in after_editions,
                    }
                )

        return {
            "mode": "degraded",
            "bootstrap": boot,
            "scenario_checks": checks,
            "lifecycle_checks": lifecycle_checks,
            "cache_stats": self.hybrid_search.cache_stats(),
        }

    def run_conflict_suite(self) -> dict[str, Any]:
        """Run M8 conflict-dose adjudication cases plus consultation retry idempotency proof."""
        boot = self.bootstrap_sample_corpus()
        cases_path = self.sample_dir / "conflict_adjudication_cases.json"
        payload = json.loads(cases_path.read_text(encoding="utf-8"))
        cases = payload.get("cases", [])

        policy = self.conflict_policy_store.load_active()
        checks: list[dict[str, Any]] = []
        for case in cases:
            doctor = DoctorIdentity.from_dict(case["doctor"])
            turns = [DialogueTurn.from_dict(t, idx) for idx, t in enumerate(case["turns"], 1)]
            consultation_id = str(case["consultation_id"])
            first = self.ask_dialogue(
                session_id=str(case.get("session_id", case["case_id"])),
                doctor=doctor,
                turns=turns,
                query_timestamp=str(case["query_timestamp"]),
                consultation_id=consultation_id,
            )
            first_receipt = first["receipt"]
            first_report = first["conflict_adjudication"] or {}
            row_count_after_first = self.ledger.count_receipts_by_idempotency_key(
                f"{doctor.doctor_id}::{consultation_id}"
            )

            # Exact retry of the same consultation form: must replay the same receipt.
            second = self.ask_dialogue(
                session_id=str(case.get("session_id", case["case_id"])),
                doctor=doctor,
                turns=turns,
                query_timestamp=str(case["query_timestamp"]),
                consultation_id=consultation_id,
            )
            second_receipt = second["receipt"]
            row_count_after_retry = self.ledger.count_receipts_by_idempotency_key(
                f"{doctor.doctor_id}::{consultation_id}"
            )

            # Determinism: re-run adjudication on the same evidence and compare key.
            resolved = self.coref.resolve_dialogue(
                session_id=str(case.get("session_id", case["case_id"])), turns=turns
            )
            search_text = self.coref.compose_search_text(resolved)
            snapshot = self.edition_hub.snapshot_at(str(case["query_timestamp"]))
            search_resp = self.hybrid_search.search(
                doctor=doctor,
                query_text=search_text,
                query_timestamp=str(case["query_timestamp"]),
            )
            bundle = self.reranker.rerank_and_answer(
                query_text=search_text,
                hits=search_resp.hits,
                snapshot=snapshot,
                clinical_domain_signal=resolved.clinical_domain_signal,
            )
            replay_report = self.adjudicate_query(
                resolved=resolved,
                search_resp=search_resp,
                answer_bundle=bundle,
                query_text=self.compose_adjudication_text(turns, resolved),
            )

            alignment_ok = True
            alignment_details: list[dict[str, Any]] = []
            for group in first_report.get("groups", []):
                for cand in group.get("candidates", []):
                    quote = cand.get("quote", {})
                    edition = self.edition_hub.get_edition(cand["edition_id"])
                    body = edition.body if edition is not None else None
                    from clinical_rag_guard.core.verbatim_quotes import verify_quote_offsets

                    ok = verify_quote_offsets(
                        quoted_excerpt=quote.get("quoted_excerpt", ""),
                        char_start=int(quote.get("char_start", 0)),
                        char_end=int(quote.get("char_end", 0)),
                        edition_body=body,
                    )
                    alignment_ok = alignment_ok and ok and bool(cand.get("quote_alignment_verified"))
                    alignment_details.append(
                        {
                            "clause_id": cand["clause_id"],
                            "span": [quote.get("char_start"), quote.get("char_end")],
                            "verified": ok,
                            "truncated": bool(quote.get("truncated")),
                        }
                    )

            expect = case.get("expect", {})
            groups = first_report.get("groups", [])
            selected_group = next((g for g in groups if g.get("selected_edition_id")), None)
            selected_edition = selected_group["selected_edition_id"] if selected_group else ""
            selected_section = ""
            if selected_group:
                winner_cand = next(
                    (c for c in selected_group.get("candidates", []) if c.get("is_selected_main")),
                    None,
                )
                selected_section = winner_cand.get("section_tag", "") if winner_cand else ""
            expectation_met = (
                (not expect.get("conflict_detected") or first_report.get("detected") is True)
                and (not expect.get("selected_edition_id") or selected_edition == expect["selected_edition_id"])
                and (not expect.get("selected_section_tag") or selected_section == expect["selected_section_tag"])
                and (
                    not expect.get("opposing_edition_id")
                    or any(
                        c.get("edition_id") == expect["opposing_edition_id"]
                        for g in groups
                        for c in g.get("candidates", [])
                    )
                )
            )
            checks.append(
                {
                    "case_id": case["case_id"],
                    "consultation_id": consultation_id,
                    "receipt_id": first_receipt["receipt_id"],
                    "retry_receipt_id": second_receipt["receipt_id"],
                    "retry_is_replay": bool(second.get("idempotent_replay")),
                    "same_evidence_on_retry": first_receipt["receipt_id"] == second_receipt["receipt_id"],
                    "ledger_rows_for_form": row_count_after_retry,
                    "ledger_row_count_after_first": row_count_after_first,
                    "no_duplicate_ledger_record": row_count_after_first == 1 and row_count_after_retry == 1,
                    "conflict_detected": first_report.get("detected", False),
                    "posture": first_report.get("posture"),
                    "group_count": first_report.get("group_count", 0),
                    "selected_edition_id": selected_edition,
                    "selected_section_tag": selected_section,
                    "expected_selected_edition": expect.get("selected_edition_id", ""),
                    "selection_matches_expectation": (
                        not expect.get("selected_edition_id")
                        or selected_edition == expect["selected_edition_id"]
                    ),
                    "expectation_met": expectation_met,
                    "decision_codes": [g.get("decision_code") for g in groups],
                    "policy_version": first_report.get("policy_version"),
                    "policy_digest": first_report.get("policy_digest"),
                    "reproducibility_key": first_report.get("reproducibility_key"),
                    "recompute_reproducibility_key": replay_report.reproducibility_key,
                    "policy_caliber_reproducible": (
                        first_report.get("reproducibility_key") == replay_report.reproducibility_key
                        and first_report.get("policy_digest") == replay_report.policy_digest
                    ),
                    "quote_alignment_ok": alignment_ok,
                    "quote_alignment_details": alignment_details,
                    "zero_leakage_verified": first_receipt["leakage_report"]["passed"],
                }
            )

        return {
            "mode": "conflicts",
            "bootstrap": boot,
            "active_policy": {
                "policy_version": policy.policy_version,
                "policy_sequence": policy.policy_sequence,
                "policy_digest": policy.digest,
                "store_root": str(self.conflict_policy_store.root),
            },
            "case_count": len(checks),
            "all_expectations_met": all(c["expectation_met"] for c in checks),
            "all_retry_idempotent": all(c["same_evidence_on_retry"] and c["no_duplicate_ledger_record"] for c in checks),
            "all_quotes_aligned": all(c["quote_alignment_ok"] for c in checks),
            "all_calibers_reproducible": all(c["policy_caliber_reproducible"] for c in checks),
            "checks": checks,
        }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical_rag_guard.cli",
        description="Clinical guideline conversational RAG with ACL pre-filtering and edition revocation",
    )
    parser.add_argument("--db", default=":memory:", help="SQLite WAL database path (default :memory:)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run normal multi-turn doctor consultation suite")
    sub.add_parser("degraded", help="Run degraded ACL, revocation, OOD, Unicode, and numeric stability suite")
    sub.add_parser("conflicts", help="Run M8 same-condition dose conflict adjudication and retry idempotency suite")

    policy_p = sub.add_parser("policy", help="Inspect, activate, or rollback versioned conflict adjudication policy")
    policy_sub = policy_p.add_subparsers(dest="policy_command", required=True)
    policy_sub.add_parser("list", help="List registered conflict policy versions and active pointer")
    policy_show = policy_sub.add_parser("show", help="Show the active conflict adjudication policy document")
    policy_show.add_argument("--version", default="", help="Show a specific registered version")
    policy_act = policy_sub.add_parser("activate", help="Activate a registered conflict policy version")
    policy_act.add_argument("--version", required=True)
    policy_act.add_argument("--reason", default="CLI manual activation")
    policy_rb = policy_sub.add_parser("rollback", help="Roll back to an earlier conflict policy version")
    policy_rb.add_argument("--version", default="", help="Target version (default: previous active version)")
    policy_rb.add_argument("--reason", default="CLI rollback")

    ask_p = sub.add_parser("ask", help="Execute a doctor consultation query and emit traceable Q&A receipt")
    ask_p.add_argument("--session-id", default="CLI-SESSION-001")
    ask_p.add_argument("--consultation-id", default="", help="Stable consultation form id for retry idempotency")
    ask_p.add_argument("--idempotency-key", default="", help="Explicit idempotency key (overrides consultation-id)")
    ask_p.add_argument("--doctor-id", default="DOC-CARD-102")
    ask_p.add_argument("--department", default="CARDIOLOGY")
    ask_p.add_argument("--rank", default="ATTENDING")
    ask_p.add_argument("--clearances", default="PUBLIC,DEPT_INTERNAL")
    ask_p.add_argument("--timestamp", default="2026-06-15T12:00:00Z")
    ask_p.add_argument("--query", default="")
    ask_p.add_argument("--turns-json", default="")

    rev_p = sub.add_parser("revoke", help="Revoke a clinical guideline edition with optimistic locking")
    rev_p.add_argument("--edition-id", required=True)
    rev_p.add_argument("--expected-version", type=int, required=True)
    rev_p.add_argument("--reason", default="Manual clinical safety revocation")

    led_p = sub.add_parser("ledger", help="Inspect persisted Q&A evidence receipts and optionally export JSON")
    led_p.add_argument("--limit", type=int, default=20)
    led_p.add_argument("--export-json", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning structured JSON on stdout."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    pipeline = ClinicalRagPipeline(db_path=args.db)

    if args.command == "demo":
        payload = pipeline.run_demo_suite()
    elif args.command == "degraded":
        payload = pipeline.run_degraded_suite()
    elif args.command == "conflicts":
        payload = pipeline.run_conflict_suite()
    elif args.command == "policy":
        store = pipeline.conflict_policy_store
        if args.policy_command == "list":
            active = store.read_active_pointer()
            payload = {
                "mode": "policy-list",
                "store_root": str(store.root),
                "active_pointer": active,
                "versions": [info.to_dict() for info in store.list_versions()],
                "activation_log": store.activation_log(limit=50),
            }
        elif args.policy_command == "show":
            if args.version:
                policy = store._read_version(args.version)  # noqa: SLF001 - CLI admin surface
            else:
                policy = store.load_active()
            payload = {"mode": "policy-show", "policy": policy.to_dict()}
        elif args.policy_command == "activate":
            policy = store.activate(args.version, reason=args.reason)
            payload = {"mode": "policy-activate", "policy": policy.to_dict(), "active_pointer": store.read_active_pointer()}
        elif args.policy_command == "rollback":
            policy = store.rollback(args.version or None, reason=args.reason)
            payload = {"mode": "policy-rollback", "policy": policy.to_dict(), "active_pointer": store.read_active_pointer()}
        else:  # pragma: no cover - argparse required=True guards this
            parser.error(f"Unknown policy command: {args.policy_command}")
            return 2
    elif args.command == "ask":
        pipeline.bootstrap_sample_corpus()
        clearances = tuple(c.strip().upper() for c in args.clearances.split(",") if c.strip())
        doctor = DoctorIdentity(
            doctor_id=args.doctor_id,
            department=args.department.upper(),
            rank=args.rank.upper(),
            granted_clearances=clearances or ("PUBLIC",),
        )
        if args.turns_json:
            raw_turns = json.loads(args.turns_json)
            turns = [DialogueTurn.from_dict(t, idx) for idx, t in enumerate(raw_turns, 1)]
        else:
            turns = [DialogueTurn(turn_id=1, speaker="doctor", text=args.query or "利伐沙班CrCl 38 mL/min怎么减量？")]
        try:
            payload = pipeline.ask_dialogue(
                session_id=args.session_id,
                doctor=doctor,
                turns=turns,
                query_timestamp=args.timestamp,
                consultation_id=args.consultation_id or None,
                idempotency_key=args.idempotency_key or None,
            )
        except IdempotencyConflictError as exc:
            payload = {"error": "IDEMPOTENCY_KEY_PAYLOAD_MISMATCH", "detail": str(exc), "idempotency_key": exc.idempotency_key}
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 2
    elif args.command == "revoke":
        pipeline.bootstrap_sample_corpus()
        mut = pipeline.edition_hub.revoke_edition(
            edition_id=args.edition_id,
            expected_row_version=args.expected_version,
            reason=args.reason,
        )
        payload = {"mode": "revoke", "mutation": mut.to_dict()}
    elif args.command == "ledger":
        if args.db == ":memory:":
            pipeline.run_demo_suite()
        receipts = pipeline.ledger.list_receipts(limit=args.limit)
        events = [e.to_dict() for e in pipeline.ledger.list_interception_events(limit=args.limit * 5)]
        payload = {
            "mode": "ledger",
            "receipt_count": len(receipts),
            "interception_event_count": len(events),
            "receipts": receipts,
        }
        if args.export_json:
            summary = pipeline.ledger.export_ledger_json(args.export_json, limit=args.limit)
            payload["export"] = summary.to_dict()
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
