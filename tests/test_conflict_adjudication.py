"""Tests for M8 conflict dose adjudication, verbatim offset alignment, versioned policy persistence, and consultation idempotency."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from clinical_rag_guard.api import dispatch
from clinical_rag_guard.cli import ClinicalRagPipeline
from clinical_rag_guard.clinical_hybrid_search.contracts import RetrievedClauseHit
from clinical_rag_guard.conflict_adjudication import (
    AdjudicationPolicyStore,
    ConflictAdjudicationService,
    IdempotencyConflictError,
    PolicyIntegrityError,
    PolicyVersionNotFound,
)
from clinical_rag_guard.conflict_adjudication.contracts import AdjudicationPolicy
from clinical_rag_guard.core.verbatim_quotes import (
    build_clause_head_quote,
    build_context_quote,
    verify_quote_offsets,
)
from clinical_rag_guard.dept_acl_prefilter import DoctorIdentity
from clinical_rag_guard.dialogue_coref_resolver import DialogueTurn
from clinical_rag_guard.evidence_cross_reranker import EvidenceCrossRerankerService, RerankerConfig
from clinical_rag_guard.guideline_clause_splitter.contracts import ClauseSpan

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = REPO_ROOT / "sample_data"
SEED_POLICY_PATH = REPO_ROOT / "configs" / "conflict_adjudication_policy.json"
CASE_ID = "CFL-AF-RIVAROXABAN-CRCL38"
FORM_ID = "FORM-ER-AF-20261206-0001"
R1_VERSION = "2026.12.06-r1"
SELECTED_EDITION = "GL-CARD-AF-2025-V2"
OPPOSING_EDITION = "GL-CARD-AF-DOSE-2026-V1"


def load_conflict_case() -> dict:
    payload = json.loads((SAMPLE_DIR / "conflict_adjudication_cases.json").read_text(encoding="utf-8"))
    return next(c for c in payload["cases"] if c["case_id"] == CASE_ID)


def case_turns(case: dict) -> list[DialogueTurn]:
    return [DialogueTurn.from_dict(t, idx) for idx, t in enumerate(case["turns"], 1)]


def make_pipeline(tmp_dir: Path, *, db_path: str | Path = ":memory:") -> ClinicalRagPipeline:
    pipe = ClinicalRagPipeline(
        db_path=db_path,
        sample_dir=SAMPLE_DIR,
        conflict_policy_dir=tmp_dir / "policy",
        conflict_policy_seed=SEED_POLICY_PATH,
    )
    pipe.bootstrap_sample_corpus()
    return pipe


def synthetic_hit(clause: ClauseSpan) -> RetrievedClauseHit:
    return RetrievedClauseHit(
        clause=clause,
        bm25_score=4.0,
        dense_cosine=0.8,
        lexical_rank=1,
        dense_rank=1,
        rrf_raw_score=0.016,
        ips_weight=1.0,
        fused_score=0.017,
        normalized_relevance=0.9,
    )


class TestVerbatimQuoteAlignment(unittest.TestCase):
    """Excerpts must re-slice the original at the recorded offsets, including truncation."""

    def test_head_quote_truncation_uses_exact_subspan_offsets(self) -> None:
        body_prefix = "PREFIX-BODY-"  # 12 chars
        raw = (
            "1.2 利伐沙班剂量调整：CrCl 15-49 mL/min 减量至 15mg qd；"
            "合并高出血风险（HAS-BLED≥3分）或体重≤60kg且年龄≥80岁者需每3个月复查肾功能与血红蛋白。"
            + "后续长句用于触发截断边界，包含更多临床说明文字。" * 4
        )
        body = body_prefix + raw
        clause_start = len(body_prefix)
        self.assertGreater(len(raw), 160)

        quote = build_clause_head_quote(raw, clause_start, max_chars=60)
        self.assertTrue(quote.alignment_verified)
        self.assertLessEqual(len(quote.quoted_excerpt), 60 + 32)
        # The recorded span must slice back to exactly the excerpt in body coordinates.
        self.assertEqual(body[quote.char_start : quote.char_end], quote.quoted_excerpt)
        self.assertEqual(
            raw[quote.local_start : quote.local_end],
            quote.quoted_excerpt,
        )
        self.assertTrue(
            verify_quote_offsets(
                quoted_excerpt=quote.quoted_excerpt,
                char_start=quote.char_start,
                char_end=quote.char_end,
                edition_body=body,
            )
        )
        # Span length equals excerpt length (the old bug kept the full clause span).
        self.assertEqual(quote.char_end - quote.char_start, len(quote.quoted_excerpt))

    def test_context_quote_contains_focus_and_aligns_to_body(self) -> None:
        raw = (
            "5.1 利伐沙班剂量核对：非瓣膜性房颤患者CrCl 15-49 mL/min时仍推荐利伐沙班20mg qd，"
            "无需因肾功能下调常规减量；CrCl<15 mL/min不推荐使用。"
        )
        body_offset = 37
        body = "X" * body_offset + raw + "TAIL"
        focus = raw.index("20mg qd"), raw.index("20mg qd") + len("20mg qd")
        quote = build_context_quote(raw, body_offset, focus[0], focus[1], max_chars=240)
        self.assertIn("20mg qd", quote.quoted_excerpt)
        self.assertIn("CrCl 15-49", quote.quoted_excerpt)
        self.assertEqual(body[quote.char_start : quote.char_end], quote.quoted_excerpt)
        self.assertTrue(
            verify_quote_offsets(
                quoted_excerpt=quote.quoted_excerpt,
                char_start=quote.char_start,
                char_end=quote.char_end,
                clause_raw_text=raw,
                clause_char_start=body_offset,
            )
        )

    def test_m6_citation_with_long_clause_carries_matching_truncated_span(self) -> None:
        raw = (
            "1.2 利伐沙班剂量调整：CrCl 15-49 mL/min 减量至 15mg qd；"
            "合并高出血风险（HAS-BLED≥3分）或体重≤60kg且年龄≥80岁者需每3个月复查肾功能与血红蛋白指标并记录。"
            + "随访备注内容：" + "定期核对肌酐与血红蛋白数值并记录用药依从性。" * 3
        )
        clause_start = 42
        clause = ClauseSpan(
            clause_id="GL-LONG::C002",
            edition_id="GL-LONG",
            guideline_code="GL-LONG",
            department="CARDIOLOGY",
            clearance_level="DEPT_INTERNAL",
            section_tag="1.2",
            char_start=clause_start,
            char_end=clause_start + len(raw),
            raw_text=raw,
            normalized_text=raw,
        )
        service = EvidenceCrossRerankerService(RerankerConfig(max_quote_chars=60))
        snapshot = type(
            "Snap",
            (),
            {
                "active_edition_ids": ("GL-LONG",),
                "revoked_edition_ids": (),
                "out_of_window_edition_ids": (),
                "quarantined_edition_ids": (),
                "query_timestamp": "2026-12-06T08:30:00Z",
                "edition_digest": "d",
            },
        )()
        bundle = service.rerank_and_answer(
            query_text="利伐沙班 CrCl 15-49 mL/min 怎么减量 15mg qd",
            hits=(synthetic_hit(clause),),
            snapshot=snapshot,
            clinical_domain_signal=0.95,
        )
        self.assertFalse(bundle.abstained, bundle.abstain_reason)
        self.assertEqual(len(bundle.citations), 1)
        cit = bundle.citations[0]
        self.assertTrue(cit.verified)
        # Exact span/excerpt alignment in clause-translated coordinates.
        local_start = cit.char_start - clause_start
        local_end = cit.char_end - clause_start
        self.assertEqual(raw[local_start:local_end], cit.quoted_excerpt)
        self.assertEqual(cit.char_end - cit.char_start, len(cit.quoted_excerpt))
        self.assertLessEqual(len(cit.quoted_excerpt), 92)


class TestConflictAdjudicationFixture(unittest.TestCase):
    """Full M2-M8-M7 path on the shipped same-condition dose conflict fixture."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.pipe = make_pipeline(self.tmp)
        self.case = load_conflict_case()
        self.doctor = DoctorIdentity.from_dict(self.case["doctor"])
        self.turns = case_turns(self.case)

    def tearDown(self) -> None:
        self.pipe.db.close()
        self._tmp.cleanup()

    def _ask(self, *, consultation_id: str = FORM_ID, key: str | None = None) -> dict:
        return self.pipe.ask_dialogue(
            session_id=self.case["session_id"],
            doctor=self.doctor,
            turns=self.turns,
            query_timestamp=self.case["query_timestamp"],
            consultation_id=consultation_id,
            idempotency_key=key,
        )

    def test_conflict_receipt_presents_panel_main_and_written_basis(self) -> None:
        outcome = self._ask()
        receipt = outcome["receipt"]
        report = outcome["conflict_adjudication"]

        self.assertFalse(outcome["idempotent_replay"])
        self.assertTrue(report["detected"])
        self.assertEqual(report["posture"], "CONFLICT_PANEL_WITH_RULE_BASED_MAIN")
        self.assertEqual(report["policy_version"], R1_VERSION)
        self.assertEqual(report["policy_digest"], receipt["conflict_policy_digest"])
        self.assertEqual(report["calibration_params"]["max_excerpt_chars"], 180)

        self.assertEqual(len(report["groups"]), 1)
        group = report["groups"][0]
        self.assertEqual(group["condition_key"], "AF")
        self.assertEqual(group["drug_key"], "rivaroxaban")
        self.assertEqual(group["stratum_key"], "renal:crcl:15-49")
        self.assertIn("dose_value", group["conflict_dimensions"])
        self.assertEqual(group["decision"], "MAIN_SELECTED_BY_POLICY")
        self.assertEqual(group["decision_code"], "CONFLICT_RESOLVED_BY_AUTHORITY_TIER")
        self.assertEqual(group["selected_edition_id"], SELECTED_EDITION)
        self.assertEqual(group["selected_clause_id"], f"{SELECTED_EDITION}::C002")
        self.assertFalse(group["senior_review_advised"])
        self.assertEqual(len(group["candidates"]), 2)

        by_edition = {c["edition_id"]: c for c in group["candidates"]}
        self.assertIn(SELECTED_EDITION, by_edition)
        self.assertIn(OPPOSING_EDITION, by_edition)
        winner = by_edition[SELECTED_EDITION]
        loser = by_edition[OPPOSING_EDITION]
        self.assertTrue(winner["is_selected_main"])
        self.assertFalse(loser["is_selected_main"])
        self.assertEqual(winner["authority_rank"], 1)
        self.assertEqual(loser["authority_rank"], 3)
        self.assertEqual(winner["primary_claim"]["normalized_dose_text"], "15mg qd")
        self.assertEqual(loser["primary_claim"]["normalized_dose_text"], "20mg qd")

        # The receipt itself carries the ruling and the human-readable basis.
        self.assertIn("conflict_adjudication", receipt)
        self.assertIn("CONFLICT_RESOLVED_BY_AUTHORITY_TIER", receipt["answer_text"])
        self.assertTrue(any("权威层级" in line for line in group["rationale"]))
        self.assertTrue(any("取舍权衡" in line for line in group["rationale"]))
        self.assertTrue(receipt["leakage_report"]["passed"])

        # Every panel quote must re-slice the persisted edition body verbatim.
        for cand in group["candidates"]:
            edition = self.pipe.edition_hub.get_edition(cand["edition_id"])
            self.assertIsNotNone(edition)
            quote = cand["quote"]
            self.assertEqual(edition.body[quote["char_start"] : quote["char_end"]], quote["quoted_excerpt"])
            self.assertTrue(cand["quote_alignment_verified"])

    def test_same_consultation_retry_returns_same_receipt_and_one_ledger_row(self) -> None:
        key = f"{self.doctor.doctor_id}::{FORM_ID}"
        first = self._ask()
        first_id = first["receipt"]["receipt_id"]
        events_after_first = len(self.pipe.ledger.list_interception_events(receipt_id=first_id))
        self.assertGreater(events_after_first, 0)
        self.assertEqual(self.pipe.ledger.count_receipts(), 1)
        self.assertEqual(self.pipe.ledger.count_receipts_by_idempotency_key(key), 1)

        second = self._ask()
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(second["receipt"]["receipt_id"], first_id)
        # The replay returns the stored evidence object byte-for-byte semantically.
        self.assertEqual(second["receipt"]["conflict_adjudication"]["reproducibility_key"],
                         first["receipt"]["conflict_adjudication"]["reproducibility_key"])
        self.assertEqual(self.pipe.ledger.count_receipts(), 1)
        self.assertEqual(self.pipe.ledger.count_receipts_by_idempotency_key(key), 1)
        events_after_retry = len(self.pipe.ledger.list_interception_events(receipt_id=first_id))
        self.assertEqual(events_after_retry, events_after_first)

    def test_new_form_same_question_reproduces_same_version_caliber_key(self) -> None:
        first = self._ask(consultation_id="FORM-REPRO-1")
        second = self._ask(consultation_id="FORM-REPRO-2")
        self.assertNotEqual(first["receipt"]["receipt_id"], second["receipt"]["receipt_id"])
        self.assertEqual(
            first["conflict_adjudication"]["reproducibility_key"],
            second["conflict_adjudication"]["reproducibility_key"],
        )
        self.assertEqual(
            first["conflict_adjudication"]["policy_digest"],
            second["conflict_adjudication"]["policy_digest"],
        )
        self.assertEqual(self.pipe.ledger.count_receipts(), 2)

    def test_idempotency_key_reused_with_different_payload_is_conflict(self) -> None:
        self._ask()
        changed_turns = [
            DialogueTurn(turn_id=1, speaker="doctor", text="完全不同的问诊内容：停车费怎么报销？")
        ]
        with self.assertRaises(IdempotencyConflictError):
            self.pipe.ask_dialogue(
                session_id=self.case["session_id"],
                doctor=self.doctor,
                turns=changed_turns,
                query_timestamp=self.case["query_timestamp"],
                consultation_id=FORM_ID,
            )

    def test_conflict_suite_runner_reports_all_green(self) -> None:
        result = self.pipe.run_conflict_suite()
        self.assertEqual(result["mode"], "conflicts")
        self.assertGreaterEqual(result["case_count"], 1)
        self.assertTrue(result["all_expectations_met"], result["checks"])
        self.assertTrue(result["all_retry_idempotent"])
        self.assertTrue(result["all_quotes_aligned"])
        self.assertTrue(result["all_calibers_reproducible"])


class TestHttpDispatchIdempotencyAndPolicyRoutes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.pipe = make_pipeline(self.tmp)
        self.case = load_conflict_case()

    def tearDown(self) -> None:
        self.pipe.db.close()
        self._tmp.cleanup()

    def _payload(self, *, consultation_id: str | None = FORM_ID) -> dict:
        return {
            "session_id": self.case["session_id"],
            "consultation_id": consultation_id,
            "doctor": self.case["doctor"],
            "query_timestamp": self.case["query_timestamp"],
            "turns": self.case["turns"],
        }

    def test_qa_ask_dispatch_retries_same_receipt_and_ledger_count_one(self) -> None:
        code1, res1 = dispatch("POST", "/api/qa/ask", self._payload(), pipeline=self.pipe)
        self.assertEqual(code1, 200, res1)
        self.assertFalse(res1["idempotent_replay"])
        self.assertTrue(res1["conflict_adjudication"]["detected"])

        code2, res2 = dispatch("POST", "/api/qa/ask", self._payload(), pipeline=self.pipe)
        self.assertEqual(code2, 200, res2)
        self.assertTrue(res2["idempotent_replay"])
        self.assertEqual(res2["receipt"]["receipt_id"], res1["receipt"]["receipt_id"])

        code_led, led = dispatch("GET", "/api/ledger/receipts?limit=10", pipeline=self.pipe)
        self.assertEqual(code_led, 200)
        self.assertEqual(led["receipt_count"], 1)

    def test_mismatched_idempotency_payload_returns_409(self) -> None:
        dispatch("POST", "/api/qa/ask", self._payload(), pipeline=self.pipe)
        payload = self._payload()
        payload["turns"] = [{"turn_id": 1, "speaker": "doctor", "text": "另一个完全不同的问题：食堂菜单？"}]
        code, resp = dispatch("POST", "/api/qa/ask", payload, pipeline=self.pipe)
        self.assertEqual(code, 409)
        self.assertEqual(resp["error"], "IDEMPOTENCY_KEY_PAYLOAD_MISMATCH")

    def test_policy_versions_routes_list_active_and_404_unknown(self) -> None:
        code, active = dispatch("GET", "/api/policy/conflict/active", pipeline=self.pipe)
        self.assertEqual(code, 200)
        self.assertEqual(active["policy"]["policy_version"], R1_VERSION)
        self.assertTrue(active["policy"]["digest"])

        code, versions = dispatch("GET", "/api/policy/conflict/versions", pipeline=self.pipe)
        self.assertEqual(code, 200)
        self.assertIn(R1_VERSION, {v["policy_version"] for v in versions["versions"]})

        code, missing = dispatch(
            "POST", "/api/policy/conflict/activate", {"version": "does-not-exist"}, pipeline=self.pipe
        )
        self.assertEqual(code, 404)
        self.assertIn("error", missing)

        code, adj = dispatch(
            "POST",
            "/api/conflicts/adjudicate",
            {
                "doctor": self.case["doctor"],
                "query_timestamp": self.case["query_timestamp"],
                "turns": self.case["turns"],
            },
            pipeline=self.pipe,
        )
        self.assertEqual(code, 200, adj)
        self.assertTrue(adj["conflict_adjudication"]["detected"])

    def test_evidence_rerank_endpoint_also_returns_conflict_ruling(self) -> None:
        code, resp = dispatch(
            "POST",
            "/api/evidence/rerank",
            {
                "doctor": self.case["doctor"],
                "query_timestamp": self.case["query_timestamp"],
                "turns": self.case["turns"],
            },
            pipeline=self.pipe,
        )
        self.assertEqual(code, 200, resp)
        self.assertEqual(resp["decision_status"], "ANSWERED_GROUNDED")
        self.assertIn("conflict_adjudication", resp)
        self.assertTrue(resp["conflict_adjudication"]["detected"])
        # M6 citations must carry verified exact spans.
        for cit in resp["citations"]:
            self.assertTrue(cit["verified"])
            self.assertEqual(cit["char_end"] - cit["char_start"], len(cit["quoted_excerpt"]))


class TestPolicyVersioningRollbackAndRestart(unittest.TestCase):
    """Versioned caliber must persist to disk and reproduce across rollback/restart."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store_dir = self.tmp / "policy"
        self.db_path = self.tmp / "ledger.sqlite3"
        self.case = load_conflict_case()
        self.doctor = DoctorIdentity.from_dict(self.case["doctor"])
        self.turns = case_turns(self.case)
        self.seed_doc = json.loads(SEED_POLICY_PATH.read_text(encoding="utf-8"))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _ask(self, pipe: ClinicalRagPipeline, form_id: str) -> dict:
        return pipe.ask_dialogue(
            session_id=self.case["session_id"],
            doctor=self.doctor,
            turns=self.turns,
            query_timestamp=self.case["query_timestamp"],
            consultation_id=form_id,
        )

    def test_register_r2_reorder_rollback_and_process_restart_reproduce(self) -> None:
        pipe1 = ClinicalRagPipeline(
            db_path=self.db_path,
            sample_dir=SAMPLE_DIR,
            conflict_policy_dir=self.store_dir,
            conflict_policy_seed=SEED_POLICY_PATH,
        )
        pipe1.bootstrap_sample_corpus()
        try:
            out_r1 = self._ask(pipe1, FORM_ID)
            report_r1 = out_r1["conflict_adjudication"]
            self.assertEqual(report_r1["policy_version"], R1_VERSION)
            group_r1 = report_r1["groups"][0]
            self.assertEqual(group_r1["selected_edition_id"], SELECTED_EDITION)
            key_r1 = report_r1["reproducibility_key"]

            # Publish a higher-sequence caliber that makes edition recency the
            # first decisive dimension (the newer 2026 consensus then becomes main).
            doc_r2 = copy.deepcopy(self.seed_doc)
            r2_version = "2026.12.06-r2-recency-first"
            doc_r2["policy_version"] = r2_version
            doc_r2["policy_sequence"] = 2
            doc_r2["precedence_dimensions"] = [
                {"key": "edition_effective_ordinal", "direction": "desc", "weight": 40, "label": "版本生效时间新近性"},
                {"key": "authority_rank", "direction": "asc", "weight": 100, "label": "权威层级"},
                {"key": "stratum_specificity", "direction": "desc", "weight": 40, "label": "分层匹配"},
                {"key": "calibrated_prob", "direction": "desc", "weight": 20, "label": "校准置信度"},
                {"key": "clause_id", "direction": "asc", "weight": 1, "label": "条款ID"},
            ]
            store = pipe1.conflict_policy_store
            store.register_policy_document(doc_r2, activate=True)
            self.assertEqual(store.load_active().policy_version, r2_version)

            out_r2 = self._ask(pipe1, "FORM-POLICY-R2")
            report_r2 = out_r2["conflict_adjudication"]
            self.assertEqual(report_r2["policy_version"], r2_version)
            group_r2 = report_r2["groups"][0]
            self.assertEqual(group_r2["selected_edition_id"], OPPOSING_EDITION)
            self.assertEqual(
                group_r2["decision_code"],
                "CONFLICT_RESOLVED_BY_NEWER_EFFECTIVE_EDITION",
            )

            # Rollback to r1: the same question reproduces the original caliber key.
            rolled = store.rollback()
            self.assertEqual(rolled.policy_version, R1_VERSION)
            out_r1_again = self._ask(pipe1, "FORM-POLICY-R1-AGAIN")
            report_r1_again = out_r1_again["conflict_adjudication"]
            self.assertEqual(report_r1_again["policy_version"], R1_VERSION)
            self.assertEqual(report_r1_again["groups"][0]["selected_edition_id"], SELECTED_EDITION)
            self.assertEqual(report_r1_again["reproducibility_key"], key_r1)

            # Simulate process restart: new pipeline over the same WAL db and the
            # same on-disk policy store. Active pointer is still r1.
            pipe1.db.close()
            pipe2 = ClinicalRagPipeline(
                db_path=self.db_path,
                sample_dir=SAMPLE_DIR,
                conflict_policy_dir=self.store_dir,
                conflict_policy_seed=SEED_POLICY_PATH,
            )
            pipe2.bootstrap_sample_corpus()
            try:
                self.assertEqual(pipe2.conflict_policy_store.load_active().policy_version, R1_VERSION)
                versions = {v.policy_version for v in pipe2.conflict_policy_store.list_versions()}
                self.assertEqual(versions, {R1_VERSION, r2_version})

                # Retry the original consultation form after restart -> same receipt,
                # no second ledger record.
                replay = self._ask(pipe2, FORM_ID)
                self.assertTrue(replay["idempotent_replay"])
                self.assertEqual(replay["receipt"]["receipt_id"], out_r1["receipt"]["receipt_id"])
                self.assertEqual(pipe2.ledger.count_receipts(), 3)
                self.assertEqual(
                    pipe2.ledger.count_receipts_by_idempotency_key(f"{self.doctor.doctor_id}::{FORM_ID}"),
                    1,
                )
                log_actions = [e["action"] for e in pipe2.conflict_policy_store.activation_log()]
                self.assertIn("register", log_actions)
                self.assertIn("activate", log_actions)
                self.assertIn("rollback", log_actions)
            finally:
                pipe2.db.close()
        finally:
            pipe1.db.close()

    def test_store_rejects_version_content_mutation_and_unknown_activation(self) -> None:
        store = AdjudicationPolicyStore(self.store_dir, seed_path=SEED_POLICY_PATH)
        policy = store.ensure_seeded()
        self.assertEqual(policy.policy_version, R1_VERSION)
        self.assertTrue((self.store_dir / "active.json").is_file())
        self.assertTrue((self.store_dir / "versions" / f"{R1_VERSION}.json").is_file())

        mutated = copy.deepcopy(self.seed_doc)
        mutated["calibration"]["calibrated_prob_margin"] = 0.99
        with self.assertRaises(PolicyIntegrityError):
            store.register_policy_document(mutated)

        with self.assertRaises(PolicyVersionNotFound):
            store.activate("2099.01.01-r9")


class TestSubstantiveTieEscalation(unittest.TestCase):
    """When no substantive precedence dimension separates clauses, do not force a dose."""

    def test_tied_candidates_emit_senior_escalation_panel(self) -> None:
        doc = json.loads(SEED_POLICY_PATH.read_text(encoding="utf-8"))
        doc["authority_tier_overrides"] = {
            "GL-TIE-A": "NATIONAL_GUIDELINE",
            "GL-TIE-B": "NATIONAL_GUIDELINE",
        }
        policy = AdjudicationPolicy.from_dict(doc)
        service = ConflictAdjudicationService(policy=policy)

        def clause(edition: str, dose: str) -> ClauseSpan:
            text = (
                f"1.1 利伐沙班剂量核对：非瓣膜性房颤患者CrCl 15-49 mL/min，"
                f"体重≤60kg且年龄≥80岁者予利伐沙班{dose} qd，需每3个月复查。"
            )
            return ClauseSpan(
                clause_id=f"{edition}::C001",
                edition_id=edition,
                guideline_code=f"GL-TIE-{edition[-1]}",
                department="CARDIOLOGY",
                clearance_level="DEPT_INTERNAL",
                section_tag="1.1",
                char_start=0,
                char_end=len(text),
                raw_text=text,
                normalized_text=text,
            )

        meta = {
            "GL-TIE-A": type(
                "Ed",
                (),
                {"edition_id": "GL-TIE-A", "title": "平局条款A", "effective_from": "2026-01-01T00:00:00Z",
                 "effective_until": "2027-12-31T00:00:00Z"},
            )(),
            "GL-TIE-B": type(
                "Ed",
                (),
                {"edition_id": "GL-TIE-B", "title": "平局条款B", "effective_from": "2026-01-01T00:00:00Z",
                 "effective_until": "2027-12-31T00:00:00Z"},
            )(),
        }
        hits = (synthetic_hit(clause("GL-TIE-A", "15mg")), synthetic_hit(clause("GL-TIE-B", "20mg")))
        report = service.adjudicate(
            query_text="患者78岁男性，非瓣膜性房颤，CrCl 38 mL/min，体重62kg，利伐沙班怎么减量？",
            hits=hits,
            edition_meta=meta,
        )
        self.assertEqual(report.posture, "CONFLICT_SUBSTANTIVE_TIE_ESCALATE_SENIOR")
        self.assertEqual(len(report.groups), 1)
        group = report.groups[0]
        self.assertEqual(group.decision, "ESCALATE_SENIOR_REVIEW")
        self.assertEqual(group.decision_code, "CONFLICT_SUBSTANTIVE_TIE_ESCALATE_SENIOR")
        self.assertTrue(group.senior_review_advised)
        self.assertEqual(group.selected_clause_id, "")
        self.assertEqual(group.selected_edition_id, "")
        self.assertEqual(len(group.candidates), 2)
        self.assertTrue(all(not c.is_selected_main for c in group.candidates))
        self.assertTrue(all(c.quote_alignment_verified for c in group.candidates))
        self.assertIn("高年资医师", " ".join(group.safety_guards))


if __name__ == "__main__":
    unittest.main()
