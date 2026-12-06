"""Render conflict adjudication reports into the Chinese receipt section text."""

from __future__ import annotations

from clinical_rag_guard.conflict_adjudication.contracts import ConflictAdjudicationReport, ConflictGroup


def _format_claim(claim: dict) -> str:
    bits = [claim.get("normalized_dose_text", "")]
    if claim.get("daily_dose_mg") is not None:
        bits.append(f"≈每日{claim['daily_dose_mg']:g}mg")
    if claim.get("weight_based"):
        bits.append("按体重计量")
    if claim.get("route"):
        bits.append(claim["route"])
    return "（".join([bits[0], "；".join(bits[1:]) + "）"]) if len(bits) > 1 and bits[1] else bits[0]


def render_group_panel(group: ConflictGroup) -> str:
    cal = group
    lines: list[str] = []
    dim_labels = {
        "dose_value": "剂量数值",
        "dose_basis": "计量基准",
        "frequency": "给药频次",
        "route": "给药途径",
        "adjustment_rule": "调整规则",
    }
    dim_text = "、".join(dim_labels.get(d, d) for d in group.conflict_dimensions)
    lines.append(
        f"◆ 冲突组 {group.group_id}｜{group.condition_label} · {group.drug_label} · {group.stratum_label}"
    )
    lines.append(f"  冲突口径：{dim_text}。{group.conflict_detail}")
    for rank_pos, cand in enumerate(group.candidates, 1):
        marker = "[主推]" if cand.is_selected_main else ("[并列-升级复核]" if group.decision == "ESCALATE_SENIOR_REVIEW" else "[并列]")
        quote = cand.quote
        align = "偏移逐字对齐已核验" if cand.quote_alignment_verified else "对齐核验未通过"
        primary = cand.primary_claim or {}
        lines.append(
            f"  {marker} 候选{rank_pos}：{cand.edition_id} 第{cand.section_tag}条"
            f"（权威级 {cand.authority_tier}/rank={cand.authority_rank}，{align}，"
            f"原文偏移[{quote.get('char_start')},{quote.get('char_end')})）"
        )
        lines.append(f"    标题：{cand.edition_title}（生效 {cand.effective_from[:10]} 至 {cand.effective_until[:10]}）")
        lines.append(f"    剂量口径：{_format_claim(primary)}")
        excerpt = quote.get("quoted_excerpt", "")
        trunc = "（长条款边界截断，摘录即偏移切片）" if quote.get("truncated") else ""
        lines.append(f"    逐字引文：“{excerpt}”{trunc}")
    for rationale in group.rationale:
        lines.append(f"  取舍依据：{rationale}")
    for guard in group.safety_guards:
        lines.append(f"  安全护栏：{guard}")
    lines.append(f"  裁决码：{group.decision_code}（确定性={group.deterministic}，建议高年资复核={group.senior_review_advised}）")
    return "\n".join(lines)


def render_conflict_section(report: ConflictAdjudicationReport) -> str:
    """Produce the receipt appendix that makes the conflict ruling auditable."""
    if not report.detected:
        return ""
    header = (
        "\n\n===== 同病症多条款剂量口径冲突裁决 =====\n"
        f"裁决口径版本：{report.policy_version}（sequence={report.policy_sequence}，digest={report.policy_digest[:16]}）\n"
        f"答复口径：{report.posture}\n"
        f"可复现键：{report.reproducibility_key}\n"
    )
    body = "\n".join(render_group_panel(group) for group in report.groups)
    # Each group panel already renders its full safety-guard list (including the
    # versioned policy footer); the report-level summary closes the receipt section.
    return header + body + ("\n" + report.summary if report.summary else "")
