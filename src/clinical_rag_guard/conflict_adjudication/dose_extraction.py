"""Deterministic extraction of structured dosage claims with verbatim raw anchors.

The extractor runs over the NFKC-normalized clause text produced by M1's
alignment machinery and maps every normalized match back to clause-local raw
offsets, then to edition-body coordinates (``clause.char_start + local``).
Full-width digits/units (``２０ｍｇｑｄ``) normalize to canonical ASCII forms while
the recorded anchors still point at the original characters.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Sequence

from clinical_rag_guard.conflict_adjudication.contracts import AdjudicationPolicy, DoseClaim
from clinical_rag_guard.guideline_clause_splitter.offset_segmenter import normalize_with_alignment

_DOSE_RE = re.compile(
    r"(?<![A-Za-z0-9.])"
    r"(?P<value>\d+(?:\.\d+)?)"
    r"(?:\s*[-–~至]\s*(?P<upper>\d+(?:\.\d+)?))?"
    r"\s*(?P<unit>mg/kg/d|mg/kg|mg/d|mg|ug|mcg|g|ml/kg|ml/min/1\.73m2|ml/min|mmhg|iu)"
    r"(?P<tail>(?:\s*(?:qd|od|bid|tid|qid|q\d+h|q\d+min|iv|po|im|sc)){0,3})"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_DRUG_MENTION_TEMPLATE = r"(?<![A-Za-z0-9]){alias}(?![A-Za-z0-9])"

_RENAL_BAND_RE = re.compile(
    r"(?P<metric>crcl|egfr)\s*(?:(?P<op>>=|<=|≥|≤|>|<|=))?\s*"
    r"(?P<lo>\d+(?:\.\d+)?)\s*[-–~至]\s*(?P<hi>\d+(?:\.\d+)?)"
    r"(?:\s*(?:ml/min/1\.73m2|ml/min|m2))?",
    re.IGNORECASE,
)
_RENAL_THRESHOLD_RE = re.compile(
    r"(?P<metric>crcl|egfr)\s*(?P<op>>=|≤|>=|<=|≥|>|<)\s*(?P<value>\d+(?:\.\d+)?)"
    r"(?:\s*(?:ml/min/1\.73m2|ml/min|m2))?",
    re.IGNORECASE,
)
_AGE_RE = re.compile(r"(?:年龄\s*)?(?P<age>\d{2,3})\s*岁")
_WEIGHT_RE = re.compile(r"体重\s*(?:≤|<=|＜|<|≥|>=|＞|>)?\s*(?P<weight>\d+(?:\.\d+)?)\s*kg", re.IGNORECASE)

_NO_REDUCTION_RE = re.compile(r"不区分[^。；;]{0,16}(?:年龄|体重)|无需[^。；;]{0,16}减量|不需要[^。；;]{0,16}减量|不要求[^。；;]{0,16}减量|无需因[^。；;]{0,20}减量")
_REDUCTION_RE = re.compile(r"减量至|减量为|下调[^。；;]{0,10}剂量|剂量调整")
_CONTRAINDICATION_RE = re.compile(r"禁用|禁止使用|不推荐使用")
_CAP_RE = re.compile(r"单次上限|上限\s*\d|不超过\s*\d|最大剂量")

_FREQ_TOKEN_RE = re.compile(r"q\d+h|qd|od|bid|tid|qid", re.IGNORECASE)
_ROUTE_TOKENS = {"iv", "po", "im", "sc"}

#: Strong segment boundaries used to keep a dose claim's stratum/rule context
#: inside the same clinical statement (prevents crossing into the next band).
_SEGMENT_BREAKS = set("。；;\n！？!?")

_MASS_UNIT_TO_MG = {"mg": 1.0, "ug": 0.001, "mcg": 0.001, "g": 1000.0}


@dataclass(frozen=True)
class PatientStratum:
    """Patient parameters parsed from the consultation query for specificity scoring."""

    renal_metric: str = ""
    renal_value: float | None = None
    age: int | None = None
    weight_kg: float | None = None
    text: str = ""

    def renal_band_matches(self, stratum_key: str) -> bool:
        """Return True when the parsed patient renal value falls in the claim band."""
        if self.renal_value is None or not stratum_key or stratum_key == "renal:any":
            return False
        key = stratum_key
        if key.startswith("renal:"):
            key = key[len("renal:") :]
        try:
            if ":" not in key:
                return False
            metric, band = key.split(":", 1)
            if metric != self.renal_metric:
                # CrCl and eGFR are different metrics; do not cross-match.
                return False
            if "-" in band:
                lo_s, hi_s = band.split("-", 1)
                return float(lo_s) <= self.renal_value < float(hi_s)
            if band.startswith("ge"):
                return self.renal_value >= float(band[2:])
            if band.startswith("lt"):
                return self.renal_value < float(band[2:])
        except (ValueError, IndexError):
            return False
        return False


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "")


def canonical_drug_name(name: str, policy: AdjudicationPolicy) -> str:
    return policy.drug_canonical_aliases.get(normalize_text(name).strip().lower(), normalize_text(name).strip().lower())


def drug_label_for(key: str, policy: AdjudicationPolicy) -> str:
    return policy.drug_display_names.get(key, key)


def parse_patient_stratum(query_text: str) -> PatientStratum:
    """Extract CrCl/eGFR numeric value, age, and weight from a consultation query.

    Range expressions (``CrCl 15-49``) describe guideline bands; a bare value
    (``CrCl 38``) is the patient's measured parameter. The bare matcher refuses
    the leading digits of a range so a band endpoint is never read as the patient
    value.
    """
    norm = normalize_text(query_text)
    renal_metric, renal_value = "", None
    bare = re.search(
        r"(?P<metric>crcl|egfr)\s*(?:降到|降至|为|是|≈|约)?\s*"
        r"(?P<value>\d+(?:\.\d+)?)(?!\d)(?!\s*[-–~至])",
        norm,
        re.IGNORECASE,
    )
    if bare:
        renal_metric = bare.group("metric").lower()
        renal_value = float(bare.group("value"))
    else:
        band = _RENAL_BAND_RE.search(norm)
        if band:
            renal_metric = band.group("metric").lower()
            renal_value = float(band.group("lo"))
    age_match = _AGE_RE.search(norm)
    weight_match = _WEIGHT_RE.search(norm)
    return PatientStratum(
        renal_metric=renal_metric,
        renal_value=renal_value,
        age=int(age_match.group("age")) if age_match else None,
        weight_kg=float(weight_match.group("weight")) if weight_match else None,
        text=norm,
    )


def _drug_mentions(norm: str, policy: AdjudicationPolicy) -> list[tuple[int, int, str, str]]:
    """Return non-overlapping drug mention spans ordered by position."""
    candidates: list[tuple[int, int, str, str, int]] = []
    for alias, key in policy.drug_canonical_aliases.items():
        alias_norm = normalize_text(alias).lower()
        if not alias_norm:
            continue
        pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(alias_norm) + r"(?![A-Za-z0-9])", re.IGNORECASE)
        for match in pattern.finditer(norm.lower()):
            candidates.append((match.start(), match.end(), key, drug_label_for(key, policy), len(alias_norm)))
    # Longest alias wins; drop overlapping shorter mentions.
    candidates.sort(key=lambda item: (item[0], -item[4]))
    chosen: list[tuple[int, int, str, str]] = []
    occupied: list[tuple[int, int]] = []
    for start, end, key, label, _length in candidates:
        if any(not (end <= lo or start >= hi) for lo, hi in occupied):
            continue
        occupied.append((start, end))
        chosen.append((start, end, key, label))
    chosen.sort(key=lambda item: item[0])
    return chosen


def _metric_display(metric: str) -> str:
    return {"crcl": "CrCl", "egfr": "eGFR"}.get(metric.lower(), metric.upper())


def _fmt_num(value: float) -> str:
    return str(int(value)) if abs(value - int(value)) < 1e-9 else f"{value:g}"


def _parse_stratum_context(window: str) -> tuple[str, str, str]:
    """Return (metric, stratum_key, label) for the renal stratum in a context window."""
    band = _RENAL_BAND_RE.search(window)
    if band:
        metric = band.group("metric").lower()
        lo = _fmt_num(float(band.group("lo")))
        hi = _fmt_num(float(band.group("hi")))
        key = f"{metric}:{lo}-{hi}"
        unit = "mL/min/1.73m²" if metric == "egfr" else "mL/min"
        return metric, f"renal:{key}", f"{_metric_display(metric)} {lo}-{hi} {unit}"
    threshold = _RENAL_THRESHOLD_RE.search(window)
    if threshold:
        metric = threshold.group("metric").lower()
        op = threshold.group("op")
        value = _fmt_num(float(threshold.group("value")))
        if op in (">=", "≥", ">"):
            key = f"{metric}:ge{value}"
            label = f"{_metric_display(metric)}≥{value}"
        else:
            key = f"{metric}:lt{value}"
            label = f"{_metric_display(metric)}<{value}"
        unit = "mL/min/1.73m²" if metric == "egfr" else "mL/min"
        return metric, f"renal:{key}", f"{label} {unit}"
    return "", "renal:any", "肾功能分层未明示"


def _rule_code(window: str) -> str:
    if _CONTRAINDICATION_RE.search(window):
        return "contraindication"
    if _NO_REDUCTION_RE.search(window):
        return "no_age_weight_or_renal_reduction"
    if _REDUCTION_RE.search(window):
        return "dose_reduction_adjustment"
    if _CAP_RE.search(window):
        return "dose_cap"
    return "standard_regimen"


def extract_dose_claims(
    clause_raw_text: str,
    clause_char_start: int,
    policy: AdjudicationPolicy,
    *,
    query_drug_keys: Sequence[str] = (),
) -> list[DoseClaim]:
    """Extract all structured dose claims from one clause with exact body anchors."""
    aligned = normalize_with_alignment(clause_raw_text)
    norm = aligned.normalized_text
    mentions = _drug_mentions(norm, policy)
    query_keys = {k.lower() for k in query_drug_keys}

    claims: list[DoseClaim] = []
    for match in _DOSE_RE.finditer(norm):
        unit = match.group("unit").lower()
        # Skip laboratory-unit matches that are not administration doses.
        if unit in {"ml/min", "ml/min/1.73m2", "mmhg"}:
            continue
        tail = match.group("tail") or ""
        freq_tokens = [tok.lower() for tok in _FREQ_TOKEN_RE.findall(tail)]
        route_tokens = [tok.lower() for tok in re.findall(r"\b(?:iv|po|im|sc)\b", tail.lower())]
        frequency = " ".join(freq_tokens)
        route = " ".join(dict.fromkeys(route_tokens))
        value = float(match.group("value"))
        upper = float(match.group("upper")) if match.group("upper") else None

        # Associate the nearest preceding drug mention (or closest mention overall).
        drug_key, drug_label = "", ""
        preceding = [m for m in mentions if m[1] <= match.start()]
        if preceding:
            drug_key, drug_label = preceding[-1][2], preceding[-1][3]
        elif mentions:
            nearest = min(mentions, key=lambda m: min(abs(m[0] - match.start()), abs(m[1] - match.start())))
            drug_key, drug_label = nearest[2], nearest[3]
        if query_keys and drug_key and drug_key not in query_keys:
            continue

        raw_start_local, raw_end_local = aligned.raw_span_for(match.start(), match.end())
        raw_dose_text = clause_raw_text[raw_start_local:raw_end_local]

        daily_dose_mg: float | None = None
        weight_based = unit in {"mg/kg", "mg/kg/d"}
        if unit in _MASS_UNIT_TO_MG:
            mass_mg = value * _MASS_UNIT_TO_MG[unit]
            mult = 1
            for tok in freq_tokens:
                mult *= int(policy.calibration.dose_frequency_daily_multiplier.get(tok, 1))
            if freq_tokens:
                daily_dose_mg = mass_mg * mult
            elif unit == "mg/d":
                daily_dose_mg = mass_mg
            else:
                daily_dose_mg = mass_mg  # per-administration fixed dose

        # Segment-aware context: stay inside the same 。；; sentence segment so a
        # dose in the CrCl>=50 segment never inherits the CrCl 15-49 band of the
        # next segment (and a contraindication in a later segment is not attached).
        seg_lo = 0
        for idx in range(match.start() - 1, -1, -1):
            if norm[idx] in _SEGMENT_BREAKS:
                seg_lo = idx + 1
                break
        seg_hi = len(norm)
        for idx in range(match.end(), len(norm)):
            if norm[idx] in _SEGMENT_BREAKS:
                seg_hi = idx + 1
                break
        segment = norm[seg_lo:seg_hi]
        before_dose = norm[seg_lo:match.start()]
        metric, stratum_key, stratum_label = _parse_stratum_context(before_dose)
        if stratum_key == "renal:any":
            after_dose = norm[match.end():seg_hi]
            metric, stratum_key, stratum_label = _parse_stratum_context(after_dose[:48])
        rule = _rule_code(segment)

        claims.append(
            DoseClaim(
                drug_key=drug_key,
                drug_label=drug_label or drug_key,
                normalized_dose_text=match.group(0).strip(),
                raw_dose_text=raw_dose_text,
                dose_value=value,
                dose_upper=upper,
                unit=unit,
                frequency=frequency,
                route=route,
                daily_dose_mg=daily_dose_mg,
                weight_based=weight_based,
                stratum_metric=metric,
                stratum_key=stratum_key,
                stratum_label=stratum_label,
                adjustment_rule=rule,
                claim_char_start=clause_char_start + raw_start_local,
                claim_char_end=clause_char_start + raw_end_local,
            )
        )
    return claims


def query_drug_keys_from_text(query_text: str, policy: AdjudicationPolicy) -> list[str]:
    """Resolve all canonical drug keys mentioned in a raw query string."""
    norm = normalize_text(query_text).lower()
    keys: list[str] = []
    for alias, key in sorted(policy.drug_canonical_aliases.items(), key=lambda kv: len(kv[0]), reverse=True):
        alias_norm = normalize_text(alias).lower()
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(alias_norm) + r"(?![A-Za-z0-9])", norm):
            if key not in keys:
                keys.append(key)
    return keys


def query_condition_keys_from_text(query_text: str, policy: AdjudicationPolicy) -> list[str]:
    """Resolve condition family keys mentioned in a raw query string."""
    norm = normalize_text(query_text).lower()
    keys: list[str] = []
    for family in policy.condition_families:
        for alias in family.get("aliases", ()):  # type: ignore[union-attr]
            alias_norm = normalize_text(str(alias)).lower()
            if alias_norm and alias_norm in norm:
                if family["key"] not in keys:
                    keys.append(str(family["key"]))
                break
    return keys


def condition_family_for_text(text: str, policy: AdjudicationPolicy) -> list[dict[str, Any]]:
    """Return condition families whose aliases occur in ``text`` (clause + title)."""
    norm = normalize_text(text).lower()
    found: list[dict[str, Any]] = []
    for family in policy.condition_families:
        for alias in family.get("aliases", ()):  # type: ignore[union-attr]
            alias_norm = normalize_text(str(alias)).lower()
            if alias_norm and alias_norm in norm:
                found.append(dict(family))
                break
    return found
