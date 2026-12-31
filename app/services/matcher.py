from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from concurrent.futures import ThreadPoolExecutor, wait
import logging
import os
import random
import re
import time

from app.config import settings
from app.schemas import (
    CandidateRow,
    CatalogContext,
    LLMPreviewOutput,
    CustomPricedRow,
    PreviewAssumption,
    PreviewCoveragePrompt,
    PreviewCoverageSummary,
    PreviewDoubleReadSummary,
    PreviewDuplicateFlag,
    PreviewIndicativeRange,
    PreviewMatchedRow,
    PreviewRequest,
    PreviewReviewQueueItem,
    PreviewReviewSummary,
    PreviewResponse,
    PreviewTelemetry,
    PreviewUnmatchedItem,
)
from app.services.calculator import (
    calculate_client_total_cost,
    resolve_client_cost_per_unit,
)
from app.services.candidate_shortlist import (
    _extract_active_sections,
    shortlist_candidates,
)
from app.services.area_counts import leave_area_counts_empty
from app.services.floor_cover import keep_unnamed_floor_covering
from app.services.llm_client import LLMClient
from app.services.named_layers import (
    add_flat_roof_waterproofing,
    add_roof_flashing,
    tick_named_layers,
)
from app.services.normalizer import (
    detect_area,
    expand_tokens,
    fold_plural,
    is_scope_descriptor_segment,
    normalize_prompt,
    normalize_unit,
    parse_quantity_and_unit,
    split_prompt_segments,
    tokenize,
)
from app.services.prompt_builder import build_preview_user_message
from app.services.scope_coverage import build_scope_coverage_assumptions
from app.services.scope_extractor import extract_scope
from app.services.socket_count import count_sockets_once
from app.services.strip_extras import (
    OPTIONAL_PREFIX,
    mark_optional_stripping,
    mark_optional_wall_tiling,
)
from app.services.ufh_summary import count_underfloor_heating_once
from app.services.unit_check import unit_family_mismatch
from app.services.unmarked_rooms import leave_unmarked_rooms_empty
from app.services.scope_matching import (
    build_scope_matching_context,
    is_extracted_context_segment,
    match_row_to_extracted_section,
    TakeoffSuggestion,
    suggest_quantity_from_takeoff,
)
from app.services.generated_takeoff_defaults import (
    TAKEOFF_HEURISTICS_SOURCE,
    TAKEOFF_HEURISTICS_VERSION,
)
from app.services.preview_validator import validate_and_materialize_match
from app.services.openai_failures import AIAccountUnavailableError


@dataclass(frozen=True)
class MatchCandidate:
    row: CandidateRow
    score: float


logger = logging.getLogger(__name__)


_GUARDRAIL_STATUS_TO_CODE = {
    "Allowance required": "allowance_required",
    "Client allowance": "client_allowance_review_required",
    "Do not include": "do_not_include",
    "External pricing": "external_pricing_needed",
    "Pricing review": "review_required_specialist_scope",
    "User amount required": "user_amount_required",
    "specialist_required": "review_required_specialist_scope",
}
_REVIEW_GUARDRAIL_CODES = {
    "allowance_required",
    "client_allowance_review_required",
    "external_pricing_needed",
    "review_required_removal_scope",
    "review_required_small_scope",
    "review_required_specialist_scope",
    "user_amount_required",
}
_DIRECT_SUPPORT_STOP_TOKENS = {
    # Function words and units are not support: "Lay laminate flooring WITH underlay" shared only "with" with
    # "extension WITH flat roof", which was enough to treat the flooring as asked for.
    "a",
    "an",
    "and",
    "at",
    "by",
    "cm",
    "for",
    "from",
    "in",
    "including",
    "incl",
    "inc",
    "lay",
    "m",
    "mm",
    "of",
    "on",
    "per",
    "plus",
    "the",
    "to",
    "with",
    "x",
    "all",
    "allowance",
    "build",
    "convert",
    "existing",
    "fit",
    "fix",
    "general",
    "install",
    "item",
    "items",
    "new",
    "old",
    "preliminaries",
    "project",
    "property",
    "refurb",
    "remove",
    "replace",
    "room",
    "rooms",
    "service",
    "services",
    "strip",
    "structure",
    "supply",
    "throughout",
    "work",
    "works",
}
_GUARDRAIL_DEFAULT_REASONS = {
    "allowance_required": "This row should stay as an allowance and needs estimator review before pricing.",
    "client_allowance_review_required": "This row depends on a client or architect allowance and needs manual review.",
    "external_pricing_needed": "This row needs external pricing confirmation before it can be finalized.",
    "review_required_removal_scope": "Pricing review due to guardrail status.",
    "review_required_small_scope": "Pricing review due to guardrail status.",
    "review_required_specialist_scope": "Pricing review due to guardrail status.",
    "user_amount_required": "This row needs a user-provided amount and should not be finalized automatically.",
}
_DYNAMIC_SHORTLIST_BASE_LIMIT = 150
_DYNAMIC_SHORTLIST_SECTION_BONUS = 10
_DYNAMIC_SHORTLIST_CANDIDATE_BONUS_DIVISOR = 10
_DYNAMIC_SHORTLIST_CANDIDATE_BONUS_MAX = 100
_DYNAMIC_SHORTLIST_MAX_LIMIT = 320
_PREVIEW_ROUGH_TOKEN_BUDGET = 21000
_PREVIEW_ROUGH_CHAR_BUDGET = _PREVIEW_ROUGH_TOKEN_BUDGET * 4
_PREVIEW_SHORTLIST_TRIM_STEP = 20
_PREVIEW_HARD_MIN_SHORTLIST_SIZE = 80
_PREVIEW_ACCEPTED_EXAMPLE_PRESSURE_RATIO = 0.88
_PREVIEW_ACCEPTED_EXAMPLE_COVERAGE_THRESHOLD = 140
_MEASURED_QUANTITY_REQUIRED_UNITS = {"m", "m2", "m3", "lm"}
_GENERIC_HOURLY_NAME_HINTS = (
    "general electrics",
    "general plumbing",
    "building control fee",
    "temporary floor protection",
)


def _allows_profit_override(prompt: str) -> bool:
    return bool(re.search(r"\b(profit|margin)\b", prompt, re.IGNORECASE))


def _allows_labour_markup_override(prompt: str) -> bool:
    return bool(
        re.search(
            r"\b(labou?r markup|labou?r margin|worker markup)\b", prompt, re.IGNORECASE
        )
    )


def _allows_material_markup_override(prompt: str) -> bool:
    return bool(
        re.search(
            r"\b(material markup|material margin|materials markup|materials margin)\b",
            prompt,
            re.IGNORECASE,
        )
    )


def _score_segment_against_row(
    segment: str, row: CandidateRow, requested_unit: str | None
) -> float:
    segment_tokens = expand_tokens(tokenize(segment))
    work_tokens = expand_tokens(tokenize(row.WorkName))
    context_tokens = expand_tokens(
        tokenize(
            " ".join(
                filter(
                    None,
                    [
                        row.WorkName,
                        row.WorkGroupName or "",
                        row.WorkItemCode or "",
                        row.GuardrailStatus or "",
                    ],
                )
            )
        )
    )
    overlap = len(segment_tokens & work_tokens) * 2 + len(
        segment_tokens & context_tokens
    )

    score = float(overlap)
    normalized_row_unit = normalize_unit(row.Unit)
    if overlap > 0 and requested_unit and normalized_row_unit == requested_unit:
        score += 1.5
    if (
        overlap > 0
        and requested_unit
        and normalized_row_unit
        and normalized_row_unit != requested_unit
    ):
        score -= 0.75
    return score


def _best_match(
    segment: str,
    rows: list[CandidateRow],
    used_ids: set[str],
    requested_unit: str | None,
) -> MatchCandidate | None:
    best: MatchCandidate | None = None
    for row in rows:
        if row.INSIDEQUOTESGUID in used_ids:
            continue
        score = _score_segment_against_row(segment, row, requested_unit)
        if best is None or score > best.score:
            best = MatchCandidate(row=row, score=score)
    return best


# "catalog-12#2": the second place or surface that needs the same catalogue work.
_REPEAT_MARK = "#"


def _pick_signature(llm_row, source_prompt: str) -> tuple[str, str]:
    """Where a pick came from: its room, and the line of the scope it quotes (only if that line is really there)."""
    area = " ".join((llm_row.AREA or "").lower().split())
    quoted = llm_row.SourceSnippet
    line = ""
    if quoted and _looks_like_valid_source_snippet(quoted, source_prompt):
        line = _normalize_for_substring_check(quoted)
    return area, line


# A scope line or an area that covers every room: the same work for one of those rooms is already inside it.
# "The whole wall" or "throughout the ground floor" is one part of the job, not all of it.
_HOME = r"(?:flat|house|property|apartment|home)"
_WHOLE_JOB_RE = re.compile(
    rf"\b(?:every room|all rooms|all areas|(?:whole|entire) (?:{_HOME}|project)"
    rf"|throughout(?! the (?!{_HOME})))\b"
)
# Rooms named only by reference: not the kitchen, but one set of rooms however it is worded.
_AGREED_ROOMS_RE = re.compile(r"\b(agreed|those|these|selected|relevant)\b.*\brooms?\b")
# An area that says no room at all.
_NO_ROOM_RE = re.compile(
    r"^(flat|house|property|interior|internal|general|various|"
    r"(lower ground|ground|first|second|third|loft) floor( level)?)$"
)
_SURFACE_RE = re.compile(r"\b(floor|wall|ceiling|roof)(?:s|ing|ings)?\b")


def _says_whole_job(pick: tuple[str, str]) -> bool:
    """The quoted scope line decides; the model's own area wording only counts when it quoted nothing."""
    area, line = pick
    return bool(_WHOLE_JOB_RE.search((line or area).lower()))


def _room_names(area: str) -> set[str]:
    """The rooms an area names, however written: "New WC (utility room)" is the utility room, "Living-room" the living
    room. Empty when it names none."""
    if not area or _NO_ROOM_RE.match(area) or _WHOLE_JOB_RE.search(area):
        return set()
    if _AGREED_ROOMS_RE.search(area):
        return {"agreed rooms"}
    names = set()
    for part in re.split(r"[()/,&+]|\band\b", area.replace("-", " ")):
        words = [word for word in part.split() if word not in {"new", "the", "room"}]
        if words:
            names.add(" ".join(words))
    return names


def _is_another_surface(work_name: str, line: str, other_line: str) -> bool:
    """Only for a work that names no surface itself: "Ceiling and walls paint" is not a second work because one of the
    lines that asks for it also mentions floor tiles."""
    if _SURFACE_RE.search(work_name.lower()):
        return False
    surfaces = set(_SURFACE_RE.findall(line.lower()))
    other = set(_SURFACE_RE.findall(other_line.lower()))
    return bool(surfaces and other and not surfaces & other)


# The confidence from which the draft ticks a row by itself.
_SURE_PICK = 0.75


def _is_another_place(
    row_id: str,
    work_name: str,
    pick: tuple[str, str],
    earlier: list[tuple[str, str]],
) -> bool:
    """Floor tiles and wall tiles can both be "Tiles stripping", and the kitchen and the bathroom each need their own
    isolation. The same work again is kept only for another named room or another surface. A row already on the quote
    (a numeric id) is updated in place, so it cannot appear twice; a whole-project work is counted once."""
    if row_id.isdigit() or "(whole project)" in work_name.lower():
        return False
    area, line = pick
    rooms = _room_names(area)
    for other_area, other_line in earlier:
        other_rooms = _room_names(other_area)
        another_room = bool(rooms and other_rooms and not rooms & other_rooms)
        if line and line == other_line:
            if not another_room:
                return False
        elif not (another_room or _is_another_surface(work_name, line, other_line)):
            return False
    return True


def _append_review_reason(existing: str | None, extra: str) -> str:
    existing = (existing or "").strip()
    if not existing:
        return extra
    if extra in existing:
        return existing
    return f"{existing} {extra}".strip()


def _normalized_guardrail_code(row: CandidateRow) -> str:
    code = (row.GuardrailCode or "").strip().lower()
    if code:
        return code
    return _GUARDRAIL_STATUS_TO_CODE.get((row.GuardrailStatus or "").strip(), "")


def _guardrail_reason_text(row: CandidateRow) -> str:
    code = _normalized_guardrail_code(row)
    detail = (row.GuardrailDetail or "").strip()
    if detail:
        return detail
    return _GUARDRAIL_DEFAULT_REASONS.get(code, (row.GuardrailStatus or "").strip())


def _significant_support_tokens(value: str) -> set[str]:
    return {
        token
        for token in expand_tokens(tokenize(value))
        if token and token not in _DIRECT_SUPPORT_STOP_TOKENS and not token.isdigit()
    }


def _in_the_singular(tokens: set[str]) -> set[str]:
    """Plurals folded on both sides. A word that is no support as it stands stays none in the singular."""
    ignored = {fold_plural(word) for word in _DIRECT_SUPPORT_STOP_TOKENS}
    return expand_tokens({fold_plural(token) for token in tokens}) - ignored


def _build_scope_support_tokens(scope_text: str, extracted_scope) -> set[str]:
    scope_parts = [scope_text]
    if extracted_scope is not None:
        property_context = extracted_scope.property_context
        scope_parts.append(property_context.property_type)
        scope_parts.append(property_context.location)
        scope_parts.extend(property_context.project_scopes)
        scope_parts.extend(room.name for room in extracted_scope.rooms)
        for section in extracted_scope.sections:
            scope_parts.append(section.title)
            scope_parts.extend(section.lines[:24])
            scope_parts.extend(item.name for item in section.count_items[:8])
            scope_parts.extend(item.name for item in section.measure_items[:8])
            scope_parts.extend(item.name for item in section.dimension_items[:8])
    return _significant_support_tokens(" ".join(part for part in scope_parts if part))


_SOURCE_SNIPPET_MIN_OVERLAP = 2
# A citation is meant to be a single short line an estimator can scan at a
# glance next to the row - not the whole prompt. When extraction produced no
# sections/lines, _find_source_snippet falls back to splitting the raw prompt
# on sentence boundaries; if the prompt has none (one long run-on sentence),
# that fallback yields exactly one "line" equal to the whole prompt, which
# would trivially score highest and get returned as the "citation". Reject
# anything this long rather than quote the entire prompt back at the estimator.
_SOURCE_SNIPPET_MAX_LENGTH = 200


def _normalize_for_substring_check(value: str) -> str:
    """Lowercase and collapse whitespace/punctuation so near-identical text
    compares equal regardless of minor formatting differences."""
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _find_source_snippet(
    row_name: str,
    area_hint: str,
    *,
    scope_text: str,
    extracted_scope,
) -> str | None:
    """Best-effort: find the line in the scope text that most likely describes this
    row, so the estimator can see exactly why it appeared without re-reading the
    whole prompt. Returns None rather than fabricating a citation when nothing
    scores well enough - a missing citation is honest, a wrong one is worse than none."""
    row_tokens = _significant_support_tokens(f"{row_name} {area_hint}")
    if not row_tokens:
        return None

    candidate_lines: list[str] = []
    if extracted_scope is not None:
        for section in extracted_scope.sections:
            candidate_lines.extend(section.lines)
            candidate_lines.extend(item.raw_text for item in section.count_items)
            candidate_lines.extend(item.raw_text for item in section.measure_items)
            candidate_lines.extend(item.raw_text for item in section.dimension_items)
    if not candidate_lines and scope_text:
        candidate_lines = [
            line.strip() for line in re.split(r"[\n.;]+", scope_text) if line.strip()
        ]

    best_line: str | None = None
    best_overlap = 0
    for line in candidate_lines:
        line_tokens = _significant_support_tokens(line)
        if not line_tokens:
            continue
        overlap = len(row_tokens & line_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_line = line

    required_overlap = min(_SOURCE_SNIPPET_MIN_OVERLAP, len(row_tokens))
    if (
        best_line
        and best_overlap >= required_overlap
        and len(best_line) <= _SOURCE_SNIPPET_MAX_LENGTH
    ):
        return best_line.strip()
    return None


def _looks_like_valid_source_snippet(candidate: str | None, scope_text: str) -> bool:
    """Reject an LLM-reported SourceSnippet that doesn't actually look like it came
    from the prompt - guards against a hallucinated quote presented as a citation.

    Requires the (normalized) candidate to actually appear as a substring of the
    prompt. A bag-of-words overlap check isn't enough here: the LLM could stitch a
    plausible-sounding sentence out of real words scattered across the prompt and
    still pass a token-overlap threshold without ever having "quoted" anything."""
    if not candidate or not candidate.strip():
        return False
    if len(candidate) > _SOURCE_SNIPPET_MAX_LENGTH:
        return False
    normalized_candidate = _normalize_for_substring_check(candidate)
    if not normalized_candidate:
        return False
    normalized_scope = _normalize_for_substring_check(scope_text)
    return normalized_candidate in normalized_scope


def _resolve_source_snippet(
    *,
    llm_reported: str | None,
    row_name: str,
    area_hint: str,
    scope_text: str,
    extracted_scope,
) -> str | None:
    if llm_reported and _looks_like_valid_source_snippet(llm_reported, scope_text):
        return llm_reported.strip()
    return _find_source_snippet(
        row_name, area_hint, scope_text=scope_text, extracted_scope=extracted_scope
    )


def _has_direct_scope_support(
    row: CandidateRow,
    *,
    scope_text: str,
    extracted_scope,
    takeoff_suggestion=None,
) -> bool:
    # A measured room is not, by itself, support for a job: a scope that only says "4 x 5 m extension" must not make
    # "laminate flooring 20 m2" look supported just because a floor area could be worked out. The job's own words have to
    # appear in the scope. (A takeoff quantity is still used for the quantity of a row that is supported.)
    row_tokens = _significant_support_tokens(row.WorkName)
    if not row_tokens:
        row_tokens = _significant_support_tokens(row.WorkGroupName or "")
    if not row_tokens:
        return True

    scope_tokens = _build_scope_support_tokens(scope_text, extracted_scope)
    # "worktops" in the description is the "worktop" of the work's name: without this the model's right pick for
    # "Fit new worktops and upstands" was thrown away as not asked for.
    return bool(scope_tokens & row_tokens) or bool(
        _in_the_singular(scope_tokens) & _in_the_singular(row_tokens)
    )


def _resolve_shortlist_limit(
    raw_prompt: str, extracted_scope, *, candidate_count: int = 0
) -> int:
    active_section_count = len(_extract_active_sections(raw_prompt))
    if active_section_count == 0 and extracted_scope is not None:
        active_section_count = len(
            [
                section
                for section in extracted_scope.sections
                if section.lines
                or section.count_items
                or section.measure_items
                or section.dimension_items
            ]
        )
    candidate_scale_bonus = 0
    if candidate_count > _DYNAMIC_SHORTLIST_BASE_LIMIT:
        candidate_scale_bonus = min(
            (candidate_count - _DYNAMIC_SHORTLIST_BASE_LIMIT)
            // _DYNAMIC_SHORTLIST_CANDIDATE_BONUS_DIVISOR,
            _DYNAMIC_SHORTLIST_CANDIDATE_BONUS_MAX,
        )
    return min(
        _DYNAMIC_SHORTLIST_BASE_LIMIT
        + active_section_count * _DYNAMIC_SHORTLIST_SECTION_BONUS
        + candidate_scale_bonus,
        _DYNAMIC_SHORTLIST_MAX_LIMIT,
    )


def _count_actionable_scope_sections(extracted_scope) -> int:
    if extracted_scope is None:
        return 0
    return len(
        [
            section
            for section in extracted_scope.sections
            if section.key not in {"property", "full_scope", "floor_areas_rooms"}
            and (
                section.lines
                or section.count_items
                or section.measure_items
                or section.dimension_items
            )
        ]
    )


def _minimum_budget_shortlist_size(extracted_scope) -> int:
    actionable_sections = _count_actionable_scope_sections(extracted_scope)
    if actionable_sections <= 0:
        return _PREVIEW_HARD_MIN_SHORTLIST_SIZE
    return min(max(_PREVIEW_HARD_MIN_SHORTLIST_SIZE, actionable_sections * 8), 160)


def _estimate_preview_message_chars(
    *,
    prompt: str,
    candidate_rows: list[CandidateRow],
    extracted_scope,
    accepted_examples,
) -> int:
    return len(
        build_preview_user_message(
            prompt=prompt,
            candidate_rows=candidate_rows,
            extracted_scope=extracted_scope,
            accepted_examples=accepted_examples,
        )
    )


def _build_shortlist_budget_assumption(
    *,
    original_size: int,
    final_size: int,
    rough_tokens: int,
) -> PreviewAssumption | None:
    if final_size >= original_size:
        return None
    return PreviewAssumption(
        text=(
            f"Candidate shortlist was reduced from {original_size} to {final_size} rows "
            f"to keep the LLM request within the current token budget (~{rough_tokens} input tokens)."
        ),
        kind="token_budget_trim",
        severity="info",
    )


def _build_examples_budget_assumption(
    *,
    original_count: int,
    final_count: int,
    rough_tokens: int,
) -> PreviewAssumption | None:
    if final_count >= original_count:
        return None
    action = (
        "omitted"
        if final_count == 0
        else f"reduced from {original_count} to {final_count}"
    )
    return PreviewAssumption(
        text=(
            f"Accepted examples were {action} to preserve candidate coverage within the current token budget "
            f"(~{rough_tokens} input tokens)."
        ),
        kind="token_budget_trim",
        severity="info",
    )


def _fit_accepted_examples_to_budget(
    *,
    prompt: str,
    shortlist: list[CandidateRow],
    extracted_scope,
    accepted_examples,
) -> tuple[list, PreviewAssumption | None]:
    if not accepted_examples:
        return [], None

    baseline_chars = _estimate_preview_message_chars(
        prompt=prompt,
        candidate_rows=shortlist,
        extracted_scope=extracted_scope,
        accepted_examples=accepted_examples,
    )
    if baseline_chars <= _PREVIEW_ROUGH_CHAR_BUDGET and not (
        len(shortlist) >= _PREVIEW_ACCEPTED_EXAMPLE_COVERAGE_THRESHOLD
        and baseline_chars
        > int(_PREVIEW_ROUGH_CHAR_BUDGET * _PREVIEW_ACCEPTED_EXAMPLE_PRESSURE_RATIO)
    ):
        return list(accepted_examples), None

    example_variants: list[list] = []
    if len(accepted_examples) > 1:
        example_variants.append(list(accepted_examples[:1]))
    example_variants.append([])

    best_variant = list(accepted_examples)
    best_chars = baseline_chars
    chosen_assumption: PreviewAssumption | None = None

    for variant in example_variants:
        variant_chars = _estimate_preview_message_chars(
            prompt=prompt,
            candidate_rows=shortlist,
            extracted_scope=extracted_scope,
            accepted_examples=variant,
        )
        if variant_chars < best_chars:
            best_variant = list(variant)
            best_chars = variant_chars
            chosen_assumption = _build_examples_budget_assumption(
                original_count=len(accepted_examples),
                final_count=len(variant),
                rough_tokens=max(variant_chars // 4, 1),
            )
        if variant_chars <= _PREVIEW_ROUGH_CHAR_BUDGET:
            break

    return best_variant, chosen_assumption


def _fit_shortlist_to_budget(
    *,
    prompt: str,
    shortlist: list[CandidateRow],
    extracted_scope,
    accepted_examples,
) -> tuple[list[CandidateRow], PreviewAssumption | None]:
    if len(shortlist) <= 1:
        return shortlist, None

    current = shortlist
    message_chars = _estimate_preview_message_chars(
        prompt=prompt,
        candidate_rows=current,
        extracted_scope=extracted_scope,
        accepted_examples=accepted_examples,
    )
    if message_chars <= _PREVIEW_ROUGH_CHAR_BUDGET:
        return current, None

    minimum_size = min(_minimum_budget_shortlist_size(extracted_scope), len(shortlist))
    while len(current) > minimum_size and message_chars > _PREVIEW_ROUGH_CHAR_BUDGET:
        next_size = max(minimum_size, len(current) - _PREVIEW_SHORTLIST_TRIM_STEP)
        current = current[:next_size]
        message_chars = _estimate_preview_message_chars(
            prompt=prompt,
            candidate_rows=current,
            extracted_scope=extracted_scope,
            accepted_examples=accepted_examples,
        )

    while (
        len(current) > _PREVIEW_HARD_MIN_SHORTLIST_SIZE
        and message_chars > _PREVIEW_ROUGH_CHAR_BUDGET
    ):
        next_size = max(
            _PREVIEW_HARD_MIN_SHORTLIST_SIZE,
            len(current) - _PREVIEW_SHORTLIST_TRIM_STEP,
        )
        if next_size >= len(current):
            break
        current = current[:next_size]
        message_chars = _estimate_preview_message_chars(
            prompt=prompt,
            candidate_rows=current,
            extracted_scope=extracted_scope,
            accepted_examples=accepted_examples,
        )

    return current, _build_shortlist_budget_assumption(
        original_size=len(shortlist),
        final_size=len(current),
        rough_tokens=max(message_chars // 4, 1),
    )


def _looks_like_token_budget_error(exc: Exception) -> bool:
    fragments: list[str] = []
    current: BaseException | None = exc
    while current is not None:
        text = str(current).strip()
        if text:
            fragments.append(text.lower())
        current = current.__cause__
    haystack = " ".join(fragments)
    return any(
        marker in haystack
        for marker in (
            "request too large",
            "tokens per min",
            "rate_limit_exceeded",
            "input or output tokens must be reduced",
        )
    )


def _retry_trimmed_shortlist(
    *,
    prompt: str,
    shortlist: list[CandidateRow],
    extracted_scope,
    accepted_examples,
) -> tuple[list[CandidateRow], PreviewAssumption | None]:
    if len(shortlist) <= _PREVIEW_HARD_MIN_SHORTLIST_SIZE:
        return shortlist, None

    next_size = max(
        _PREVIEW_HARD_MIN_SHORTLIST_SIZE, len(shortlist) - _PREVIEW_SHORTLIST_TRIM_STEP
    )
    trimmed = shortlist[:next_size]
    message_chars = _estimate_preview_message_chars(
        prompt=prompt,
        candidate_rows=trimmed,
        extracted_scope=extracted_scope,
        accepted_examples=accepted_examples,
    )
    return trimmed, _build_shortlist_budget_assumption(
        original_size=len(shortlist),
        final_size=len(trimmed),
        rough_tokens=max(message_chars // 4, 1),
    )


def _apply_guardrail_policy(
    matched_row: PreviewMatchedRow,
    *,
    row: CandidateRow,
) -> tuple[bool, list[PreviewAssumption], PreviewUnmatchedItem | None]:
    code = _normalized_guardrail_code(row)
    if not code:
        return False, [], None

    reason = _guardrail_reason_text(row)
    assumptions: list[PreviewAssumption] = []
    if code == "do_not_include":
        assumptions.append(
            PreviewAssumption(
                text=f"Guardrail excluded '{row.WorkName}' from the AI draft because it is marked do_not_include.",
                kind="guardrail_excluded",
                severity="warning",
            )
        )
        return (
            True,
            assumptions,
            PreviewUnmatchedItem(
                source_text=row.WorkName,
                reason=reason
                or "This item is marked do_not_include and should not be auto-added to the quote.",
            ),
        )

    if code in _REVIEW_GUARDRAIL_CODES:
        matched_row.NeedsReview = True
        matched_row.Confidence = min(matched_row.Confidence, 0.74)
        matched_row.ReviewReason = _append_review_reason(
            matched_row.ReviewReason,
            reason or "Pricing review due to guardrail status.",
        )
        assumptions.append(
            PreviewAssumption(
                text=f"Guardrail review retained for '{row.WorkName}': {reason or 'Pricing review due to guardrail status.'}",
                kind="guardrail_review",
                severity="warning",
            )
        )

    return False, assumptions, None


_UFH_NAMED = re.compile(r"under[\s-]?floor\s+heating|\bufh\b", re.IGNORECASE)


def _is_measured_ufh(row: PreviewMatchedRow) -> bool:
    return (
        row.Unit in {"m²", "m2"}
        and row.QUANTITY > 0
        and bool(_UFH_NAMED.search(row.SourceSnippet or ""))
    )


def _apply_specialist_trade_review(
    matched_row: PreviewMatchedRow,
    *,
    row: CandidateRow,
    segment: str,
) -> list[PreviewAssumption]:
    assumptions: list[PreviewAssumption] = []
    tokens = tokenize(
        " ".join(
            filter(
                None,
                [
                    row.WorkName,
                    row.WorkItemCode or "",
                    row.WorkGroupName or "",
                    segment,
                ],
            )
        )
    )

    specialist_reasons: list[str] = []
    specialist_trade_tags: list[str] = []
    if ("consumer" in tokens and "unit" in tokens) or (
        "distribution" in tokens and "board" in tokens
    ):
        specialist_reasons.append(
            "Consumer unit / board work should stay on specialist review because board spec, protection type, and testing scope still need confirmation."
        )
        specialist_trade_tags.append("electrical")
    if "rewire" in tokens:
        specialist_reasons.append(
            "Rewire scope should stay on specialist review because circuit count, containment, and testing scope usually need a manual electrical decision."
        )
        specialist_trade_tags.append("electrical")
    if "circuit" in tokens:
        specialist_reasons.append(
            "Circuit-based electrical scope should stay on specialist review because circuit schedule, load assumptions, and certification requirements need confirmation."
        )
        specialist_trade_tags.append("electrical")
    if any(token in tokens for token in {"boiler", "cylinder", "megaflo"}):
        specialist_reasons.append(
            "Boiler / cylinder work should stay on specialist review because appliance spec, flue or discharge routing, and commissioning scope still need confirmation."
        )
        specialist_trade_tags.append("plumbing-heating")
    if "ufh" in tokens or ("underfloor" in tokens and "heating" in tokens):
        specialist_reasons.append(
            "Underfloor heating scope should stay on specialist review because zoning, manifold layout, controls, and floor build-up coordination need confirmation."
        )
        specialist_trade_tags.append("plumbing-heating")
    if "gas" in tokens and any(
        token in tokens for token in {"line", "pipe", "pipework"}
    ):
        specialist_reasons.append(
            "Gas line scope should stay on specialist review because route, capacity, and compliance requirements need confirmation."
        )
        specialist_trade_tags.append("plumbing-heating")
    if any(token in tokens for token in {"manifold", "soil", "drain", "stack"}):
        specialist_reasons.append(
            "Drainage / manifold / soil-stack work should stay on specialist review because routing, access, and connection strategy still need confirmation."
        )
        specialist_trade_tags.append("plumbing-heating")

    if specialist_reasons:
        matched_row.NeedsReview = True
        # Underfloor heating the scope names with its area is asked for, not guessed: it stays flagged but is ticked.
        cap = (
            0.75
            if len(specialist_reasons) == 1 and _is_measured_ufh(matched_row)
            else 0.74
        )
        matched_row.Confidence = min(matched_row.Confidence, cap)
        for reason in specialist_reasons:
            matched_row.ReviewReason = _append_review_reason(
                matched_row.ReviewReason, reason
            )
        scope_label = "specialist trade"
        if (
            "electrical" in specialist_trade_tags
            and "plumbing-heating" in specialist_trade_tags
        ):
            scope_label = "specialist electrical and plumbing/heating"
        elif "electrical" in specialist_trade_tags:
            scope_label = "specialist electrical"
        elif "plumbing-heating" in specialist_trade_tags:
            scope_label = "specialist plumbing/heating"
        assumptions.append(
            PreviewAssumption(
                text=f"{scope_label.capitalize()} review retained for '{row.WorkName}' because the matched scope includes high-risk engineering decisions that still need manual confirmation.",
                kind="specialist_review",
                severity="warning",
            )
        )

    return assumptions


def _apply_unit_family_review(matched_row: PreviewMatchedRow) -> list[PreviewAssumption]:
    """Flag a row whose scope line states a length/area/volume in another family than the work's unit (see unit_check)."""
    sentence = unit_family_mismatch(matched_row.Unit, matched_row.SourceSnippet)
    if not sentence:
        return []
    matched_row.NeedsReview = True
    # Below the draft's tick-by-default line: a quantity in the wrong unit must be looked at before it is taken.
    matched_row.Confidence = min(matched_row.Confidence, 0.74)
    matched_row.ReviewReason = " ".join(
        part for part in (matched_row.ReviewReason, sentence) if part
    )
    return [
        PreviewAssumption(
            text=f"{matched_row.WorkName}: {sentence}",
            kind="unit_mismatch",
            severity="warning",
        )
    ]


def _apply_hourly_unit_review(
    matched_row: PreviewMatchedRow,
    *,
    row: CandidateRow,
    scope_text: str,
    matched_section_key: str | None,
) -> list[PreviewAssumption]:
    normalized_unit = normalize_unit(row.Unit)
    if normalized_unit != "hour":
        return []

    section_key = matched_section_key or ""
    lowered_scope = scope_text.lower()
    lowered_name = (row.WorkName or "").strip().lower()
    assumptions: list[PreviewAssumption] = []
    review_reason: str | None = None

    if any(hint in lowered_name for hint in _GENERIC_HOURLY_NAME_HINTS):
        review_reason = "This match uses a generic hourly row. Prefer a more specific counted or measured row if one exists in the catalog."
    elif section_key == "electrical" and any(
        keyword in lowered_scope
        for keyword in (
            "switch",
            "socket",
            "spotlight",
            "downlight",
            "extractor",
            "appliance",
            "thermostat",
        )
    ):
        review_reason = "Electrical point scope matched to an hourly row. Confirm whether a point-based electrical row should be used instead."
    elif section_key in {"plumbing", "heating"} and any(
        keyword in lowered_scope
        for keyword in (
            "radiator",
            "basin",
            "bath",
            "shower",
            "toilet",
            "wc",
            "boiler",
            "ufh",
        )
    ):
        review_reason = "Plumbing / heating scope matched to an hourly row. Confirm whether a point-based or measured row should be used instead."
    elif (
        section_key in {"flooring", "tiling", "plastering", "ceilings_and_insulation"}
        and matched_row.QUANTITY >= 8
    ):
        review_reason = "Area-driven finish scope matched to an hourly row. Confirm whether an m2-based row should be used instead."
    elif section_key in {"joinery", "carpentry", "woodwork_painting"} and any(
        keyword in lowered_scope
        for keyword in ("skirting", "architrave", "window board")
    ):
        review_reason = "Joinery finish scope matched to an hourly row. Confirm whether a length- or count-based row should be used instead."
    elif section_key == "ceilings_and_insulation" and any(
        keyword in lowered_scope
        for keyword in ("insulation", "rockwool", "pir", "acoustic")
    ):
        review_reason = "Insulation scope matched to an hourly row. Confirm whether an m2-based insulation row should be used instead."

    if not review_reason:
        return assumptions

    matched_row.NeedsReview = True
    matched_row.Confidence = min(matched_row.Confidence, 0.72)
    matched_row.ReviewReason = _append_review_reason(
        matched_row.ReviewReason, review_reason
    )
    assumptions.append(
        PreviewAssumption(
            text=f"Hourly review retained for '{row.WorkName}' because the current scope looks count- or area-driven rather than open-ended labour time.",
            kind="hourly_row_review",
            severity="warning",
        )
    )
    return assumptions


def _build_preview_row_from_candidate(
    row: CandidateRow,
    quantity: float,
    area: str,
    confidence: float,
    needs_review: bool,
    review_reason: str | None = None,
    matched_section_key: str | None = None,
    matched_section_title: str | None = None,
    matched_section_order: int | None = None,
    source_snippet: str | None = None,
) -> PreviewMatchedRow:
    client_cost_per_unit = resolve_client_cost_per_unit(
        is_fixed_rate=row.IsFixedRate,
        fixed_client_rate=row.FixedClientRate,
        work_labour_cost=row.WorkLabourCost,
        work_mat_cost=row.WorkMatCost,
        work_other_cost=row.WorkOtherCost,
        labour_markup=row.LabourMarkup,
        material_markup=row.MaterialMarkup,
        profit=row.PROFIT,
        work_qty_for_norm=row.WorkQTYforNorm,
    )
    client_total_cost = calculate_client_total_cost(quantity, client_cost_per_unit)

    return PreviewMatchedRow(
        INSIDEQUOTESGUID=row.INSIDEQUOTESGUID,
        WORKGUID=row.WORKGUID,
        WorkName=row.WorkName,
        Unit=row.Unit,
        AREA=area,
        QUANTITY=quantity,
        PROFIT=row.PROFIT,
        LabourMarkup=row.LabourMarkup,
        MaterialMarkup=row.MaterialMarkup,
        WorkLabourCost=row.WorkLabourCost,
        WorkMatCost=row.WorkMatCost,
        WorkOtherCost=row.WorkOtherCost,
        WorkQTYforNorm=row.WorkQTYforNorm,
        ClientCostPerUnit=client_cost_per_unit,
        ClientTotalCost=client_total_cost,
        Confidence=round(confidence, 2),
        NeedsReview=needs_review,
        ReviewReason=review_reason,
        SourceSnippet=source_snippet,
        MatchedSectionKey=matched_section_key,
        MatchedSectionTitle=matched_section_title,
        MatchedSectionOrder=matched_section_order,
    )


def _build_review_summary(
    matched_rows: list[PreviewMatchedRow],
    unmatched_items: list[PreviewUnmatchedItem],
    assumptions: list[PreviewAssumption],
) -> PreviewReviewSummary:
    review_count = sum(1 for row in matched_rows if row.NeedsReview)
    return PreviewReviewSummary(
        matched_count=len(matched_rows),
        ready_count=len(matched_rows) - review_count,
        review_count=review_count,
        unmatched_count=len(unmatched_items),
        assumption_count=len(assumptions),
    )


def _truncate_fallback_reason(reason: str, *, limit: int = 240) -> str:
    normalized = " ".join((reason or "").split()).strip()
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[: limit - 3].rstrip()}..."


def _build_preview_telemetry(
    request: PreviewRequest,
    *,
    shortlist_size: int,
    extracted_scope,
    llm_metadata: dict[str, object] | None = None,
    accepted_example_count: int | None = None,
    fallback_reason: str = "",
) -> PreviewTelemetry:
    room_count = 0
    if extracted_scope is not None:
        room_count = (
            getattr(extracted_scope.takeoff_summary, "room_count", 0)
            or len(getattr(extracted_scope, "room_takeoff", []) or [])
            or len(getattr(extracted_scope, "rooms", []) or [])
        )

    llm_metadata = llm_metadata or {}
    rules_context = request.rules_context
    return PreviewTelemetry(
        candidate_row_count=len(request.candidate_rows),
        shortlist_size=shortlist_size,
        accepted_example_count=len(request.accepted_examples)
        if accepted_example_count is None
        else accepted_example_count,
        room_count=room_count,
        llm_attempt_count=int(llm_metadata.get("llm_attempt_count", 0) or 0),
        llm_latency_ms=int(llm_metadata.get("llm_latency_ms", 0) or 0),
        parse_retry_used=bool(llm_metadata.get("parse_retry_used", False)),
        structured_output_mode=str(
            llm_metadata.get("structured_output_mode", "") or ""
        ),
        fallback_reason=_truncate_fallback_reason(fallback_reason),
        takeoff_heuristics_version=TAKEOFF_HEURISTICS_VERSION
        if extracted_scope is not None
        else "",
        takeoff_heuristics_source=TAKEOFF_HEURISTICS_SOURCE
        if extracted_scope is not None
        else "",
        rule_version=rules_context.rule_version if rules_context is not None else "",
        canonical_source=rules_context.canonical_source
        if rules_context is not None
        else "",
        runtime_source=rules_context.runtime_source
        if rules_context is not None
        else "",
        published_version=rules_context.published_version
        if rules_context is not None
        else "",
        published_at=rules_context.published_at or ""
        if rules_context is not None
        else "",
    )


def _build_extracted_scope(prompt: str):
    try:
        return extract_scope(prompt)
    except Exception:
        logger.exception(
            "Structured scope extraction failed during preview generation."
        )
        return None


def _has_normalized_input(request: PreviewRequest) -> bool:
    return bool(request.normalized_prompt_markdown or request.normalized_scope)


def _is_untouched_normalisation(request: PreviewRequest) -> bool:
    """The service's own rewrite, sent back as it was: the person edits the text and the structured scope is dropped."""
    return bool(request.normalized_prompt_markdown and request.normalized_scope)


_JOB_CONTEXT_HEADING = "ANSWERS ABOUT THE WHOLE JOB"


def _without_job_context(piece: str) -> str:
    return piece.split(_JOB_CONTEXT_HEADING)[0].rstrip()


def _job_context(request: PreviewRequest) -> str:
    """The person's answers to the questions, for every piece of a long scope."""
    if not _is_untouched_normalisation(request):
        return ""
    lines = []
    for answer in request.clarification_answers:
        value = answer.value
        if isinstance(value, list):
            value = ", ".join(str(item) for item in value)
        elif isinstance(value, bool):
            value = "Yes" if value else "No"
        if str(value).strip():
            label = answer.question_id.replace("_", " ")
            lines.append(f"{label}: {str(value).strip()}")
    if not lines:
        return ""
    return "\n".join(
        [
            f"{_JOB_CONTEXT_HEADING} (for the lines above; never add a row from these alone):",
            *lines,
        ]
    )


def _scope_for_piece(extracted_scope, piece: str):
    """Rooms and takeoff are the job's; the sections and the scope sentences are only this piece's. With the whole job's,
    every call tried to cover everything, and the works shortlisted for the flooring lines were the ones the rest of the
    letter asks for (floor removal came 45th, floor insulation 107th, neither reached the model)."""
    if extracted_scope is None:
        return None
    own = _build_extracted_scope(piece)
    property_context = extracted_scope.property_context.model_copy(
        update={
            "project_scopes": own.property_context.project_scopes if own else [],
        }
    )
    return extracted_scope.model_copy(
        update={
            "sections": own.sections if own else [],
            "property_context": property_context,
        }
    )


def _resolve_preview_input(request: PreviewRequest) -> tuple[str, object | None, str]:
    if _is_untouched_normalisation(request):
        # Works are picked from the person's own words: the rewrite loses bullets and cuts sentences at commas, so
        # lines vanish. It is kept for the questions and the takeoff.
        own = _build_extracted_scope(request.prompt)
        extracted_scope = request.normalized_scope
        if own and own.sections:
            extracted_scope = extracted_scope.model_copy(
                update={"sections": own.sections}
            )
        return request.prompt.strip(), extracted_scope, "normalized"
    if _has_normalized_input(request):
        normalized_prompt = (
            request.normalized_prompt_markdown or request.prompt
        ).strip()
        extracted_scope = request.normalized_scope or _build_extracted_scope(
            normalized_prompt
        )
        # When scope comes from document analysis (sections=[]), supplement sections from the
        # user's scope prompt so shortlisting and active_scope_sections work correctly.
        if extracted_scope is not None and not extracted_scope.sections:
            prompt_scope = _build_extracted_scope(normalized_prompt)
            if prompt_scope and prompt_scope.sections:
                extracted_scope = extracted_scope.model_copy(
                    update={"sections": prompt_scope.sections}
                )
        return normalized_prompt, extracted_scope, "normalized"
    extracted_scope = _build_extracted_scope(request.prompt)
    return request.prompt, extracted_scope, "raw"


# Pricing the unmatched items is extra: the draft must come back without it rather than not at all. The site stops
# waiting after 120 s, so pricing has to be over well before that, counted from when the draft was started.
PRICING_DEADLINE_SECONDS = 90.0
PRICING_GROUP_SIZE = 6  # measured: 25 items in one call took 36 s of its 45 s limit; in groups side by side, 20 s


def _price_unmatched_items_safely(
    unmatched_items: list[PreviewUnmatchedItem],
    catalog_context: CatalogContext | None,
    assumptions: list[PreviewAssumption],
    started: float | None = None,
) -> list[CustomPricedRow]:
    """Prices the unmatched items in groups, side by side, within what is left of the draft's time. Whatever fails or is
    late surfaces as a visible assumption instead of looking identical to "nothing needed custom pricing"."""
    if not (unmatched_items and catalog_context):
        return []
    from app.services.custom_work_service import (
        CustomPricingUnavailable,
        batch_price_unmatched,
    )

    groups = [
        unmatched_items[index : index + PRICING_GROUP_SIZE]
        for index in range(0, len(unmatched_items), PRICING_GROUP_SIZE)
    ]
    elapsed = 0.0 if started is None else time.monotonic() - started
    time_left = PRICING_DEADLINE_SECONDS - elapsed
    pool = ThreadPoolExecutor(max_workers=min(PREVIEW_BATCH_WORKERS, len(groups)))
    try:
        futures = [
            pool.submit(batch_price_unmatched, group, catalog_context)
            for group in groups
            if time_left > 0
        ]
        done, _ = wait(futures, timeout=max(time_left, 0))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    priced: list[CustomPricedRow] = []
    unpriced = 0
    for index, group in enumerate(groups):
        future = futures[index] if index < len(futures) else None
        if future not in done:
            unpriced += len(group)
            continue
        try:
            priced.extend(future.result())
        except CustomPricingUnavailable:
            unpriced += len(group)
    if unpriced:
        assumptions.append(
            PreviewAssumption(
                text=(
                    f"Custom pricing could not be generated for {unpriced} unmatched "
                    "item(s) — AI pricing was unavailable. Price these manually or retry."
                ),
                kind="custom_pricing_failed",
                severity="warning",
            )
        )
    return priced


def _build_response_warnings(
    assumptions: list[PreviewAssumption], *, extra_messages: list[str] | None = None
) -> list[str]:
    warnings: list[str] = []
    for assumption in assumptions:
        if assumption.severity != "warning":
            continue
        text = (assumption.text or "").strip()
        if text and text not in warnings:
            warnings.append(text)
    for message in extra_messages or []:
        normalized = " ".join(message.split()).strip()
        if normalized and normalized not in warnings:
            warnings.append(normalized)
    return warnings[:8]


def _build_coverage_summary(
    matched_rows: list[PreviewMatchedRow],
    unmatched_items: list[PreviewUnmatchedItem],
    extracted_scope,
    *,
    normalized_scope_used: bool,
) -> PreviewCoverageSummary:
    matched_section_count = len(
        {row.MatchedSectionKey for row in matched_rows if row.MatchedSectionKey}
    )
    section_count = 0
    room_count = 0
    if extracted_scope is not None:
        section_count = len(
            [
                section
                for section in getattr(extracted_scope, "sections", [])
                if section.lines
                or section.count_items
                or section.measure_items
                or section.dimension_items
            ]
        )
        room_count = (
            getattr(extracted_scope.takeoff_summary, "room_count", 0)
            or len(getattr(extracted_scope, "room_takeoff", []) or [])
            or len(getattr(extracted_scope, "rooms", []) or [])
        )
    return PreviewCoverageSummary(
        room_count=room_count,
        section_count=section_count,
        matched_section_count=matched_section_count,
        unmatched_item_count=len(unmatched_items),
        normalized_scope_used=normalized_scope_used,
    )


def _normalize_queue_code(value: str, *, fallback: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return normalized or fallback


_INDICATIVE_RANGE_TIGHT_BAND = 0.10
_INDICATIVE_RANGE_WIDE_BAND = 0.35
_INDICATIVE_RANGE_CONFIDENT_THRESHOLD = 0.8
_INDICATIVE_RANGE_UNMATCHED_HIGH_FACTOR = 0.5


_INDICATIVE_RANGE_INCOMPLETE_RATIO = 0.15


def _build_indicative_range(
    matched_rows: list[PreviewMatchedRow],
    unmatched_items: list[PreviewUnmatchedItem],
    custom_priced_rows: list[CustomPricedRow],
    coverage_summary: PreviewCoverageSummary | None = None,
) -> PreviewIndicativeRange | None:
    """A confidence-weighted spread of the totals already computed for this
    preview - not a second pricing system. Confident rows (not flagged for
    review, high match confidence) get a tight +-10% band; everything else
    (low-confidence matches, custom-priced unmatched items) gets a wide +-35%
    band. Unresolved scope (items the AI never matched at all) only widens the
    high end, since a missing row can only make the real total go up."""
    if not matched_rows and not custom_priced_rows:
        return None

    matched_total = sum(row.ClientTotalCost for row in matched_rows)
    confident_total = sum(
        row.ClientTotalCost
        for row in matched_rows
        if not row.NeedsReview
        and row.Confidence >= _INDICATIVE_RANGE_CONFIDENT_THRESHOLD
    )
    uncertain_total = matched_total - confident_total
    custom_total = sum(
        row.labour_cost + row.material_cost + row.other_cost
        for row in custom_priced_rows
    )

    low = (
        confident_total * (1 - _INDICATIVE_RANGE_TIGHT_BAND)
        + uncertain_total * (1 - _INDICATIVE_RANGE_WIDE_BAND)
        + custom_total * (1 - _INDICATIVE_RANGE_WIDE_BAND)
    )
    high = (
        confident_total * (1 + _INDICATIVE_RANGE_TIGHT_BAND)
        + uncertain_total * (1 + _INDICATIVE_RANGE_WIDE_BAND)
        + custom_total * (1 + _INDICATIVE_RANGE_WIDE_BAND)
    )

    if unmatched_items:
        priced_row_count = len(matched_rows) + len(custom_priced_rows)
        average_row_cost = (
            (matched_total + custom_total) / priced_row_count
            if priced_row_count
            else 0.0
        )
        high += (
            len(unmatched_items)
            * average_row_cost
            * _INDICATIVE_RANGE_UNMATCHED_HIGH_FACTOR
        )

    low = max(0.0, round(low, 2))
    high = max(low, round(high, 2))

    needs_review_count = sum(1 for row in matched_rows if row.NeedsReview)
    basis_parts = [
        f"{len(matched_rows)} row{'s' if len(matched_rows) != 1 else ''} matched"
    ]
    if needs_review_count:
        basis_parts.append(f"{needs_review_count} flagged for review")
    if unmatched_items:
        basis_parts.append(
            f"{len(unmatched_items)} scope item{'s' if len(unmatched_items) != 1 else ''} unmatched"
        )

    # A missing catalog match per line item is one signal, but a whole scope
    # section (e.g. plastering, flooring) with zero matched rows is a much
    # bigger gap than any single unmatched line — count both so a draft that's
    # "mostly matched by item count" but missing entire sections still gets
    # flagged as incomplete.
    priced_row_count = len(matched_rows) + len(custom_priced_rows)
    total_item_count = priced_row_count + len(unmatched_items)
    unmatched_item_ratio = (
        len(unmatched_items) / total_item_count if total_item_count else 0.0
    )

    missing_section_count = 0
    missing_section_ratio = 0.0
    if coverage_summary is not None and coverage_summary.section_count:
        missing_section_count = max(
            0, coverage_summary.section_count - coverage_summary.matched_section_count
        )
        missing_section_ratio = missing_section_count / coverage_summary.section_count
    if missing_section_count:
        basis_parts.append(
            f"{missing_section_count} scope section"
            f"{'s' if missing_section_count != 1 else ''} not priced yet"
        )

    incomplete = (
        unmatched_item_ratio >= _INDICATIVE_RANGE_INCOMPLETE_RATIO
        or missing_section_ratio >= _INDICATIVE_RANGE_INCOMPLETE_RATIO
    )
    basis = ", ".join(basis_parts) + "."
    if incomplete:
        basis = (
            "Not enough of the scope is priced yet for this number to mean "
            "much — " + basis
        )

    return PreviewIndicativeRange(
        low=low,
        high=high,
        matched_total=round(matched_total + custom_total, 2),
        basis=basis,
        incomplete=incomplete,
    )


_DUPLICATE_NAME_SIMILARITY_THRESHOLD = 0.82
_DUPLICATE_MIN_SHARED_TOKENS = 2
_DUPLICATE_NORMALIZE_RE = re.compile(r"[^a-z\s]")


def _normalize_work_name_for_duplicate_check(name: str) -> str:
    lowered = name.lower()
    stripped = _DUPLICATE_NORMALIZE_RE.sub(" ", lowered)
    return re.sub(r"\s+", " ", stripped).strip()


# Words that say what a work is done to. When each name has one the other lacks, they are two works.
_DUPLICATE_SUBJECT_WORDS = frozenset(
    "electrical electric water gas heating floor floors wall walls ceiling ceilings "
    "internal external skirting architrave door doors window windows".split()
)


# Words every fitting line shares: they say what is done, not what it is done to.
_DUPLICATE_FITTING_WORDS = frozenset(
    "client supply supplied install installation fit fitting connect connection hook hookup standard new".split()
)


def _names_different_subjects(name_a: str, name_b: str) -> bool:
    words_a, words_b = set(name_a.split()), set(name_b.split())
    return bool(
        (words_a - words_b) & _DUPLICATE_SUBJECT_WORDS
        and (words_b - words_a) & _DUPLICATE_SUBJECT_WORDS
    )


def _is_same_work_elsewhere(row_a: PreviewMatchedRow, row_b: PreviewMatchedRow) -> bool:
    """One work kept for two named places ("strip the floor" in the kitchen and in the hallway): not counted twice."""
    area_a = (row_a.AREA or "").strip().lower()
    area_b = (row_b.AREA or "").strip().lower()
    return (
        row_a.INSIDEQUOTESGUID.split("#")[0] == row_b.INSIDEQUOTESGUID.split("#")[0]
        and bool(area_a and area_b)
        and area_a != area_b
    )


def _build_duplicate_flags(
    matched_rows: list[PreviewMatchedRow],
) -> list[PreviewDuplicateFlag]:
    """Detect two DIFFERENT matched rows that look like the same work counted
    twice in the same room/section. The existing used_ids dedup in
    _generate_llm_preview only rejects the model picking the exact same catalog
    row id twice - it does nothing for two different rows describing
    overlapping scope (e.g. two "strip out kitchen" variants both matched for
    the same room). Grouped by section/area first (cheap, no LLM call) so this
    never compares unrelated rows from opposite ends of the quote; within a
    group, both a string-similarity threshold AND a minimum shared-token count
    must hold, so short generic names like "Paint walls" vs "Paint ceiling"
    don't false-positive on the string ratio alone."""
    groups: dict[str, list[PreviewMatchedRow]] = {}
    for row in matched_rows:
        key = row.MatchedSectionKey or (row.AREA or "").strip().lower()
        if not key:
            # No section/area to group by - give each such row its own key so it's
            # never compared against another ungrouped row. Bucketing every
            # ungrouped row together would compare unrelated rows from opposite
            # ends of the quote just because neither happened to have an AREA,
            # which is exactly what the section/area grouping above is meant to
            # prevent (e.g. generic Preliminaries lines with no room assigned).
            key = f"_ungrouped:{row.INSIDEQUOTESGUID}"
        groups.setdefault(key, []).append(row)

    flags: list[PreviewDuplicateFlag] = []
    for scope_label, rows in groups.items():
        if len(rows) < 2:
            continue
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                row_a, row_b = rows[i], rows[j]
                if row_a.INSIDEQUOTESGUID == row_b.INSIDEQUOTESGUID:
                    continue
                if _is_same_work_elsewhere(row_a, row_b):
                    continue
                name_a = _normalize_work_name_for_duplicate_check(row_a.WorkName)
                name_b = _normalize_work_name_for_duplicate_check(row_b.WorkName)
                if not name_a or not name_b:
                    continue
                if _names_different_subjects(name_a, name_b):
                    continue
                similarity = SequenceMatcher(None, name_a, name_b).ratio()
                if similarity < _DUPLICATE_NAME_SIMILARITY_THRESHOLD:
                    continue
                tokens_a = _significant_support_tokens(row_a.WorkName)
                tokens_b = _significant_support_tokens(row_b.WorkName)
                if len(tokens_a & tokens_b) < _DUPLICATE_MIN_SHARED_TOKENS:
                    continue
                # A bath and a toilet are both "install and connect (client supply)".
                subject_a = tokens_a - _DUPLICATE_FITTING_WORDS
                subject_b = tokens_b - _DUPLICATE_FITTING_WORDS
                if subject_a and subject_b and not subject_a & subject_b:
                    continue
                flags.append(
                    PreviewDuplicateFlag(
                        row_a_guid=row_a.INSIDEQUOTESGUID,
                        row_b_guid=row_b.INSIDEQUOTESGUID,
                        row_a_title=row_a.WorkName,
                        row_b_title=row_b.WorkName,
                        similarity=round(similarity, 2),
                        scope_label=""
                        if scope_label.startswith("_ungrouped:")
                        else scope_label,
                        suggested_action="Keep whichever better matches the scope, or confirm both rows are genuinely separate work before applying.",
                    )
                )
    return flags


_DOUBLE_READ_RECOMMEND_TOTAL_THRESHOLD = 15000.0
_DOUBLE_READ_RECOMMEND_REVIEW_RATIO_THRESHOLD = 0.3
_DOUBLE_READ_TEMPERATURE = 0.4
_DOUBLE_READ_QUANTITY_TOLERANCE = 0.15


def _should_recommend_double_read(matched_rows: list[PreviewMatchedRow]) -> bool:
    """Advisory only - never triggers a second LLM pass by itself. A large draft
    or one with a lot of low-confidence rows is where an independent cross-check
    is actually worth the extra cost/latency; the frontend uses this to
    pre-highlight the manual "Re-check independently" button, not to auto-run it."""
    if not matched_rows:
        return False
    matched_total = sum(row.ClientTotalCost for row in matched_rows)
    if matched_total > _DOUBLE_READ_RECOMMEND_TOTAL_THRESHOLD:
        return True
    review_ratio = sum(1 for row in matched_rows if row.NeedsReview) / len(matched_rows)
    return review_ratio > _DOUBLE_READ_RECOMMEND_REVIEW_RATIO_THRESHOLD


def _run_double_read(
    client: LLMClient,
    *,
    source_prompt: str,
    shortlist: list[CandidateRow],
    extracted_scope,
    document_context: str | None,
    matched_rows: list[PreviewMatchedRow],
) -> PreviewDoubleReadSummary | None:
    """Run an independent, perturbed second pass over the same scope and mark
    each first-pass row's Corroborated field. The first pass runs at
    temperature=0 (hardcoded default), so a naive identical re-run would just
    repeat the same answer and prove nothing - this pass instead uses a nonzero
    temperature, a shuffled candidate order (structured-output list position
    bias is real), and no few-shot accepted_examples (removes anchoring toward
    previously-accepted rows). Both passes validate through the same
    catalog-pricing path; this second pass is only ever used for cross-check,
    never to override the first pass's pricing. Returns None (leaving every
    row's Corroborated untouched) if the second pass itself fails - this is an
    advisory cross-check, not something that should fail the whole preview."""
    shuffled_shortlist = list(shortlist)
    # Seeded on the prompt text so a given request perturbs deterministically
    # (reproducible in tests) without ever repeating the exact same order twice
    # for genuinely different scopes.
    random.Random(source_prompt).shuffle(shuffled_shortlist)

    try:
        second_pass_output = client.preview_match(
            prompt=source_prompt,
            candidate_rows=shuffled_shortlist,
            extracted_scope=extracted_scope,
            accepted_examples=None,
            document_context=document_context,
            temperature=_DOUBLE_READ_TEMPERATURE,
        )
    except Exception:
        return None

    second_pass_quantity_by_guid: dict[str, float] = {
        row.INSIDEQUOTESGUID: (row.QUANTITY or 0)
        for row in second_pass_output.matched_rows
    }

    corroborated_count = 0
    diverged_count = 0
    only_in_first_pass_count = 0
    for row in matched_rows:
        second_pass_quantity = second_pass_quantity_by_guid.get(
            row.INSIDEQUOTESGUID.split(_REPEAT_MARK)[0]
        )
        if second_pass_quantity is None:
            row.Corroborated = False
            only_in_first_pass_count += 1
            continue
        # A row still waiting for its measurement is 0 in both passes: that agrees; a figure in only one does not.
        if row.QUANTITY > 0:
            quantity_diff_ratio = (
                abs(second_pass_quantity - row.QUANTITY) / row.QUANTITY
            )
        else:
            quantity_diff_ratio = 0.0 if second_pass_quantity <= 0 else 1.0
        if quantity_diff_ratio <= _DOUBLE_READ_QUANTITY_TOLERANCE:
            row.Corroborated = True
            corroborated_count += 1
        else:
            row.Corroborated = False
            diverged_count += 1

    first_pass_guids = {
        row.INSIDEQUOTESGUID.split(_REPEAT_MARK)[0] for row in matched_rows
    }
    only_in_second_pass_count = len(
        [guid for guid in second_pass_quantity_by_guid if guid not in first_pass_guids]
    )

    return PreviewDoubleReadSummary(
        corroborated_count=corroborated_count,
        diverged_count=diverged_count,
        only_in_first_pass_count=only_in_first_pass_count,
        only_in_second_pass_count=only_in_second_pass_count,
    )


def _build_review_queue(
    matched_rows: list[PreviewMatchedRow],
    unmatched_items: list[PreviewUnmatchedItem],
    assumptions: list[PreviewAssumption],
) -> list[PreviewReviewQueueItem]:
    queue: list[PreviewReviewQueueItem] = []
    seen_codes: set[str] = set()

    def register(item: PreviewReviewQueueItem) -> None:
        if item.code in seen_codes:
            return
        seen_codes.add(item.code)
        queue.append(item)

    for row in matched_rows:
        if not row.NeedsReview:
            continue
        title = row.WorkName or "Review matched row"
        reason = (
            (row.ReviewReason or "").strip()
            or "This matched row still needs estimator review before it is safe to apply."
        )
        lowered_reason = reason.lower()
        kind = "manual_review"
        recommended_action = "Check the matched row, confirm the quantity or unit basis, and only apply it if the estimator agrees."
        if any(
            token in lowered_reason
            for token in (
                "specialist",
                "boiler",
                "consumer unit",
                "rewire",
                "circuit",
                "ufh",
                "gas line",
                "drainage",
            )
        ):
            kind = "specialist_review"
            recommended_action = "Hold this on estimator review and confirm the specialist scope before it is priced or applied."
        elif "hourly row" in lowered_reason or "generic hourly" in lowered_reason:
            recommended_action = "Swap this to a counted or measured row if a better catalog match exists."
        register(
            PreviewReviewQueueItem(
                code=_normalize_queue_code(
                    f"row-{row.WORKGUID or row.WorkName}", fallback="row-review"
                ),
                title=title,
                message=reason,
                severity="warning",
                kind=kind,
                scope_label=row.MatchedSectionTitle,
                recommended_action=recommended_action,
                suggested_prompt=f"Clarify '{title}' with room/level, quantity, and the exact scope basis if it still belongs in the quote.",
            )
        )

    for item in unmatched_items:
        source_text = (item.source_text or "").strip()
        if not source_text:
            continue
        register(
            PreviewReviewQueueItem(
                code=_normalize_queue_code(
                    f"unmatched-{source_text}", fallback="unmatched-scope"
                ),
                title=source_text,
                message=item.reason
                or "This scope line was not matched into a priced row.",
                severity="warning",
                kind="missing_scope",
                recommended_action="Either add clearer scope detail and rerun AI or add the row manually in the quote workspace.",
                suggested_prompt=f"Add explicit scope for '{source_text}' with room/level, quantity, unit, and whether it should be included.",
            )
        )

    for assumption in assumptions:
        kind = (assumption.kind or "").strip()
        if kind not in {
            "guardrail_review",
            "guardrail_excluded",
            "scope_support_missing",
        }:
            continue
        text = (assumption.text or "").strip()
        if not text:
            continue
        register(
            PreviewReviewQueueItem(
                code=_normalize_queue_code(
                    f"{kind}-{text[:48]}", fallback=kind or "review"
                ),
                title="Pricing / scope guardrail",
                message=text,
                severity=assumption.severity or "warning",
                kind="manual_review",
                recommended_action="Keep this on estimator review and confirm whether it should be carried, priced externally, or left out.",
            )
        )

    return queue[:10]


def _build_coverage_prompts(
    unmatched_items: list[PreviewUnmatchedItem],
    assumptions: list[PreviewAssumption],
) -> list[PreviewCoveragePrompt]:
    prompts: list[PreviewCoveragePrompt] = []
    seen_codes: set[str] = set()

    def register(prompt: PreviewCoveragePrompt) -> None:
        if prompt.code in seen_codes:
            return
        seen_codes.add(prompt.code)
        prompts.append(prompt)

    for item in unmatched_items:
        source_text = (item.source_text or "").strip()
        if not source_text:
            continue
        register(
            PreviewCoveragePrompt(
                code=_normalize_queue_code(
                    f"coverage-{source_text}", fallback="coverage-item"
                ),
                title=source_text,
                message=item.reason or "AI could not place this scope into the draft.",
                severity="warning",
                suggested_prompt=f"Add explicit scope for '{source_text}' with room or level, quantity, unit, and whether it should still be included.",
            )
        )

    for assumption in assumptions:
        kind = (assumption.kind or "").strip()
        if kind not in {
            "coverage_gap",
            "section_coverage_gap",
            "section_detail_coverage_gap",
            "room_finish_coverage_gap",
            "level_joinery_coverage_gap",
        }:
            continue
        text = (assumption.text or "").strip()
        if not text:
            continue
        register(
            PreviewCoveragePrompt(
                code=_normalize_queue_code(
                    f"{kind}-{text[:48]}", fallback=kind or "coverage"
                ),
                title="Coverage gap to confirm",
                message=text,
                severity=assumption.severity or "warning",
                suggested_prompt="Add the missing scope explicitly with room or level, plus counts, areas, or lengths, then rerun the AI draft.",
            )
        )

    return prompts[:8]


def _generate_mock_preview(request: PreviewRequest) -> PreviewResponse:
    source_prompt, extracted_scope, input_mode = _resolve_preview_input(request)
    prompt = normalize_prompt(source_prompt)
    segments = split_prompt_segments(prompt)
    shortlist_prompt = (
        f"{prompt}, {build_scope_matching_context(extracted_scope)}"
        if extracted_scope
        else prompt
    )
    shortlist_limit = _resolve_shortlist_limit(
        source_prompt,
        extracted_scope,
        candidate_count=len(request.candidate_rows),
    )
    shortlist = shortlist_candidates(
        shortlist_prompt, request.candidate_rows, limit=shortlist_limit
    )

    matched_rows: list[PreviewMatchedRow] = []
    unmatched_items: list[PreviewUnmatchedItem] = []
    assumptions: list[PreviewAssumption] = []
    used_ids: set[str] = set()

    for segment in segments:
        if extracted_scope and is_extracted_context_segment(segment, extracted_scope):
            assumptions.append(
                PreviewAssumption(
                    text=f"Structured scope label noted: '{segment}'. Matching was focused on actionable work rows instead of section headings.",
                    kind="scope_context",
                    severity="info",
                )
            )
            continue

        if ":" not in segment and is_scope_descriptor_segment(segment):
            assumptions.append(
                PreviewAssumption(
                    text=f"Scope descriptor noted: '{segment}'. Matching was focused on priced work rows instead of the high-level project label.",
                    kind="scope_descriptor",
                    severity="info",
                )
            )
            continue

        quantity, requested_unit = parse_quantity_and_unit(segment)
        best = _best_match(segment, shortlist, used_ids, requested_unit)

        if not best or best.score <= 0:
            unmatched_items.append(
                PreviewUnmatchedItem(
                    source_text=segment,
                    reason="No confident match found in candidate quote rows.",
                )
            )
            continue

        row = best.row
        used_ids.add(row.INSIDEQUOTESGUID)

        resolved_quantity = quantity or (
            row.QUANTITY if row.QUANTITY and row.QUANTITY > 0 else 1
        )
        resolved_area = detect_area(segment) or (row.AREA or "")
        confidence = min(0.99, round(0.45 + best.score / 4, 2))
        needs_review = confidence < 0.75
        review_reasons: list[str] = []
        normalized_row_unit = normalize_unit(row.Unit)

        takeoff_suggestion = (
            suggest_quantity_from_takeoff(row, extracted_scope, segment)
            if extracted_scope
            else None
        )

        if quantity is None:
            if (
                takeoff_suggestion
                and takeoff_suggestion.quantity
                and takeoff_suggestion.quantity > 0
            ):
                resolved_quantity = takeoff_suggestion.quantity
                if takeoff_suggestion.area:
                    resolved_area = takeoff_suggestion.area
                if takeoff_suggestion.assumption:
                    assumptions.append(takeoff_suggestion.assumption)
                if takeoff_suggestion.needs_review:
                    needs_review = True
                confidence = max(
                    confidence, 0.78 if not takeoff_suggestion.needs_review else 0.7
                )
                if takeoff_suggestion.review_reason:
                    review_reasons.append(takeoff_suggestion.review_reason)
            else:
                if normalized_row_unit in _MEASURED_QUANTITY_REQUIRED_UNITS and not (
                    row.QUANTITY and row.QUANTITY > 0
                ):
                    assumptions.append(
                        PreviewAssumption(
                            text=f"Skipped '{row.WorkName}' because its {normalized_row_unit} quantity was not stated and no defensible takeoff could be recovered.",
                            kind="quantity_missing",
                            severity="warning",
                        )
                    )
                    unmatched_items.append(
                        PreviewUnmatchedItem(
                            source_text=segment,
                            reason=f"Matched '{row.WorkName}' by scope, but {normalized_row_unit} quantity was missing and could not be safely inferred.",
                        )
                    )
                    continue
                assumptions.append(
                    PreviewAssumption(
                        text=f"Quantity not found for '{row.WorkName}', defaulted to {resolved_quantity}.",
                        kind="quantity_missing",
                        severity="warning",
                    )
                )
                needs_review = True
                review_reasons.append(
                    "Quantity was not found in the prompt, so a default value was used."
                )

        if (
            requested_unit
            and normalized_row_unit
            and requested_unit != normalized_row_unit
        ):
            assumptions.append(
                PreviewAssumption(
                    text=(
                        f"Unit mismatch for '{row.WorkName}': prompt used {requested_unit}, "
                        f"candidate row uses {normalized_row_unit}."
                    ),
                    kind="unit_mismatch",
                    severity="warning",
                )
            )
            needs_review = True
            review_reasons.append(
                f"Prompt unit {requested_unit} does not match the row unit {normalized_row_unit}."
            )

        if needs_review and not review_reasons:
            review_reasons.append(
                "Low-confidence match. Please review before applying."
            )

        section_match = (
            match_row_to_extracted_section(row, extracted_scope, segment)
            if extracted_scope
            else None
        )
        if not _has_direct_scope_support(
            row,
            scope_text=segment,
            extracted_scope=extracted_scope,
            takeoff_suggestion=takeoff_suggestion,
        ):
            unmatched_items.append(
                PreviewUnmatchedItem(
                    source_text=segment,
                    reason=f"Matched row '{row.WorkName}' was rejected because the prompt does not contain direct scope evidence for it.",
                )
            )
            assumptions.append(
                PreviewAssumption(
                    text=f"Rejected '{row.WorkName}' because the segment did not contain direct scope evidence for that row.",
                    kind="scope_support_missing",
                    severity="warning",
                )
            )
            continue

        matched_row = _build_preview_row_from_candidate(
            row=row,
            quantity=resolved_quantity,
            area=resolved_area,
            confidence=confidence,
            needs_review=needs_review,
            review_reason=" ".join(review_reasons).strip() or None,
            matched_section_key=section_match.key if section_match else None,
            matched_section_title=section_match.title if section_match else None,
            matched_section_order=section_match.order if section_match else None,
            source_snippet=_find_source_snippet(
                row.WorkName,
                resolved_area,
                scope_text=segment,
                extracted_scope=extracted_scope,
            ),
        )
        assumptions.extend(
            _apply_hourly_unit_review(
                matched_row,
                row=row,
                scope_text=source_prompt,
                matched_section_key=matched_row.MatchedSectionKey,
            )
        )
        should_skip, guardrail_assumptions, guardrail_unmatched = (
            _apply_guardrail_policy(
                matched_row,
                row=row,
            )
        )
        assumptions.extend(guardrail_assumptions)
        if should_skip:
            if guardrail_unmatched is not None:
                unmatched_items.append(guardrail_unmatched)
            continue
        matched_rows.append(matched_row)
        specialist_assumptions = _apply_specialist_trade_review(
            matched_rows[-1],
            row=row,
            segment=segment,
        )
        assumptions.extend(specialist_assumptions)

    summary_text = (
        f"Matched {len(matched_rows)} works, {len(unmatched_items)} items need review."
        if matched_rows or unmatched_items
        else "No matches were produced."
    )

    assumptions.extend(
        build_scope_coverage_assumptions(source_prompt, matched_rows, extracted_scope)
    )
    custom_priced_rows = _price_unmatched_items_safely(
        unmatched_items, request.catalog_context, assumptions
    )
    review_queue = _build_review_queue(matched_rows, unmatched_items, assumptions)
    coverage_prompts = _build_coverage_prompts(unmatched_items, assumptions)
    coverage_summary = _build_coverage_summary(
        matched_rows,
        unmatched_items,
        extracted_scope,
        normalized_scope_used=input_mode == "normalized",
    )
    indicative_range = _build_indicative_range(
        matched_rows, unmatched_items, custom_priced_rows, coverage_summary
    )
    duplicate_flags = _build_duplicate_flags(matched_rows)

    return PreviewResponse(
        summary_text=summary_text,
        service_mode="mock",
        input_mode=input_mode,
        review_summary=_build_review_summary(
            matched_rows, unmatched_items, assumptions
        ),
        matched_rows=matched_rows,
        unmatched_items=unmatched_items,
        custom_priced_rows=custom_priced_rows,
        assumptions=assumptions,
        review_queue=review_queue,
        coverage_prompts=coverage_prompts,
        telemetry=_build_preview_telemetry(
            request,
            shortlist_size=len(shortlist),
            extracted_scope=extracted_scope,
        ),
        warnings=_build_response_warnings(assumptions),
        coverage_summary=coverage_summary,
        indicative_range=indicative_range,
        duplicate_flags=duplicate_flags,
        error_text="",
    )


PREVIEW_BATCH_LINES = max(int(os.getenv("PREVIEW_BATCH_LINES", "5")), 0)  # 0 = one call for the whole scope
PREVIEW_BATCH_MIN_LINES = 8  # a scope shorter than this stays in one call
PREVIEW_BATCH_WORKERS = 6
_BATCH_SYMBOLS = r"[-*\u2022\u25e6\u25aa\u2023\u00b7\u2013]"
_BATCH_BULLET = re.compile(rf"^\s*(?:{_BATCH_SYMBOLS}|\d+[.)])\s+\S")
_BATCH_SYMBOL_BULLET = re.compile(rf"^\s*{_BATCH_SYMBOLS}\s+\S")
_BATCH_NUMBERED = re.compile(r"^\s*\d+[.)]\s+\S")
_BATCH_EMPTY_BULLET = re.compile(rf"^\s*{_BATCH_SYMBOLS}\s*$")
_BATCH_HEADING_LIMIT = 1200


def _numbered_headings(lines: list[str]) -> set[int]:
    """"1. Kitchen strip-out" above a list of "•" lines is their heading, not a work of its own."""
    filled = [index for index, line in enumerate(lines) if line.strip()]
    return {
        index
        for index, following in zip(filled, filled[1:])
        if _BATCH_NUMBERED.match(lines[index])
        and _BATCH_SYMBOL_BULLET.match(lines[following])
    }


def split_scope_into_batches(
    source_prompt: str, per_batch: int, min_lines: int
) -> list[str]:
    """Cut a scope written one work per line into pieces of at most `per_batch` lines.

    Each piece keeps the heading lines that stood above its lines, so "KITCHEN:" still reads as the room. A prompt
    that is not a list (a paragraph, a few lines) comes back whole.
    """
    # A bullet with nothing after it (left over in a pasted message) is not a heading for the lines below it.
    lines = [
        line
        for line in source_prompt.splitlines()
        if not _BATCH_EMPTY_BULLET.match(line)
    ]
    headings = _numbered_headings(lines)

    def is_bullet(index: int) -> bool:
        return index not in headings and bool(_BATCH_BULLET.match(lines[index]))

    bullets = sum(1 for index in range(len(lines)) if is_bullet(index))
    if per_batch <= 0 or bullets < min_lines:
        return [source_prompt]

    batches: list[str] = []
    heading: list[str] = []
    pending: list[str] = []  # non-bullet lines seen since the last bullet
    current: list[str] = []
    count = 0
    seen_bullet = False

    def flush() -> None:
        nonlocal current, count
        if current:
            batches.append("\n".join(current))
        current = []
        count = 0

    for index, line in enumerate(lines):
        if is_bullet(index):
            heading_lines = [text for text in pending if text.strip()]
            pending = []
            if heading_lines:
                # new heading above this bullet: a new piece
                flush()
                heading = heading_lines
            if count >= per_batch:
                flush()
            if not current:
                head_text = "\n".join(heading)
                if len(head_text) > _BATCH_HEADING_LIMIT:
                    head_text = head_text[-_BATCH_HEADING_LIMIT:]
                if head_text:
                    current.append(head_text)
            current.append(line)
            count += 1
            seen_bullet = True
        elif seen_bullet and line[:1].isspace() and line.strip() and not pending:
            current.append(line)  # a wrapped continuation of the bullet above
        else:
            pending.append(line)
    if pending and seen_bullet:
        tail = [text for text in pending if text.strip()]
        if tail and current:
            current.append("\n".join(tail))
    flush()
    return batches or [source_prompt]


def _merge_batch_results(parts):
    """Put the answers of the pieces together as one answer; the shortlists and notes are unions."""
    matched: list = []
    unmatched: list = []
    assumptions: list = []
    shortlist: list = []
    seen_candidates: set[str] = set()
    budget_assumptions: list = []
    accepted_examples = parts[0][2] if parts else []
    for llm_output, part_shortlist, _examples, part_budget in parts:
        matched.extend(llm_output.matched_rows)
        unmatched.extend(llm_output.unmatched_items)
        for assumption in llm_output.assumptions:
            if assumption.text not in {item.text for item in assumptions}:
                assumptions.append(assumption)
        for row in part_shortlist:
            if row.INSIDEQUOTESGUID not in seen_candidates:
                seen_candidates.add(row.INSIDEQUOTESGUID)
                shortlist.append(row)
        for assumption in part_budget:
            if assumption.text not in {item.text for item in budget_assumptions}:
                budget_assumptions.append(assumption)
    merged = LLMPreviewOutput(
        matched_rows=matched, unmatched_items=unmatched, assumptions=assumptions
    )
    return merged, shortlist, accepted_examples, budget_assumptions


def _match_scope_text(
    request: PreviewRequest,
    client: LLMClient,
    source_prompt: str,
    extracted_scope,
):
    """One shortlist + one model call for this piece of the scope.

    Returns (llm_output, shortlist, accepted_examples, budget_assumptions).
    """
    prompt = normalize_prompt(_without_job_context(source_prompt))
    shortlist_prompt = (
        f"{prompt}, {build_scope_matching_context(extracted_scope)}"
        if extracted_scope
        else prompt
    )
    shortlist_limit = _resolve_shortlist_limit(
        source_prompt,
        extracted_scope,
        candidate_count=len(request.candidate_rows),
    )
    shortlist = shortlist_candidates(
        shortlist_prompt, request.candidate_rows, limit=shortlist_limit
    )
    budget_assumptions: list[PreviewAssumption] = []
    accepted_examples, examples_budget_assumption = _fit_accepted_examples_to_budget(
        prompt=source_prompt,
        shortlist=shortlist,
        extracted_scope=extracted_scope,
        accepted_examples=request.accepted_examples,
    )
    if examples_budget_assumption:
        budget_assumptions.append(examples_budget_assumption)
    shortlist, budget_assumption = _fit_shortlist_to_budget(
        prompt=source_prompt,
        shortlist=shortlist,
        extracted_scope=extracted_scope,
        accepted_examples=accepted_examples,
    )
    if budget_assumption:
        budget_assumptions.append(budget_assumption)
    candidate_lookup = {row.INSIDEQUOTESGUID: row for row in shortlist}

    # Pass the structured source prompt so the LLM sees headings and room dimensions intact.
    while True:
        try:
            llm_output = client.preview_match(
                prompt=source_prompt,
                candidate_rows=shortlist,
                extracted_scope=extracted_scope,
                accepted_examples=accepted_examples,
                document_context=request.document_context or None,
            )
            break
        except TypeError as exc:
            error_text = str(exc)
            if "extracted_scope" in error_text or "accepted_examples" in error_text:
                llm_output = client.preview_match(
                    prompt=source_prompt, candidate_rows=shortlist
                )
                break
            raise
        except Exception as exc:
            if not _looks_like_token_budget_error(exc):
                raise
            if accepted_examples:
                accepted_examples = []
                retry_examples_assumption = _build_examples_budget_assumption(
                    original_count=len(request.accepted_examples),
                    final_count=0,
                    rough_tokens=max(
                        _estimate_preview_message_chars(
                            prompt=source_prompt,
                            candidate_rows=shortlist,
                            extracted_scope=extracted_scope,
                            accepted_examples=accepted_examples,
                        )
                        // 4,
                        1,
                    ),
                )
                if retry_examples_assumption:
                    budget_assumptions.append(retry_examples_assumption)
                continue
            retried_shortlist, retry_budget_assumption = _retry_trimmed_shortlist(
                prompt=source_prompt,
                shortlist=shortlist,
                extracted_scope=extracted_scope,
                accepted_examples=accepted_examples,
            )
            if len(retried_shortlist) >= len(shortlist):
                raise
            shortlist = retried_shortlist
            candidate_lookup = {row.INSIDEQUOTESGUID: row for row in shortlist}
            if retry_budget_assumption:
                budget_assumptions.append(retry_budget_assumption)
    return llm_output, shortlist, accepted_examples, budget_assumptions


def _floor_hint(work_name: str, snippet: str | None) -> str:
    """The line that asked may say floor where the work name does not ("Tiles stripping")."""
    name, line = work_name.lower(), (snippet or "").lower()
    if "stripping" not in name or "floor" in name or "wall" in name:
        return ""
    return "floor" if "floor" in line and "wall" not in line else ""


def _named_room_floor(
    candidate: CandidateRow, place: str, snippet: str | None, extracted_scope
) -> TakeoffSuggestion | None:
    """A floor work placed in exactly one scheduled room takes that room's floor area.

    Deliberately narrow: "New WC (utility room)", "Agreed rooms" or "Living room" name no scheduled
    room, so they stay without a figure.
    """
    name = candidate.WorkName.lower()
    if candidate.Unit not in {"m²", "m2"} or any(
        word in name for word in ("wall", "ceiling", "repair", "patch")
    ):
        return None
    if "floor" not in name and not _floor_hint(candidate.WorkName, snippet):
        return None
    place = " ".join(place.lower().split())
    schedule = extracted_scope.room_takeoff
    rooms = [room for room in schedule if room.name.lower() == place] or [
        room
        for room in schedule
        if place in [part.strip() for part in room.name.lower().split("/")]
    ]
    if len(rooms) != 1 or not rooms[0].area_m2:
        return None
    room, quantity = rooms[0], float(rooms[0].area_m2)
    return TakeoffSuggestion(
        quantity=quantity,
        needs_review=True,
        review_reason=f"Quantity is the floor area of {room.name} from the room schedule. Check that the whole floor is meant.",
        assumption=PreviewAssumption(
            text=f"Quantity for '{candidate.WorkName}' is the floor area of {room.name}: {quantity:g}.",
            kind="takeoff_quantity",
            severity="warning",
        ),
    )


def _generate_llm_preview(
    request: PreviewRequest, client: LLMClient
) -> PreviewResponse:
    started = time.monotonic()
    source_prompt, extracted_scope, input_mode = _resolve_preview_input(request)
    prompt = normalize_prompt(source_prompt)
    allow_profit_override = _allows_profit_override(prompt)
    allow_labour_markup_override = _allows_labour_markup_override(prompt)
    allow_material_markup_override = _allows_material_markup_override(prompt)

    batches = split_scope_into_batches(
        source_prompt, PREVIEW_BATCH_LINES, PREVIEW_BATCH_MIN_LINES
    )
    pieces = len(batches)
    context = _job_context(request)
    if context:
        batches = [f"{batch}\n\n{context}" for batch in batches]
    if pieces > 1:
        # A long scope in one call loses lines (measured: 33-60 % of the finished estimate's rows became works with
        # 14 lines per call, 49-61 % with 5, 78-82 % with 1), so it goes in short pieces, each with its own shortlist.
        with ThreadPoolExecutor(
            max_workers=min(PREVIEW_BATCH_WORKERS, len(batches))
        ) as pool:
            parts = list(
                pool.map(
                    lambda text: _match_scope_text(
                        request, client, text, _scope_for_piece(extracted_scope, text)
                    ),
                    batches,
                )
            )
        llm_output, shortlist, accepted_examples, budget_assumptions = (
            _merge_batch_results(parts)
        )
        client.last_preview_metadata = {
            **(getattr(client, "last_preview_metadata", None) or {}),
            "llm_attempt_count": len(batches),
        }
    else:
        llm_output, shortlist, accepted_examples, budget_assumptions = (
            _match_scope_text(request, client, batches[0], extracted_scope)
        )
    candidate_lookup = {row.INSIDEQUOTESGUID: row for row in shortlist}

    llm_metadata = getattr(client, "last_preview_metadata", None) or {
        "llm_attempt_count": 1
    }
    matched_rows: list[PreviewMatchedRow] = []
    # An answer is context, not a line of the scope: the model sometimes lists it back as a work nobody matched.
    context_lines = {
        _normalize_for_substring_check(line) for line in context.splitlines()
    }
    unmatched_items = [
        item
        for item in llm_output.unmatched_items
        if _normalize_for_substring_check(item.source_text) not in context_lines
    ]
    assumptions = [*budget_assumptions, *list(llm_output.assumptions)]
    picked: dict[str, list[tuple[str, str]]] = {}
    signatures = [
        _pick_signature(llm_row, source_prompt) for llm_row in llm_output.matched_rows
    ]
    # Where a work is asked for in every room, that reading is the one to keep, whichever piece came first.
    whole_job = {
        llm_row.INSIDEQUOTESGUID: pick
        for llm_row, pick in zip(llm_output.matched_rows, signatures)
        if _says_whole_job(pick) and not llm_row.INSIDEQUOTESGUID.isdigit()
    }

    # A sure pick of a work outranks a doubtful one for the same place, whichever piece came first: "11 sockets" must
    # not be lost to a guess made for "electrical first and second fix".
    sure: dict[str, list[tuple[str, str]]] = {}
    for llm_row, pick in zip(llm_output.matched_rows, signatures):
        if (llm_row.Confidence or 0) >= _SURE_PICK and not llm_row.INSIDEQUOTESGUID.isdigit():
            sure.setdefault(llm_row.INSIDEQUOTESGUID, []).append(pick)

    for llm_row, pick in zip(llm_output.matched_rows, signatures):
        earlier = picked.get(llm_row.INSIDEQUOTESGUID, [])
        known = candidate_lookup.get(llm_row.INSIDEQUOTESGUID)
        work_name = known.WorkName if known else ""
        covering = whole_job.get(llm_row.INSIDEQUOTESGUID)
        covered = bool(
            covering
            and not _says_whole_job(pick)
            and not _is_another_surface(work_name, pick[1], covering[1])
        )
        outranked = bool(
            llm_row.Confidence is not None
            and llm_row.Confidence < _SURE_PICK
            # A whole-job pick covers the others: dropping it here would lose the work altogether.
            and not _says_whole_job(pick)
            and llm_row.INSIDEQUOTESGUID in sure
            and not _is_another_place(
                llm_row.INSIDEQUOTESGUID,
                work_name,
                pick,
                sure[llm_row.INSIDEQUOTESGUID],
            )
        )
        if (
            covered
            or outranked
            or (
                earlier
                and not _is_another_place(
                    llm_row.INSIDEQUOTESGUID, work_name, pick, earlier
                )
            )
        ):
            assumptions.append(
                PreviewAssumption(
                    text=f"Duplicate AI selection ignored for row {llm_row.INSIDEQUOTESGUID}."
                )
            )
            continue

        candidate = candidate_lookup.get(llm_row.INSIDEQUOTESGUID)
        takeoff_suggestion = None
        effective_llm_row = llm_row
        if (
            (llm_row.QUANTITY is None or llm_row.QUANTITY <= 0)
            and extracted_scope
            and candidate
            and not earlier
        ):
            # Try to recover missing quantities from the structured takeoff before strict validation.
            segment_hint = " ".join(
                filter(None, [llm_row.AREA, candidate.WorkName])
            )
            takeoff_suggestion = suggest_quantity_from_takeoff(
                candidate, extracted_scope, segment_hint
            )
            if not takeoff_suggestion.quantity:
                takeoff_suggestion = (
                    _named_room_floor(
                        candidate, llm_row.AREA, llm_row.SourceSnippet, extracted_scope
                    )
                    or takeoff_suggestion
                )
            if takeoff_suggestion.quantity and takeoff_suggestion.quantity > 0:
                effective_llm_row = llm_row.model_copy(
                    update={
                        "QUANTITY": takeoff_suggestion.quantity,
                        "AREA": takeoff_suggestion.area or llm_row.AREA,
                    }
                )

        try:
            matched_row, validation_assumptions = validate_and_materialize_match(
                llm_row=effective_llm_row,
                candidate_lookup=candidate_lookup,
                allow_profit_override=allow_profit_override,
                allow_labour_markup_override=allow_labour_markup_override,
                allow_material_markup_override=allow_material_markup_override,
                allow_unmeasured=True,
            )
        except ValueError as exc:
            quantity_missing = llm_row.QUANTITY is None or llm_row.QUANTITY <= 0
            source_text = candidate.WorkName if candidate else llm_row.INSIDEQUOTESGUID
            reason = f"AI returned an invalid row and it was skipped: {exc}"
            if quantity_missing:
                reason = "This work was found, but the description gives no quantity for it. Say how many, or add the work by hand."
                assumptions.append(
                    PreviewAssumption(
                        text=f"Skipped '{source_text}' because no defensible quantity could be recovered from the prompt, scope summary, or candidate defaults.",
                        kind="quantity_missing",
                        severity="warning",
                    )
                )
            unmatched_items.append(
                PreviewUnmatchedItem(
                    source_text=source_text,
                    reason=reason,
                )
            )
            continue

        if (
            takeoff_suggestion
            and takeoff_suggestion.quantity
            and takeoff_suggestion.quantity > 0
        ):
            matched_row.QUANTITY = takeoff_suggestion.quantity
            if takeoff_suggestion.area:
                matched_row.AREA = takeoff_suggestion.area
            matched_row.ClientTotalCost = calculate_client_total_cost(
                matched_row.QUANTITY,
                matched_row.ClientCostPerUnit,
            )
            matched_row.Confidence = max(
                matched_row.Confidence,
                0.78 if not takeoff_suggestion.needs_review else 0.7,
            )
            if takeoff_suggestion.needs_review:
                matched_row.NeedsReview = True
            if takeoff_suggestion.review_reason and not matched_row.ReviewReason:
                matched_row.ReviewReason = takeoff_suggestion.review_reason
            if takeoff_suggestion.assumption:
                assumptions.append(takeoff_suggestion.assumption)
        if extracted_scope:
            if candidate:
                # Use AREA hint for section matching too.
                segment_hint = " ".join(
                    filter(None, [llm_row.AREA, candidate.WorkName])
                )
                section_match = match_row_to_extracted_section(
                    candidate, extracted_scope, segment_hint
                )
                if section_match:
                    matched_row.MatchedSectionKey = section_match.key
                    matched_row.MatchedSectionTitle = section_match.title
                    matched_row.MatchedSectionOrder = section_match.order
        matched_row.SourceSnippet = _resolve_source_snippet(
            llm_reported=llm_row.SourceSnippet,
            row_name=matched_row.WorkName,
            area_hint=" ".join(filter(None, [llm_row.AREA, matched_row.WorkName])),
            scope_text=source_prompt,
            extracted_scope=extracted_scope,
        )
        if candidate and not _has_direct_scope_support(
            candidate,
            scope_text=source_prompt,
            extracted_scope=extracted_scope,
            takeoff_suggestion=takeoff_suggestion,
        ):
            unmatched_items.append(
                PreviewUnmatchedItem(
                    source_text=matched_row.WorkName,
                    reason="AI selected a row that is not directly supported by the prompt or structured scope.",
                )
            )
            assumptions.append(
                PreviewAssumption(
                    text=f"Rejected '{matched_row.WorkName}' because the prompt and structured scope did not contain direct evidence for that row.",
                    kind="scope_support_missing",
                    severity="warning",
                )
            )
            continue
        if candidate:
            should_skip, guardrail_assumptions, guardrail_unmatched = (
                _apply_guardrail_policy(
                    matched_row,
                    row=candidate,
                )
            )
            assumptions.extend(guardrail_assumptions)
            if should_skip:
                if guardrail_unmatched is not None:
                    unmatched_items.append(guardrail_unmatched)
                continue
        if candidate := candidate_lookup.get(llm_row.INSIDEQUOTESGUID):
            segment_hint = " ".join(filter(None, [llm_row.AREA, candidate.WorkName]))
            assumptions.extend(
                _apply_hourly_unit_review(
                    matched_row,
                    row=candidate,
                    scope_text=source_prompt,
                    matched_section_key=matched_row.MatchedSectionKey,
                )
            )
            assumptions.extend(
                _apply_specialist_trade_review(
                    matched_row,
                    row=candidate,
                    segment=segment_hint,
                )
            )
            assumptions.extend(_apply_unit_family_review(matched_row))
        if earlier:
            # The draft tells its rows apart by this id; the work itself stays WORKGUID.
            matched_row.INSIDEQUOTESGUID = (
                f"{llm_row.INSIDEQUOTESGUID}{_REPEAT_MARK}{len(earlier) + 1}"
            )
        matched_rows.append(matched_row)
        assumptions.extend(validation_assumptions)
        picked.setdefault(llm_row.INSIDEQUOTESGUID, []).append(pick)

    scope_as_written = "\n".join(
        [request.prompt, *(a.value for a in request.clarification_answers)]
    )
    count_sockets_once(matched_rows, scope_as_written)
    count_underfloor_heating_once(matched_rows)
    leave_area_counts_empty(matched_rows)
    works_offered = {row.INSIDEQUOTESGUID: row for row in request.candidate_rows}
    for row in [
        *keep_unnamed_floor_covering(
            matched_rows, unmatched_items, scope_as_written, request.candidate_rows
        ),
        *add_flat_roof_waterproofing(
            matched_rows, unmatched_items, scope_as_written, request.candidate_rows
        ),
        *add_roof_flashing(
            matched_rows, unmatched_items, scope_as_written, request.candidate_rows
        ),
    ]:
        if extracted_scope:
            section_match = match_row_to_extracted_section(
                works_offered[row.INSIDEQUOTESGUID],
                extracted_scope,
                " ".join(filter(None, [row.AREA, row.WorkName])),
            )
            if section_match:
                row.MatchedSectionKey = section_match.key
                row.MatchedSectionTitle = section_match.title
                row.MatchedSectionOrder = section_match.order

    summary_text = (
        f"Matched {len(matched_rows)} works, {len(unmatched_items)} items need review."
        if matched_rows or unmatched_items
        else "No matches were produced."
    )

    mark_optional_stripping(matched_rows, scope_as_written)
    mark_optional_wall_tiling(matched_rows)
    tick_named_layers(matched_rows)
    leave_unmarked_rooms_empty(matched_rows, scope_as_written)

    assumptions.extend(
        build_scope_coverage_assumptions(source_prompt, matched_rows, extracted_scope)
    )
    custom_priced_rows = _price_unmatched_items_safely(
        unmatched_items, request.catalog_context, assumptions, started
    )
    review_queue = _build_review_queue(matched_rows, unmatched_items, assumptions)
    coverage_prompts = _build_coverage_prompts(unmatched_items, assumptions)
    coverage_summary = _build_coverage_summary(
        matched_rows,
        unmatched_items,
        extracted_scope,
        normalized_scope_used=input_mode == "normalized",
    )
    # An optional extra is not part of the price until the person ticks it, so it is in neither figure.
    priced_rows = [
        row
        for row in matched_rows
        if not (row.ReviewReason or "").startswith(OPTIONAL_PREFIX)
    ]
    indicative_range = _build_indicative_range(
        priced_rows, unmatched_items, custom_priced_rows, coverage_summary
    )
    duplicate_flags = _build_duplicate_flags(priced_rows)
    double_read_summary = (
        _run_double_read(
            client,
            source_prompt=source_prompt,
            shortlist=shortlist,
            extracted_scope=extracted_scope,
            document_context=request.document_context,
            matched_rows=matched_rows,
        )
        if request.double_read
        else None
    )
    double_read_recommended = _should_recommend_double_read(matched_rows)

    return PreviewResponse(
        summary_text=summary_text,
        service_mode="llm",
        input_mode=input_mode,
        review_summary=_build_review_summary(
            matched_rows, unmatched_items, assumptions
        ),
        matched_rows=matched_rows,
        unmatched_items=unmatched_items,
        custom_priced_rows=custom_priced_rows,
        assumptions=assumptions,
        review_queue=review_queue,
        coverage_prompts=coverage_prompts,
        telemetry=_build_preview_telemetry(
            request,
            shortlist_size=len(shortlist),
            extracted_scope=extracted_scope,
            llm_metadata=llm_metadata,
            accepted_example_count=len(accepted_examples),
        ),
        warnings=_build_response_warnings(assumptions),
        coverage_summary=coverage_summary,
        indicative_range=indicative_range,
        duplicate_flags=duplicate_flags,
        double_read_summary=double_read_summary,
        double_read_recommended=double_read_recommended,
        error_text="",
    )


def generate_preview(request: PreviewRequest) -> PreviewResponse:
    client = LLMClient()
    if client.is_enabled():
        try:
            return _generate_llm_preview(request, client)
        except AIAccountUnavailableError:
            # Not a bad answer to patch over with a keyword guess: the AI cannot be used at all, and the person must be told.
            raise
        except Exception as exc:
            if not settings.allow_mock_fallback:
                raise RuntimeError(
                    "LLM preview failed and mock fallback is disabled in this environment."
                ) from exc
            fallback = _generate_mock_preview(request)
            fallback_kind = (
                "normalized_service_fallback"
                if _has_normalized_input(request)
                else "service_fallback"
            )
            fallback_message = (
                f"Normalized AI parsing failed, so heuristic fallback mode was used instead: {str(exc)}"
                if _has_normalized_input(request)
                else f"LLM preview failed, mock fallback was used instead: {str(exc)}"
            )
            fallback.assumptions.append(
                PreviewAssumption(
                    text=fallback_message,
                    kind=fallback_kind,
                    severity="warning",
                )
            )
            fallback.summary_text = (
                f"{fallback.summary_text} Fallback heuristic mode was used."
            )
            fallback.service_mode = "mock-fallback"
            llm_metadata = getattr(client, "last_preview_metadata", None) or {}
            fallback.telemetry.llm_attempt_count = max(
                fallback.telemetry.llm_attempt_count,
                int(llm_metadata.get("llm_attempt_count", 0) or 0),
            )
            fallback.telemetry.llm_latency_ms = max(
                fallback.telemetry.llm_latency_ms,
                int(llm_metadata.get("llm_latency_ms", 0) or 0),
            )
            fallback.telemetry.parse_retry_used = bool(
                llm_metadata.get(
                    "parse_retry_used", fallback.telemetry.parse_retry_used
                )
            )
            fallback.telemetry.structured_output_mode = str(
                llm_metadata.get(
                    "structured_output_mode", fallback.telemetry.structured_output_mode
                )
                or fallback.telemetry.structured_output_mode
            )
            fallback.telemetry.fallback_reason = _truncate_fallback_reason(
                f"{type(exc).__name__}: {exc}"
            )
            if fallback.telemetry.room_count > 0:
                fallback.telemetry.takeoff_heuristics_version = (
                    TAKEOFF_HEURISTICS_VERSION
                )
                fallback.telemetry.takeoff_heuristics_source = TAKEOFF_HEURISTICS_SOURCE
            fallback.review_summary = _build_review_summary(
                fallback.matched_rows,
                fallback.unmatched_items,
                fallback.assumptions,
            )
            fallback.warnings = _build_response_warnings(fallback.assumptions)
            return fallback

    if not settings.allow_mock_fallback:
        raise RuntimeError(
            "LLM preview is not configured and mock mode is disabled in this environment."
        )

    fallback = _generate_mock_preview(request)
    fallback.assumptions.append(
        PreviewAssumption(
            text="Service is running in mock mode because OPENAI_API_KEY or OPENAI_MODEL is not configured.",
            kind="service_mode",
            severity="info",
        )
    )
    fallback.telemetry.fallback_reason = "llm_not_configured"
    fallback.review_summary = _build_review_summary(
        fallback.matched_rows,
        fallback.unmatched_items,
        fallback.assumptions,
    )
    fallback.warnings = _build_response_warnings(fallback.assumptions)
    return fallback
