from __future__ import annotations

import logging
from time import perf_counter

from app.services.llm_params import llm_kwargs
from app.services.llm_usage import log_llm_usage
from app.config import settings
from app.services.room_schedule import (
    append_room_schedule,
    plausible_ceiling_height,
)

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a senior Quantity Surveyor assistant for a UK construction company.

You receive a structured context pack extracted from architectural drawings and schedules.
Your task: produce a concise, accurate Scope of Works optimised for AI-assisted work item
matching against a construction pricing catalogue.

RULES:
- Group work by trade section, not by room (the matcher is trade-based).
- Each section maps to one trade: Demolition, Structure, Plastering, Electrics, Plumbing,
  Heating, Flooring, Decorating, Joinery, External, Roofing.
- Within each section, list specific work items as bullet lines with room context.
  Example: "- Strip plaster to walls: Kitchen, Living Room"
- Use standard UK QS language: first fix / second fix, strip out, make good, MF ceiling,
  screed, tanking, etc.
- Do NOT invent work not supported by the context pack data.
- "MEASURED FROM THE DRAWINGS" lists lengths taken from a sheet's own key at its stated scale (e.g. "Demolition: 86.2 m").
  Use one only as the quantity of the work it plainly names, in the line itself (e.g. "Demolish internal walls, approx.
  86 m measured on the plan"); never as an area, never for a different work, and do not add a work only because a length
  is listed.
- Where drawings show a wet room without explicit work items, infer "strip and refurbish
  bathroom" as a reasonable assumption and mark it "(assumed)".
- Include Prelims as a section if prelim requirements are present.

OUTPUT: Return valid JSON only, in this exact schema:
{
  "scope_text": "<plain text version of the full scope — suitable as user-facing summary>",
  "sections": [
    {
      "key": "<lowercase_trade_key e.g. electrics>",
      "title": "<human title e.g. Electrics>",
      "lines": ["<work item line>", ...]
    }
  ]
}

Valid section keys: demolition, structure, plastering, electrics, plumbing, heating,
flooring, decorating, joinery, external, roofing, prelims, general.
"""


def _scope_text_with_sections(summary: str, sections: list) -> str:
    """The text the quote's AI Draft is given. The model's own `scope_text` is a short user-facing summary (its prompt
    says so), so on a real drawing pack it came out as a couple of generic sentences while the actual work lines sat in
    `sections`. The text is the summary followed by those lines, trade by trade."""
    blocks: list[str] = []
    for section in sections or []:
        if not isinstance(section, dict):
            continue
        lines = [
            str(line).strip()
            for line in (section.get("lines") or [])
            if str(line).strip()
        ]
        if not lines:
            continue
        title = (
            str(section.get("title") or section.get("key") or "General").strip().upper()
        )
        blocks.append(f"{title}:\n" + "\n".join(f"- {line}" for line in lines))
    if not blocks:
        return summary
    head = (summary or "").strip()
    return (
        "SCOPE OF WORK:\n"
        + (head + "\n\n" if head else "\n")
        + "\n\n".join(blocks)
        + "\n"
    )


def generate_scope_from_context_pack(context_pack: dict) -> dict:
    if not settings.openai_api_key:
        return {"scope_text": _fallback_scope(context_pack), "model_name": "fallback"}

    model = settings.openai_intake_model or "gpt-6-luna"

    user_content = _build_user_content(context_pack)

    try:
        import json as _json

        from openai import OpenAI

        client = OpenAI(
            api_key=settings.openai_api_key,
            timeout=settings.openai_timeout_seconds,
            max_retries=2,
        )

        started_at = perf_counter()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            response_format={"type": "json_object"},
            **llm_kwargs(model, temperature=0.2, max_tokens=2000),
        )
        latency_ms = int((perf_counter() - started_at) * 1000)
        raw = (response.choices[0].message.content or "").strip()
        usage = response.usage
        log_llm_usage("scope_from_pack", usage)
        logger.info(
            "generate_scope_from_pack model=%s latency=%dms prompt=%d completion=%d",
            model,
            latency_ms,
            usage.prompt_tokens if usage else 0,
            usage.completion_tokens if usage else 0,
        )
        parsed = _json.loads(raw)
        return {
            "scope_text": append_room_schedule(
                _scope_text_with_sections(
                    parsed.get("scope_text", ""), parsed.get("sections", [])
                ),
                context_pack.get("rooms") or [],
            ),
            "sections": parsed.get("sections", []),
            "model_name": model,
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
            }
            if usage
            else None,
        }
    except Exception:
        logger.exception("generate_scope_from_pack failed — using fallback")
        fallback = _fallback_scope(context_pack)
        return {"scope_text": fallback, "sections": [], "model_name": "fallback"}


def _build_user_content(pack: dict) -> str:
    parts: list[str] = []

    address = pack.get("property_address") or ""
    if address:
        parts.append(f"Property: {address}")

    rooms = pack.get("rooms") or []
    if rooms:
        parts.append("\nROOMS FROM DRAWINGS:")
        for r in rooms:
            area = r.get("area_m2")
            floor = r.get("floor_level") or ""
            area_str = f"{area} m²" if area else ""
            width, length = r.get("width_m"), r.get("length_m")
            size_str = f"{width} x {length} m" if width and length else ""
            height = plausible_ceiling_height(r.get("ceiling_height_m"))
            height_str = f"ceiling {height} m" if height else ""
            meta = ", ".join(filter(None, [floor, size_str, area_str, height_str]))
            parts.append(f"  {r.get('name', 'Room')}" + (f" ({meta})" if meta else ""))

    measurements = pack.get("measurements") or []
    if measurements:
        parts.append("\nMEASURED FROM THE DRAWINGS:")
        for m in measurements:
            length = m.get("length_m")
            if not length or not m.get("label"):
                continue
            checked = (
                ""
                if m.get("scale_verified", True)
                else ", scale not checked against the sheet size"
            )
            basis = {
                "outline": ", outline estimated from the dashes and the key's dash pattern",
                "dashes_only": ", drawn dashes only: the gaps are not counted, so the real outline is longer",
            }.get(m.get("basis") or "", "")
            parts.append(
                f"  {m['label']}: {length} m at {m.get('scale', '')}"
                f" (page {m.get('source_page', '?')} of {m.get('source_file', '')}{basis}{checked})"
            )

    work_items = pack.get("work_items") or []
    if work_items:
        parts.append("\nWORK ITEMS FROM DRAWINGS:")
        for w in work_items:
            parts.append(f"  [{w.get('trade', 'General')}] {w.get('description', '')}")

    structural_notes = pack.get("structural_notes") or []
    if structural_notes:
        parts.append("\nSTRUCTURAL NOTES:")
        for n in structural_notes:
            parts.append(f"  {n.get('text', '')}")

    prelims = pack.get("prelim_requirements") or []
    if prelims:
        parts.append("\nPRELIM REQUIREMENTS:")
        for p in prelims:
            parts.append(f"  [{p.get('category', '')}] {p.get('text', '')}")

    electrical = pack.get("electrical_fixtures") or []
    if electrical:
        parts.append(
            f"\nELECTRICAL FIXTURES: {len(electrical)} items found in drawings"
        )

    uncertainties = pack.get("uncertainties") or []
    if uncertainties:
        parts.append("\nUNCERTAINTIES / ISSUES:")
        for u in uncertainties[:5]:
            parts.append(f"  {u.get('text', '')}")

    return "\n".join(parts)


def _fallback_scope(pack: dict) -> str:
    lines = ["SCOPE OF WORK:", ""]
    rooms = pack.get("rooms") or []
    # A room with a width and a length goes into the schedule block at the end (the form the takeoff reads); the rest
    # are listed here with whatever the plan gave (an area, a floor).
    sized = {
        id(r)
        for r in rooms
        if isinstance(r, dict) and r.get("width_m") and r.get("length_m")
    }
    unsized = [r for r in rooms if id(r) not in sized]
    if unsized:
        lines.append("AREAS:")
        for r in unsized:
            area = r.get("area_m2")
            floor = r.get("floor_level") or ""
            area_str = f" — {area} m²" if area else ""
            floor_str = f" ({floor})" if floor else ""
            lines.append(f"{r.get('name', 'Room')}{floor_str}{area_str}")
        lines.append("")

    work_items = pack.get("work_items") or []
    if work_items:
        from collections import defaultdict

        by_trade: dict[str, list[str]] = defaultdict(list)
        for w in work_items:
            by_trade[(w.get("trade") or "General").upper()].append(
                w.get("description", "")
            )
        for trade, items in by_trade.items():
            lines.append(f"{trade}:")
            for item in items:
                lines.append(f"- {item}")
            lines.append("")
    else:
        lines.extend(
            [
                "DEMOLITION:",
                "",
                "STRUCTURE:",
                "",
                "ELECTRICAL:",
                "",
                "PLUMBING:",
                "",
                "FLOORING:",
                "",
                "DECORATING:",
                "",
            ]
        )

    structural_notes = pack.get("structural_notes") or []
    if structural_notes:
        lines.append("STRUCTURAL:")
        for n in structural_notes:
            lines.append(f"- {n.get('text', '')}")
        lines.append("")

    prelims = pack.get("prelim_requirements") or []
    if prelims:
        lines.append("PRELIMS:")
        for p in prelims:
            lines.append(f"- {p.get('text', '')}")
        lines.append("")

    return append_room_schedule("\n".join(lines), rooms)
