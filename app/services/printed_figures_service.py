"""Figures printed on a drawing, read tile by tile.

A big sheet (A1) sent as one picture is shrunk until the small lettering is unreadable (a plan whose dimensions
read 5 as a whole page gave about 60 on its four quarters). The caller cuts the sheet into tiles at a size the model
can read and this module asks about each tile, then joins the answers. The model is told to write only what is printed;
every value is checked here again (a dimension must be a plausible number of millimetres, a steel section must look
like one) and what fails the check is dropped, never repaired. The person confirms what is kept.
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from app.config import settings
from app.services.llm_params import LIGHT_EFFORT, llm_kwargs
from app.services.llm_usage import log_llm_usage

logger = logging.getLogger(__name__)

MAX_TILES = 9
MAX_WORKERS = 4

PROMPT = """You are reading a part (a tile) of a UK architectural or structural drawing sheet for a quantity surveyor.
Write down ONLY what is actually printed in this tile. Never estimate, scale or calculate a number, and never
guess a figure that is not legible: leave it out.
Return JSON:
{"dimensions": [{"value_mm": int, "what": str}],
 "steel": [{"mark": str, "section": str}],
 "ceilings": [{"room": str, "height_mm": int}],
 "foundations": [{"what": str, "width_mm": int|null, "depth_mm": int|null}],
 "rooms": [{"name": str, "length_mm": int|null, "width_mm": int|null}]}
Rules:
- dimensions: every printed dimension string (in millimetres; convert metres to mm: 3.5 m = 3500), with what it measures
  in a few words ("wall length", "opening width", "beam span", ...). Not wall thicknesses in notes, not levels.
- steel: each beam, column or lintel mark (SB1, B2, SP1, ...) with its printed section (e.g. "UC 203x203x46",
  "UB 254x146x31", "100x100x6 SHS"). Both must be printed; skip a mark with no section.
- ceilings: a printed ceiling or floor-to-ceiling height with the room it is printed in.
- foundations: a printed foundation or footing size (width and depth in mm) with what it is.
- rooms: a room with a printed size, as printed.
Use empty lists for what the tile does not show."""

_SECTION_RE = re.compile(
    r"^(?:(?:UKB|UKC|UB|UC|RSJ|PFC|TFC|RHS|SHS|CHS|EA|UA)\s*)?\d{2,4}\s*[x×]\s*\d{2,4}(?:\s*[x×]\s*\d{1,3}(?:\.\d+)?)?"
    r"(?:\s*(?:UKB|UKC|UB|UC|RSJ|PFC|TFC|RHS|SHS|CHS|EA|UA))?$",
    re.IGNORECASE,
)


def _clean_text(value: object, limit: int = 60) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _mm(value: object, low: int, high: int) -> int | None:
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return number if low <= number <= high else None


def clean_reading(data: object) -> dict:
    """Keep only values that look like what they claim to be."""
    out: dict[str, list[dict]] = {
        "dimensions": [],
        "steel": [],
        "ceilings": [],
        "foundations": [],
        "rooms": [],
    }
    if not isinstance(data, dict):
        return out
    for row in data.get("dimensions") or []:
        if not isinstance(row, dict):
            continue
        value = _mm(row.get("value_mm"), 100, 60000)
        if value is not None:
            out["dimensions"].append(
                {"value_mm": value, "what": _clean_text(row.get("what"))}
            )
    for row in data.get("steel") or []:
        if not isinstance(row, dict):
            continue
        mark = _clean_text(row.get("mark"), 12)
        section = _clean_text(row.get("section"), 40)
        if mark and _SECTION_RE.match(section):
            out["steel"].append({"mark": mark, "section": section})
    for row in data.get("ceilings") or []:
        if not isinstance(row, dict):
            continue
        height = _mm(row.get("height_mm"), 1800, 6000)
        if height is not None:
            out["ceilings"].append(
                {"room": _clean_text(row.get("room")), "height_mm": height}
            )
    for row in data.get("foundations") or []:
        if not isinstance(row, dict):
            continue
        width = _mm(row.get("width_mm"), 100, 3000)
        depth = _mm(row.get("depth_mm"), 100, 5000)
        if width is not None or depth is not None:
            out["foundations"].append(
                {
                    "what": _clean_text(row.get("what")),
                    "width_mm": width,
                    "depth_mm": depth,
                }
            )
    for row in data.get("rooms") or []:
        if not isinstance(row, dict):
            continue
        length = _mm(row.get("length_mm"), 500, 30000)
        width = _mm(row.get("width_mm"), 500, 30000)
        name = _clean_text(row.get("name"))
        if name and length is not None and width is not None:
            out["rooms"].append({"name": name, "length_mm": length, "width_mm": width})
    return out


def merge_readings(readings: list[dict]) -> dict:
    """Join the tiles' answers; the same figure read twice (tiles overlap a little) is kept once."""
    merged: dict[str, list[dict]] = {
        key: [] for key in ("dimensions", "steel", "ceilings", "foundations", "rooms")
    }
    seen: set[tuple] = set()
    for reading in readings:
        for kind, rows in reading.items():
            for row in rows:
                key = (kind, *(str(value).lower() for value in row.values()))
                if key in seen:
                    continue
                seen.add(key)
                merged[kind].append(row)
    return merged


def _read_tile(
    client, model: str, tile: dict
) -> tuple[dict | None, dict | None, str | None]:
    try:
        response = client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{tile['image_base64']}",
                                "detail": "high",
                            },
                        },
                    ],
                }
            ],
            **llm_kwargs(model, max_tokens=4096, effort=LIGHT_EFFORT),
        )
        raw_usage = response.usage
        log_llm_usage("printed_figures", raw_usage)
        usage = (
            {
                "prompt_tokens": raw_usage.prompt_tokens,
                "completion_tokens": raw_usage.completion_tokens,
            }
            if raw_usage
            else None
        )
        data = json.loads(response.choices[0].message.content or "{}")
        return clean_reading(data), usage, None
    except Exception as exc:  # noqa: BLE001 - one tile failing must not lose the others
        logger.warning("Printed figures: tile %s failed: %s", tile.get("label"), exc)
        return None, None, str(exc)[:200]


def read_printed_figures(tiles: list[dict]) -> dict:
    """`tiles`: [{label, image_base64}]. Returns the joined figures and how many tiles were read."""
    tiles = tiles[:MAX_TILES]
    if not settings.openai_api_key:
        return {
            "figures": clean_reading({}),
            "tiles_read": 0,
            "tiles_failed": len(tiles),
            "model_name": "",
            "usage": None,
            "error": "OpenAI not configured.",
        }
    from openai import OpenAI

    model = settings.openai_intake_fast_model or "gpt-6-luna"
    client = OpenAI(
        api_key=settings.openai_api_key,
        timeout=settings.openai_timeout_seconds,
        max_retries=2,
    )
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        results = list(pool.map(lambda tile: _read_tile(client, model, tile), tiles))
    readings = [reading for reading, _usage, _error in results if reading is not None]
    prompt = sum((usage or {}).get("prompt_tokens", 0) for _r, usage, _e in results)
    completion = sum(
        (usage or {}).get("completion_tokens", 0) for _r, usage, _e in results
    )
    errors = [error for _r, _u, error in results if error]
    logger.info(
        "Printed figures: %d/%d tiles read in %dms prompt=%d completion=%d",
        len(readings),
        len(tiles),
        int((perf_counter() - started) * 1000),
        prompt,
        completion,
    )
    return {
        "figures": merge_readings(readings),
        "tiles_read": len(readings),
        "tiles_failed": len(tiles) - len(readings),
        "model_name": model,
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
        "error": errors[0] if errors and not readings else None,
    }
