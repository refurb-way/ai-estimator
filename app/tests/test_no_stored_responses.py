"""What the phone app sends about people's homes must not stay in OpenAI's answer history (its privacy policy says so)."""

import re
from pathlib import Path

import pytest

SERVICES = Path(__file__).resolve().parents[1] / "services"


@pytest.mark.parametrize("name", ["room_visual_service", "renovation_recommendations_service", "room_layout_service", "room_works_service"])
def test_every_call_says_store_false(name):
    calls = re.findall(r"responses\.(?:parse|create)\(\n\s+(.*)", (SERVICES / f"{name}.py").read_text())
    assert calls
    assert all(first.startswith("store=False") for first in calls)
