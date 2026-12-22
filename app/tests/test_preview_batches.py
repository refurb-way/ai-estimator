"""AI Fill sends a long scope to the model in short pieces (a long list in one call loses lines)."""

from __future__ import annotations

import threading

from app.schemas import LLMPreviewMatchedRow, LLMPreviewOutput, PreviewRequest
from app.services import matcher
from app.services.matcher import split_scope_into_batches

KITCHEN = "SCOPE OF WORK:\n\nKITCHEN:\n" + "\n".join(f"- Kitchen: strip item {i} (3 m²)" for i in range(7))
BATHROOM = "\n\nBATHROOM:\n" + "\n".join(f"- Bath: fit item {i}\n  and make good {i}" for i in range(6))


class TestSplitter:
    def test_pieces_of_at_most_five_lines_keep_their_heading(self):
        pieces = split_scope_into_batches(KITCHEN + BATHROOM, 5, 8)

        assert [piece.count("\n- ") + piece.startswith("- ") for piece in pieces] == [5, 2, 5, 1]
        assert all("KITCHEN:" in piece for piece in pieces[:2])
        assert all("BATHROOM:" in piece for piece in pieces[2:])
        assert "and make good 5" in pieces[3]  # a wrapped line stays with its bullet

    def test_every_line_is_in_exactly_one_piece(self):
        text = KITCHEN + BATHROOM + "\nNote at the end."
        pieces = split_scope_into_batches(text, 4, 8)
        joined = "\n".join(pieces)

        for i in range(7):
            assert joined.count(f"strip item {i} ") == 1
        for i in range(6):
            assert joined.count(f"Bath: fit item {i}\n") == 1
        assert "Note at the end." in pieces[-1]

    def test_a_paragraph_or_a_short_list_stays_whole(self):
        assert split_scope_into_batches("Strip the kitchen and replace the floor. " * 10, 5, 8) == [
            "Strip the kitchen and replace the floor. " * 10
        ]
        short = "\n".join(f"- line {i}" for i in range(7))
        assert split_scope_into_batches(short, 5, 8) == [short]

    def test_zero_switches_it_off(self):
        text = "\n".join(f"- line {i}" for i in range(20))
        assert split_scope_into_batches(text, 0, 8) == [text]

    def test_blank_lines_between_bullets_do_not_start_new_pieces(self):
        text = "\n\n".join(f"- line {i}" for i in range(10))
        assert len(split_scope_into_batches(text, 5, 8)) == 2


class FakeClient:
    """Matches a candidate when the first word of its name appears in the piece it was sent."""

    def __init__(self):
        self.prompts: list[str] = []
        self.candidate_counts: list[int] = []
        self.lock = threading.Lock()
        self.last_preview_metadata = {}

    def preview_match(self, *, prompt, candidate_rows, **_):
        with self.lock:
            self.prompts.append(prompt)
            self.candidate_counts.append(len(candidate_rows))
        rows = [
            LLMPreviewMatchedRow(INSIDEQUOTESGUID=row.INSIDEQUOTESGUID, QUANTITY=3)
            for row in candidate_rows
            if row.WorkName.split()[0].lower() in prompt.lower()
        ]
        return LLMPreviewOutput(matched_rows=rows, unmatched_items=[], assumptions=[])


def _candidate(guid: str, name: str) -> dict:
    return {
        "INSIDEQUOTESGUID": guid,
        "WORKGUID": f"w-{guid}",
        "WorkName": name,
        "Unit": "m2",
        "WorkLabourCost": 10,
        "WorkMatCost": 4,
        "WorkOtherCost": 1,
        "WorkQTYforNorm": 1,
        "PROFIT": 20,
        "LabourMarkup": 15,
        "MaterialMarkup": 10,
    }


def test_a_long_scope_goes_to_the_model_in_pieces_and_the_answers_are_put_together():
    request = PreviewRequest(
        quote_guid="q-batches",
        prompt=KITCHEN + BATHROOM,
        candidate_rows=[
            _candidate("c-strip", "Strip kitchen units"),
            _candidate("c-fit", "Fit bathroom suite"),
            _candidate("c-other", "Zebra crossing paint"),
        ],
    )
    client = FakeClient()

    response = matcher._generate_llm_preview(request, client)

    assert len(client.prompts) == 4, client.prompts
    assert all(prompt.count("\n- ") <= 5 for prompt in client.prompts)
    names = {row.WorkName for row in response.matched_rows}
    assert {"Strip kitchen units", "Fit bathroom suite"} <= names
    assert response.telemetry.llm_attempt_count == 4


def test_a_short_scope_is_still_one_call():
    request = PreviewRequest(
        quote_guid="q-short",
        prompt="Kitchen: strip units\nBathroom: fit suite",
        candidate_rows=[_candidate("c-strip", "Strip kitchen units")],
    )
    client = FakeClient()

    matcher._generate_llm_preview(request, client)

    assert len(client.prompts) == 1
