"""From a real client's message pasted into the draft: invisible characters after every bullet made the whole letter one
call, and a second line needing the same catalogue work was thrown away without a word."""

from app.schemas import (
    BatchCorrectionsRequest,
    LLMPreviewMatchedRow,
    LLMPreviewOutput,
    PreviewRequest,
    PromptNormalizationRequest,
)
from app.services import matcher
from app.services.matcher import split_scope_into_batches

WJ = "\u2060"
PASTED = "\n".join(
    [
        f"1.{WJ} {WJ}Kitchen strip-out",
        f"•{WJ}  {WJ}Disconnect services.",
        f"•{WJ}  {WJ}Remove the units.",
        f"•{WJ}  {WJ}Remove the floor finishes.",
        f"•{WJ}  {WJ}Clear the room.",
        f"2.{WJ} {WJ}Bathroom strip-out",
        f"•{WJ}  {WJ}Remove sanitaryware.",
        f"•{WJ}  {WJ}Remove the door.",
        f"•{WJ}  {WJ}Remove wall tiles.",
        f"•{WJ}  {WJ}Clear the room.",
    ]
)


def test_invisible_characters_are_gone_from_every_text_request():
    preview = PreviewRequest(
        quote_guid="q",
        prompt=PASTED,
        normalized_prompt_markdown=f"a{WJ}b\ufeff",
        candidate_rows=[_candidate("catalog-1", "Strip units")],
    )
    assert WJ not in preview.prompt
    assert preview.normalized_prompt_markdown == "ab"
    assert PromptNormalizationRequest(prompt="x\u200by").prompt == "xy"
    assert BatchCorrectionsRequest(text=f"x{WJ}", items=[]).text == "x"


def test_a_pasted_letter_is_cut_into_pieces_under_their_headings():
    cleaned = PromptNormalizationRequest(prompt=PASTED).prompt

    pieces = split_scope_into_batches(cleaned, 5, 8)

    assert len(pieces) == 2, pieces
    assert pieces[0].startswith("1. Kitchen strip-out\n•")
    assert pieces[1].startswith("2. Bathroom strip-out\n•")


def test_an_empty_bullet_does_not_take_the_place_of_the_heading():
    lines = PASTED.replace(WJ, "").split("\n")
    lines.insert(6, "•\t")

    pieces = split_scope_into_batches("\n".join(lines), 5, 8)

    assert pieces[1].startswith("2. Bathroom strip-out\n•  Remove sanitaryware.")


def test_a_numbered_list_of_works_is_still_a_list():
    text = "\n".join(f"{number}. Fit door {number}" for number in range(1, 11))

    pieces = split_scope_into_batches(text, 5, 8)

    assert len(pieces) == 2
    assert "10. Fit door 10" in pieces[1]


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


class RepeatingClient:
    def __init__(self, rows):
        self.rows = rows
        self.last_preview_metadata = {}

    def preview_match(self, **_):
        return LLMPreviewOutput(
            matched_rows=self.rows, unmatched_items=[], assumptions=[]
        )


SCOPE = "Remove floor tiles in the kitchen.\nStrip wall tiles above the worktop."


def _pick(row_id: str, line: str, area: str = "Kitchen") -> LLMPreviewMatchedRow:
    return LLMPreviewMatchedRow(
        INSIDEQUOTESGUID=row_id, AREA=area, QUANTITY=3, SourceSnippet=line
    )


def _draft(rows, row_id="catalog-1"):
    request = PreviewRequest(
        quote_guid="q",
        prompt=SCOPE,
        candidate_rows=[_candidate(row_id, "Tiles stripping")],
    )
    return matcher._generate_llm_preview(request, RepeatingClient(rows))


def test_the_same_work_for_another_line_is_kept_and_told_apart():
    response = _draft(
        [
            _pick("catalog-1", "Remove floor tiles in the kitchen."),
            _pick("catalog-1", "Strip wall tiles above the worktop."),
        ]
    )

    assert [row.INSIDEQUOTESGUID for row in response.matched_rows] == [
        "catalog-1",
        "catalog-1#2",
    ]
    assert {row.WORKGUID for row in response.matched_rows} == {"w-catalog-1"}
    assert [row.SourceSnippet for row in response.matched_rows] == SCOPE.split("\n")


def test_the_same_line_twice_is_still_one_row():
    line = "Remove floor tiles in the kitchen."

    response = _draft([_pick("catalog-1", line), _pick("catalog-1", line)])

    assert len(response.matched_rows) == 1


def test_a_row_already_on_the_quote_is_not_listed_twice():
    response = _draft(
        [
            _pick("12", "Remove floor tiles in the kitchen."),
            _pick("12", "Strip wall tiles above the worktop."),
        ],
        row_id="12",
    )

    assert len(response.matched_rows) == 1


def test_an_independent_check_of_an_unmeasured_row_does_not_divide_by_zero():
    row = LLMPreviewMatchedRow(
        INSIDEQUOTESGUID="catalog-1",
        AREA="Kitchen",
        QUANTITY=0,
        ReviewReason="Needs measurement: floor area",
        SourceSnippet="Remove floor tiles in the kitchen.",
    )
    request = PreviewRequest(
        quote_guid="q",
        prompt=SCOPE,
        candidate_rows=[_candidate("catalog-1", "Tiles stripping")],
        double_read=True,
    )

    response = matcher._generate_llm_preview(request, RepeatingClient([row]))

    assert [r.Corroborated for r in response.matched_rows] == [True]
