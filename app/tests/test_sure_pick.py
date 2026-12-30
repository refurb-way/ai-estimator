from app.schemas import (
    CandidateRow,
    LLMPreviewMatchedRow,
    LLMPreviewOutput,
    PreviewRequest,
)
from app.services import matcher


def _draft(picks):
    class Model:
        last_preview_metadata = {}

        def preview_match(self, **_):
            return LLMPreviewOutput(
                matched_rows=[
                    LLMPreviewMatchedRow(
                        INSIDEQUOTESGUID="sockets",
                        QUANTITY=quantity,
                        Confidence=confidence,
                        SourceSnippet=line,
                    )
                    for quantity, confidence, line in picks
                ],
                unmatched_items=[],
                assumptions=[],
            )

    request = PreviewRequest(
        quote_guid="q",
        prompt="Electrical first and second fix.\n11 sockets.",
        candidate_rows=[
            CandidateRow(
                INSIDEQUOTESGUID="sockets",
                WORKGUID="sockets",
                WorkName="Double socket supply and install",
                Unit="No.",
                WorkQTYforNorm=1,
                PROFIT=20,
                LabourMarkup=15,
                MaterialMarkup=10,
            )
        ],
    )
    return matcher._generate_llm_preview(request, Model()).matched_rows


def test_a_sure_count_outranks_an_earlier_guess():
    rows = _draft(
        [(4, 0.52, "Electrical first and second fix."), (11, 0.95, "11 sockets.")]
    )

    assert [(row.QUANTITY, row.Confidence) for row in rows] == [(11, 0.95)]


def test_a_doubtful_pick_stays_when_nothing_surer_exists():
    rows = _draft([(4, 0.52, "Electrical first and second fix.")])

    assert [row.QUANTITY for row in rows] == [4]


def test_a_doubtful_whole_job_pick_is_not_lost_with_the_sure_one():
    rows = _draft(
        [
            (4, 0.6, "Fit sockets in every room."),
            (2, 0.9, "Two sockets in the kitchen."),
        ]
    )

    assert len(rows) == 1
