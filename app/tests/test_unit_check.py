"""A measured quantity in the wrong unit family is flagged with the sum that fixes it, never silently changed."""

from __future__ import annotations

from app.services.unit_check import stated_measures, unit_family_mismatch


class TestStatedMeasures:
    def test_reads_lengths_areas_and_volumes(self):
        assert stated_measures("Footings 22 m, slab 26 m2, concrete 12.5 m3") == [
            (22.0, "length"),
            (26.0, "area"),
            (12.5, "volume"),
        ]

    def test_ignores_words_that_only_start_like_a_unit(self):
        assert stated_measures("3 metres of skirting, 2 mm gap, 5 mixers") == []


class TestMismatch:
    def test_length_stated_for_a_per_m3_work_explains_length_width_depth(self):
        text = unit_family_mismatch("m³", "Strip foundations 22 m")
        assert text is not None
        assert "22 m" in text and "m³" in text and "length × width × depth" in text

    def test_length_stated_for_a_per_m2_work_explains_height(self):
        text = unit_family_mismatch("m²", "Brick and block walls 24 m")
        assert text is not None and "length × height" in text

    def test_area_stated_for_a_per_m3_work_explains_depth(self):
        text = unit_family_mismatch("m3", "Concrete slab 26 m2")
        assert text is not None and "area × depth" in text

    def test_quiet_when_the_line_gives_the_right_unit_too(self):
        assert unit_family_mismatch("m²", "Walls 24 m long, 57.6 m2") is None

    def test_quiet_when_the_units_agree(self):
        assert unit_family_mismatch("m²", "Plaster skim walls 60 m2") is None
        assert unit_family_mismatch("lm", "Skirting 18 m") is None

    def test_quiet_for_counts_lump_sums_and_hours(self):
        assert unit_family_mismatch("No.", "Sockets 12 m of cable") is None
        assert unit_family_mismatch("item", "Skip 8 m3") is None
        assert unit_family_mismatch("hour", "Labour 20 m") is None

    def test_quiet_without_a_snippet_or_unit(self):
        assert unit_family_mismatch("m²", None) is None
        assert unit_family_mismatch(None, "walls 24 m") is None


def test_the_draft_flags_a_length_put_into_a_per_m3_work_and_leaves_a_matching_unit_alone():
    from app.schemas import LLMPreviewMatchedRow, LLMPreviewOutput, PreviewRequest
    from app.services import matcher

    class Client:
        last_preview_metadata: dict = {}

        def preview_match(self, *, candidate_rows, **_):
            return LLMPreviewOutput(
                matched_rows=[
                    LLMPreviewMatchedRow(
                        INSIDEQUOTESGUID=row.INSIDEQUOTESGUID, QUANTITY=22
                    )
                    for row in candidate_rows
                ],
                unmatched_items=[],
                assumptions=[],
            )

    def candidate(guid, name, unit):
        return {
            "INSIDEQUOTESGUID": guid,
            "WORKGUID": f"w-{guid}",
            "WorkName": name,
            "Unit": unit,
            "WorkLabourCost": 10,
            "WorkMatCost": 4,
            "WorkOtherCost": 1,
            "WorkQTYforNorm": 1,
            "PROFIT": 20,
            "LabourMarkup": 15,
            "MaterialMarkup": 10,
        }

    request = PreviewRequest(
        quote_guid="q-units",
        prompt="Strip foundations 22 m\nSkirting boards 22 m",
        candidate_rows=[
            candidate("c-found", "Strip foundations, concrete", "m³"),
            candidate("c-skirt", "Skirting boards fitted", "lm"),
        ],
    )

    response = matcher._generate_llm_preview(request, Client())

    rows = {row.WorkName: row for row in response.matched_rows}
    found = rows["Strip foundations, concrete"]
    assert found.NeedsReview
    assert "length × width × depth" in (found.ReviewReason or "")
    assert any(a.kind == "unit_mismatch" for a in response.assumptions)
    assert "length × width × depth" not in (
        rows["Skirting boards fitted"].ReviewReason or ""
    )
