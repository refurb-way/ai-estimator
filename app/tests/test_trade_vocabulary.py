from __future__ import annotations

from app.services.normalizer import expand_tokens, tokenize
from app.services.prompt_builder import build_preview_system_prompt


def test_what_people_write_is_treated_as_what_the_catalogue_says():
    # found by running messy descriptions against the work library: each of these was a real miss
    assert "fuse" in expand_tokens({"consumer"})
    assert "waterproofing" in expand_tokens({"tank"})
    assert "dish" in expand_tokens({"dishwasher"})
    assert "connect" in expand_tokens({"hookup"})
    assert "wc" in expand_tokens({"toilet"})
    assert "vanity" in expand_tokens({"basin"})
    assert "replace" in expand_tokens({"change"})


def test_take_out_and_plumb_in_read_as_remove_and_connect():
    assert "remove" in tokenize("take out the old units")
    assert "remove" in tokenize("rip out tiles")
    assert "connect" in tokenize("plumb in the dishwasher")


def test_the_matcher_prompt_carries_the_trade_glossary():
    prompt = build_preview_system_prompt()
    for phrase in (
        '"tanking" = waterproofing',
        '"consumer unit" = fuse board',
        "never reject a row only because the prompt uses a different word",
    ):
        assert phrase in prompt


def test_a_word_in_several_groups_keeps_what_every_group_says():
    # "plaster" sits in two groups; the later one used to replace the earlier one
    assert {"skim", "render"} <= expand_tokens({"plaster"})
    # "wc" sits in the bathroom group and the toilet group
    assert {"bathroom", "toilet"} <= expand_tokens({"wc"})


def test_groundworks_and_roof_drainage_wording_meets_the_catalogue_names():
    assert "trench" in expand_tokens({"excavation"})
    assert "drainage" in expand_tokens({"foul"})
    assert "guttering" in expand_tokens({"gutter"})
    assert "propping" in expand_tokens({"prop"})
    assert "flashing" in expand_tokens({"abutment"})
    assert "propping" in tokenize("provide temporary support to the wall")
    assert "downpipe" in tokenize("fit new down pipes")


def test_an_ing_or_ed_form_reads_as_the_word_the_catalogue_uses():
    assert "strip" in tokenize("tiles stripping")
    assert "strip" in tokenize("existing floor stripped")
    assert "remove" in tokenize("removing the old units")
    assert "demolish" in tokenize("demolished walls")


def test_stripping_a_tile_finish_shortlists_the_tile_stripping_work():
    from app.schemas import CandidateRow
    from app.services.candidate_shortlist import shortlist_candidates

    def row(code: str, name: str) -> CandidateRow:
        return CandidateRow(
            INSIDEQUOTESGUID=f"row-{code}",
            WORKGUID=code,
            WorkItemCode=code,
            WorkGroupName="Demolition",
            WorkName=name,
            Unit="m²",
            WorkLabourCost=5,
            WorkMatCost=1,
            WorkQTYforNorm=1,
            PROFIT=20,
            LabourMarkup=15,
            MaterialMarkup=10,
        )

    rows = [
        row("1", "Tiles stripping"),
        row("2", "Glued solid floor stripping"),
        row("3", "Paint walls two coats"),
        row("4", "Install socket"),
    ]
    short = shortlist_candidates("Strip the existing wall tile finishes", rows, limit=2)
    assert short[0].WorkItemCode == "1"
