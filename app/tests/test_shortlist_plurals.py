from app.schemas import CandidateRow
from app.services.candidate_shortlist import shortlist_candidates
from app.services.normalizer import fold_plural


def _row(code: str, name: str, unit: str = "No.") -> CandidateRow:
    return CandidateRow(
        INSIDEQUOTESGUID=f"row-{code}",
        WORKGUID=code,
        WorkItemCode=code,
        WorkGroupName="Structural works",
        WorkName=name,
        Unit=unit,
        WorkLabourCost=10,
        WorkMatCost=10,
        WorkQTYforNorm=1,
        PROFIT=20,
        LabourMarkup=15,
        MaterialMarkup=10,
    )


def test_regular_plurals_fold_to_the_singular():
    assert fold_plural("padstones") == "padstone"
    assert fold_plural("closers") == "closer"
    assert fold_plural("batteries") == "battery"
    assert fold_plural("boxes") == "box"
    assert fold_plural("ties") == "tie"


def test_words_that_only_look_plural_and_numbers_stay_as_written():
    for word in ("access", "radius", "basis", "gas", "250s", "12"):
        assert fold_plural(word) == word


def test_a_plural_in_the_request_finds_the_singular_work_name():
    rows = [_row("A", "Wall concrete padstone to receive steel beam")] + [
        _row(f"X{i}", f"Unrelated decorating job number {i}") for i in range(30)
    ]
    shortlist = shortlist_candidates(
        "Install padstones beneath beams and infill gaps", rows, limit=5
    )
    assert "A" in {row.WorkItemCode for row in shortlist}


def test_a_singular_in_the_request_finds_the_plural_work_name():
    rows = [_row("B", "Cavity closers installing", "lm")] + [
        _row(f"Y{i}", f"Unrelated decorating job number {i}") for i in range(30)
    ]
    shortlist = shortlist_candidates("Fit a cavity closer", rows, limit=5)
    assert "B" in {row.WorkItemCode for row in shortlist}
