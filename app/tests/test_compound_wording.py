from __future__ import annotations

import pytest

from app.services.normalizer import fold_plural, tokenize


@pytest.mark.parametrize(
    "written",
    ["downlights", "23 Down lights", "down light", "Downlight"],
)
def test_downlights_read_the_same_however_they_are_written(written):
    assert "downlight" in tokenize(written)
    assert "downlight" in tokenize("Down lights install (Client supply)")


@pytest.mark.parametrize(
    ("library", "written"),
    [
        ("Wall paper stripping", "Remove the existing wallpaper"),
        ("Window sill fitting", "new windowsills"),
        ("Dish washer install and connect", "connect the dishwasher"),
    ],
)
def test_a_work_written_in_two_words_meets_the_one_word_spelling(library, written):
    shared = {fold_plural(word) for word in tokenize(library)} & {
        fold_plural(word) for word in tokenize(written)
    }
    assert shared & {"wallpaper", "windowsill", "dishwasher"}


@pytest.mark.parametrize("written", ["Compacted sub-base", "a sub base", "subbase"])
def test_a_sub_base_meets_the_librarys_subbase(written):
    assert "subbase" in tokenize(written)
