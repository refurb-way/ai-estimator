"""The tokeniser remembers what it has read (a draft was spending 12 s per piece re-reading the same work names)."""

from app.services.candidate_shortlist import _folded_terms
from app.services.normalizer import tokenize_terms


def test_a_caller_changing_the_words_does_not_change_what_is_remembered():
    for read in (tokenize_terms, _folded_terms):
        first = read("Remove the kitchen units")
        expected = list(first)
        first.append("changed")

        assert read("Remove the kitchen units") == expected
