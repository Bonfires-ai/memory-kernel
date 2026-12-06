"""Who a message could mean: known records and fixed choices found in the text, and names not known yet."""

from __future__ import annotations

import pytest

from memory_kernel.changes.candidates import choice_candidates, new_names, record_candidates
from memory_kernel.changes.model import Candidate, Record


def rec(name: str, *, aliases: list[str] | None = None, kind: str = "sponsor", id: str | None = None) -> Record:
    return Record(id or f"r-{name.lower().replace(' ', '-')}", kind, name, tuple(aliases or ()), ())


def names(candidates: list[Candidate]) -> list[str]:
    return [c.name for c in candidates]


ROSTER = [
    rec("Ana", kind="person", id="u-ana"),
    rec("Bruno", kind="person", id="u-bruno"),
    rec("Acme Robotics", aliases=["Acme"]),
    rec("Zeta Labs"),
    rec("Orbit Media"),
]


def test_the_longest_known_name_wins():
    records = [rec("Acme Robotics", aliases=["Acme"]), rec("Goldline")]
    assert names(record_candidates("Acme Robotics is our Gold sponsor.", records, "sponsor")) == ["Acme Robotics"]
    assert names(record_candidates("Acme's booth is ready", records, "sponsor")) == ["Acme Robotics"]
    assert choice_candidates("Goldline is in", ["Gold", "Silver"]) == []


def test_a_person_addressed_is_not_a_sponsor_candidate():
    assert names(record_candidates("Bruno, Zeta Labs will sponsor the closing party.", ROSTER, "sponsor")) == [
        "Zeta Labs"
    ]


def test_a_candidate_carries_the_record_and_is_not_new():
    assert record_candidates("Zeta Labs is in", ROSTER, "sponsor") == [Candidate("r-zeta-labs", "Zeta Labs", False)]


def test_matching_ignores_case_and_allows_a_curly_possessive():
    assert names(record_candidates("zeta labs’s banner", ROSTER, "sponsor")) == ["Zeta Labs"]
    assert names(record_candidates("ORBIT MEDIA", ROSTER, "sponsor")) == ["Orbit Media"]


def test_each_record_appears_once_in_order_of_first_appearance():
    text = "Orbit Media, Acme, Zeta Labs and Acme Robotics again"
    assert names(record_candidates(text, ROSTER, "sponsor")) == ["Orbit Media", "Acme Robotics", "Zeta Labs"]


def test_a_name_inside_another_word_is_not_a_match():
    assert record_candidates("Zeta Labsy", ROSTER, "sponsor") == []


def test_nothing_in_gives_nothing_out():
    assert record_candidates("", ROSTER, "sponsor") == []
    assert record_candidates("Zeta Labs", [], "sponsor") == []
    assert choice_candidates("", ["Gold"]) == []
    assert choice_candidates("Gold", []) == []
    assert new_names("", ROSTER) == []


def test_choices_are_found_as_whole_words_in_order():
    assert choice_candidates("Silver or gold?", ["Gold", "Silver", "Bronze"]) == ["Silver", "Gold"]
    assert choice_candidates("Gold Media tier", ["Gold", "Gold Media"]) == ["Gold Media"]


@pytest.fixture(scope="module")
def parser_loaded():
    from memory_kernel.graph.g1_nlp import turn_doc

    return turn_doc("warm up")


@pytest.mark.usefixtures("parser_loaded")
def test_an_unknown_name_is_offered_as_new():
    assert new_names("Nova Bank will sponsor the closing party.", ROSTER) == ["Nova Bank"]


@pytest.mark.usefixtures("parser_loaded")
def test_a_known_name_is_not_new_even_with_an_opener_before_it():
    assert new_names("Zeta Labs will sponsor the closing party.", ROSTER) == []
    assert new_names("Bruno, Zeta Labs will sponsor the closing party.", ROSTER) == []
    assert new_names("FYI Zeta Labs will sponsor the closing party.", ROSTER) == []
    assert new_names("Great, thank you Bruno.", ROSTER) == []


@pytest.mark.usefixtures("parser_loaded")
def test_an_opener_the_parser_does_not_glue_to_the_name_is_left_out():
    assert new_names("Heads up Nova Bank is in.", ROSTER) == ["Nova Bank"]
    assert new_names("Great, Nova Bank will sponsor the closing party.", ROSTER) == ["Nova Bank"]
    assert new_names("Hi Bruno, Nova Bank will sponsor the closing party.", ROSTER) == ["Nova Bank"]


@pytest.mark.usefixtures("parser_loaded")
def test_a_name_a_record_shares_still_counts_as_known():
    records = [*ROSTER, rec("Zeta Group", aliases=["Zeta Labs"])]
    assert new_names("Zeta Labs will sponsor the closing party.", records) == []


def test_a_name_two_records_share_gives_both_in_input_order():
    records = [rec("Acme Robotics", aliases=["Acme"]), rec("Acme Foods", aliases=["Acme"]), rec("Zeta Labs")]
    assert names(record_candidates("Acme is in", records, "sponsor")) == ["Acme Robotics", "Acme Foods"]


def test_a_curly_and_a_straight_apostrophe_are_the_same_inside_a_name():
    records = [rec("O'Neil Media")]
    assert names(record_candidates("O’Neil Media is in", records, "sponsor")) == ["O'Neil Media"]
    assert names(record_candidates("O'Neil Media is in", [rec("O’Neil Media")], "sponsor")) == ["O’Neil Media"]


def test_a_name_with_regex_characters_is_matched_as_written():
    records = [rec("A+ Media")]
    assert names(record_candidates("A+ Media is in", records, "sponsor")) == ["A+ Media"]
    assert record_candidates("AA Media is in", records, "sponsor") == []


def test_a_name_at_the_start_and_the_end_and_before_punctuation():
    assert names(record_candidates("Zeta Labs", ROSTER, "sponsor")) == ["Zeta Labs"]
    text = "Zeta Labs, Acme Robotics and Orbit Media."
    assert names(record_candidates(text, ROSTER, "sponsor")) == ["Zeta Labs", "Acme Robotics", "Orbit Media"]


def test_an_empty_alias_is_ignored_and_a_record_named_twice_is_listed_once():
    records = [rec("Zeta Labs", aliases=["", "  ", "Zeta"])]
    assert names(record_candidates("Zeta Labs and Zeta Labs again, and Zeta", records, "sponsor")) == ["Zeta Labs"]


@pytest.mark.usefixtures("parser_loaded")
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("We signed Nova Bank.", ["Nova Bank"]),
        ("Thanks to Nova Bank for the booth.", ["Nova Bank"]),
        ("Our new sponsor is Nova Bank.", ["Nova Bank"]),
        ("Nova Bank and Polar Systems are in.", ["Nova Bank", "Polar Systems"]),
        ("Nova Bank's logo is ready.", ["Nova Bank"]),
        ("Hey Nova Bank will sponsor the closing party.", ["Nova Bank"]),
    ],
)
def test_a_name_the_sentence_uses_as_a_participant_is_offered(text, expected):
    assert new_names(text, []) == expected


@pytest.mark.usefixtures("parser_loaded")
@pytest.mark.parametrize(
    "text",
    [
        "@desk Polar Systems will sponsor the afterparty.",
        "hey @desk Polar Systems paid 5000",
        "@Dana said Polar Systems will sponsor the afterparty.",
        "Polar Systems will sponsor the afterparty @desk",
    ],
)
def test_a_chat_handle_is_never_part_of_a_new_name(text):
    """The parser tags "@desk" a proper noun and hangs it on the name beside it: a message typed to an agent by its
    handle would offer "@desk Polar Systems"."""
    assert new_names(text, []) == ["Polar Systems"]


@pytest.mark.trf
@pytest.mark.usefixtures("parser_loaded")
def test_a_person_addressed_is_not_offered_as_a_new_name():
    """Pins the trf parser's reading of an address before a name: the small model the turn parser falls back to reads
    "Bruno, Nova Bank ..." with Bruno as a participant, and offers both names."""
    assert new_names("Bruno, Nova Bank will sponsor the closing party.", []) == ["Nova Bank"]
    assert new_names("Great, thank you Bruno.", []) == []
