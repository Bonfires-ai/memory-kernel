"""Declaring an action: a catalogue tool with what may fill each slot and one effect on records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory_kernel.changes.declare import Effect, Fill, actions_of
from memory_kernel.runtime.catalogue import CatalogueError, parse_catalogue

FIXTURES = Path(__file__).parents[2] / "fixtures"
FIXTURE = FIXTURES / "actions-catalogue.json"


def _with(tool: str, **over) -> bytes:
    data = json.loads(FIXTURE.read_bytes())
    row = next(t for t in data["tools"] if t["name"] == tool)
    for key, value in over.items():
        row[key.replace("_", "-", 1)] = value
    return json.dumps(data).encode()


def test_the_demo_catalogue_declares_four_actions():
    specs = actions_of(json.loads(FIXTURE.read_bytes())["tools"])
    assert sorted(specs) == ["paid", "pledge", "sponsor", "tier"]
    assert specs["sponsor"].effect == Effect("link", "sponsor", "sponsors", ("target",))
    assert specs["tier"].slots["tier"] == Fill("choices", None, ("Gold", "Silver", "Bronze", "Media"))
    assert specs["pledge"].effect == Effect("add", "to", "promised", ("what", "due"))
    assert specs["pledge"].optional == frozenset({"due"})


def test_slots_default_to_text_and_carry_their_fill_and_consent():
    specs = actions_of(json.loads(FIXTURE.read_bytes())["tools"])
    assert specs["pledge"].slots["what"] == Fill("text", None, ())
    assert specs["pledge"].slots["due"] == Fill("date", None, ())
    assert specs["sponsor"].slots["target"] == Fill("record", "part", ())
    assert specs["sponsor"].consent == "speaker_turn"
    assert "{sponsor} sponsors {target}" in specs["sponsor"].wordings


def test_the_demo_catalogue_loads_with_its_cards():
    assert len(parse_catalogue(FIXTURE.read_bytes(), "demo").tools) == 4


@pytest.mark.parametrize(
    ("tool", "effect"),
    [
        ("sponsor", "move a b c"),
        ("sponsor", "link sponsor sponsors nobody"),
        ("sponsor", "link sponsor sponsors"),
        ("tier", "set what tier tier"),
        ("tier", "set sponsor tier missing"),
        ("pledge", "add to promised {what, missing}"),
        ("pledge", "add to promised what"),
        ("pledge", "add to promised {}"),
        ("sponsor", 7),
    ],
)
def test_a_bad_effect_refuses_the_whole_catalogue(tool, effect):
    with pytest.raises(CatalogueError, match=f"tool '{tool}'"):
        parse_catalogue(_with(tool, x_effect=effect), "demo")


def test_the_speaker_can_stand_where_a_record_slot_can():
    parse_catalogue(_with("sponsor", x_effect="link speaker sponsors target"), "demo")
    parse_catalogue(_with("tier", x_effect="set speaker tier tier"), "demo")
    with pytest.raises(CatalogueError, match="speaker"):
        parse_catalogue(_with("sponsor", x_effect="link sponsor sponsors speaker"), "demo")


@pytest.mark.parametrize(
    "fill", [{"record": ""}, {"choices": []}, {"choices": [1]}, "datee", {"record": "a", "choices": ["b"]}, 3]
)
def test_a_bad_fill_is_refused(fill):
    data = json.loads(FIXTURE.read_bytes())
    data["tools"][1]["x-args"]["tier"]["fill"] = fill
    with pytest.raises(CatalogueError, match="tool 'tier'.*fill"):
        parse_catalogue(json.dumps(data).encode(), "demo")


def test_optional_is_a_boolean_and_agrees_with_required():
    data = json.loads(FIXTURE.read_bytes())
    data["tools"][2]["x-args"]["due"]["optional"] = "yes"
    with pytest.raises(CatalogueError, match="optional must be a boolean"):
        parse_catalogue(json.dumps(data).encode(), "demo")
    data = json.loads(FIXTURE.read_bytes())
    data["tools"][2]["input_schema"]["required"].append("due")
    with pytest.raises(CatalogueError, match="'due'.*required"):
        parse_catalogue(json.dumps(data).encode(), "demo")


def test_a_record_slot_the_effect_stands_on_cannot_be_optional():
    data = json.loads(FIXTURE.read_bytes())
    data["tools"][0]["x-args"]["target"]["optional"] = True
    data["tools"][0]["input_schema"]["required"].remove("target")
    with pytest.raises(CatalogueError, match="tool 'sponsor'.*target.*optional"):
        parse_catalogue(json.dumps(data).encode(), "demo")


def test_a_catalogue_without_the_additions_loads_as_before():
    raw = (FIXTURES / "office-catalogue.json").read_bytes()
    assert parse_catalogue(raw, "office").tools
    assert actions_of(json.loads(raw)["tools"]) == {}


def test_parse_effect_reads_the_three_shapes_and_refuses_others():
    from memory_kernel.changes.declare import parse_effect

    assert parse_effect("link a sponsors b") == Effect("link", "a", "sponsors", ("b",))
    assert parse_effect("set speaker tier t") == Effect("set", "speaker", "tier", ("t",))
    assert parse_effect("add to promised {what, due}") == Effect("add", "to", "promised", ("what", "due"))
    with pytest.raises(CatalogueError):
        parse_effect("erase everything")


def test_the_description_comes_from_the_catalogue_row_and_defaults_to_empty():
    schema = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}
    rows = [
        {
            "name": "one",
            "description": "does one thing",
            "input_schema": schema,
            "x-effect": "set a f b",
            "x-args": {"a": {"fill": {"record": "part"}}},
        },
        {"name": "two", "input_schema": schema, "x-effect": "set a f b", "x-args": {"a": {"fill": {"record": "part"}}}},
    ]
    specs = actions_of(rows)
    assert specs["one"].description == "does one thing"
    assert specs["two"].description == ""


def test_speaker_is_a_reserved_word_and_cannot_be_a_slot():
    data = json.loads(FIXTURE.read_bytes())
    row = next(t for t in data["tools"] if t["name"] == "sponsor")
    row["input_schema"]["properties"]["speaker"] = {"type": "string"}
    row["x-args"]["speaker"] = {"role": "agent"}
    with pytest.raises(CatalogueError, match="tool 'sponsor'.*speaker.*reserved"):
        parse_catalogue(json.dumps(data).encode(), "demo")


def _plus_ordinary(required: object = ("speaker", "text")) -> dict:
    """The demo catalogue and an ordinary tool (no ``x-effect``) whose parameters are ``speaker`` and ``text``."""
    data = json.loads(FIXTURE.read_bytes())
    data["tools"].append(
        {
            "name": "note",
            "description": "write a note down",
            "x-side-effect": True,
            "input_schema": {
                "type": "object",
                "properties": {"speaker": {"type": "string"}, "text": {"type": "string"}},
                "required": list(required) if isinstance(required, tuple) else required,
            },
            "x-args": {"speaker": {"role": "agent"}, "text": {"role": "theme"}},
            "x-forms": ["note that {speaker} said {text}"],
        }
    )
    return data


def test_an_ordinary_tool_may_keep_a_parameter_named_speaker():
    data = _plus_ordinary()
    catalogue = parse_catalogue(json.dumps(data).encode(), "demo")
    assert "note" in [t.name for t in catalogue.tools]
    assert "note" not in actions_of(data["tools"])


def test_an_action_may_not_declare_speaker_in_any_case():
    data = json.loads(FIXTURE.read_bytes())
    row = next(t for t in data["tools"] if t["name"] == "sponsor")
    row["input_schema"]["properties"]["Speaker"] = {"type": "string"}
    row["x-args"]["Speaker"] = {"role": "agent"}
    with pytest.raises(CatalogueError, match="tool 'sponsor'.*Speaker.*reserved"):
        parse_catalogue(json.dumps(data).encode(), "demo")


@pytest.mark.parametrize("required", [None, True, 3, [["what"]], {"what": True}])
def test_a_required_that_is_not_a_list_of_names_is_read_as_naming_nothing(required):
    data = _plus_ordinary(required)
    next(t for t in data["tools"] if t["name"] == "pledge")["input_schema"]["required"] = required
    catalogue = parse_catalogue(json.dumps(data).encode(), "demo")
    assert {"note", "pledge"} <= {t.name for t in catalogue.tools}


def test_the_names_in_a_mixed_required_list_are_still_checked_against_optional():
    data = json.loads(FIXTURE.read_bytes())
    next(t for t in data["tools"] if t["name"] == "pledge")["input_schema"]["required"] = ["to", 3, None, "due"]
    with pytest.raises(CatalogueError, match="tool 'pledge'.*'due'.*required"):
        parse_catalogue(json.dumps(data).encode(), "demo")
