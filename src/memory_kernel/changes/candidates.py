"""Who a message could mean: the known records (or fixed choices) the text names, and the names it has that are not
known yet.

Pure text matching, no model call of its own beyond the parser ``new_names`` reads proper nouns with. The later judge
chooses among these candidates, which is what keeps its choice bounded. A name matches case-insensitively on word
boundaries, with a trailing ``'s`` or ``’s`` allowed; where two matches overlap the longest wins, so "Acme Robotics"
beats its alias "Acme" and "Goldline" is no match for "Gold".
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from typing import TYPE_CHECKING

from memory_kernel.changes.model import Candidate, Record

if TYPE_CHECKING:
    from memory_kernel.changes.declare import ActionSpec
    from memory_kernel.changes.model import Source

# the dependency labels the parser gives the words of one multi-word name ("Nova" in "Nova Bank")
_NAME_PART = frozenset({"compound", "flat"})
# the labels of a word the sentence uses as a participant; a name hanging off anything else (an interjection, an
# address, an adverbial) is not one the message is about
_NOMINAL = frozenset(
    {"nsubj", "nsubjpass", "dobj", "pobj", "iobj", "dative", "attr", "oprd", "conj", "appos", "poss", "ROOT"}
)


def _key(name: str) -> str:
    """A name as it is compared: lower case, the curly apostrophe read as the straight one."""
    return name.strip().replace("’", "'").lower()


def _matches(text: str, names: Iterable[str]) -> list[tuple[int, int, str]]:
    """Every non-overlapping ``(start, end, key)`` of ``names`` in ``text`` in text order, the longest where two
    overlap (the earlier on a tie). ``key`` is ``_key`` of the name that matched."""
    spans: list[tuple[int, int, str]] = []
    for key in dict.fromkeys(_key(n) for n in names if n and n.strip()):
        body = re.escape(key).replace("'", "['’]")
        pattern = re.compile(rf"(?<!\w){body}(?:['’]s)?(?!\w)", re.IGNORECASE)
        spans.extend((m.start(), m.start() + len(key), key) for m in pattern.finditer(text))
    spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
    kept: list[tuple[int, int, str]] = []
    for start, end, key in spans:
        if all(end <= k[0] or start >= k[1] for k in kept):
            kept.append((start, end, key))
    return sorted(kept)


def record_candidates(text: str, records: Sequence[Record], kind: str) -> list[Candidate]:
    """The records of ``kind`` whose name or alias the text names, each once, in order of first appearance. A name two
    records share gives both, in the order of ``records``."""
    owners: dict[str, list[Record]] = {}
    for record in records:
        if record.kind == kind:
            for name in (record.name, *record.aliases):
                if name.strip() and record not in owners.setdefault(_key(name), []):
                    owners[_key(name)].append(record)
    found: dict[str, Candidate] = {}
    for _, _, key in _matches(text, owners):
        for record in owners[key]:
            found.setdefault(record.id, Candidate(record.id, record.name, False))
    return list(found.values())


def choice_candidates(text: str, choices: Sequence[str]) -> list[str]:
    """The choices that appear in the text as whole words, each once, in order of first appearance."""
    by_key = {_key(c): c for c in choices if c.strip()}
    return list(dict.fromkeys(by_key[key] for _, _, key in _matches(text, by_key)))


def new_names(text: str, known: Sequence[Record]) -> list[str]:
    """The proper-noun phrases of the text that overlap no known record's name or alias, whatever its kind. A chat
    handle ("@desk") is never one, nor a word of one."""
    if not text.strip():
        return []
    from memory_kernel.graph.g1_nlp import turn_doc

    doc = turn_doc(text)
    taken = _matches(text, [n for r in known for n in (r.name, *r.aliases)])
    names: list[str] = []
    run: list = []
    for token in [*doc, None]:
        if token is not None and _name_word(token):
            run.append(token)
            continue
        for start, end in _units(run):
            if not any(start < e and end > s for s, e, _ in taken):
                names.append(doc.text[start:end])
        run = []
    return list(dict.fromkeys(names))


def _name_word(token) -> bool:
    """Whether a token can be a word of a name: a proper noun not written with an ``@``. The parser tags a chat handle
    ("@desk") a proper noun and hangs it on the name beside it; a handle addresses someone and names no record."""
    return token.pos_ == "PROPN" and "@" not in token.text


def _participant(head) -> bool:
    """Whether the sentence uses a name headed by ``head`` as a participant. A ``conj`` or ``appos`` counts only when
    what it is joined to is one in turn."""
    seen = 0
    while head.dep_ in ("conj", "appos") and head.head.i != head.i and seen < len(head.doc):
        head, seen = head.head, seen + 1
    return head.dep_ in _NOMINAL


def _units(run: list) -> list[tuple[int, int]]:
    """The ``(start, end)`` of each name in a run of adjacent proper-noun tokens that the sentence uses as a participant.
    A name is a head token plus the run's tokens the parser hangs on it (or on one of its parts) as ``compound`` or
    ``flat``, before or after it; a token hanging off anything else heads a unit of its own, and a unit whose head is not
    a participant (``_NOMINAL``) is left out."""
    if not run:
        return []
    ids = {t.i for t in run}
    unit_of = {t.i: t.i for t in run}

    def root(i: int) -> int:
        while unit_of[i] != i:
            i = unit_of[i]
        return i

    for token in run:
        if token.dep_ in _NAME_PART and token.head.i in ids and token.head.i != token.i:
            unit_of[token.i] = token.head.i
    members: dict[int, list] = {}
    for token in run:
        members.setdefault(root(token.i), []).append(token)
    doc = run[0].doc
    return [
        (doc[min(t.i for t in ts)].idx, doc[max(t.i for t in ts)].idx + len(doc[max(t.i for t in ts)].text))
        for head, ts in members.items()
        if _participant(doc[head])
    ]


def slot_candidates(spec: ActionSpec, text: str, records: Sequence[Record]) -> dict[str, list[Candidate]]:
    """Per record or choices slot of ``spec``, who the whole message could mean. A record slot also gets each new name."""
    fresh = [Candidate(None, name, True) for name in new_names(text, records)]
    out: dict[str, list[Candidate]] = {}
    for slot, fill in spec.slots.items():
        if fill.kind == "record" and fill.record_kind:
            out[slot] = [*record_candidates(text, records, fill.record_kind), *fresh]
        elif fill.kind == "choices":
            out[slot] = [Candidate(None, value, False) for value in choice_candidates(text, fill.choices)]
    return out


def cited_candidates(
    spec: ActionSpec, sources: Sequence[Source], records: Sequence[Record], slots: Collection[str]
) -> dict[str, list[Candidate]]:
    """Per slot of ``slots`` (record or choices), the candidates every source's text names, each once."""
    out: dict[str, list[Candidate]] = {slot: [] for slot in slots}
    for source in sources:
        for slot, found in slot_candidates(spec, source.text, records).items():
            if slot in out:
                out[slot].extend(c for c in found if c not in out[slot])
    return out
