"""Which change a proposal (or an examined message) is already answered by: pure rules over the changes found through the
messages, no I/O.

A change is LIVE while it is ``waiting`` or ``recorded``; a dismissed, revoked or ignored one is history and answers nothing.
A proposal is answered by a live change of the same action over one of its messages whose bound values equal the
proposal's (the speaker too, when the proposal can tell it). What the service does with the answer:

- a recorded one is returned as it is;
- a waiting one that someone asked for, when the caller is not an organiser, is returned as it is;
- any other waiting one is TAKEN OVER: the proposal is judged anew and written under that change's id.

A change that holds another text for a message the proposal cites (``edited``) is never returned as it is: the proposal
is judged over the texts sent. A recorded one the judge then calls stated with the same values is ``reread`` (rewritten
from those texts, still recorded); any other is taken over as above. Failing a same-valued one, a waiting overheard change
whose decided record and choices slots agree is taken over too.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from memory_kernel.changes.judge import Verdict
from memory_kernel.changes.model import Change, Source
from memory_kernel.changes.proposal import aligned, decided_agree, values_of

LIVE = ("waiting", "recorded")


@dataclass(frozen=True)
class Search:
    """What was found: ``answer`` is returned as it is, ``target`` is judged and taken over (a recorded ``edited`` one is
    reread instead); at most one of the two is set. ``edited``: the target holds another text for a cited message.
    ``spare``: a waiting change saying the same, taken over in place of an edited recorded target the judge does not
    confirm, so asking again does not add a change each time."""

    answer: Change | None = None
    target: Change | None = None
    edited: bool = False
    spare: Change | None = None


def stored_text(change: Change, key: str) -> str | None:
    """The text the change holds for the message with ``key``."""
    return next((s.text for s in change.sources if s.key == key), None)


def edited(change: Change, sources: Sequence[Source]) -> bool:
    """Whether ``change`` holds another text than the one sent for a message of ``sources`` (one it does not rest on does
    not count)."""
    return any(stored_text(change, s.key) not in (None, s.text) for s in sources)


def search(
    found: Sequence[Change], action: str, values: Mapping[str, str], organiser: bool, sources: Sequence[Source]
) -> Search:
    """The answer to a proposal over ``sources`` among ``found`` (the changes over its messages). Among the changes that
    say the same, a recorded one comes first, then one holding the texts sent, then the oldest."""
    alive = [c for c in found if c.action == action and c.status in LIVE]
    same = sorted(
        (c for c in alive if aligned(values_of(c.bindings), values) == values),
        key=lambda c: (c.status != "recorded", edited(c, sources), c.created_at, c.id),
    )
    if same:
        best = same[0]
        if edited(best, sources):
            return Search(target=best, edited=True, spare=next((c for c in same if c.status == "waiting"), None))
        if best.status == "recorded" or ("requested" in best.origin and not organiser):
            return Search(answer=best)
        return Search(target=best)
    heard = next(
        (c for c in alive if c.origin == ("overheard",) and c.status == "waiting" and decided_agree(c, values)), None
    )
    return Search(target=heard, edited=heard is not None and edited(heard, sources))


def takeover_sources(target: Change | None, sources: Sequence[Source]) -> list[Source]:
    """The messages a taken-over change rests on: its own, in their stored order, each replaced by the proposal's copy
    when the proposal cites the same message (so an edited text is what is judged and stored), then the proposal's others."""
    if target is None:
        return list(sources)
    cited = {s.key: s for s in sources}
    held = {s.key for s in target.sources}
    return [*(cited.get(s.key, s) for s in target.sources), *(s for s in sources if s.key not in held)]


def resent(change: Change, sources: Sequence[Source]) -> bool:
    """Whether ``sources`` hold every message ``change`` rests on: rewritten from them, it holds no older text."""
    sent = {s.key for s in sources}
    return all(s.key in sent for s in change.sources)


def reread(change: Change, judged: Sequence[Source], verdict: Verdict, sources: Sequence[Source]) -> Change:
    """A recorded change the judge called stated, with the same values, over the texts sent: its sources become the
    messages judged and its receipt the new one; its id, status, values, asker, recorder and times stay. Its mark is
    cleared when the proposal sent every message it rests on (else a message not sent again may still be stale)."""
    return replace(change, sources=tuple(judged), receipt=verdict.receipt, edited_after=not resent(change, sources))


def covering(change: Change, found: Sequence[Change]) -> Change | None:
    """The live change of the same action, over the same message, that already says what an examined ``change`` says: on
    every record or choices slot both have bound they agree, and they share at least one. The speaker counts as a slot when
    both have one."""
    mine = values_of(change.bindings, closed_only=True)
    for other in found:
        if other.id == change.id or other.action != change.action or other.status not in LIVE:
            continue
        theirs = values_of(other.bindings, closed_only=True)
        shared = mine.keys() & theirs.keys()
        if shared and all(mine[k] == theirs[k] for k in shared):
            return other
    return None
