# The runtime contract

What the kernel hands an agent runtime (a `TurnPlan`), what the agent runtime hands back (result rows), and the rules
that bind them. The kernel plans and judges; **it never runs a tool**. The game (the agent runtime) resolves each tool
step against its world, commits the effect, and reports a verdict. The acceptance suite is
`tests/unit/runtime/test_effectful_contract.py`.

## The TurnPlan

`Runtime.plan(turn)` (HTTP `POST /v1/bonfires/{id}/plan`) returns one `TurnPlan`:

| field | meaning |
|---|---|
| `plan_id` | string: the plan's id (a uuid hex); `resume` and `retry` name the plan by it, and every `step_id` starts with it |
| `bonfire_id` | string: the bonfire the plan was made for |
| `turn` | object: the turn as given (`text`, `speaker`, `addressee`, `participants`, `chat_id`, `message_id`, `at`) |
| `status` | `answered`, `needs_tools`, `repair` or `unread` |
| `program` | the program the reading made (memory operations and tool steps), after `invoke` expansion |
| `answer_shape` | the frame's answer shape, for the answer directive |
| `answer` | the answer, when `answered` by memory |
| `memory_results` | each memory operation's result, by variable |
| `tool_steps` | the pending tool steps (below); empty unless `needs_tools` |
| `licence` | the tools the program may use, or `null` (rules below) |
| `failure` | `{step_id, tool, kind, detail}` of the step a verdict refused; else `null` |
| `trace` | the execution steps (`op`, `args`, `out`, `ok`, `reused`) and timings |
| `diagnostics` | why a plan is a repair or unread, in words |
| `reading` | how the turn was read (`applied`, `root`, `complete`, `retried`, `ms`; `alternatives` and `composed` when they apply, see [Frames](#frames) and [Context](#context)) |
| `hand` | the constructions the turn drew, with their standing |
| `frames` | what read which words of the turn, on every plan whatever its status (see [Frames](#frames)) |
| `left` | the text the primary analysis did not consume, as written (the whole turn when nothing read it) |

The trace carries `parser: "sm-fallback"` when the runtime had to parse on the small spaCy model because its configured
model would not load (see [The parser](#the-parser)). The key is absent otherwise.

A pending tool step is `{step_id, tool, args, side_effect, needs_confirmation, actor, checks}`:

- `step_id` is `<plan_id>:<i>:<occ>`. No id is valid in two plans.
- `actor` is the turn's speaker.
- `checks` is `[{param, constraint, result}]` with `result` one of `pass`, `fail`, `unknown`.

A `licence` row is `{tool, side_effect, needs_confirmation, reads, writes}`.

## Frames

Every plan carries `frames`: what read which words of the turn, from the primary analysis and the competing ones. The
agent acts on them (the kernel affords, the agent calls); the kernel runs only a complete reading through its gate.

```json
{"name": "make", "kind": "tool", "construction": "frame.make.make", "roles": {"title": null},
 "complete": false, "analysis": 0, "composed_with": null}
```

| key | meaning |
|---|---|
| `name` | a tool (a catalogue card's procedure), a taught phrase's spec id, `teach_phrase` (the editor), `yes`/`no` (a reply), or a question root's id |
| `kind` | `tool`, `phrase`, `editor`, `reply` or `question` |
| `construction` | the construction that read it: a frame part (`frame.<name>.<word>`), a card, a taught root, a base root |
| `roles` | role -> the text bound to it, or `null` when open; a tool's roles are its parameters, a phrase's its slots; the editor and a reply have none |
| `complete` | the analysis passed its goal tests (it read the whole turn) |
| `analysis` | which analysis it came from: 0 is the primary |
| `composed_with` | the open frame a follow-up composed with (see [Context](#context)), else `null` |

- **Frame parts.** Each live catalogue card and taught phrase gets one generated construction per (name, anchor word),
  as a `part` whose meaning is `(frame ?frame <name>)`. The anchor is the first verb of its form as the turn parser
  tags it, as its lemma ("please send {X} to {Y}" is `send`); a form with no verb is anchored on its first noun or
  proper noun ("the {X} report" is `report`); a form with neither ("{X} please", "who {X}?") gets no part and is read
  by its whole form only. Parts are built when the grammar loads, never stored, record no standing, and load below
  everything live, so a card still reads its own sentences completely ("take JUJ-3" is the take card, bound). A part
  applies wherever its word occurs as a whole token: "make onboard josh" reads a partial `make` frame with every role
  open, and "please take JUJ-3 and put it on Doing" reads `take` and `put`. A part never reads inside a word
  ("archive" not in "archives"), and a one-word part also reads its word as a verb ("please archive it", "it was
  archived"); two parts on adjacent plain words share a space, so only one reads.
  A word that leads a card and a taught phrase affords both. The engine applies a message's parts one after another
  (at most one part-made child per search node), so ten verbs cost ten steps, not every order and subset.
- **Roots.** The root of each analysis is a frame too: a card is a `tool` frame with its roles cut from the turn (the
  NP cut, as the tool gets it), a taught root a `phrase`, a reply root a `reply`, any other base root a `question`.
- **Up to three analyses.** A complete primary reading adds the competing analyses the engine finds
  (`RuntimeEngine.comprehend_all`), one per other root, three in all: "who is Zed?" with a taught "who {X}?" gives the
  phrase and the base memory question. The search for them leaves frame parts out (no complete analysis holds one)
  and stops at the engine's deadline inside the search, so verbs in a slot's text cost it nothing. A partial primary
  has none. When the n-best read fails, the primary stands on
  its own frames and `reading["alternatives"]` says why. An analysis through a draft not usable here affords nothing.
- **Inside a bound role.** A slot's filler can swallow another verb's clause: "search about the monkey situation and
  write note about it" reads completely as `search` with the whole rest as its query. A turn with two marked verbs or
  more reads each bound role of its complete frames on its own (one level deep), and the `tool`, `phrase` and
  `editor` frames found there follow the frames above (`write(body: note about it)` here): an affordance, never an
  action (C5).
- **The editor and the replies are base rows**, never an office catalogue row: `frame.editor.teach`,
  `frame.editor.mean` and (1.5.2) `frame.editor.phrase` (parts of "teach", "means" and "phrase", reading "teach",
  "X means Y", "file X means ...", "I mean" and "make a phrase for that" anywhere) afford `teach_phrase`; `reply.yes` and
  `reply.no` (one row more per final "." or "!") are narrow roots. A reply plan is `unread` with its reply frame:
  it answers the turn before, nothing runs. "yes please take it" is no reply.
- **No catch-all.** No construction completes any message: a message nothing reads has no frame and is `unread`. An
  `{X}` root would read every turn completely and silence every frame.
- **A partial reading is never run.** It is `unread` with its frames; the agent decides what to call.

## Context

`Runtime.plan(turn, context=[Frame])` (HTTP: a `context` list in the plan body) names the open frames of the
speaker's turn before: a frame whose effect has not run (the caller never sends a frame whose call committed), with a
role still open or held back by the agent (bound, but it asked instead of calling). At most 8 frames; each needs a non-empty `name`, a `kind` of the five and `roles` (role -> text or
`null`); `construction`, `complete`, `analysis` and `composed_with` may come with their types; any other key, or a
wrong type, is refused (HTTP 422).

- **Composition.** A turn that reads as a bare fragment (nothing complete, and no frame of its own) is read again
  inside each open frame's forms: for each context frame of kind `tool` or `phrase`, each live root it names (the
  tool's cards, or the phrase), each slot whose role is open, that root rendered with the turn's text in the slot and
  the frame's bound roles in the others ("JUJ-3" against an open `take` frame is read as "take JUJ-3"). The turn's
  final marks are dropped first: they end its sentence and would land mid-way in a rendering ("JUJ-3." against
  give(person=Milo) is "give JUJ-3 to Milo"). A closing quote or bracket (spaCy morph `PunctType` Quot or Brck) is
  not a final mark and stays with its opener ('"JUJ-3"' binds '"JUJ-3"'). A turn of nothing but marks ("?", "...")
  composes with nothing: it stays an unread turn. A root with
  another slot still open is not rendered ("Doing" against `put` with the ticket open composes nothing).
- **A frame held back is re-filled, after every open role.** A frame whose one bound role is the slot of a one-slot
  root is then rendered with the turn's text in place of that value: "take the new one" reads completely as
  take(ticket="new one") (a ticket can be named by its title), the agent asks "which ticket?", nothing runs, and
  "JUJ-3" is read as "take JUJ-3". A frame with two or more roles bound is never re-filled (which value the answer
  replaces is the agent's to say): "Doing" against put(ticket=JUJ-3, place="new lane") composes nothing.
- **The first rendering that reads completely through a root of that frame is the plan's reading.** It runs as that
  root's reading would; its frames of the open frame's name carry `composed_with`; `reading["composed"]` is
  `{"with": <name>, "text": <the rendering>}` (or `{"error"}` when the engine failed it, the turn's own reading then
  standing); `reading["ms"]` counts every read. `turn.text` stays the turn's own text.
- **Never composed:** a complete turn ("look at the inbox" ignores an open `take`), and a turn with a frame of its own
  ("make onboard josh"): the whole message never fills an open slot. With no context, "JUJ-4" reads nothing.

### The `/context` frame

`POST /v1/bonfires/{id}/context` (`mk serve`) returns a `frame` read from the query by the wh-word rules (unless the caller passes `answer_shape`, which sets the shape): no Jev call,
no frame cache, no query shard. It carries `shape` only.
cached by an older kernel is never returned. A client must not read either key.

## Teaching

`Runtime.teach(TeachRequest)` (HTTP `POST .../teach`) compiles a definition into a staged draft; `confirm(draft_id,
by)` (HTTP `POST .../teach/{draft_id}/confirm`) makes it live. Teaching is admission: a teach reads its body clauses
and its forms' own renderings, a handful of reads, and holds the bonfire's engine only for that. A filler's read back
(below) may search for up to 2 s, plus the first search of each root it is read inside, so a filler's teach, refused
or not, can take longer than 2 s.

A request makes ROOTS (a whole turn) unless it says otherwise. 2.1 adds three fields, each optional: `fills` makes
fillers, `affordance` states the words that raise a root's frame, and `modify` changes a live construction. A request
with none of them teaches exactly as on 2.0.2: the same draft ids and rows (up to variable names).

- **Refused** (a draft with `problems`, nothing staged): a malformed request; a body clause that does not read, or
  reads as a question, a quantified phrase or the turn window; a reference ("it", "them") that names no one earlier
  step; a program the registry refuses; a step that runs in the agent after an office step that waits for the board's
  approval (see [Structured steps](#structured-steps)); a form that does not read its own renderings through itself
  once loaded on top of the grammar (the self-read); a form with the skeleton of a live construction (its normalised
  literals, every slot one placeholder) unless `replace` is set, and with a base or catalogue construction even then.
  With an installed row's skeleton (a hand row a grammar installed) the problem names the way out: `modify <id>`.
- **Duplicates.** A draft every form of which is already a live taught phrase or catalogue card (the same normalised
  form and the same meaning up to slot and variable names) is refused with one problem per form naming it, and
  nothing else: `form 'file {X}' is already the live construction <id>`. A draft only some of whose forms are live as
  they are (a phrase taught again with `replace` and a new default for its short form) is taught as any other.
- **No generalisation refusal.** A broad form ("who {X}?" next to the base `who-be-x`) is admitted. Where it and
  another construction both read a turn, both reach the agent as competing analyses (see [Frames](#frames)), and the
  outcome of the call the agent makes moves their standing. Wider overlaps are never searched for at teach time.
- **`competes`.** The draft reports, per form text, the frames the live grammar reads that form's own renderings as
  before the draft loads: "look at the office" with the office catalogue gives the `look` card, `place` "office". A
  form nothing reads gives `[]`. The agent tells the teacher what the phrase will compete with.
- **Replace** removes, at confirm, the live taught or mined rows with the draft's skeleton (recorded at teach time in
  `provenance["replaces"]`, and at confirm in `provenance["replaced"]` with the successor). A catalogue card or an
  installed row is never replaced by teaching (an installed row is modified).
- **Confirm reads nothing.** It checks the teacher, the drafts the body read through (confirmed first), and a live
  construction with the draft's skeleton gone live since (refused: teach it again with `replace`).
- A staged draft loads below everything live and is usable only by its teacher, in the chat where it was taught. It
  is compiled at `DRAFT_SCORE` (0.0), below any score a live row can have, whatever its own score and counters say
  (a modify keeps its row's score; a teacher's pick on alternatives counts for their draft in their process). So until
  the confirm, wherever a live row reads their turn everyone else reads what they read before the draft existed, and a
  draft reads only where nothing live does, for its teacher too (a turn only a draft reads is unread for anyone else,
  with a diagnostic that says so). Its self-read loads it on top of everything with its own score.

### A filler (`fills`)

`fills` (`np`, `name`, `clause`, `time` or `verb`) makes each form a FILLER of that kind: it fills a slot of that kind
in another construction ("{H:clause} even though {D:clause}" fills a clause slot).

- Its form holds as many slots as it needs, of any kind the compiler accepts; what the compiler refuses is refused with
  its reason. A slot named X, L or R is refused: `{X}` is the filler's own whole span, which its body may name, and l
  and r are the span's edges.
- Its meaning opens with the op that names the words in a slot of its kind over its span: `clause-span` for a clause,
  `lemma-span` for a verb, `name-span` for any other kind. So a taught `time` filler gives the slot the words as
  written, not a time, where the base time fillers bind one.
- It is read back inside a live root that has a slot of its kind, not alone: its rendering placed in that root's first
  slot of its kind, the bonfire's own roots first, then the base set's. It passes when any complete analysis this
  teacher may use applies both the root and the filler (at 0.5 it need not be the first reading). The read back has
  one 2 s deadline for the whole draft. With no live root of its kind the teach is refused before anything is read
  (`no live root has a <kind> slot`). The draft names the root each form was read inside: `Draft.inside`, HTTP
  `"inside"` (absent for a root).
- It replaces and competes with no live row: a rival filler is what recorded choices settle. `replace` with `fills` is
  refused. A duplicate of a live filler of its kind is refused, at confirm too, and so is a form with a base filler's
  kind and skeleton ("it" as an np filler).
- It states no score, so it starts at 0.5. A staged filler that composes changes no one's search: the live rows decide
  whether the grammar composes.

### A stated affordance

A root's `affordance` is the words that raise its frame, one frame part each. Each word is one token as the
normaliser reads it alone ("don't" is two), holds a letter or digit from a to z or 0 to 9, and compiles as a part; no
two are one word ("Fees" and "fees"). Teach and the install door refuse anything else (`frames.affordance_problems`).
`[]` gives none: the root is then reached by its full form only. Unstated (`null`), it is derived from the form as
before, and the row has no `affordance` key. A filler raises no frame and states none.

### Modify

`modify` names a live construction by id, and the request gives only the parts that change: one form (with the row's
slots, by name and in order: a body invoking the row passes them by position), a body (the meaning) or an affordance.
An empty `forms` keeps the form as stored, an empty `body` the meaning, a `null` affordance the affordance. The row's
unit and the kind it fills are kept, and so are its stated score, its answer shape and, for an installed row, the
grammar's provenance keys.

- **Modifiable:** taught and mined rows, and hand rows a grammar installed. Refused: a base row, a catalogue card, a
  hand row no grammar installed, a draft, a part, a modify with `replace`, one that gives nothing, one that changes
  nothing, two forms, a form with other slots, and a row gone (the problem names the live row its chain leads to).
- **Checked whole** as a new construction of that unit and kind is (competition with every live row but the one it
  modifies, the compiler, duplicates, base rivals, the read back with the row gone), and staged as a draft under a new
  id with `provenance["modifies"]` and `["replaces"]` naming the row.
- **Confirm** refuses it when the row is no longer live (another modify took its place). Otherwise it removes the row,
  records it in `provenance["replaced"]` (its successor the new row, the row's own records carried along), and gives
  the new row the row's standing as this process holds it then, the confirm counted, or a fresh standing when the
  form's skeleton changed. A body that invoked the row, or a choice recorded against its id, follows the record to the
  new row.
- **A modify gives the row a new id.** A modified installed row is a taught row from then on. For a root that changes
  its frame: the kind goes from `tool` to `phrase`, the name from the procedure's name to the new id, and the roles from
  the tool's parameters to the slot names, even when only the affordance changed.

Limits, as built:

- Standing at confirm is the old row's as THIS process holds it. Uses another process added since this one last read
  the row are deleted with the row.
- A kept form of a row that was not taught (installed or mined) names its slots for a new body in capitals: slot `h` is
  `{H}`, and a body writing `{h}` is refused ("body slot {h} is in no form").
- An installed filler with a slot named `x` cannot keep its form and take a new body (`{X}` would be ambiguous: the
  refusal says a filler's slot may not be named X). An installed filler whose form has a base filler's skeleton cannot
  be modified at all (the base-rival refusal). An installed root with a verb, time or name slot cannot get a new form
  (a root's form writes np and clause slots only).

### Structured steps

1.5.2: a body entry may be a call instead of a clause: `{"call": "<tool>", "args": {"<param>": "<value>"}}`. Any tool
of the catalogue composes this way, one with no `x-forms` too (an agent's tool, `think`). Admission is the same: the
self-read of the forms and the duplicate check; nothing in the call is read by the grammar.

- **A value** is one of:
  - `"{X}"`: a slot of the forms. A slot the form leaves out is its default's text, as written (a literal: "me" stays
    "me", where a clause reads it as the speaker).
  - `"it"`: the result of the step just before, which must produce one that fits the parameter (see [References in a
    taught body](#references-in-a-taught-body); an untyped result fits any parameter). Only the exact word is a
    reference: "summarise it in three lines" is a literal.
  - `"them"`: what it is in a clause: every fitting earlier result, into a `many` parameter only.
  - Any other string: a literal.
  - A value that holds a brace but is not exactly one slot ("news about {X}") is refused.
- **Every parameter the tool declares is given.** A tool step takes all of its parameters, as a form binds all of them;
  a parameter left out, one the tool does not have, an unknown tool or a keyword (`recall`) is refused, naming it.
- **It compiles to the ops a read clause gives**: `procedure` + `seq` + the tool op, its parameters in declared order,
  each literal a `const` op. A slot that fills the tool's `x-returns` parameter rebinds as in a clause.
- **Shape.** `call` a non-empty string, `args` (optional when the tool has no parameter) an object of non-empty strings,
  nothing else. HTTP: a body entry of another shape is a 422; a tool or parameter name holds at most 256 characters, a
  value at most 500, a call at most 32 parameters.
- **An agent step after the board (C12).** A step whose tool runs in the agent (`x-runner: agent`) after an office step
  that waits for the board's approval (a side effect the speaker's turn does not consent to: `x-consent: confirm`, or an
  unknown effect) is refused, in the expanded program (through an invoked phrase too): the board's approval runs the
  office's step, and nothing would run the agent's after it. An office step after it, or an agent step before it, is
  admitted.
- The request is kept as sent (`provenance["request"]["body"]`); the draft id does not depend on a call's key order.

### Score and recorded choices

A row may state `score`, a number from 0.2 to 0.8 (a grammar file's row may; a taught row does not, and a modify keeps
its row's). Absent, it is 0.5 and the row is stored as before. `ConstructionStore.record_choices([(winner, loser),
...])` counts picks in one write: the winner's `won` and the loser's `lost` grow by one, as counters on the row's node
(the writer's `add_choices`). A construction compiles with `start + 0.2 × (won − lost) / (won + lost + 4)`, `start`
being its score: never more than 0.2 from it. Among equal scores the last loaded still wins. An alternate's name counts
for its spec. A side with no stored row (a base row, the generated clause filler, a card, an unknown id) is skipped; a
side that a confirmed replace or modify took out counts for the live row its chain leads to; a pair whose two sides are
one row is skipped. A staged draft's choice is counted in this process only.

Nothing reads differently until the grammar is loaded again (`runtime.store.load_store(store, engine)`): a running
`Runtime` reads on the scores it loaded, and 2.1 has no `Runtime.reload()`. The counters are added to, never set, so
several processes serving one bonfire add up. A process reads them when its store opens (its runtime is built), and a
row's counters again when it records a use or a choice on that row itself; loading the grammar again does not read the
graph, so another process's picks are seen only when the store is opened again.

### Alternatives and the runtime's options

`Runtime.alternatives(turn, through=None, limit=16, maximal=True)` returns `Alternatives(found, cut_short)`: every
distinct complete analysis of the turn (two whose programs are equal up to variable names are one), each an
`Alternative(plan, path)`. The plan is walked with `resume` exactly as one from `plan`; it never records standing and
is never in the chat's turn window. The path names each construction applied and the slot it filled: `("", root id)`
first, then every filled slot by its address from the root (`"s"`, `"s/h"`), a slot left to the generated clause
filler naming `GENERATED` (`clause`).

- `found[0]` is `plan`'s reading when `plan` reads the turn completely with a reading this speaker may use (and through
  `through`, a root's id, when one is named); otherwise `found` holds what the wider search finds, and may be empty. No
  alternative applies someone else's draft.
- `maximal` drops an analysis that leaves to the generated clause filler a piece another kept analysis reads with
  another filler in the same slot, never the first.
- The search is bounded by `ALTERNATIVES_RAW` (256) analyses, `ALTERNATIVES_NODE_CAP` (5000) nodes and
  `ALTERNATIVES_DEADLINE_MS` (10 s). `cut_short` is true when a bound ended it, or when more than `limit` alternatives
  were left.
- Each call keeps up to `limit` plans in the runtime's one plan cache (`MAX_PLANS`, 256, shared with every chat's
  pending plans), so a large `limit` can push out other chats' plans.
- It raises `RuntimeEngineError` when the engine fails, and then keeps no plan.

`Runtime(analyses=3, raise_engine_errors=False)`: `analyses` is how many analyses a plan's frames report (`ANALYSES`);
1 reads the primary analysis alone, with no competing analyses and no bound role read on its own.
`raise_engine_errors=True` makes `plan` raise the `RuntimeEngineError` that would leave the turn unread (the grammar's
load or the turn's read failed) instead of planning it unread with a `runtime engine:` diagnostic. The reads a plan can
do without (competing analyses, bound roles, a composition with the turn before) still do without: a caller that must
see every engine error reads one analysis, with no context.

### The grammar file and `mk grammar install`

A grammar file is JSON, `kernel-grammar/v1`: a `name`, `rows` and `examples`. A row is a construction as the store
holds it (`id`, `unit`, `fills`, `form`, `meaning`, `answer_shape`), with an optional `score` and, for a root, an
optional `affordance`. It never states `kind`, `status`, `standing` or `provenance` (the door sets them) or
`as_written` (the kernel sets it on a frame part it compiles). An example is a sentence and the tool steps its first
reading must give, in order, under the file's own scores: at least one step.

`runtime.grammar.install(store, engine, file, registry=, cards=)` installs it whole or not at all. It checks every row
(it compiles, no filler slot is named `l` or `r`, a stated affordance passes, every tool a meaning calls is in the
catalogue with that many arguments) and every id (unique in the file; not a base row's, the generated clause filler's,
a catalogue card's, one in the frame parts' namespace `frame.`, or one a stored row holds that this grammar did not
install). It needs at least one example, and reads every example on the engine through a scratch store of the live rows
the store would hold after the install, at the file's own scores. A staged draft is never in it. Then one write: the
file's rows are put as `hand` rows whose provenance names the grammar and the file's hash, and this grammar's other
installed rows (the ones the file no longer holds) are removed; a row teach has modified since stays. A row that stays keeps its counters. A refused file writes nothing.

- **A row teach has modified since** (a live taught row of this grammar that holds the id, or that took its place) is
  not a clash: it stays, the file's row is left out, and the result names the id (`kept_taught`). An example whose
  reading applied such a taught row is not judged against its stated steps: it is named (`through_taught`). When an
  example fails and the install keeps taught rows, the failing examples are read once more with the file's rows in the
  kept rows' places; one that reads as stated there through a kept id is named too. Any other failing example refuses
  the file, and its line names the kept rows.
- **The result** (`Installed`): `name`, `sha256`, `added`, `replaced`, `removed`, `kept_taught`, `examples` (how many
  were judged), `through_taught`, `unexercised` (rows put that no judged example applied) and `note` (a plain line when
  no example was judged, else null).
- **Errors.** `GrammarError` is a refused file, with every problem in `problems`; a live engine that refused the scratch
  grammar or an example's read (`engine.Refused`) is one of them. `RuntimeEngineError` is an engine fault (a timeout, a
  dead process, a transport failure, a start refused, `Runaway`), raised as the engine raised it, with nothing written,
  but in one case: the write landed and the engine could not then load the new grammar, which its message says.
- **The engine.** Nothing else may read on it while the door works: the self-test loads a scratch grammar into it. The
  door leaves it as it found it: a started engine (`RuntimeEngine.started`, also one a fault tore down) ends running on
  the bonfire's grammar as the store now stands; one not started ends stopped.

`mk grammar install BONFIRE_ID FILE` does the same against a bonfire's Neo4j group and catalogue, on its own engine
(`MK_RUNTIME_FCG_PORT`, default 9711, stopped before exit). Exit 0 prints `{name, sha256, added, replaced, removed,
kept_taught, examples, through_taught, unexercised, note}`, with `through_taught` as a count. Exit 1 is a refused file:
`{"refused": "the grammar file was refused", "problems": [...]}`, and nothing written. Exit 2 is everything else, as
`{"refused": "..."}`: an engine fault, a file that cannot be read, a group that is not a bonfire, a Neo4j that does
not answer. A running `mk serve` reads the new rows when its runtime next loads.

### The supply

A comprehension on the text grammar is offered, at every node of its search, only the constructions every one of whose
literals occurs in the text it reads, in the order the default supply offers them. A construction with no literal is
always offered, and a formulation (no text) is offered everything. A construction left out could not apply, so under
the same bounds every reading is the one the default supply gives, but for the numbers FCG gives variables; a search
that a deadline or a node cap used to cut short may get further. `RuntimeEngine.offered(text)` names what a
comprehension of `text` is offered. A grammar that composes (a live filler holding a clause slot) is also searched
filling the leftmost open slot first: it may list a reading's predicates in another order, name another op index in a
diagnostic, and bind less in a partial reading of a turn it does not read.

## The parser

The runtime parses every turn once, with one spaCy model, whatever the turn is (a question, a command, a taught
phrase). The model is chosen per purpose:

| purpose | setting | default |
|---|---|---|
| `turn` (everything said in a turn) | `MK_TURN_SPACY_MODEL` | `en_core_web_trf` |
| `extraction` (build, append and the parser service) | `MK_EXTRACTION_SPACY_MODEL` | `en_core_web_trf` |
| `query` (serve and the runtime's memory ops reading graph text back) | `MK_EXTRACTION_SPACY_MODEL` | `en_core_web_trf` |

- **Subject frame.** A turn with no subject that does not open on a verb is read as addressed ("you ..."), so a bare
  command parses verb-first. The frame word is never the actor (the runtime decides the actor), and the parse is
  returned over the original text with its original offsets.
- **Fallback.** If the `turn` model other than `en_core_web_sm` fails to load (not installed, a missing package or
  factory), the runtime logs a warning, parses on `en_core_web_sm` (the frame still applies) and sets the TurnPlan trace
  note `parser: "sm-fallback"`. A turn never fails over the parser. `extraction` never falls back: it fails loudly,
  because a silent fallback would build a different graph.
- **Query policy.** Serve never goes empty over a missing model. The readers that run at query time (the `/context`
  entity sheet's identity lines, the runtime `identity-lines` op, the tense reading behind relative-time rendering) use
  the `query` purpose: the configured extraction model, and when it will not load (a bare install without
  `memory-kernel[parser]` or the trf model) `en_core_web_sm`, with a logged warning and a note (`parser_note("query")`
  is `"sm-fallback"`). Only a missing `en_core_web_sm` as well leaves them with nothing to read; that skips the reading
  and never raises. Three policies, then: build fails loud, query and turn fall back with a note.
- **One copy per model.** A process loads each spaCy model once, whatever the purpose: `turn`, `extraction`, `query`,
  the grammar operations and the event stages all share it (guarded by a lock, so two threads never each load one). A
  process that used to hold three transformer copies (about 2.5 GB resident) holds one (about 1.2 GB). NER is off in
  that copy; nothing consumes entity output (the attribute is read but always empty).
- **Whitespace.** An empty or whitespace-only text (`" "`, `"\n"`, `"\xa0"`) is tokenized and not parsed, because the
  transformer model raises on it; every parse entry point does this. A turn is parsed stripped and returned over the
  text as written, with the leading and trailing whitespace as space tokens and every other offset exact, so `" hum a tune"`
  reads as `"hum a tune"` does.
- **Extraction on trf.** Extraction defaults to `en_core_web_trf`; `MK_EXTRACTION_SPACY_MODEL=en_core_web_sm` opts out.
  It needs `memory-kernel[parser]` and the trf model (`mk setup` installs it) and fails loudly without them. The
  closed-class anchors are one set for every parser and do not change. On CPU a build's projection stages take
  noticeably longer (a 1,778-message build spent about 27 minutes more in build_dry and write); `MK_SPACY_GPU=1` with
  the `gpu` extra moves it to a GPU, and a parse-once fix is planned for 1.4.1.
- **Install.** `mk setup` installs the pinned `en_core_web_trf` 3.8.0 wheel (436 MB) with the other components. The
  model loads only with `memory-kernel[parser]` installed (`spacy-curated-transformers`, torch, transformers), and
  `mk setup --check` reports it not OK when it cannot load.
- **Speed.** A turn parses in about 90 ms on CPU. Optional GPU: `pip install "memory-kernel[gpu]"` adds
  `cupy-cuda12x>=13` (CUDA 12), and `MK_SPACY_GPU=1` makes the process call `spacy.prefer_gpu()` once before its first
  model loads (logged; with no usable GPU spaCy stays on the CPU). The extra alone changes nothing.

## Result rows and verdicts

`Runtime.resume(plan_id, results)` (HTTP `POST .../plan/{plan_id}/resume`, body `{"results": [...]}`) takes one row per
pending step:

```json
{"step_id": "...", "tool": "...", "args": {}, "verdict": "committed", "value": null, "detail": null}
```

`verdict` is one of `committed`, `precondition_failed`, `tool_error`, `declined`. `committed` carries the `value` the
world produced; the others carry a `detail`.

A row whose `tool` or canonical-JSON `args` differ from the pending step is rejected (`ResumeError`, HTTP 409) before any
state changes. Key order in `args` is moot. A refused verdict makes the plan a `repair` with `failure` set; the plan's
licence is kept. A repair waits on no tool, so a resume against it is a `ResumeError`.

## Step ids, retry and committed effects

- **Retry.** `Runtime.retry(plan_id)` (HTTP `POST .../plan/{plan_id}/retry`) re-issues only the failed step, under the
  same `step_id`; earlier committed steps stay committed. The plan returns to `needs_tools` with `failure` cleared. A
  plan with no `failure` is a `ResumeError`. A retry records its own outcome on the plan's constructions.
- **Committed.** `Runtime.plan(turn, committed=[{tool, args, value}])` (HTTP: a `committed` list in the plan body) names
  effects already done. The `args` must equal the step's `tool_steps[].args` exactly (entity dicts included). Each entry
  resolves one step: it is answered with the entry's value (trace `reused`) and never issued. Every entry needs a
  `value` key (`null` when the effect produced none); an entry without one is refused (HTTP 422). Entries with the same
  `tool` and `args` resolve in the order given, so list `committed` in the order the steps were issued (ledger order).
  A phrase run once per member issues identical calls (`take {"item": "water"}` for each member), and a result flows
  into later args: out of order, one member's result binds to another and an effect already done is issued again.
- **Replay under composition.** A step whose args hold an earlier step's result is issued again with identical args
  when that step is committed: the committed `value` binds exactly as given, a structured or non-ASCII value and the
  list a `gather` builds included, and a canonical-JSON comparison of the args holds. Plan the same turn again with the
  steps already run in `committed`, in issue order; once the last one is committed nothing is issued. A phrase run once
  per member replays each member's own results.

### Recovery

A plan is kept for 15 minutes after its last use, and a catalogue reload drops every plan of the bonfire. A `resume` or
`retry` of a dropped plan answers `404` ("the plan expired or the catalogue was reloaded"). The game then plans the same
turn again with `committed`: the steps it already ran, so the new plan issues only what is left.

## The licence

`licence` is `null` only for an `unread` turn, or a repair of a program that names no tool (a memory question, which the
agent runtime hands to today's path). A program that names any tool, or contains an `invoke`, carries its own licence on
every outcome: a plan-time repair, a verdict repair, a repair after a committed effect. A dangling `invoke` repairs with
`[]` at least. A tool a taught row copied inline that the catalogue has since dropped is still listed, with
`side_effect: null` and `needs_confirmation: true`. The kernel surfaces the licence; the game enforces it.

## Slot constraints

This corrects amendment G3 ("an unmet constraint the kernel can see repairs at plan time"): only a store-kind mismatch does.

A catalogue parameter may declare a `constraint` (a WordNet concept, such as `tune`) or a `kind` (a store kind, such as
`Person`):

- A lexical constraint **never blocks**. Its result rides on the issued step as `checks` for the game's Resolve (the
  WordNet rule is coarse: any sense under the concept passes).
- Only a store-kind mismatch on a resolved memory entity blocks: a `repair` before any step, with the licence kept.
- Today this applies only to hand-written cards whose meanings resolve entities (`find-entity`). Generated catalogue
  cards bind slots as text and never resolve entities, so a catalogue `kind` does not block. Whether kind-typed
  parameters resolve is for the workshop plan to decide (R7).

## Standing

World verdicts (`precondition_failed`, `declined`, `tool_error`) count in a construction's `uses_world` only. They are
neutral for precedence and never lower `uses_failed`. A misreading, an empty result or an unresolved name counts as a
failed use. A `committed` end of turn counts as `uses_ok`.

## The confirmation policy

`needs_confirmation` on a step and a licence row comes from `Runtime(policy=...)` (default `DEFAULT_POLICY`):

1. `side_effect` false: never.
2. `side_effect` unknown (`None`): always.
3. `consent: "speaker_turn"` and the step's `actor` is the turn's speaker: not marked (the turn is the consent).
4. Otherwise: marked.

## `invoke`

A taught body clause that reads through a taught construction stores a **reference** to it, not a copy.

- It expands at plan time to the live version, following `provenance["replaced"][].successor`. Nesting is at most 8
  deep.
- A cycle is refused at teach time and repaired at plan time.
- A confirm that removes a row with no successor (a replace by generalisation a 1.5.0 draft recorded; a 1.5.1 replace
  always has one) orphans its invokers: the confirm names them in `provenance["warnings"]` of the confirmed rows
  (HTTP: `warnings` in the response).
- A dangling reference repairs with its name, and the invoker records `failed`.

## References in a taught body

A clause of a taught body may refer to an earlier step's result: "it" (one result) or "them" (all of them). The kernel
binds the reference when the body is taught; a stored body never holds the turn window.

- **Producers** are the earlier tool steps of the same body, in body order: each a clause of exactly one catalogue
  tool. An `invoke` clause, or a clause of several tools, is not a producer.
- **Fit.** A producer fits a consuming parameter when that parameter has no `kind`, or the producer's kind (the `kind`
  of its tool's `x-returns` parameter) equals it. A tool with no `x-returns` gives an untyped result (every agent tool
  and `think` does).
- **Untyped results fill string parameters (1.5.2, C13).** Where no earlier producer has a kinded parameter's kind, an
  untyped result fits it too: "web search for X, think: pick the most urgent, make a ticket from it" composes, and the
  tool checks the value when it runs (the office refuses a ticket that does not exist). Producers of the kind come
  first, so a body 1.5.1 accepted binds as it did ("take X, look at Doing, give it to R": "it" is take's ticket). A
  live plan never refuses a step for a text value in a kinded parameter (only a resolved entity of another store kind
  blocks, see [Slot constraints](#slot-constraints)).
- **In a structured step** "it" is the result of the step just before (see [Structured steps](#structured-steps)), not
  the one fitting producer.
- **Singular.** "it" must have exactly one fitting producer; with none the teach is refused. With several it is refused
  ("say which (use a slot of the form, or 'them' for all), or write the step as a structured step"), unless every one
  of them is untyped (its tool has no `x-returns`: an agent tool, `think`): then "it" is the nearest of them, as a
  structured step's "it" is the step just before (1.5.2, C13). So "web search for X, think: pick the most urgent, write
  it" writes what think gave, and "... make a ticket from it" makes a ticket of it. A producer whose tool has an
  `x-returns` is never passed over for a nearer one: "take X, think: say why, write it" is still refused. Into a `many`
  parameter "it" is a list of one: a reference ("it"/"them") into a `many` parameter is always a list. Plain slot or
  constant text into one stays text, as in 1.4.
- **Plural.** "them" fills only a parameter that takes several values (`many`), with the list of every fitting
  producer's result in body order (a list of one when there is one). Into a parameter that takes one value it is refused.
- **Rebinding.** A slot that fills the `x-returns` parameter of a tool refers, in later clauses, to that step's result:
  in `take water`, `make {X} from them`, `give {X} to {R}` the give gets what make returned, while make itself gets the
  slot's text (a later step that returns the same slot gets the earlier result). A constant never rebinds; a slot
  produced twice means the latest producer. Without `x-returns` no slot is rebound; "it"/"them" still bind to untyped
  results where the parameter has no `kind`; bodies 1.4 accepted compile unchanged.
- **Once per member.** A step that runs once per member (a clause `everyone` distributes: "give tea to everyone") has
  several results.
  - A reference to it is refused ("runs once per member, so it has several results").
  - A slot it fills is not rebound: later clauses keep the slot's text.
- **No earlier step.** A reference in the body's first clause (no earlier clause at all) would read the turn window:
  refused, the message saying a body's referent must be "a slot or a constant, or an earlier step's result of this
  phrase". After only an `invoke` clause or a clause of several tools, the message is "no earlier step of this phrase
  produces one that fits" the parameter.
- **`everyone` into both kinds.** One `everyone` set read both into a `many` parameter and into one that takes one value
  is refused: a taught "serve {R}" = `make tea from {R}`, `give cake to {R}`, then "serve everyone". Teaching checks the
  expanded body, and a live turn is a repair. Both say "'everyone' fills both a parameter that takes several values
  ('material') and one that takes one ('person'): say it in two clauses".
- **`everyone` through an invoked phrase.** Whether `everyone` distributes, and whether it fills both kinds, is decided
  by what it feeds once invoked phrases are expanded, in a taught body as in a live turn: with "stock {R}" = `make tea
  from {R}`, a taught body "stock everyone" makes once, with all the participants as the material.
- **A live turn.** "them" outside a taught body ("give them to Ana") is a repair, not an error: 'them' refers to a
  taught phrase's earlier steps, and a turn has none. An `everyone` set distributes a live turn's procedure once per
  member, except when every reader is a `many` parameter, where it stays one list.

## The catalogue

A bonfire's catalogue (`BonfireMeta.catalogue_json`, absent until the first `PUT`: no tools) is `kernel-catalogue/v1`. Each tool has:

- `name`, `input_schema` (its properties are the parameters) and `x-side-effect` (required, boolean).
- `x-args`: one entry per parameter with `role` (required) and optional `kind`, `constraint`, `many`, `fill` and `optional`
  (the last two are read for actions: see [Changes, records and actions](#changes-records-and-actions)).
- `x-consent`: `confirm` (default) or `speaker_turn`.
- `x-runner` (optional, 1.5.2): `office` (default) or `agent`, where the tool's step runs. The kernel keeps it
  (`ToolSpec.runner`, the registry's `OpSpec.runner`) for the teach-time rule of [Structured steps](#structured-steps);
  the caller routes each pending step by it. Any other value is refused naming the tool.
- `x-returns` (optional): `{"of": "<param>"}`. The tool's result stands for the referent of that parameter (`make`'s
  result is the made `item`); its kind is that parameter's `kind`, if any. The parameter must exist and must not be
  `many`. Without it the tool returns an untyped value. See [References in a taught body](#references-in-a-taught-body).
- `x-forms`: forms such as `"play {pattern} on {source}"`; every parameter is bound by a slot.

Each form makes one live hand card, `card.<tool>.<n>`. Cards are attached in memory beside the stored rows and never
persisted.

- `GET /v1/bonfires/{id}/catalogue` returns `{sha256, tools}`, `tools` being the stored catalogue's tool rows, read
  now, and `judge` beside them when the catalogue declares one ([The judge's questions](#the-judges-questions)). `PUT` stores a validated file (400 with the reason on a bad one) and answers with exactly what a `GET` returns
  after the install; it does not move `committed_run`. `mk catalogue install BONFIRE_ID FILE` does the same from the CLI.
- One gate decides "would this load?": a file is installed only if the runtime's registry takes its tools and every card
  compiles. A tool named like a keyword (`recall`, `answer`) or a reserved value op (`gather`, `plural`), a name outside
  the construction-id charset (`a-z`, `0-9`, `.`, `_`, `-`, compared lowercased) and two names that differ only in case
  are refused (400, `mk catalogue` exits 2), and the previous catalogue keeps serving.
- A tool name must match the construction-id charset even when the tool has no `x-forms`. The gate is strict on purpose:
  tool names are program ops.
- A `PUT` drains in-flight calls within `MK_SERVE_TEACH_WAIT_MS`, then reloads the bonfire's runtime. A cold engine start
  counts as in flight; a start longer than `MK_SERVE_TEACH_WAIT_MS` (15 s default) gives the `PUT` a `503` ("busy ...
  retry later") and the catalogue is unchanged. In-memory plans are dropped: an old plan id answers 404 (see
  [Recovery](#recovery)).
- A plan made while the bonfire teaches waits up to `MK_SERVE_TEACH_WAIT_MS` (default 15000), then answers `unread`
  ("runtime busy: teaching", or "runtime busy: reloading the tool catalogue" while a `PUT` reloads it).
- A tool that declares `x-effect` is an **action**: see [Changes, records and actions](#changes-records-and-actions).
  Its `fill`, `optional`, `x-effect` and `x-judge` are checked by the same gate as the rest of the file, so a bad one
  refuses the whole catalogue (400) and names the tool. A catalogue with an action must also declare the questions the
  judge asks about it ([The judge's questions](#the-judges-questions)); one that does not is refused when it is put.

## Changes, records and actions

This is what `mk serve` does with chat messages, once `MK_SERVE_CHANGES` is on (2.3). The kernel reads what a chat
states about a bonfire's records (a sponsor, a part of the event, a person), keeps it as *changes* until a person agrees,
and folds the agreed ones into a *picture*. It never runs a tool; a change is a record in the graph, not an effect in a
world. The routes below are the contract with the chat runtime that calls them.

### Three words

- A **record** is a thing the picture is about: `{id, kind, name, aliases, chat_user_ids}`. The `kind` is free text
  that an action's slot names (`sponsor`, `part`); the kernel fixes one, `person`, for the record a chat user id belongs
  to. A name or an alias matches a message on whole words, ignoring case.
- An **action** is a catalogue tool that declares what it does to records, so the kernel can find it in a chat message:
  "record that a sponsor sponsors a part", "set a sponsor's tier". A tool without `x-effect` is an ordinary tool and
  is not an action.
- A **change** is one use of an action: what filled each slot (`bindings`), the messages it rests on (`sources`), the
  action's first wording with the values in place (`sentence`), the construction that found it (`matched`) and where it
  stands (`status`).

A change has one of five **statuses**:

| status | meaning |
|---|---|
| `waiting` | read, not decided. `needs` says what is still missing (below). |
| `recorded` | a person said yes (or an organiser's clean request was taken, see [Proposing](#proposing-a-change)). Only recorded changes reach the picture. |
| `dismissed` | a person said no to a waiting change. |
| `ignored` | the judge read the message as something other than a statement. `reason` is the option it chose: a key the catalogue's `stated` question declares (the demo catalogue's are `negated`, `conditional`, `asked`, `hypothetical` and `not_about_this`). Kept so the same message is not judged twice. |
| `revoked` | a recorded change taken back; it leaves the picture. |

A change has one or two **origins**. `overheard`: the kernel read a message nobody had asked about, found an action in
it and made the change itself (examining, below). `requested`: an agent proposed it because a person addressed the agent
(`POST /changes`). A requested proposal that takes over an overheard waiting change carries both.

A waiting change's `needs` are objects `{kind, slot}`: `choose` (a record or choices slot the judge could not decide),
`new_name` (a name that is on no record yet; a person confirms it), `value` (a text or date slot the reading left empty),
`speaker` (the speaker is not a known person), `second_look` (the judge could not decide whether the message states the
action) and `yes` (only an organiser's yes is missing).

### Declaring an action in the catalogue

An action is an ordinary catalogue tool ([The catalogue](#the-catalogue)) with these additions. Every key the changes
feature reads:

- `x-effect` (what makes the tool an action): one string, one of
  `link <A> <rel> <B>` (a line from record A to record B), `set <A> <field> <S>` (A's field gets slot S's value) and
  `add <A> <list> {<s1>, <s2>}` (a list of A gets an item made of those slots). `A` is a record slot, or the word
  `speaker` (the person who said the message). `B` is a record slot. `S`, `s1`, ... are slots of the tool. `rel`,
  `field` and `list` are names (`[A-Za-z_][A-Za-z0-9_]*`). A slot the effect stands on (`A` and, for `link`, `B`) cannot
  be optional.
- `x-args.<slot>.fill` (what may fill the slot), one of:
  `{"record": "<kind>"}` (a known record of that kind, or a new name),
  `{"choices": ["a", "b"]}` (one of the listed values, matched on whole words; the list is not empty),
  `"date"` (words the kernel turns into a day when they name one: an ISO date, or what the temporal reader resolves
  against the message's own time to a day; the words are kept either way) and plain text (no `fill`, or any slot with
  no `fill`). Anything else refuses the catalogue.
- `x-args.<slot>.optional` (boolean, default false): a missing value does not make the change wait. An optional slot
  cannot also be in `input_schema.required`. Only the string entries of a `required` list are read; a `required` that
  is not a list names nothing (as in 2.2, which never read it), so it does not refuse the catalogue.
- `x-forms`: the wordings. The grammar finds an action through them; the **first** wording is the `sentence` a change
  shows (an unbound slot shows as "…"). Every wording must bind every parameter ([The catalogue](#the-catalogue)).
- `x-consent`: `speaker_turn` lets a clean request from an organiser be recorded at once; `confirm` (the default) always
  waits for a person's yes.
- `description` (the tool's, not an `x-` key) is sent to the judge as the action's description (the tool's name when it
  has none).

### The judge's questions

**The kernel holds no sentence of a question.** Every instruction and criterion the judge is sent comes from the
catalogue; the kernel fixes only what is asked and how the answers combine. A catalogue declares the questions in a
top-level `judge` object:

```json
"judge": {
  "stated": {
    "instructions": "Decide from the messages alone what the speaker does with the candidate statement.",
    "options": {
      "stated": "The speaker states the candidate statement as a fact or a firm commitment.",
      "negated": "The speaker says the candidate statement is not so, or is not happening.",
      "asked": "The speaker asks whether the candidate statement is so."
    }
  },
  "slot": {
    "instructions": "Choose what the messages themselves name for this slot.",
    "candidate": "The messages mean {candidate} for the {slot}.",
    "none": "None of the listed options is what the messages mean for the {slot}.",
    "asks_for": {"record": "a known {kind}", "choices": "one of the listed values"}
  },
  "new_name": {"instructions": "The messages say this: {statement}"}
}
```

- `stated` (every action needs it): one jev `choice` over `options`, about the change's sentence
  (`state.candidate_statement`). **The option `stated` is the yes.** Every other key is a reason the catalogue names: it
  is the `reason` of an `ignored` change and of a refused proposal, as written. `options` holds `stated` and at least one
  other; a key is a name (`[A-Za-z_][A-Za-z0-9_]*`) and none of the kernel's own refusal codes (below).
- `slot` (needed by an action with a record or choices slot): one jev `choice` per slot that has a **known** candidate
  (a known record, a listed value), over those candidates and "none of them". `candidate` is the criterion of one
  candidate (it must hold `{candidate}`), `none` the criterion of "none of them". `asks_for` is optional: per fill kind
  (`record`, `choices`), a line shown beside the slot's options in the question's state.
- `new_name` (needed by an action with a record slot): one jev `noul` (the probability that one statement is true)
  **per new name** of a record slot, the first four the message offers. `instructions` is that statement; it must hold
  `{statement}` or `{candidate}`.

Placeholders, filled by the kernel: `{candidate}` (the candidate's name), `{slot}` (the slot's name), `{kind}` (the
record kind of a record slot) and, in `new_name` only, `{statement}`: the action's first wording with the new name in
its slot. Its other slots show what a proposal gives them; for an overheard message, the reader's words for a text or
date slot, else the slot's only known candidate, else its only candidate, else "…". The name asked about is never put
in another slot beside itself (a new name is offered to every record slot). An action with no wording has no sentence:
its new names are not asked about and stay for a person to choose. `candidate` and `new_name` may hold
`{candidate}` and `{slot}` (`new_name` also `{statement}` and `{kind}`), `none` and `slot.instructions` only `{slot}`,
`asks_for.record` `{slot}` and `{kind}`, `asks_for.choices` `{slot}`. Any other `{word}` in a template refuses the
catalogue, and so does a key the kernel does not read.

An action may declare `x-judge`, an object of the same shape. Each of `stated`, `slot` and `new_name` it holds replaces
the catalogue's **whole** (an action's own `slot` without `asks_for` has none); what it leaves out comes from `judge`.

How the answers combine, per record or choices slot (an answer is *accepted* when it is at least 0.75 and leads the next
by at least 0.20):

1. the `slot` choice accepts a known candidate: that record or value;
2. the choice accepts "none of them", or was not asked (no known candidate): the new name whose `noul` is accepted;
   failing that, "none of them" when every new name was asked about and each got at most 0.25, else undecided;
3. the choice accepts nothing: undecided.

So a known record the messages name is never passed over for a new name, and a new name is taken only on a clear yes to
the action's own sentence with that name in it. A new name still waits for a person (`new_name`).

**A catalogue whose actions lack their questions.** `PUT /catalogue` and `mk catalogue install` refuse (400) a file in
which an action needs a question that neither `judge` nor its `x-judge` declares, naming the tool and the parts. A
malformed `judge` or `x-judge` refuses the catalogue wherever it is read. A catalogue **stored before 2.4.0** has no
`judge`; it still loads, its tools plan as before, and its actions are not judged until the catalogue is put again with
its questions: `POST /changes` answers `refused` with the reason `no_questions` (after the `edited_after` marks and
`unknown_action`, before any slot check), and `examine` returns a message that names such an action in `unexamined`
(its marks written, no reading, no paid call). Reading, resolving and revoking are unchanged.

No action may declare a slot named `speaker`, in any case (`Speaker` too): the word is reserved for the change's own
binding of who said the message (`x-effect` may stand on it). Such a catalogue is refused (400, "tool '<name>':
'<slot>' is reserved and cannot be a slot"). The check runs on actions only: an ordinary tool (no `x-effect`) may keep a
parameter named `speaker`, as in 2.2.

An action that leaves the catalogue is not deleted: its `Action` node is marked `retired`, and the changes that name it
keep the `effect` they were made with, so they still fold into the picture.

**`PUT /v1/bonfires/{id}/catalogue` on a bonfire that uses actions.** The file is validated first (400, the previous
catalogue stays). Then the bonfire is marked as reloading, the PUT waits for plans in flight (at most
`MK_SERVE_TEACH_WAIT_MS`, then 503 and nothing changed), writes the catalogue to the bonfire's `BonfireMeta`, **then**
writes one `Action` node per action (marking the others `retired`), and reloads the bonfire's runtime: its engine stops,
its plans and its turn window are lost. A failure of either write is a 503 whose reason says the catalogue is written first
and its actions second, so a half install is repaired by sending the same PUT again. The `Action` nodes are written
whether or not `MK_SERVE_CHANGES` is set; `mk catalogue install` writes the catalogue only, not the `Action` nodes (a `PUT`
of the same file writes them). Messages read while the bonfire reloads come back `unexamined` and are tried again, and so
does the rest of an `examine` request that a reload began or ended during (its actions are the old catalogue's, and no
runtime is made from them).

### The routes

All routes are under `/v1/bonfires/{id}`. They are served only when `MK_SERVE_CHANGES` is true (`1`, `true`, `yes` or
`on`, any case; unset or anything else is off, the default). With it off every one of them answers `404` with the serve
refusal body `{"engine": "kernel", "degraded": true, "reason": "changes are off for this deployment"}`, before the
bonfire is looked up and with nothing built. With it on, an unknown bonfire is `404` (`unknown bonfire '<id>'`) and a
bonfire that does not load is `503`, as on the other runtime routes.

Every answer object carries all its keys, nulls included. Every refusal (`404`, `409`, `422`, `503`) is the serve
refusal body above, with the code or text in `reason`. A body is read strictly: an unknown field, a wrong type, a
string that is not valid UTF-8 or a value past a cap is a `422` naming the problem. Any failure the routes do not
expect (the graph is down, the service does not build) is a `503` whose reason is `changes: <exception type>`, never a
traceback.

Shapes (every `at` is ISO 8601; `Change` and `Picture` are as the reading above describes them):

```
Source  {"message_id", "chat_id", "speaker_id", "speaker_name", "text", "at"}    all six required
Person  {"id", "name"}
Record  {"id", "kind", "name", "aliases": [str], "chat_user_ids": [str]}
SlotIn  {"record": "<id>"} | {"new": "<name>"} | {"value": "<text>"}            exactly one key
Change  {"id", "action", "status", "origin": [...], "needs": [{"kind", "slot"}], "bindings": [...], "sources": [Source],
         "sentence", "matched", "reason", "receipt", "asked_by", "resolved_by", "revoked_by",
         "said_at", "created_at", "resolved_at", "revoked_at", "edited_after"}
Binding {"slot", "fill": "record"|"choices"|"date"|"text", "value", "record_id", "new", "date",
         "candidates": [{"record_id", "name", "new"}]}
Picture {"records": [{"record", "fields": {name: {value, change_id, said_at}},
                      "lists": {name: [{item: {slot: text}, change_id, said_at}]},
                      "links": [{rel, to: Record, change_id, said_at}]}]}
```

A change's `receipt` is the judge's answer as kept, `{question_sha256, model, probabilities, cost_usd, ms}`, or null when
no answer was kept (the call failed). `probabilities` holds, per question asked, the usable numbers: `stated` and
`slot:<slot>` by option key (`c<i>` is the `<i>`-th of the candidates the question was asked with, counted from 0,
and `none`), and `new:<slot>:<i>` as `{"yes": p}` for the new name at that place. Those are the slot's `candidates` on
the change, except on a recorded change rewritten after an edit, which keeps its first candidates beside the new
receipt. `cost_usd` is the cost the provider reported when that is a finite number of at
least zero, and null otherwise.

| route | body | 200 answer |
|---|---|---|
| `POST /changes/examine` | `{"messages": [Source], "dry_run"?: bool}` | `{"changes": [Change], "unexamined": [message_id]}` |
| `POST /changes` | `{"action", "slots": {slot: SlotIn}, "sources": [Source], "asked_by"?: Person or null, "organiser": bool}` | `{"outcome": "recorded"\|"waiting"\|"refused", "change": Change or null, "reason": str or null}` |
| `POST /changes/{change}/resolve` | `{"decision": "record"\|"dismiss", "by": Person, "slots"?: {slot: SlotIn}}` | `{"change": Change}` |
| `POST /changes/{change}/revoke` | `{"by": Person}` | `{"change": Change}` |
| `GET /changes?status=&origin=&since=` | | `{"changes": [Change]}`, newest `created_at` first |
| `GET /records` | | `{"records": [Record]}` |
| `PUT /records` | `{"records": [Record]}`, only `kind` and `name` required | `{"records": [Record]}` with ids filled |
| `GET /picture` | | `Picture` |
| `POST /reply` | `{"text"}` | `{"reply": "yes"\|"no"\|null}` |

Statuses and reasons, route by route:

- `examine`: `200`; `422` a bad body. A message the kernel could not examine is in `unexamined`, not an error.
- `POST /changes`: `200` for a well-formed body (the `404` and `503` above aside), **a refusal included** (`outcome: "refused"`, `change: null`,
  `reason` one code of the closed list below); `422` a bad body.
- `resolve`: `200`; `404` `unknown change '<id>'`; `409` `not_waiting` (the change is not waiting) or `still_needs:<slot>`
  (recording needs an answer for that slot and `slots` has none); `422` an answer for a slot the action does not have
  (`unknown_slot:<slot>`) or an answer that is no good (`unknown_record:<slot>`, `not_a_choice:<slot>`,
  `not_in_messages:<slot>`), with nothing written; `422` also a bad body.
- `revoke`: `200`; `404`; `409` `not_recorded`; `422` a bad body.
- `GET /changes`: `200`; `422` for a `status` outside the five, an `origin` outside `overheard` and `requested`, or a
  `since` that is not ISO 8601. `since` keeps the changes created at or after that moment, whatever offset it is written
  in (one with no offset is UTC); one whose UTC time is past the calendar's end keeps no change, and one before its start
  keeps every change.
- `PUT /records`: a record with the same `kind` and the same name (case and spacing aside) as a stored one updates it,
  keeps its id and has its aliases and chat user ids **replaced** by the ones sent; any other is new. `422` a bad body.
- `GET /records`, `GET /picture`, `POST /reply`: `200` (`reply` is null when the text is not a bare yes or no, and also
  when the reader fails or a catalogue reload began or ended after the request read the bonfire's meta); `422` a bad
  `reply` body.

The closed list of reason codes, written `code` or `code:<slot>`:

- a proposal's `reason` when `outcome` is `refused`: `unknown_action`, `no_sources`, `unknown_slot:<slot>`,
  `missing_slot:<slot>`, `unknown_record:<slot>`, `not_a_choice:<slot>`, `not_in_messages:<slot>`, `no_questions`
  (the bonfire's catalogue declares no questions for the action), and the judge's: a key of the catalogue's `stated`
  options other than `stated` (the demo catalogue's are `negated`, `conditional`, `asked`, `hypothetical`,
  `not_about_this`). The kernel's own codes are closed; the judge's are the catalogue's and can never be one of them;
- an `ignored` change's `reason`: one of the judge's;
- a `409`'s `reason`: `not_waiting`, `not_recorded`, `still_needs:<slot>`;
- a resolve `422`'s `reason`: `unknown_slot:<slot>`, `unknown_record:<slot>`, `not_a_choice:<slot>`,
  `not_in_messages:<slot>` (`<slot>` may be `speaker`).

**Caps** (a larger body is a `422`): a message's `text`, a `reply` text and a slot value, 20,000 characters; 500 messages
in one examine; 100 sources and 64 slots in one proposal or answer; 1,000 records in one `PUT /records`; 64 aliases and 64
chat user ids in one record; every id, `at`, name, kind, action and slot name, 256 characters. `speaker_id` and
`speaker_name` may be empty strings; `message_id`, `chat_id` and every other id may not. `PUT /catalogue` keeps its own
cap (1,000,000 bytes).

### Paid calls

**Two of these routes make a paid call: `POST /changes/examine` and `POST /changes`.** Both ask the decision model
(jev, `typesafe/jev-1.13`, through OpenRouter) one question document per judged message or proposal (its `stated`
question, a choice per slot with a known candidate and a `noul` per new name asked about, in one call). An action whose
catalogue declares no questions is never judged. The call uses the OpenRouter
key `mk serve` resolves from its own environment (`OPENROUTER_API_KEY`, the one its other paid calls use) and times out
after 10 seconds. With no key the call fails like any other failure of it.

- `examine` judges once for each action the reader finds in a message, unless the message already has its change for
  that action and its text has not changed (or a person has acted on that change). A reading that a live change then covers is still paid for, and not written. A message that names no action costs nothing. A judge failure leaves that message
  `unexamined` and writes no reading of it.
- `POST /changes` judges once, unless a recorded change already says the same over the texts sent (returned as it is)
  or a waiting one that a person asked for, over the texts sent, answers a caller who is not an organiser. A change that
  holds another text for a message the proposal sends is never returned without a judge call. A judge failure does not
  refuse the proposal: the change waits with a `second_look` need.
- `resolve`, `revoke`, `GET /changes`, `GET`/`PUT /records`, `GET /picture` and `POST /reply` never call the judge.
  Reading a message (examine, reply) uses the bonfire's runtime engine, which makes no paid call.

### Examining

`examine` takes messages as they were said and finds the actions they state. It never records anything: recording is
a person's decision.

1. **One message at a time.** Each message is read by the bonfire's runtime grammar (the same reader as `/plan`, on the
   chat `changes:<chat_id>`, so an examined message never enters a real chat's turn window), then candidates are drawn from the whole text,
   the judge is asked once per action found, and the result is stored as a `waiting` change (with its needs) or an
   `ignored` one. The reader's own words for a slot are dirty ("Zeta Labs will"), so the candidates come from the text:
   known records of the slot's kind named on whole words (the longest match wins, an alias counts), choices values on whole
   words, and each proper-noun phrase that the parser takes for a participant and that is on no record: a *new name*.
   A word written with an `@` (a chat handle, an e-mail address) is never one, nor part of one. A word that is not a name
   can be offered as one; the judge chooses among the known candidates, is asked about each new name on its own
   ([The judge's questions](#the-judges-questions)), and a person confirms a new name.
   A message that has nothing for any slot of the action (no candidate, and none of the reader's own words, as when only
   a frame part applied: "please record that") is no reading of it: the judge is not asked and nothing is stored or returned.
   The judge's choice is accepted only when its top answer is at least 0.75 and leads the next by at least 0.20, and a
   new name by the same rule over the new names' answers; otherwise the slot stays undecided (`choose`), or for the main
   question the change gets `second_look`.
2. **The probe read.** The reading is a probe: the plan is not kept (no `resume`, no place in the plan table or the turn
   window) and records no standing on the constructions it applied.
3. **`matched`** is the construction id of the first frame that named the action: `card.<action>.<n>` when one of the
   action's wordings (a card) read the sentence, `frame.<action>.<word>` when only a frame part did. The id holds the
   action's name in lower case; the change's `action` is the name as the catalogue writes it, and a name with a capital,
   a `-`, a `.` or a `_` is found as any other.
4. **`unexamined` means the message was not looked at, now.** It comes back that way when the bonfire is teaching or reloading
   its catalogue (or began or ended a reload after the request's meta was read), every engine is busy, the runtime does
   not start or raises, the engine faults (the grammar does not load, the engine crashes or times out), the judge call
   fails, or the store fails. Send it again. A reading that names nothing is
   different: the message was read and no action is in it, so it is not listed anywhere; this includes a text the engine refuses or
   runs away on.
5. **Two skip rules, per request.** After a message that could not be read because the bonfire teaches or reloads or the engines
   are busy, or once a catalogue reload has begun or ended since the request read the bonfire's meta, the rest of that
   request come back `unexamined` without a try. After two engine faults in a row the rest do too; one
   fault does not skip the rest, and a good read resets the count.
6. **Nothing new is listed twice.** A message whose own overheard change was asked for, recorded, dismissed or revoked is
   returned as it is, not judged again. A waiting reading that a live change over the same message already says (the
   same action, the same record and choices values) is still judged first (a paid call) and then not written or listed.
7. **`dry_run: true`** writes nothing, marks included, and returns the changes as they would be written.
8. **`edited_after`.** When a stored change cites a message and that message now arrives with another text, in an
   `examine` or in a proposal (before any of the proposal's checks), the change is marked `edited_after: true`, whatever
   its origin and status. The marks are written before the judge is asked, so a judge failure or a refusal does not lose
   them. The
   mark is cleared only by a rewrite from the new text: examining rewrites an overheard change from it, and a proposal
   that the judge confirms over the texts it sent rewrites the change it is recognised as (see
   [Proposing](#proposing-a-change)), provided it sent every message that change rests on. A take-over over the texts
   the change already holds keeps the mark. A marked recorded change stays in the picture; a person decides.

### Proposing a change

`POST /changes` is how an agent that a person addressed asks for a change. The kernel does not trust the agent: each slot
is checked against the action and the messages before the judge is asked.

- A slot answer is `{"record": id}` (a record of the slot's kind), `{"new": name}`, or `{"value": text}` (one of the
  `choices`, or text or date words). A text, a date and a new name must appear in a source's text **on whole words**:
  neither end may fall inside a word; the value kept is the source's own letters and case. A new name that is already a record's
  name or alias binds that record. A choices value must be one of the listed ones.
- **Recognised by what it says, not by an id.** The kernel looks for a live change (`waiting` or `recorded`) of the
  same action that shares a source message and holds the same values (the speaker too, when the proposal can tell it); a
  recorded one comes first, then one holding the texts sent, then the oldest. A recorded one is returned as it is, as
  `recorded`, with nothing written. A waiting one that a person asked for is returned as it is to a caller who is not an
  organiser. Any other waiting one, and a waiting overheard one whose decided slots agree, is **taken over**: the proposal
  is judged over the texts it sent and the result is written under that change's id, which keeps its first asker and its
  creation time and adds the `requested` origin. A dismissed, ignored or revoked change is never replaced: the proposal
  becomes a new change. An id is a handle only.
- **Over an edited message.** A change that holds another text for a message the proposal sends is never returned as it
  is: it is marked `edited_after` first, and the proposal is judged over the texts sent. A recorded one that the judge
  confirms (it says the messages state it and agrees with every proposed record and choice) is rewritten from those texts
  and stays recorded under its id, with its values, its asker, who recorded it and its times; its receipt is the new
  one. A recorded one the judge does not confirm stays as it was, marked; nothing revokes it. The proposal is then refused
  when the judge reads the messages as not stating it, and otherwise waits, taking over a waiting change that says the
  same or as a new change. A waiting one over another text is taken over as above.
- **Nothing becomes recorded through `POST /changes` without a judge call in that call.** A proposal is recorded at once
  only when the judge says the messages state it, agrees with every proposed record, the caller is an organiser with an
  `asked_by`, no slot is a new name, the action's `x-consent` is `speaker_turn` and, when the effect stands on `speaker`, the speaker is known. Anything else waits
  (`needs` says why, and always ends with `yes`), or is refused when the judge reads the messages as not stating it.
- **The `speaker` binding.** When an action's effect stands on `speaker`, the change has a binding of its own named
  `speaker`, bound to a person record when every source has one speaker and a person record lists that chat user id; else
  the change needs `speaker`. A later confirming message by someone else never changes who said it.
- `resolve` with `"decision": "record"` needs every `needs` answered by `slots` (`second_look` and `yes` are answered by the
  call); it creates the new records, adds an alias when a name was mapped to a known record, lists the speaker's chat
  user id on a person, and records. A `{"value": text}` for a text or a date slot is a correction, with or without a
  need on that slot: it replaces the value, checked as an answer to a `value` need is (a person's words: trimmed, they
  need not appear in the messages; a blank one is no answer and the value stays). A `record` or `new` answer for a record
  slot that has no need, and a `value` for a choices slot that has none, are not read: changing what the judge chose is
  not what `resolve` is for. A slot the action does not have is refused (`unknown_slot:<slot>`; a need on such a
  slot, as on any slot of an action no longer in the catalogue, stays `still_needs:<slot>`), and so is an answer of the
  wrong form, need or not (a `value` for a record slot, a `record` for a text, date or choices slot:
  `unknown_record:<slot>`; a `new` for a text or date slot: `not_in_messages:<slot>`; a `new` for a choices slot:
  `not_a_choice:<slot>`). `speaker` is a record slot of an action whose effect stands on the speaker and a slot the
  action does not have otherwise. Nothing is written unless every answer is good. `"dismiss"` reads no answers. Both
  need the change to be `waiting`.

### The picture

`GET /picture` folds the `recorded` changes over the records, in the order they were said (`said_at`, then `resolved_at`,
then id), so logging an old remark late never overrides a newer one. A `set` keeps the last value, an `add` appends, a `link`
appears once per relation and target. A change reads its effect from the one it was recorded with. A change whose subject
record is gone, or that has no effect, is skipped.

### The write path

These are the guarantees and the limits, as built.

- **Where it is written.** The changes feature writes through `ChangeStore`, the serving process's second write path
  (the `NarrowWriter` is the first). It writes three node kinds, each carrying the bonfire's `group_id`: `Action` (one per
  action, with its `effect` and `retired`), `Record` and `Change` (plain properties for what a query filters on, the rest
  as JSON). Their edges: `OF` (change to action), `BINDS {slot}` (change to the record that filled a slot) and `CITES` (change
  to the `Episodic` node of a message it rests on). None of the three carries `Entity` or `Episodic`, and no edge carries a
  `group_id`.
- **`CITES` is best effort.** A message becomes an `Episodic` node minutes after it is said, so the node usually does not
  exist when the change is stored. The store links only the messages already in the graph, and never creates one. A change's
  `message_ids` and `message_keys` properties are the authority for joining a change to its messages; do not rely on
  the edge. `OF` is guaranteed (the store makes the `Action` node if it is missing) and so is `BINDS` (a binding to a record
  the group does not hold writes nothing and raises).
- **One lock per bonfire, held for a whole operation.** Propose, resolve, revoke, seed and the examining of one
  message each hold the bonfire's lock from their first read to their last write, **the judge call included**, so
  a slow judge delays every other write to that bonfire. The lock is an in-process lock: it serialises writes **within one
  `mk serve` process only. Two serve processes writing one bonfire are not serialised.** The store has no conditional write.
  Reads (`GET /changes`, `/records`, `/picture`, `/reply`) do not take it.
- **Writes survive a cancelled request.** Examine, propose, resolve, revoke and `PUT /records` each run as a task of their
  own: a caller that hangs up cancels the request and not the write, so the lock is never released while a write is still
  running. A failure of such a write after the caller left is logged once, with the exception's type only.
- **Not one transaction.** A change is replaced in one transaction (delete, put, its edges). A resolve that records writes
  the new records, then each alias, then the change, as separate transactions; examining and proposing write their
  `edited_after` marks first, before the judge is asked, and examining writes its readings after all judging. A crash between them leaves the earlier writes in place.
- **Constraints are not made by serve.** The uniqueness constraints on `Change`, `Record` and `Action` (per `group_id`)
  are ensured when a bonfire is sealed (`seal_seed`) and by an append's `write` stage; `mk serve` issues no DDL, so a bonfire
  sealed before 2.3 lacks them until an append runs.
- **A bonfire rebuild deletes its actions, records and changes.** `mk bonfire empty GROUP --rebuild` deletes **every node
  that carries the group's `group_id`**, in batches (`graph_seed.empty_group`): the `Action`, `Record` and `Change` nodes
  with the rest, the `BonfireMeta` too (and with it the installed catalogue) and the taught phrases. The changes are not
  rebuilt from messages; seed the records and install the catalogue again after a rebuild.
- **The store's Cypher has not been run against a database here.** The statements have not been executed in this tree's
  test runs unless `MK_TEST_NEO4J_URI` is set: the `needs_neo4j` tests (`tests/unit/changes/test_store_neo4j.py`) skip
  without it, and they were skipped when 2.3.0 was prepared. The in-memory twin (`tests/unit/changes/memory_store.py`)
  mirrors the store's semantics in Python and runs no Cypher. Run that suite against a database before relying on the store.

### Logs

The routes log ids, counts and type names: one line per operation (`changes.examine`: the bonfire id and the counts of
messages, changes and unexamined; `changes.propose`: the outcome and the change id, or the reason code without its
slot, `unknown_slot` and not `unknown_slot:<slot>`, since a slot name is the agent's text (the answer keeps the whole
reason);
`changes.resolve` and `changes.revoke`: the change id and the new status; `changes.seed`: the count), and on a failure the
exception's **type name**. A message's text, a sentence, a speaker's or a record's name, an answer of the judge and an
exception's text are never logged; nor is a key. (The runtime's own lines about a runtime that does not start carry its
reason with secrets redacted, as for `/plan`.)

### The held-out numbers

How well the demo catalogue's wordings find rewordings and keep out sentences that must not be recorded is measured
with `tests/fixtures/changes/held-out.json` (16 rewordings and 9 sentences that must not be recorded, invented data).
**Measured once, on 2026-12-05, against 2.3.0 on a deployed kernel** (one run, the demo catalogue, the batch's roster
seeded, `dry_run`; 25 messages, none left `unexamined`):

- Of the 16 rewordings, 3 were found by a card, 2 by a frame part and 11 were not found. All 5 found were called stated
  by the judge, each with every expected record and choice slot as expected.
- Of the 9 sentences that must not be recorded, 4 ended `ignored`, 4 were not found, and 1 (a doubt: "... is not sure
  ... will sponsor ...") ended `waiting` with a `second_look` need, so a person looks before anything is recorded. None
  ended `waiting` without that need.
- 6 changes offered a weekday ("Monday", "Friday") as a new-name candidate; none bound one as a new name.

These numbers are 2.3.0's. Since 2.4.0 the judge's words come from the catalogue: the demo catalogue's `stated` and
`slot` words are the ones 2.3 held, and a message whose candidates are all known records gets the same question document
byte for byte (pinned by a test), so they carry over for such messages. A new name is now asked about on its own. The
question documents 2.4.0 builds for nine invented messages were sent to the deployed model on 2026-12-06 (one run): a
new sponsor the message states got 0.94 to 0.97 (four of four); a new name in a negated, asked or conditional message,
or one the message gives another role, 0.02 to 0.26 (five of five); and a known record named beside an unknown word
kept the known record. A second run of five more: with two new names in one message the stated sponsor got 0.97 and the
other 0.03; a new part beside a known sponsor got 0.97; a name in a message that is no sponsorship 0.31 and 0.28; and a
new sponsor whose part is on no record (so its sentence has a gap) only 0.64, which waits for a person's choice.
**This batch has not been run again on 2.4.0.** In an earlier trial of the same statement by
hand, a weekday offered as a new part ("Zeta Labs sponsors Monday") scored 0.76 and 0.84: the fault is the candidate,
and a person still confirms every new name.

So what the grammar finds, the judge decides well, and it finds about a third of the rewordings: a wording far from the
catalogue's is not overheard. A request an agent proposes does not go through the finder. The
runner is a standalone script kept by the team outside this repository (the public repo does not hold it; it posts the batch to `examine` with `dry_run: true` and prints the counts), run against a serve with
`MK_SERVE_CHANGES=true`, the demo catalogue installed and the roster of the batch file seeded:

```
python 17-held-out-run.py BASE_URL BONFIRE_ID tests/fixtures/changes/held-out.json --seed-roster
```

It sends every message to `examine` with `dry_run: true` and prints how many rewordings were found by a card, by a frame
part and not found, how many the judge called stated, which must-not sentences ended anything but `ignored` (a `waiting`
without `second_look` is a defect), how many came back `unexamined` and how many new-name candidates were
words that are not names.
