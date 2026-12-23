"""Designer: how a new project looks and what it says on terminal-portfolio.

Runs inside the Writer stage, on drafts for a site whose schema has `look`
(version 3). The model picks a colour set by name, writes the two short texts
the page shows, and says what to draw: a quantity, a share, a comparison or a
process. It returns fact ids, never numbers or markup. Code turns those ids
into the drawing, checks every text against the verified facts, and sends the
problems back up to MAX_ATTEMPTS times. The site draws the result itself.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field

from portfolio_curator import rules
from portfolio_curator.llm import LLMOutputError
from portfolio_curator.models import Claim, FieldDraft, MetricClaim, RepoSnapshot
from portfolio_curator.nodes.common import log
from portfolio_curator.nodes.shorten import shorten
from portfolio_curator.runtime import Runtime
from portfolio_curator.schema import (
    FIGURE_COMPARE_MAX_ITEMS,
    FIGURE_LABEL_MAX_LENGTH,
    FIGURE_MAX_STEPS,
    FIGURE_MIN_STEPS,
    FIGURE_STEP_MAX_LENGTH,
    LOOK_MAX_LENGTHS,
    PALETTE_NAMES,
    PaletteName,
    js_length,
)
from portfolio_curator.untrusted import normalize_for_match, numbers_in

NODE = "writer"  # telemetry: the Designer is part of the Writer stage, not a seventh node
MAX_ATTEMPTS = 3
FULL_SHARE = 100.0
SMALLEST_CROWD = 100  # fewer dots than this is not a crowd: draw it only when nothing else holds

PALETTE_MOODS: dict[str, str] = {
    "lagoon": "light turquoise with red: water, coasts, travel",
    "lilac": "light violet with pink: culture, music, people",
    "lemon": "yellow with blue: play, learning, everyday tools",
    "cherry": "dark red with pink: history, politics, conflict",
    "sky": "light blue with dark red: air, transport, public services",
    "petrol": "dark blue-green with orange: machines, pipelines, engineering",
    "rose": "bright pink with blue: consumers, markets, media",
    "mint": "light green with red: health, food, nature",
    "cocoa": "dark brown with amber: buildings, homes, land",
    "apricot": "orange with purple: cities, sport, energy",
}

# Words that make a text sound like an advert. Renzo rejects them on sight.
_ADVERT = re.compile(
    r"\b(seamless(ly)?|leverag\w+|unlock\w*|empower\w*|revolution\w*|cutting[- ]edge|robust|"
    r"delv\w+|div(e|es|ing) (in|into|deep)|harness\w*|powerful|effortless(ly)?|game[- ]chang\w+|"
    r"journey|insights?|comprehensive|innovative|elevate\w*|discover how|"
    r"state[- ]of[- ]the[- ]art|not just|more than just|explore|find out|"
    r"(what )?the data (reveals|shows|says))\b",
    re.IGNORECASE,
)


class _Text(BaseModel):
    text: str
    cites: list[str] = Field(description="Ids of the facts this text relies on.")


class _Step(BaseModel):
    label: str = Field(
        description=f"Two to four words, at most {FIGURE_STEP_MAX_LENGTH} characters, "
        "using the words of the fact it cites, e.g. 'scrape the listings'."
    )
    cites: list[str] = Field(description="Ids of the claims that describe this step.")


class DesignerOutput(BaseModel):
    palette: PaletteName
    teaser: _Text = Field(
        description=f"One short sentence or question, at most {LOOK_MAX_LENGTHS['teaser']} "
        "characters."
    )
    hook: _Text = Field(
        description=f"One or two short sentences, at most {LOOK_MAX_LENGTHS['hook']} characters."
    )
    drawing: Literal["crowd", "share", "compare", "steps"]
    metric_id: str | None = Field(description="For crowd or share: the metric to draw.")
    compare_ids: list[str] = Field(
        description="For compare: 2 to 5 metrics that count the same kind of thing. Else empty."
    )
    steps: list[_Step] = Field(
        max_length=FIGURE_MAX_STEPS,
        description=f"Always fill this in: {FIGURE_MIN_STEPS} to {FIGURE_MAX_STEPS} steps, from "
        "the raw material to the finished thing.",
    )


# The tone to follow. A model may hand one back as its own, so code refuses them.
EXAMPLE_TEASERS = (
    "Does matcha follow the expats? I checked in eight cities.",
    "My inbox, sorted by a model running on my laptop.",
)
EXAMPLE_HOOK = (
    "Colombian laws change a few words at a time. This finds the words that changed and says "
    "in plain Spanish what they mean."
)

SYSTEM_PROMPT = f"""You design one project's page on a data scientist's portfolio.

The site: every project floods the whole screen with one flat colour. Its title is as large as
the screen allows. Above it there is one live drawing made from the project's own facts, and one
short line of text. Nothing else. The page is a mouth opener: it makes someone curious enough to
open the project, and the project tells the rest.

The drawing, pick the one that shows the project's result, or else its process:
- crowd: one large count, as a crowd of dots (74,848 matches). Use a count of real things.
- share: one percentage, as dots out of a hundred. Use an outcome a reader cares about.
- compare: 2 to 5 counts of the SAME kind of thing side by side. Never mix units.
- steps: a road from raw to finished, with {FIGURE_MIN_STEPS} to {FIGURE_MAX_STEPS} stops.
  Use it when no number is interesting by itself.

The texts:
- teaser: under the drawing, next to it. Best is the question the project answers, asked with the
  real things in it (places, people, objects), or what is odd about what it found.
  Only ask what the facts answer.
- hook: on the opening screen. What it is and what it found or does, for someone who knows nothing.
Write like a person telling a friend what they made. Plain words, concrete things, contractions
are fine. No adverts, no jargon, no "this project", no list of tools or libraries.
Always write in English, also when the facts are in Spanish. Say "I" where it is natural.
Use ONLY the facts provided: never add a number, date, name or outcome that isn't in one.

Give the hook its most surprising fact, with its number if it has one, not a description of the
topic. "What the data reveals" says nothing: say what it reveals.

The tone, from other projects (never reuse these):
- teaser: "{EXAMPLE_TEASERS[0]}"
- teaser: "{EXAMPLE_TEASERS[1]}"
- hook: "{EXAMPLE_HOOK}"

palette: the colour set whose mood fits the subject.
Length limits are hard and you cannot count exactly: aim for about 80% of each limit."""

# The site is in English, but some READMEs are in Spanish and the model follows them.
_SPANISH = re.compile(
    r"[¿¡]|\b(el|los|las|una|del|para|por|con|que|qué|cómo|datos|años|según)\b", re.IGNORECASE
)
_SPANISH_WORDS = 2
# "60% percentage of women" or "30,000 number of recipes": the drawing already shows the number.
_COUNTED = re.compile(
    r"^(the )?(total |overall )?(number|percentage|percent|share|proportion|count|amount) of ",
    re.IGNORECASE,
)

# Settings, averages and scores are numbers, but not a crowd of anything.
_NOT_A_COUNT = re.compile(
    r"\b(min|max|minimum|maximum|at least|at most|threshold|limit|average|mean|median|per|score|"
    r"rate|ratio|index|seconds?|minutes?|hours?|days?|years?|size|length|dimensions?|version)\b",
    re.IGNORECASE,
)

_QUANTITY = re.compile(
    r"^[~≈]?\s*(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*(%|k|m|bn)?\s*\+?$", re.IGNORECASE
)
_SCALE = {"": 1, "k": 1_000, "m": 1_000_000, "bn": 1_000_000_000}
_THOUSANDS_WITH_POINT = re.compile(r"^\d{1,3}(\.\d{3})+$")
_WORD = re.compile(r"[a-záéíóúüñç]{4,}")
_STEM_LENGTH = 5


def is_spanish(text: str) -> bool:
    return "¿" in text or "¡" in text or len(_SPANISH.findall(text)) >= _SPANISH_WORDS


def parse_quantity(shown: str) -> tuple[float, bool] | None:
    """(value, is a percentage) for a metric a drawing can measure, else None.

    "74.848" is left out: it may be 74,848 written the Spanish way or a decimal.
    """
    shown = shown.strip()
    match = _QUANTITY.match(shown)
    if not match or _THOUSANDS_WITH_POINT.match(shown):
        return None
    whole, decimals, unit = match.groups()
    unit = (unit or "").lower()
    value = float(whole.replace(",", "") + (decimals or ""))
    if value <= 0:
        return None
    if unit == "%":
        return (value, True) if value <= FULL_SHARE else None
    return value * _SCALE[unit], False


def _quantity(metric: MetricClaim) -> dict | None:
    parsed = parse_quantity(metric.value)
    label = _COUNTED.sub("", " ".join(metric.label.split()))
    if is_spanish(label):
        return None
    if parsed is None or not 1 <= js_length(label) <= FIGURE_LABEL_MAX_LENGTH:
        return None
    value = parsed[0]
    return {
        "label": label,
        "shown": metric.value.strip(),
        "value": int(value) if value.is_integer() else value,
    }


def _single(metric: MetricClaim | None) -> dict | None:
    """One metric as a crowd, or as a share when it is a percentage."""
    quantity = _quantity(metric) if metric else None
    if metric is None or quantity is None:
        return None
    is_share = parse_quantity(metric.value)[1]
    countable = float(quantity["value"]).is_integer() and not _NOT_A_COUNT.search(metric.label)
    if not is_share and not countable:
        return None
    return {"kind": "share" if is_share else "crowd", **quantity}


def _compare(metrics: list[MetricClaim]) -> dict | None:
    """Side by side only when code can see they count the same thing: a shared word and unit."""
    if not 2 <= len(metrics) <= FIGURE_COMPARE_MAX_ITEMS:
        return None
    items = [_quantity(metric) for metric in metrics]
    if any(item is None for item in items) or len({item["label"] for item in items}) < len(items):
        return None
    shares = {parse_quantity(metric.value)[1] for metric in metrics}
    # Words like "number of" say nothing about what is counted, so the cleaned labels are compared.
    common = set.intersection(*(set(_stems(item["label"])) for item in items))
    # A threshold next to a count, or a median next to a maximum, is not a comparison.
    measures = {
        frozenset(word.lower() for word in _NOT_A_COUNT.findall(metric.label)) for metric in metrics
    }
    same_kind = len(shares) == 1 and len(measures) == 1 and bool(common)
    return {"kind": "compare", "items": items} if same_kind else None


def _stems(text: str) -> list[str]:
    return [word[:_STEM_LENGTH] for word in _WORD.findall(normalize_for_match(text))]


def step_supported(step: _Step, claims: dict[str, Claim]) -> bool:
    """At least half of a step's words, and all its numbers, are in the README lines it cites."""
    quotes = " ".join(claims[i].quote for i in step.cites if i in claims)
    words = _stems(step.label)
    if not quotes or not words or any(i not in claims for i in step.cites):
        return False
    known = set(_stems(quotes))
    # "draw" matches "draws": one stem may be the start of the other.
    found = sum(any(k.startswith(word) or word.startswith(k) for k in known) for word in words)
    return found * 2 >= len(words) and numbers_in(step.label) <= numbers_in(quotes)


def _good_steps(output: DesignerOutput, claims: dict[str, Claim]) -> list[_Step]:
    good, seen = [], set()
    for step in output.steps:
        label = " ".join(step.label.split()).strip(" .")
        fits = 1 <= js_length(label) <= FIGURE_STEP_MAX_LENGTH and not is_spanish(label)
        if fits and label.lower() not in seen and step_supported(step, claims):
            seen.add(label.lower())
            good.append(_Step(label=label, cites=step.cites))
    return good


def build_figure(
    output: DesignerOutput,
    claims: list[Claim],
    metrics: list[MetricClaim],
    headline_id: str | None = None,
) -> tuple[dict | None, list[str], list[_Step]]:
    """(figure, metric ids it shows, steps it shows): the drawing asked for, or one that holds.

    A single number is the entry's headline when that can be drawn: the Writer chose it as the
    one that carries the project, and the page should not tell two stories.
    """
    by_id = {m.id: m for m in metrics}
    steps = _good_steps(output, {c.id: c for c in claims})
    compared = [by_id[i] for i in dict.fromkeys(output.compare_ids) if i in by_id]
    headline = by_id.get(headline_id or "")
    asked = headline if _single(headline) else by_id.get(output.metric_id or "")

    def as_steps() -> tuple[dict | None, list[str], list[_Step]]:
        if len(steps) < FIGURE_MIN_STEPS:
            return None, [], []
        return {"kind": "steps", "steps": [s.label for s in steps]}, [], steps

    def as_single(metric: MetricClaim | None) -> tuple[dict | None, list[str], list[_Step]]:
        return _single(metric), [metric.id] if metric else [], []

    options = {
        "compare": (_compare(compared), [m.id for m in compared], []),
        "crowd": as_single(asked),
        "share": as_single(asked),
        "steps": as_steps(),
    }
    fallbacks = [as_single(asked), as_steps(), *(as_single(m) for m in metrics)]
    holding = [o for o in (options[output.drawing], *fallbacks) if o[0] is not None]
    # The first that holds, unless it is a crowd too small to look like one and another isn't.
    return min(holding, key=lambda option: _is_sparse(option[0]), default=(None, [], []))


def _is_sparse(figure: dict) -> bool:
    return figure["kind"] == "crowd" and figure["value"] < SMALLEST_CROWD


def free_palettes(looks: list[dict]) -> list[str]:
    """The colour sets fewest projects wear, so no two look alike while there is a choice."""
    worn = Counter(look.get("palette") for look in looks)
    fewest = min(worn[name] for name in PALETTE_NAMES)
    return [name for name in PALETTE_NAMES if worn[name] == fewest]


def text_problems(
    name: str, item: _Text, quotes: dict[str, str], taken: list[str] | None = None
) -> list[str]:
    """What is wrong with a teaser or hook, in words the model can act on."""
    problems = []
    text = " ".join(item.text.split())
    length, cap = js_length(text), LOOK_MAX_LENGTHS[name]
    if not text:
        return [f"{name}: write it"]
    if length > cap:
        problems.append(f"{name}: {length} characters, cap {cap}; cut {length - cap + 10}")
    unknown = [i for i in item.cites if i not in quotes]
    if not item.cites or unknown:
        problems.append(f"{name}: cite only these fact ids: {sorted(quotes)}")
    extra = numbers_in(text) - set().union(*(numbers_in(q) for q in quotes.values()))
    if extra:
        problems.append(f"{name}: numbers {sorted(extra)} are not in any fact; remove them")
    advert = _ADVERT.search(text)
    if advert:
        problems.append(f"{name}: '{advert.group(0)}' sounds like an advert; say it plainly")
    others = {rules.heading_key(t) for t in (*EXAMPLE_TEASERS, EXAMPLE_HOOK, *(taken or []))}
    if rules.heading_key(text) in others:
        problems.append(f"{name}: that text belongs to another project; write this one's own")
    if is_spanish(text):
        problems.append(f"{name}: write it in English")
    if re.search(r"\bthis project\b", text, re.IGNORECASE):
        problems.append(f"{name}: don't say 'this project'; say what it is")
    return problems


def _whole_sentences(text: str, cap: int) -> str:
    """The first sentences that fit in `cap`, or the text as it is when not even one does."""
    kept = " ".join(text.split())
    while js_length(kept) > cap:
        shorter = re.match(r"(.*[.!?])\s+\S", kept)
        if shorter is None:
            return text
        kept = shorter.group(1)
    return kept


def _wishes(output: DesignerOutput, has_figure: bool) -> list[str]:
    """What would make a valid answer better. Worth another try, not worth losing the design."""
    wishes = []
    if output.teaser.text.strip().lower().startswith("why "):
        wishes.append("teaser: the facts don't say why; ask or say what was found instead")
    if not has_figure:
        wishes.append(
            f"steps: give {FIGURE_MIN_STEPS} to {FIGURE_MAX_STEPS} steps, each at most "
            f"{FIGURE_STEP_MAX_LENGTH} characters, in English, each citing one claim id and "
            "made of words copied from that claim's quote"
        )
    return wishes


def _user_prompt(
    entry: dict,
    claims: list[Claim],
    metrics: list[MetricClaim],
    free: list[str],
    worn: list[str],
    headline_id: str | None,
) -> str:
    payload = {
        "title": entry["title"],
        "summary": entry["summary"],
        "claims": [{"id": c.id, "text": c.text, "quote": c.quote} for c in claims],
        "metrics": [{"id": m.id, "label": m.label, "value": m.value} for m in metrics],
        "most_important_metric": headline_id,
        "palettes": {name: PALETTE_MOODS[name] for name in free},
        "teasers_already_used": worn,
    }
    return f"Project: {json.dumps(payload, ensure_ascii=False)}"


def design(
    repo: RepoSnapshot,
    entry: dict,
    claims: list[Claim],
    metrics: list[MetricClaim],
    looks: list[dict],
    runtime: Runtime,
    headline_id: str | None = None,
) -> tuple[dict, dict[str, FieldDraft], list[str]] | None:
    """(look, texts for the fact-checker, metric ids shown), or None when no attempt holds.

    `looks`: what the other projects wear, on the site and in this run.
    """
    free = free_palettes(looks)
    quotes = {c.id: c.quote for c in claims} | {m.id: f"{m.quote} {m.value}" for m in metrics}
    used = [look["teaser"] for look in looks if look.get("teaser")]
    prompt = _user_prompt(entry, claims, metrics, free, used, headline_id)
    problems: list[str] = []
    best: DesignerOutput | None = None  # the valid answer with the fewest wishes left
    best_rank = (False, 0)  # (has a drawing, minus the wishes left)
    for _attempt in range(MAX_ATTEMPTS):
        feedback = "\n\nFix these problems in your last answer:\n- " + "\n- ".join(problems)
        output = runtime.models.structured(
            node=NODE,
            model=runtime.config.models.designer,
            system=SYSTEM_PROMPT,
            user=prompt + (feedback if problems else ""),
            schema=DesignerOutput,
        )
        for name, item in (("teaser", output.teaser), ("hook", output.hook)):
            if js_length(" ".join(item.text.split())) > LOOK_MAX_LENGTHS[name]:
                item.text = shorten(
                    item.text, LOOK_MAX_LENGTHS[name], runtime.config.models.designer, runtime
                )
                item.text = _whole_sentences(item.text, LOOK_MAX_LENGTHS[name])
        problems = [
            *text_problems("teaser", output.teaser, quotes, used),
            *text_problems("hook", output.hook, quotes),
        ]
        if not problems:
            has_figure = build_figure(output, claims, metrics, headline_id)[0] is not None
            problems = _wishes(output, has_figure)
            rank = (has_figure, -len(problems))
            if best is None or rank > best_rank:
                best, best_rank = output, rank
            if not problems:
                break
        shown = {"teaser": output.teaser.text, "hook": output.hook.text}
        problems.append(f"Your last texts were {json.dumps(shown, ensure_ascii=False)}")
    if best is None:
        log.warning("designer: no look for %s: %s", repo.name, problems[:-1])
        return None
    output = best

    figure, metric_ids, steps = build_figure(output, claims, metrics, headline_id)
    look = {
        "palette": output.palette if output.palette in free else free[0],
        "teaser": " ".join(output.teaser.text.split()),
        "hook": " ".join(output.hook.text.split()),
    }
    if figure is not None:
        look["figure"] = figure
    fields = {
        "look.teaser": FieldDraft(text=look["teaser"], cites=output.teaser.cites),
        "look.hook": FieldDraft(text=look["hook"], cites=output.hook.cites),
    }
    for number, step in enumerate(steps, start=1):
        fields[f"look.step.{number}"] = FieldDraft(text=step.label, cites=step.cites)
    return look, fields, metric_ids


def try_design(*args, **kwargs) -> tuple[dict, dict[str, FieldDraft], list[str]] | None:
    """A project without a look still publishes, in plain colours: never lose it over this."""
    try:
        return design(*args, **kwargs)
    except LLMOutputError as error:
        log.warning("designer: %s", error)
        return None
