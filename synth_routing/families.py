"""Context-family identity for routing records.

A context family is the prompt template a context was instantiated from: two
contexts that differ only in their slot values (noun, adjective, digit) belong
to the same family. Splitting by family keeps a repeated prompt template from
straddling train and test, which the reference input-hash split allowed.

The ten templates below are the reference generator's context templates from
rmems/synthetic-factory at commit
94f7a20a1a437fe615a89a53b3aed39b3e8902cc (pipelines/moe_featurizer.py).
They are pinned here so a reference context can be mapped back to the template
that produced it. A record may also declare scenario.context_family directly;
that declaration wins over template matching.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .errors import EvaluationError

REFERENCE_COMMIT = "94f7a20a1a437fe615a89a53b3aed39b3e8902cc"

CONTEXT_TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        "prose",
        "The relay held its gate closed while the {noun} settled, and the "
        "operator logged a {adj} disposition before the next window.",
    ),
    (
        "prose",
        "Reviewers disagreed about whether the {noun} counted as evidence; "
        "the {adj} reading eventually won the argument.",
    ),
    (
        "code_python",
        "def {noun}_gate(events, threshold):\n"
        "    kept = [e for e in events if e.amplitude > threshold]\n"
        "    return sorted(kept, key=lambda e: e.t_rel_ms)",
    ),
    (
        "code_rust",
        "fn {noun}_step(state: &mut Relay, dt: f32) -> Result<(), Fault> {{\n"
        "    state.decay(dt);\n"
        "    state.commit()\n"
        "}}",
    ),
    (
        "code_sql",
        "SELECT channel, avg(amplitude) AS mean_{noun}\n"
        "FROM spike_events WHERE t_rel_ms < 50 GROUP BY channel;",
    ),
    (
        "math",
        "Let x_i denote the {noun} allocation. Minimise sum_i w_i x_i^2 "
        "subject to sum_i x_i = D and 0 <= x_i <= c_i.",
    ),
    (
        "structured",
        '{{"channel": "c{digit}", "state": "{adj}", '
        '"t_rel_ms": {digit}.0, "kind": "{noun}"}}',
    ),
    (
        "dialogue",
        "A: the {noun} looks {adj} to me.\n"
        "B: it is within tolerance; keep the loop closed and re-check next tick.",
    ),
    (
        "config",
        '[relay.{noun}]\nmode = "{adj}"\nstale_threshold_ms = {digit}\n'
        "fallback = true",
    ),
    (
        "task",
        "Given a {adj} {noun} trace, decide whether to continue, degrade, "
        "fall back, or fail closed, and justify the choice.",
    ),
)

TEMPLATE_NOUNS = (
    "spike",
    "relay",
    "thermal",
    "router",
    "expert",
    "gate",
    "burst",
    "actuator",
    "channel",
    "window",
)
TEMPLATE_ADJECTIVES = (
    "stale",
    "saturated",
    "nominal",
    "jittered",
    "corrupt",
    "degraded",
    "quarantined",
    "bounded",
)

_NOUN_SLOT = "\x01"
_ADJ_SLOT = "\x02"
_DIGIT_SLOT = "\x03"
_SLOT_PATTERN = {
    _NOUN_SLOT: "(?:" + "|".join(re.escape(word) for word in TEMPLATE_NOUNS) + ")",
    _ADJ_SLOT: "(?:" + "|".join(re.escape(word) for word in TEMPLATE_ADJECTIVES) + ")",
    _DIGIT_SLOT: r"\d+",
}
_SLOT_SPLITTER = re.compile("([" + _NOUN_SLOT + _ADJ_SLOT + _DIGIT_SLOT + "])")


def _template_pattern(template: str) -> re.Pattern[str]:
    skeleton = template.format(noun=_NOUN_SLOT, adj=_ADJ_SLOT, digit=_DIGIT_SLOT)
    parts: list[str] = []
    for chunk in _SLOT_SPLITTER.split(skeleton):
        if chunk in _SLOT_PATTERN:
            parts.append(_SLOT_PATTERN[chunk])
        elif chunk:
            parts.append(re.escape(chunk))
    return re.compile(r"\A" + "".join(parts) + r"\Z")


@dataclass(frozen=True)
class ContextTemplate:
    index: int
    domain: str
    template: str
    pattern: re.Pattern[str]

    @property
    def family_id(self) -> str:
        return f"template-{self.index:02d}"


REFERENCE_TEMPLATES = tuple(
    ContextTemplate(index, domain, template, _template_pattern(template))
    for index, (domain, template) in enumerate(CONTEXT_TEMPLATES)
)


@dataclass(frozen=True)
class FamilyAssignment:
    family_id: str
    label: str
    template_index: int | None


def reference_template_matches(context: str) -> tuple[ContextTemplate, ...]:
    """Every reference template this context instantiates (normally exactly one)."""

    return tuple(
        template
        for template in REFERENCE_TEMPLATES
        if template.pattern.match(context)
    )


_SLOT_WORD_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(word)
        for word in sorted(
            set(TEMPLATE_NOUNS) | set(TEMPLATE_ADJECTIVES),
            key=len,
            reverse=True,
        )
    )
    + r")\b"
)


def normalized_context_skeleton(context: str) -> str:
    """Digits and known reference slot words masked, whitespace collapsed.

    Unknown contexts are grouped by this skeleton, so two variants of the same
    unknown template that only swap a reference noun or adjective (or a digit)
    still share one family id.
    """

    def mask(match: re.Match[str]) -> str:
        word = match.group(0)
        return "{noun}" if word in TEMPLATE_NOUNS else "{adj}"

    masked = _SLOT_WORD_PATTERN.sub(mask, context)
    masked = re.sub(r"\d+", "#", masked)
    return " ".join(masked.split())


def assign_family(context: str, *, declared: str | None = None) -> FamilyAssignment:
    """The family a context belongs to, frozen before any split is drawn.

    A reference-template context keeps its template family. A declaration that
    disagrees with that template identity is refused, so partially annotated
    data cannot split one repeated template across two families.
    """

    matches = reference_template_matches(context)
    if len(matches) > 1:
        raise EvaluationError(
            "context matches more than one reference template "
            f"({', '.join(match.family_id for match in matches)}); "
            "reference templates must be mutually exclusive"
        )
    declared_id = (
        declared.strip() if isinstance(declared, str) and declared.strip() else None
    )
    if len(matches) == 1:
        match = matches[0]
        if declared_id is not None and declared_id != match.family_id:
            raise EvaluationError(
                f"declared context family {declared_id!r} conflicts with reference "
                f"template {match.family_id!r}; repeated templates must keep one "
                "family identity across the corpus"
            )
        label = f"{match.domain} context template #{match.index:02d}"
        return FamilyAssignment(
            family_id=match.family_id,
            label=label,
            template_index=match.index,
        )
    if declared_id is not None:
        return FamilyAssignment(
            family_id=declared_id,
            label=declared_id,
            template_index=None,
        )
    skeleton = normalized_context_skeleton(context)
    digest = hashlib.sha256(skeleton.encode("utf-8")).hexdigest()[:12]
    family_id = f"derived-{digest}"
    return FamilyAssignment(family_id=family_id, label=family_id, template_index=None)
