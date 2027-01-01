"""Tests for context-family identity."""

from __future__ import annotations

import unittest

from synth_routing.families import (
    REFERENCE_TEMPLATES,
    TEMPLATE_ADJECTIVES,
    TEMPLATE_NOUNS,
    assign_family,
    reference_template_matches,
)


def render(template: str, noun: str = "spike", adj: str = "stale", digit: int = 3) -> str:
    return template.format(noun=noun, adj=adj, digit=digit)


class ReferenceTemplateTest(unittest.TestCase):
    def test_reference_templates_are_mutually_exclusive(self):
        for template in REFERENCE_TEMPLATES:
            for noun in TEMPLATE_NOUNS:
                for adj in TEMPLATE_ADJECTIVES:
                    context = render(template.template, noun, adj, 7)
                    matches = reference_template_matches(context)
                    self.assertEqual(
                        [match.index for match in matches],
                        [template.index],
                        msg=context,
                    )

    def test_variants_of_one_template_share_a_family(self):
        first = render(REFERENCE_TEMPLATES[0].template, "relay", "stale", 1)
        second = render(REFERENCE_TEMPLATES[0].template, "actuator", "bounded", 9)
        self.assertNotEqual(first, second)
        self.assertEqual(assign_family(first).family_id, "template-00")
        self.assertEqual(
            assign_family(first).family_id,
            assign_family(second).family_id,
        )

    def test_different_templates_have_different_families(self):
        families = {
            assign_family(render(template.template, digit=index)).family_id
            for index, template in enumerate(REFERENCE_TEMPLATES)
        }
        self.assertEqual(len(families), len(REFERENCE_TEMPLATES))

    def test_declared_family_wins(self):
        context = render(REFERENCE_TEMPLATES[0].template)
        assignment = assign_family(context, declared="mini-notes")
        self.assertEqual(assignment.family_id, "mini-notes")
        self.assertIsNone(assignment.template_index)

    def test_unknown_context_falls_back_to_derived_family(self):
        first = assign_family("Order 12 shipped late")
        second = assign_family("Order 99 shipped late")
        other = assign_family("Unrelated text")
        self.assertTrue(first.family_id.startswith("derived-"))
        self.assertEqual(first.family_id, second.family_id)
        self.assertNotEqual(first.family_id, other.family_id)
