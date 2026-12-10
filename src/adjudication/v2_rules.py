"""Which v2 rule changes are active (plan of 2026-10-22, Part 2).

v1 is frozen and is the primary result; v2 rules are motivated by the v1 error analysis and are
validated on development data and Phase D outputs, then on fresh expert items. Each rule has a
name so its effect can be measured alone, and `use_v2_rules(set())` -- runner `--v2 none` --
reproduces v1 exactly.

  enzyme_gate         gate: an unlinked endpoint that names an enzyme/transporter is retrieved
                      by its target, not refused (gate.py)
  family_adjectives   "hepatic CYP450 enzymes", "major CYP enzymes" resolve to the CYP family
                      (normalisation.py)
  effect_verbs        specific effect verbs (reduces, potentiates, prolongs, elevates, lowers,
                      raises, exacerbates, depresses) frame an effect claim (claim_frame.py)
  metabolism_phrases  "undergoes hepatic metabolism via", "is hydrolyzed by" are metabolism
                      (claim_frame.py)
  negated_no_credit   a negated claim never earns SUPPORTED / PARTIALLY_SUPPORTED from slot
                      entailment (verdict.combine) -- a v1 defect: 17 as-run partials
  contradiction_citation_flag  a shipped negative whose contradicting sentence does not cover
                      every material slot is flagged (verdict.combine); verdict unchanged
  name_only_partials  a PARTIALLY_SUPPORTED claim the overstatement check reads as adding a
                      DETAIL, whose confirmed slots are only its subject/object, becomes
                      INSUFFICIENT_EVIDENCE (overstatement.demote)
  wider_topk          drug-profile and drug+enzyme evidence read to 12 sentences, not 8
                      (retrieval.py)
  role_copula         "X and Y are potent inhibitors of ..." names X as an inhibitor
                      (verdict._roles_in; affects the contradiction guard too)
  vague_cap           a vague verb (affect / influence / alter / modulate / impact) with no
                      action and no direction caps a claim at PARTIALLY_SUPPORTED (verdict.combine)
"""

from __future__ import annotations

ALL_V2_RULES = frozenset({"enzyme_gate", "family_adjectives", "effect_verbs", "metabolism_phrases",
                          "negated_no_credit", "contradiction_citation_flag", "name_only_partials",
                          "wider_topk", "role_copula", "vague_cap"})
ACTIVE: set[str] = set(ALL_V2_RULES)


def use_v2_rules(names) -> None:
    unknown = set(names) - ALL_V2_RULES
    if unknown:
        raise ValueError(f"unknown v2 rules: {sorted(unknown)}")
    ACTIVE.clear()
    ACTIVE.update(names)


def on(name: str) -> bool:
    return name in ACTIVE
