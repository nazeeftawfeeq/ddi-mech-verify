"""Candidate rule changes for the next frozen version (2026-10-30). OFF by default.

Motivated by the error reading of development set B (decision log 2026-10-30): the frozen
pipeline's CONTRADICTED verdicts confused a drug's role on new drugs, and one partial credit came
from a class list. Each rule is switchable (`use_v3_rules`, runner `--v3`); with none active the
pipeline is exactly the frozen configuration. They are kept only if they help in the
leave-one-set-out check, and are then tested on fresh data.

  other_drug_disposition  "caution if X is used with medications that undergo metabolism by
                          CYP3A4" describes OTHER drugs' metabolism: the role words in that clause
                          are not about X (`verdict._roles_in`)
  role_needs_role         a quote contradicting a claimed enzyme/transporter ROLE must state some
                          role of the claim's drug; one stating none cannot refute it
                          (`verdict._contradiction_guard`)
  no_class_list_support   a `;`-separated class list ("Adrenergic Agonists ; ... Sympathomimetics")
                          cannot support an action or effect-direction slot
                          (`verdict.apply_citation_guards`)
"""

from __future__ import annotations

ALL_V3_RULES = frozenset({"other_drug_disposition", "role_needs_role", "no_class_list_support"})
ACTIVE: set[str] = set()


def use_v3_rules(names) -> None:
    unknown = set(names) - ALL_V3_RULES
    if unknown:
        raise ValueError(f"unknown v3 rules: {sorted(unknown)}")
    ACTIVE.clear()
    ACTIVE.update(names)


def on(name: str) -> bool:
    return name in ACTIVE
