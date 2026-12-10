"""Component 2, rebuilt: evidence-grounded claim adjudication.

Design: `docs/C2_REBUILD_IMPLEMENTATION_PLAN.md` (adopted 2026-08-21).

This package REPLACES `src/verification/faith_score.py` as the production faithfulness
measure. That module is deliberately left intact and untouched -- it is the frozen FAITH
baseline this rebuild is measured against (supersede-not-delete), and §9.4 of the plan
requires it to stay runnable.

**Why a rebuild rather than a repair, in one measured fact.** PrimeKG carries 2,672,628
drug-drug edges under a single relation label and four direction-agnostic drug-protein
labels, so it can establish that a relationship EXISTS and of what TYPE, but never the
ACTION (inhibits vs induces) or the EFFECT DIRECTION -- which is where essentially all of
a DDI explanation's mechanistic content lives. 100% of 6,338 linkable claims measured
not-polarity-checkable. No formula over that schema can adjudicate a DDI mechanism claim.

The replacement adjudicates typed claims slot-by-slot against retrieved TEXT (DDInter's
260,097 curated narratives), with PrimeKG demoted to entity normalisation and direct typed
facts, and returns an explicit verdict carrying a quotable rationale span.
"""
