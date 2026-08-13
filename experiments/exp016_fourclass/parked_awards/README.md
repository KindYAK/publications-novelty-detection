# Parked: external validation against best-paper awards

Status: **parked on 2026-08-13, not folded into the manuscript.** Nothing here was ever written into
`paper/manuscript.md`; these are standalone artifacts. Restore by moving the five files back into
`paper/` and re-running `awards_fetch.py` then `awards_eval.py`.

## What it is

An attempt at the one thing the paper says it lacks: a reference standard that is human,
contemporaneous and independent of the authors. Best-paper awards 2016-2024 from AAAI, ACL, CVPR,
ICCV, ICML, IJCAI, KDD, NeurIPS, SIGIR and WWW (169 awards, 98 matched to the arXiv corpus, 77 usable
at year <= 2023). Controls are non-award papers from the same field and year, matched on citation
percentile, five per winner.

## What it found

The matching is clean: median citation percentile 0.941 in both arms, citation AUC 0.508. Against
that contrast the originator axis scores **0.397** (95% CI 0.331-0.462), significantly below chance;
median originator percentile 0.529 for winners against 0.731 for their matched controls. Every other
score sits at chance.

The controls that outrank award winners are TransUNet, BEVFormer, PINNsFormer, InternVL,
"Transformers in Vision: A Survey" and Tune-A-Video, which is the popular-derivative class the axis
is supposed to screen out. The reading that fits is that after-density tracks proximity to the centre
of gravity of the field's later vocabulary rather than priority: founders of a dominant paradigm
score high because their vocabulary became standard, and so does anything later written in it, while
strong work off the main line (IJCAI voting theory 0.295, ACL presupposition 0.394) scores low
whatever its quality.

## Why it is parked rather than discarded

It is a single external check, on a construct (best paper at a conference) that is related to but not
the same as opening a direction, and the decision on how to frame it has not been taken. It is not
discarded, and it bears directly on the paper's central claim, so it has to be settled before the
manuscript is submitted anywhere.
