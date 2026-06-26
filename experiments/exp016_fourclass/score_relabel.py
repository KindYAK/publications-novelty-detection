#!/usr/bin/env python3
"""Score the blind доразметка: when the method flags a high-impact paper as originator (top-orig)
vs popular (bottom-orig), how often do blind field experts agree? (in-the-wild precision audit).
NOTE: pool was method-selected, so this is a PRECISION audit of the method's flags, not an AUC."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BL = json.load(open(HERE / "relabel_blind.json"))
payload, guess = BL["payload"], BL["guess"]

EXPERT = {
    "cs.CL": {"1":"neither","2":"popular","3":"popular","4":"popular","5":"neither","6":"neither","7":"neither","8":"neither","9":"neither","10":"neither","11":"neither","12":"popular","13":"neither","14":"earthquaker","15":"popular","16":"popular","17":"popular","18":"popular","19":"popular","20":"neither","21":"neither","22":"popular","23":"neither","24":"earthquaker"},
    "cs.CV": {"1":"popular","2":"neither","3":"neither","4":"popular","5":"popular","6":"popular","7":"earthquaker","8":"neither","9":"popular","10":"earthquaker","11":"earthquaker","12":"popular","13":"neither","14":"neither","15":"neither","16":"popular","17":"neither","18":"neither","19":"popular","20":"neither","21":"popular","22":"popular","23":"popular","24":"popular"},
    "cs.LG": {"1":"popular","2":"neither","3":"neither","4":"earthquaker","5":"popular","6":"earthquaker","7":"neither","8":"neither","9":"popular","10":"neither","11":"popular","12":"popular","13":"neither","14":"popular","15":"popular","16":"neither","17":"neither","18":"neither","19":"popular","20":"neither","21":"neither","22":"neither","23":"popular","24":"earthquaker"},
    "cs.AI": {"1":"neither","2":"neither","3":"neither","4":"neither","5":"neither","6":"neither","7":"neither","8":"neither","9":"neither","10":"neither","11":"neither","12":"neither","13":"popular","14":"earthquaker","15":"neither","16":"neither","17":"popular","18":"neither","19":"neither","20":"popular","21":"popular","22":"neither","23":"neither","24":"neither"},
}

tab = {"earth": {"earthquaker": 0, "popular": 0, "neither": 0},
       "popular": {"earthquaker": 0, "popular": 0, "neither": 0}}
confirmed_eq, false_pos, confirmed_tool = [], [], []
for topic, items in payload.items():
    idmap = {it["n"]: (it["id"], it["title"]) for it in items}
    for n, exp in EXPERT[topic].items():
        aid, title = idmap[int(n)]
        m = guess.get(aid, "?")
        if m not in tab:
            continue
        tab[m][exp] += 1
        if m == "earth" and exp == "earthquaker":
            confirmed_eq.append((topic, aid, title))
        elif m == "earth" and exp == "popular":
            false_pos.append((topic, aid, title))
        elif m == "popular" and exp == "popular":
            confirmed_tool.append((topic, aid, title))

print("=== доразметка: blind-expert label vs method flag (high-impact, NOT in gold) ===")
print(f"  pool: 12 top-originator ('method→earthquaker') + 12 bottom-originator ('method→popular') per topic\n")
for m in ["earth", "popular"]:
    t = tab[m]; n = sum(t.values())
    lbl = "method→EARTH-QUAKER (high orig)" if m == "earth" else "method→POPULAR-DERIV (low orig)"
    print(f"  {lbl:34s} n={n:3d} | expert: earthquaker={t['earthquaker']} popular={t['popular']} neither={t['neither']}")
# precision-style reads
eqn = tab["earth"]; popn = tab["popular"]
print(f"\n  When method says EARTH-QUAKER: expert calls it earthquaker {eqn['earthquaker']}/{sum(eqn.values())} "
      f"({eqn['earthquaker']/sum(eqn.values()):.0%}), a popular-tool {eqn['popular']}/{sum(eqn.values())} "
      f"({eqn['popular']/sum(eqn.values()):.0%})")
print(f"  When method says POPULAR:      expert calls it earthquaker {popn['earthquaker']}/{sum(popn.values())} "
      f"({popn['earthquaker']/sum(popn.values()):.0%}) -> low false-'breakthrough' rate is the win")

print(f"\n  CONFIRMED missed EARTH-QUAKERS the method surfaced (method→earth & expert=earthquaker), n={len(confirmed_eq)}:")
for t, a, ti in confirmed_eq:
    print(f"    [{t}] {a}  {ti}")
print(f"\n  FALSE-POSITIVE earth flags (method→earth & expert=popular = cluster-follower problem), n={len(false_pos)}:")
for t, a, ti in false_pos:
    print(f"    [{t}] {a}  {ti}")
print(f"\n  (method→popular & expert=popular, correctly-demoted tools: n={len(confirmed_tool)})")
json.dump({"crosstab": tab, "confirmed_eq": confirmed_eq, "false_pos": false_pos},
          open(HERE / "relabel_scored.json", "w"), indent=2)
