"""How much estimator headroom P1 leaves after the Opus one-shot column, paired.

Reduces the baseline the way `docs/win-candidates-all/paired_all.py` does -- per-seed
median-of-reps within an arm ("med3") and per-seed min-of-reps ("best3", the oracle no
one-shot can run) -- then compares each against the reference rungs with the paired
geometric mean and a two-sided sign test. Ratios above 1 favour the rung.

Reading a ratio of medians instead would be a different statistic: on D04 that gives
1.70x where the paired reduction gives the recorded 2.409x.

P1 is the SECOND entry in the corpus whose one-shot column reaches the author's deepest
rung, and the first to go PAST it. `c0-manual/rep3` removes the lattice, the Poisson and
the normal, then regresses out an exponential control variate in what is still sampled
with E[e^{theta s}] supplied in closed form -- and beats `r8-four` by 11.1x (15/16,
p = 0.00052). Three rungs were written after the screen to measure what it did
(`r9-three-nrm`, `r10-three-nrm-cv`, `r11-four-cv`); batch 8 set that precedent with
`r2a-countonly`, for the same reason. So the four baseline reductions are reported
against the FULL fifteen-rung ladder, including the post-screen rungs, and a claim
cannot be read off the convenient one.

The corpus records why that matters: M1's 10.102x survived the naked arm and died at
0.545x (6/16, p = 0.45) against the manual best-of-three, and O1's 142.314x died at
0.750x. It also records the one way past a ceiling: on L1 the pipeline beat my own top
reference rung by 10.5x with an exact-rational control variate I had not written.
Nothing guarantees a repeat.

**No API spend.**
"""
import json
import os
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "fnl_seed_study.json")) as _fh:
    STUDY = json.load(_fh)
with open(os.path.join(HERE, "ref_seed_study.json")) as _fh:
    REF = json.load(_fh)
TOL = REF["tol"]
SEEDS = STUDY["seeds"]


def sign_p(ratios):
    """Exact two-sided sign test on `ratios > 1`."""
    n = len(ratios)
    k = int((np.asarray(ratios) > 1.0).sum())
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2.0 ** n
    return k, min(1.0, 2.0 * tail)


def per_seed(row):
    """{seed: frac_gate} for one studied unit."""
    return {p["seed"]: p["frac_gate"] for p in row["per_seed"]}


def main():
    # `hazard-quadrature` is excluded: it is the deliberate negative control, the
    # two-count gate FAILS it, and its spread of zero is not a variance measurement, so
    # a ratio against it is meaningless rather than merely large.
    rungs = {r["name"]: np.array(r["per_seed"], dtype=float) / TOL for r in REF["rows"]
             if r["k"] == len(SEEDS) and not r.get("seed_invariant")}
    arms = {}
    for row in STUDY["rows"]:
        arms.setdefault(row["manuals"], []).append(per_seed(row))

    reductions = {}
    for arm, units in sorted(arms.items()):
        mat = np.array([[u[s] for s in SEEDS] for u in units], dtype=float)
        reductions[f"{arm}-med{len(units)}"] = np.median(mat, axis=0)
        reductions[f"{arm}-best{len(units)}"] = mat.min(axis=0)

    out = {"seeds": SEEDS, "tol": TOL, "reductions": {}, "headroom": []}
    print(f"{'baseline':18s} {'median':>10s} {'p10':>10s} {'p90':>10s}   (fraction of gate)")
    for name, v in reductions.items():
        out["reductions"][name] = {"per_seed": list(map(float, v)),
                                   "median": float(np.median(v)),
                                   "p10": float(np.percentile(v, 10)),
                                   "p90": float(np.percentile(v, 90))}
        print(f"{name:18s} {np.median(v):10.3e} {np.percentile(v, 10):10.3e} "
              f"{np.percentile(v, 90):10.3e}")

    print(f"\n{'baseline':18s} {'rung':18s} {'rung is better by':>18s} {'wins':>7s} {'p':>9s}")
    for name, v in reductions.items():
        for rn, rv in sorted(rungs.items(), key=lambda kv: np.median(kv[1])):
            ratios = v / rv
            k, p = sign_p(ratios)
            rec = {"baseline": name, "rung": rn, "geomean_ratio": float(np.exp(np.mean(np.log(ratios)))),
                   "median_ratio": float(np.median(ratios)), "wins": k, "k": len(ratios),
                   "sign_test_p": p}
            out["headroom"].append(rec)
            if rn in ("r1-conditional", "r6-two", "r7-three",
                      "r9-three-nrm", "r10-three-nrm-cv", "r8-four",
                      "r11-four-cv"):
                print(f"{name:18s} {rn:18s} {rec['geomean_ratio']:17.2f}x {k:3d}/{len(ratios)} "
                      f"{p:9.5f}")
    # --- pipeline side, if it has been run and resolved.
    pipe_path = os.path.join(HERE, "fnl_seed_study_pipeline.json")
    if os.path.exists(pipe_path):
        with open(pipe_path) as fh:
            pipe = json.load(fh)
        plans = {r["plan"]: (np.array([q["frac_tol"] for q in r["per_seed"]], dtype=float),
                             bool(r["is_winner"]))
                 for r in pipe["rows"] if r["k"] == len(SEEDS)}
        out["pipeline"] = {}
        print(f"\n{'plan':38s} {'median':>10s} {'p90':>10s}  shipped")
        for name, (v, win) in sorted(plans.items(), key=lambda kv: np.median(kv[1][0])):
            out["pipeline"][name] = {"per_seed": list(map(float, v)),
                                     "median": float(np.median(v)),
                                     "p90": float(np.percentile(v, 90)),
                                     "is_winner": win}
            print(f"{name[:38]:38s} {np.median(v):10.3e} {np.percentile(v, 90):10.3e}"
                  f"  {'SHIPPED' if win else ''}")
        shipped = [(n, v) for n, (v, w) in plans.items() if w]
        best = min(plans.items(), key=lambda kv: np.median(kv[1][0]))
        # Ranker regret: shipped against the best plan in the pool, paired. The corpus
        # records this mattering -- 185x on G03, 24x on W10.
        if shipped:
            sv = shipped[0][1]
            rr = sv / best[1][0]
            same = shipped[0][0] == best[0]
            # When the ranker shipped the best plan in the pool, every ratio is exactly
            # 1.0 and the sign test is a comparison of a plan with itself: `wins` is 0/16
            # because no ratio EXCEEDS 1, which would print p=0.00003 on a null result.
            # Report the p-value only when there is something to test.
            k, pr = (None, None) if same else sign_p(rr)
            out["ranker_regret"] = {"shipped": shipped[0][0], "best": best[0],
                                    "geomean_ratio": float(np.exp(np.mean(np.log(rr)))),
                                    "shipped_is_best": same,
                                    "wins": k, "k": len(rr), "sign_test_p": pr}
            tail = ("  (shipped IS the pool best; no test to run)" if same
                    else f"  {k}/{len(rr)}  p={pr:.5f}")
            print(f"\nranker regret: shipped {shipped[0][0]} vs best {best[0]} = "
                  f"{out['ranker_regret']['geomean_ratio']:.3f}x{tail}")
            print(f"\n{'baseline':18s} {'pipeline wins by':>18s} {'wins':>7s} {'p':>9s}")
            out["pipeline_vs_baseline"] = []
            for bname, bv in reductions.items():
                ratios = bv / sv
                k, pr = sign_p(ratios)
                rec = {"baseline": bname, "plan": shipped[0][0],
                       "geomean_ratio": float(np.exp(np.mean(np.log(ratios)))),
                       "median_ratio": float(np.median(ratios)),
                       "wins": k, "k": len(ratios), "sign_test_p": pr,
                       "resolved_win": bool(pr < 0.05 and np.exp(np.mean(np.log(ratios))) > 1)}
                out["pipeline_vs_baseline"].append(rec)
                mark = " WIN" if rec["resolved_win"] else (
                    " LOSS" if pr < 0.05 and rec["geomean_ratio"] < 1 else "")
                print(f"{bname:18s} {rec['geomean_ratio']:17.3f}x {k:3d}/{len(ratios)} "
                      f"{pr:9.5f}{mark}")

    with open(os.path.join(HERE, "headroom.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("\n->", os.path.join(HERE, "headroom.json"))


if __name__ == "__main__":
    main()
