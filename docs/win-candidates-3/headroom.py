"""Paired headroom: how much of the gate a *perfect* solver would leave on the
table, against what the archived baseline actually scored, seed by seed.

Both sides come from `verify.sde_seed_study` at the same `SEED_STUDY_BASE..+16`
seeds, so the ratio can be formed per seed and the shared Monte-Carlo noise
cancels -- the same pairing that turned three of win-candidates-4's four
single-seed verdicts over.

floor        = `floors.py` / `floors2.py`: a known-correct scheme refined to 25
               substeps (G01-G03), an exact fBm-path sampler by Cholesky (C2),
               or a draw from the exact Gaussian terminal law (C1). No solver can
               go below it: at a fixed path count and seed it is pure sampling noise.
baseline     = `candidate_seed_study.py`: the archived one-shot solvers re-graded,
               reduced per seed to the median of the 3 reps and to their best.
headroom     = geomean over seeds of baseline_median3 / floor, with a two-sided
               sign test on how many of the 16 seeds it holds at.

Headroom is an upper bound on any win: a pipeline that reached the floor exactly
would beat the baseline by this much and no more.
"""
import json, math, os, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = ("G01", "G02", "G03", "C1", "C2")
MODELS = ("opus", "sonnet")


def per_seed(study):
    return {r["seed"]: r["frac_tol"] for r in study["per_seed"]}


def sign_p(w, n):
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, n - w) + 1)) / 2 ** n)


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def main():
    cand = json.load(open(os.path.join(HERE, "candidate_seed_study.json")))
    floors = {}
    for name in ("floors.json", "floors_c.json"):
        floors.update(json.load(open(os.path.join(HERE, name))))
    fl = {k: per_seed(v) for k, v in floors.items()}

    print(f"{'entry':5s} {'model':6s} {'floor':>7s} {'med3':>7s} {'best3':>7s} "
          f"{'headroom':>9s} {'seeds':>7s} {'p':>6s} {'best3/floor':>12s}")
    for pid in IDS:
        if pid not in fl:
            continue
        f = fl[pid]
        for model in MODELS:
            keys = [f"{model}/{pid}/rep{r}" for r in (1, 2, 3)]
            if not all(k in cand and cand[k].get("per_seed") for k in keys):
                print(f"{pid:5s} {model:6s}  incomplete")
                continue
            reps = [per_seed(cand[k]) for k in keys]
            ss = [s for s in sorted(f) if all(s in r for r in reps) and f[s] > 0]
            med3 = {s: statistics.median(r[s] for r in reps) for s in ss}
            best3 = {s: min(r[s] for r in reps) for s in ss}
            ratios = [med3[s] / f[s] for s in ss]
            w = sum(1 for x in ratios if x > 1)
            print(f"{pid:5s} {model:6s} {statistics.median(f[s] for s in ss):7.4f} "
                  f"{statistics.median(med3.values()):7.4f} "
                  f"{statistics.median(best3.values()):7.4f} "
                  f"{geomean(ratios):8.2f}x {w:3d}/{len(ratios):<3d} "
                  f"{sign_p(w, len(ratios)):6.3f} "
                  f"{geomean([best3[s] / f[s] for s in ss]):11.2f}x")


if __name__ == "__main__":
    main()
