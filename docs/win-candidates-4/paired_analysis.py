"""Paired, seed-resolved head-to-head: pipeline vs naked one-shot on win-candidates-4.

Both sides were re-graded at the SAME 16 seeds (`verify.SEED_STUDY_BASE..+16`), so the
comparison can be paired seed by seed. That removes the shared Monte-Carlo noise that
makes a median-vs-median comparison unresolvable, and turns "inside the margin" into a
sign test with 16 paired observations.

Baselines are reduced across the three recorded draws two ways, *per seed*:
  median3 -- what a user who draws 3 times and takes the median actually gets
  best3   -- the oracle a one-shot cannot run (picking it needs the answer)
"""
import json, os, statistics, sys, math

ROOT = "/Users/sahilmulki/Autonumerics"
HERE = os.path.join(ROOT, "docs/win-candidates-4")
IDS = ("D01", "D02", "D04")

pipe_recs = {r["id"]: r for r in json.load(
    open(os.path.join(ROOT, "benchmark/results/pipeline/wc4_pipeline.json")))["results"]}
base = json.load(open(os.path.join(HERE, "baseline_seed_study.json")))["studies"]


def per_seed(study):
    return {row["seed"]: row["frac_tol"] for row in study["per_seed"]}


def gm(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


print("paired over 16 common seeds; ratio = baseline / pipeline, >1 favours the pipeline")
summary = {}
for model in ("opus", "sonnet"):
    print("=" * 92)
    print(f"### {model}")
    print(f"{'':5} {'pipeline med':>12} {'base med3':>10} {'base best3':>11} | "
          f"{'med3 ratio':>10} {'pipe wins':>10} | {'best3 ratio':>11} {'pipe wins':>10}")
    rows = []
    for pid in IDS:
        p = pipe_recs[pid]
        ps = per_seed(p["verify"]["seed_study"])
        reps = [per_seed(base[f"{model}/{pid}/rep{r}"]) for r in (1, 2, 3)]
        seeds = sorted(set(ps) & set(reps[0]) & set(reps[1]) & set(reps[2]))
        med3 = {s: statistics.median(r[s] for r in reps) for s in seeds}
        best3 = {s: min(r[s] for r in reps) for s in seeds}
        r_med = [med3[s] / ps[s] for s in seeds]
        r_best = [best3[s] / ps[s] for s in seeds]
        w_med = sum(1 for x in r_med if x > 1)
        w_best = sum(1 for x in r_best if x > 1)
        print(f"{pid:5} {statistics.median(ps.values()):12.6f} "
              f"{statistics.median(med3.values()):10.6f} "
              f"{statistics.median(best3.values()):11.6f} | "
              f"{gm(r_med):10.3f} {w_med:>7}/{len(seeds)} | "
              f"{gm(r_best):11.3f} {w_best:>7}/{len(seeds)}")
        rows.append((pid, gm(r_med), w_med, gm(r_best), w_best, len(seeds)))
    print(f"{'GEO':5} {'':12} {'':10} {'':11} | {gm([r[1] for r in rows]):10.3f} "
          f"{sum(r[2] for r in rows):>7}/{sum(r[5] for r in rows)} | "
          f"{gm([r[3] for r in rows]):11.3f} {sum(r[4] for r in rows):>7}/{sum(r[5] for r in rows)}")
    summary[model] = rows

# sign test: P(pipeline wins a seed) under the null of 0.5
print("=" * 92)
print("two-sided sign test per entry (null: the pipeline wins half the seeds)")
for model, rows in summary.items():
    for pid, _, w_med, _, w_best, n in rows:
        for lab, w in (("vs median3", w_med), ("vs best3  ", w_best)):
            p = 2 * sum(math.comb(n, i) for i in range(min(w, n - w) + 1)) / 2 ** n
            p = min(p, 1.0)
            verd = ("pipeline" if w > n - w else "BASELINE") if p < 0.05 else "unresolved"
            print(f"  {model:6} {pid} {lab}: {w}/{n} seeds  p={p:.4f}  -> {verd}")
