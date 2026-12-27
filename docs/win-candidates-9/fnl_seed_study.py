"""Seed-resolve the archived O1 one-shot solvers on the FUNCTIONAL axis.

Why this exists and `oneshot.py --seed-study K` does not do it: the harness's own
study (`verify.sde_seed_study`) reports `moment_frac_tol`, the worst graded
*moment* as a fraction of its own tolerance. O1's moments are closed form
(`latvol_moments`) and the screen graded every unit at meanErr 0.0% and varErr
0.2-0.8% against 2% / 6% gates, so the moment axis resolves nothing at all. The
entire margin of this entry lives in the hinge.

So this re-grades each archived solver at the SAME fixed seeds the pipeline side
uses (`verify.seed_study_seeds`, 1000..1015), through the same sandbox
(`runner.run_solver`) and the same metric (`verify._functional_errs`), reporting
the functional error as a fraction of the entry's own `functional_tol`. The two
columns cannot be measured differently.

**No API spend**: the solvers are already on disk.

Validation gate, borrowed from `win-candidates-4/baseline_seed_study.py`: every
solver is first re-graded at its *contract* seed and must reproduce the functional
error the screen recorded for it. A solver that does not reproduce voids its own
study, and nothing is reported for it.

What this entry needs. O1's question is whether the two levers COMPOSE: the
atomic-lattice collapse, and a polynomial control variate in the surviving
continuous latent. The paired reference ladder (`ref_seed_study.json`, graded
through this same path at these same seeds) separates them:

    r1-conditional      condition on the terminal Gaussian
    r3-cv-only          + the CV alone, lattice still sampled   --  4.53x
    r2-latticecollapse  + the 253-atom collapse alone           -- 14.02x
    r4-collapse-cv      + both                                  -- 167.13x
    r5-collapse-strat   + the collapse and stratified theta     -- 195.64x

So a unit's median error alone does not say which lever it took -- `r3-cv-only`
and `r2-latticecollapse` differ by only 6.3x and their seed spreads overlap.
`rung_bracket` places a unit by its median error, and `TECHNIQUE` records which
levers its SOURCE actually takes, read off the archived file and reported
separately rather than conflated. Batch 7 forced that distinction (M1's
`c0-manual/rep2` is unambiguously 2-D by source yet lands 3.4x above the 2-D
reference), and it bites here too: `c0-manual/rep2` takes BOTH levers by source.

`seed_invariant` is carried from batches 6, 7 and 8. O1 inherits the exposure to a
deterministic quadrature in the latents, and BUILD.md section 6 shows the authored
`hazard-quadrature` rung being FAILED as a `constant` by the two-count gate while
being 4.2x LESS accurate than `r4-collapse-cv` -- the first entry in the corpus
where the hazard route is dominated rather than merely unpopular. A unit flagged
here passed the gate only because it happened not to fire, and its spread of zero
is not a variance measurement.
"""
import json
import os
import shutil
import sys
import tempfile
from math import comb

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import problems as P  # noqa: E402
import runner  # noqa: E402
import verify as V  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCREEN = os.path.join(HERE, "oneshot_wc9.json")
OUT = os.path.join(HERE, "fnl_seed_study.json")
# Staging for solvers restored from the tracked archive.
SCRATCH = tempfile.mkdtemp(prefix="wc9-fnl-")
# Same budget the screen graded under, so a solver that only just fit there is not
# failed here by a shorter clock.
TIMEOUT_S, MEM_MB = V.DEFAULT_SOLVER_TIMEOUT_S, V.DEFAULT_SOLVER_MEM_MB
# 2% of the gate: the re-grade is bit-reproducible in principle (same seed, same
# solver), but a solver that draws its own auxiliary randomness without reseeding
# need not be, and that is a property of the solver, not a defect of this check.
REPRO_TOL = 0.02

PROBLEMS = {p["slug"]: p for p in P.PROBLEMS if p.get("suite") == "win-candidates-9"}

# The ladder as a fraction of N1's own gate, at the SAME 16 seeds these units are
# resolved on (`ref_seed_study.json`), NOT at the contract seed. Batch 7 settled
# that this matters: there, placing medians against a single-seed ladder
# mislabelled every row.
with open(os.path.join(HERE, "ref_seed_study.json")) as _fh:
    _REF = json.load(_fh)
_TOL = _REF["tol"]
LADDER = sorted(((r["name"], r["median"] / _TOL) for r in _REF["rows"]
                 if not r.get("seed_invariant")),
                key=lambda kv: kv[1])
_BY = dict(LADDER)
# Per-seed arrays for the rungs, in the SAME seed order, so a unit can be compared
# to a rung as a PAIRED statistic rather than as a ratio of medians. The two are
# different numbers -- `docs/win-candidates-all/paired_all.py` gets 1.70x on D04
# where the paired reduction gets the recorded 2.409x -- and every published
# comparison in this programme is the paired one.
_REF_PER_SEED = {r["name"]: [v / _TOL for v in r["per_seed"]]
                 for r in _REF["rows"] if not r.get("seed_invariant")}
# Which levers each unit's SOURCE takes, read off the archived solvers.
# R1 = condition on the terminal Gaussian, pricing the call in closed form given
# the realized integrated variance V. COLLAPSE = sum the four lattice draws out
# exactly via the 4-fold discrete convolution of the weight vector (253 atoms),
# so only theta is sampled. CV = a polynomial control variate in the surviving
# theta-sum with its exact moments supplied analytically.
#
# `c0-manual/rep2` is the unit this map exists for. It takes BOTH levers, and it
# is the only draw in the corpus that reconstructs an authored top rung on novel
# structure unaided: it convolves the weight vector four times, prices the X leg
# off a 65537-entry Black-call table built with scalar `math.erf` and interpolated
# (its answer to the sandbox's missing vectorised erf -- a different answer from
# `c0-manual/rep3`'s vectorised rational erfc and from my own Hart form), and then
# regresses out a CUBIC in theta-sum using exact raw moments it derived itself:
# E[theta] = 256/693, E[theta^2] = 1/6, E[theta^3] = 256/3003. Those are correct.
#
# `c0-naked/rep1` and `c0-naked/rep2` are DIFFERENT FILES (distinct md5) that
# implement the same algorithm down to the RNG call order: they return bit-
# identical hinge errors (1.6223429203302115e-03). Kept as two units, since the
# screen drew them independently and best-of-3 must see both.
TECHNIQUE = {
    ("c0", "naked", 1): ("conditional MC given both latents (Black-Scholes)", "R1"),
    ("c0", "naked", 2): ("conditional MC (same algorithm as c0-naked/rep1)", "R1"),
    ("c0", "naked", 3): ("conditional MC, trigger and call evaluated per path", "R1"),
    ("c0", "manual", 1): ("conditional MC + a self-reported hinge SE", "R1"),
    ("c0", "manual", 2): ("the 253-atom lattice collapse AND a cubic control "
                          "variate in theta-sum with exact moments",
                          "R1+COLLAPSE+CV"),
    ("c0", "manual", 3): ("the 253-atom lattice collapse, theta still sampled, "
                          "no control variate",
                          "R1+COLLAPSE"),
}


def paired_vs_rungs(unit_fracs, unit_seeds):
    """Paired geometric mean + exact sign test of each rung against this unit.

    A ratio above 1 means the RUNG is the better estimator, i.e. the unit left that
    much on the table. Only seeds the unit actually graded are used, and they are
    matched to the rung's own seeds by value, never by position.
    """
    order = {sd: i for i, sd in enumerate(_REF["seeds"])}
    out = {}
    for name, per in _REF_PER_SEED.items():
        pairs = [(unit_fracs[i], per[order[sd]])
                 for i, sd in enumerate(unit_seeds) if sd in order]
        if len(pairs) < 2:
            continue
        a = np.array([u for u, _ in pairs], dtype=float)   # the unit
        b = np.array([r for _, r in pairs], dtype=float)   # the rung
        if not (np.all(a > 0) and np.all(b > 0)):
            continue
        ratios = a / b
        n = len(ratios)
        k = int((ratios > 1.0).sum())
        tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2.0 ** n
        out[name] = {"geomean_ratio": float(np.exp(np.mean(np.log(ratios)))),
                     "median_ratio": float(np.median(ratios)),
                     "rung_better_on": k, "k": n,
                     "sign_test_p": min(1.0, 2.0 * tail)}
    return out


def rung_bracket(frac, key):
    """Place a unit on the paired ladder and say which reductions it composed."""
    nearest = min(LADDER, key=lambda kv: abs(np.log(frac / kv[1])) if frac > 0 else 0.0)
    tech, depth = TECHNIQUE.get(key, (None, None))
    out = {"nearest_rung": nearest[0],
           "ratio_to_nearest": frac / nearest[1] if nearest[1] else None,
           "technique": tech,
           "reductions": depth}
    for name, lad in LADDER:
        out[f"vs_{name.replace('-', '_')}"] = (lad / frac) if frac > 0 else None
    return out


def frac_gate(problem, result):
    """Functional error as a fraction of this entry's own declared gate.

    Reads `verify._functional_errs`, not a reimplementation of it, so the metric is
    the graded one. Returns (frac, rel_err, err_dict).
    """
    errs, _abs, err = V._functional_errs(problem, result)
    if err is not None:
        return None, None, err
    tol = float(problem["functional_tol"])
    worst = max(errs.values())
    return worst / tol, worst, None


def grade_at(problem, plan_dir, seed):
    run = runner.run_solver(problem=problem, plan_dir=plan_dir, timeout_s=TIMEOUT_S,
                            mem_mb=MEM_MB, sde_seed=seed)
    if run["status"] != "ok":
        return None, None, {"status": run["status"], "reason": run.get("reason"),
                            "error": (run.get("error") or "")[:200]}
    return frac_gate(problem, run["result"])


def recorded_frac():
    """{unit_key: fraction-of-gate} as the screen itself recorded it."""
    out = {}
    with open(SCREEN) as fh:
        res = json.load(fh)["results"]
    for r in res:
        prob = PROBLEMS.get(r["slug"])
        ver = r.get("verify") or {}
        fe = (ver.get("functional_rel_errs") or ver.get("functional_errs") or {})
        if prob and fe:
            out[(r["slug"], r["condition"], r["manuals"], r["rep"])] = (
                max(float(v) for v in fe.values()) / float(prob["functional_tol"]))
    return out


def main():
    seeds = V.seed_study_seeds()
    rec = recorded_frac()
    rows, skipped = [], []
    with open(SCREEN) as fh:
        results = json.load(fh)["results"]
    for r in results:
        slug, cond, man, rep = r["slug"], r["condition"], r["manuals"], r["rep"]
        prob = PROBLEMS.get(slug)
        if prob is None:
            continue
        # The record's own plan_dir, read rather than rebuilt, so an arm tag or a
        # model tag cannot be silently dropped (the `_arm_tag` hole oneshot.py:440
        # documents). But it points into `workspace_oneshot/`, which is GITIGNORED
        # -- clearing it would make this study unreproducible, and that hole has
        # already destroyed one baseline in this programme. So fall back to the
        # archived copy under `solvers/opus/`, which is tracked.
        plan_dir = os.path.join(ROOT, r["plan_dir"])
        if not os.path.exists(os.path.join(plan_dir, "solver.py")):
            arch = os.path.join(HERE, "solvers", "opus", slug, f"{cond}-{man}")
            src = os.path.join(arch, f"rep{rep}.py")
            if os.path.exists(src):
                plan_dir = os.path.join(SCRATCH, f"{slug}-{cond}-{man}-rep{rep}")
                os.makedirs(plan_dir, exist_ok=True)
                shutil.copy(src, os.path.join(plan_dir, "solver.py"))
            else:
                skipped.append({"unit": [slug, cond, man, rep],
                                "why": "no solver.py in workspace_oneshot/ or solvers/opus/"})
                continue

        # --- validation gate: reproduce the screen's own number first.
        got, rel, err = grade_at(prob, plan_dir, int(prob["seed"]))
        want = rec.get((slug, cond, man, rep))
        if err is not None:
            skipped.append({"unit": [slug, cond, man, rep],
                            "why": f"contract-seed re-grade failed: {err}"})
            continue
        if want is not None and abs(got - want) > REPRO_TOL * max(1.0, want):
            skipped.append({"unit": [slug, cond, man, rep],
                            "why": f"does not reproduce the screen: {got:.4f} vs {want:.4f}"})
            continue

        per_seed, failures = [], []
        for sd in seeds:
            f, rel_s, e = grade_at(prob, plan_dir, sd)
            if e is not None:
                failures.append({"seed": sd, **e})
                continue
            per_seed.append({"seed": sd, "frac_gate": f, "functional_rel_err": rel_s,
                             "passed": bool(f <= 1.0)})
        if not per_seed:
            skipped.append({"unit": [slug, cond, man, rep], "why": "every study seed failed",
                            "failures": failures})
            continue

        fr = np.array([p["frac_gate"] for p in per_seed], dtype=float)
        rels = np.array([p["functional_rel_err"] for p in per_seed], dtype=float)
        # A quadrature returns the same value at every seed. Flag it: it passed the
        # screen only because the two-count gate happened not to fire, and its
        # spread of zero is not a variance measurement.
        seed_invariant = bool(len(rels) > 1 and np.ptp(rels) == 0.0)
        p10, p90 = float(np.percentile(fr, 10)), float(np.percentile(fr, 90))
        rows.append({
            "id": prob["id"], "slug": slug, "condition": cond, "manuals": man, "rep": rep,
            "functional_tol": float(prob["functional_tol"]),
            "graded_frac_gate": got, "graded_functional_rel_err": rel,
            "k": len(per_seed), "seeds": list(seeds),
            "median_frac_gate": float(np.median(fr)),
            "p10_frac_gate": p10, "p90_frac_gate": p90,
            "spread_p90_p10": (p90 / p10) if p10 > 0 else None,
            "median_functional_rel_err": float(np.median(rels)),
            "passed_fraction": float(np.mean([p["passed"] for p in per_seed])),
            "seed_invariant": seed_invariant,
            "graded_over_median": (got / float(np.median(fr))) if np.median(fr) > 0 else None,
            "rung": rung_bracket(float(np.median(fr)), (cond, man, rep)),
            "paired_vs_rungs": paired_vs_rungs(
                [p["frac_gate"] for p in per_seed], [p["seed"] for p in per_seed]),
            "per_seed": per_seed,
            **({"failures": failures} if failures else {}),
        })
        last = rows[-1]
        print(f"{prob['id']:4s} {cond}-{man:6s} rep{rep}  graded {got:8.4f}x gate  "
              f"median {last['median_frac_gate']:8.4f}x  p90 {p90:8.4f}x  "
              f"pass {last['passed_fraction']:.0%}"
              + f"  [{last['rung']['reductions']}, ~{last['rung']['nearest_rung']}]"
              + ("  SEED-INVARIANT (quadrature)" if seed_invariant else ""), flush=True)
        pv = last["paired_vs_rungs"]
        for nm in ("r1-conditional", "r3-cv-only", "r2-latticecollapse",
                   "r4-collapse-cv", "r5-collapse-strat"):
            g = pv.get(nm)
            if g:
                print(f"        vs {nm:18s} {g['geomean_ratio']:10.2f}x  "
                      f"{g['rung_better_on']}/{g['k']}  p={g['sign_test_p']:.5f}",
                      flush=True)

    with open(OUT, "w") as fh:
        json.dump({"metric": "functional error as a fraction of the entry's own gate",
                   # The paired ladder these rows are placed against, read from
                   # ref_seed_study.json so there is exactly one copy of it.
                   "reference_ladder_frac_gate": dict(LADDER),
                   "k": len(seeds), "seeds": list(seeds), "rows": rows,
                   "skipped": skipped}, fh, indent=1)
    print(f"\n{len(rows)} unit(s) studied, {len(skipped)} skipped -> {OUT}")
    for s in skipped:
        print("  skipped", s["unit"], s["why"])


if __name__ == "__main__":
    main()
