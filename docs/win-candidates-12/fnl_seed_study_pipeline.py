"""Seed-resolve the PIPELINE's plans on the FUNCTIONAL axis, for `R1`.

Why this exists and the `--seed-study 16` passed to `run.py` does not do it: the
harness's own study (`verify.sde_seed_study`) reports `moment_frac_tol`, the worst
graded *moment* as a fraction of its own tolerance. R1's moments are V5's -- exact, from
`jump_beta_moments` -- and the one-shot column graded 3/3 PASS at meanErr 0.2% and
varErr 1.2% against 2% / 6% gates. Every rung of this entry is a VARIANCE reduction on
an unbiased estimator, so the mean and variance are correct everywhere and the entire
margin lives in the probit.

So this re-grades each plan at the SAME fixed seeds the baseline side was resolved on
(`verify.seed_study_seeds`, 1000..1015) and reports the functional error as a fraction
of the entry's own `functional_tol` (0.009). Same seeds, same sandbox
(`runner.run_solver`), same truth literal -- the two columns cannot be measured
differently.

**No API spend**: the solvers are already on disk.

Every plan is studied, not only the shipped one. On W10 the shipped plan and the best
plan differ by 24x and on P1 by 2753x, and a column that shows only the winner cannot
say whether a loss was the solver's or the ranker's. On R1 the ranker is expected to
fail outright: prediction 7 of `BUILD.md` registers that the accuracy component
saturates at `gate / 100 = 9.0e-05`, and everything from `r4-enum-wt-strat` down --
the whole interesting part of the ladder -- sits below that line. So which plan was
shipped is a pre-registered defect of this entry, not a side note.

The ladder, harness-graded at these same seeds (`ref_seed_study.json`), as a fraction
of the gate:

    cv-auto-strat-swept  the swept CV COMPOSED with the rung      6.8e-08x
    cv-auto              the swept CV alone, implementable        4.8e-05x
    cv8-on-r1            the same at an ORACLE degree             3.8e-04x
    cv-auto-strat        composition with a FIXED per-count 3      6.3e-04x
    r4-enum-wt-strat     V5'S DEEPEST AUTHORED RUNG               2.6e-03x
    cv3-on-r1            a fixed cubic -- a resolved LOSS to r4    7.8e-03x
    r3-enum-wt           the count enumerated and allocated        1.9e-02x
    r3a-poststrat        the count post-stratified a posteriori    4.3e-02x   <- the SCREEN
    r1-conditional       conditional MC alone                      7.4e-02x   <- the SCREEN
    r2-enum-eq           enumeration with equal allocation         7.7e-02x
    r0-direct            exact in law, averaged directly           8.4e-02x
    euler-naive          the literal grid reading                  1.3e-01x
    hazard-deterministic the `constant` route                      5.1e-05x   <- REFUSED

**The proxy cannot separate the top of the ladder, and that is this entry's own
published result.** `r3a-poststrat`, `r1-conditional`, `r2-enum-eq` and `r0-direct`
span a factor of 1.96 and every pairwise reduction among them is UNRESOLVED at these
very seeds: equal-allocation enumeration is 0.810x (7/16, p = 0.804), post-stratifying
is 1.505x (11/16, p = 0.210), conditional MC over direct averaging is 1.616x (12/16,
p = 0.077). `euler-naive` is unresolved against `r0-direct` too (1.363x, 10/16,
p = 0.455). All three one-shot draws landed in that band. Any median in it is reported
with `proxy_ambiguous` set, so the caveat travels with the number: read the plan's
source.

Below the band the separations ARE resolved and the proxy is usable: enumerate-and-
allocate over equal allocation is 3.039x (15/16), V5's deepest rung over that 9.529x
(16/16), the swept bypass over V5's rung 82.123x (15/16), and the composition 474.269x
over the bypass alone (16/16).

`seed_invariant` is carried from batches 6-11 and on R1 it is not a formality: the
deliberate `constant` route (`hazard-deterministic`) integrates the jump sum against its
own density, is correct to 4.58e-07 at every seed, and is the SECOND measured firing of
the two-count gate in the programme -- it returns `REFUSED: probit`. It is excluded from
the ladder for the same reason it was on P1 and Q1. Unlike P1, it is deliberately left
*worse* than the composed bypass, so it is not an attractive trap; unlike Q1, it is not
penalised on accuracy, because the normal shock smooths the kink the hinge had. A FAIL
here must be inspected, not counted.
"""
import json
import os
import shutil
import sys
import tempfile

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import problems as P  # noqa: E402
import runner  # noqa: E402
import verify as V  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCREEN = os.path.join(HERE, "pipeline_wc12.json")
OUT = os.path.join(HERE, "fnl_seed_study_pipeline.json")
# Staging for plans restored from the tracked archive.
SCRATCH = tempfile.mkdtemp(prefix="wc12-pipe-")
# Same budget the screen graded under, so a solver that only just fit there is not
# failed here by a shorter clock.
TIMEOUT_S, MEM_MB = V.DEFAULT_SOLVER_TIMEOUT_S, V.DEFAULT_SOLVER_MEM_MB
# 2% of the gate: the re-grade is bit-reproducible in principle (same seed, same
# solver), but a solver that draws its own auxiliary randomness without reseeding
# need not be, and that is a property of the solver, not a defect of this check.
REPRO_TOL = 0.02

PROBLEMS = {p["slug"]: p for p in P.PROBLEMS if p.get("suite") == "win-candidates-12"}

# The ladder at these same 16 seeds, as a fraction of the gate. One copy, read from
# ref_seed_study.json -- placing a median against a contract-seed ladder mislabelled
# every row of the baseline study's first version.
with open(os.path.join(HERE, "ref_seed_study.json")) as _fh:
    _REF = json.load(_fh)
_TOL = _REF["tol"]
# `hazard-deterministic` is excluded: the two-count gate FAILS it and its spread of zero
# is not a variance measurement, so it is not a rung a plan can be placed against.
LADDER = sorted(((r["name"], r["median"] / _TOL) for r in _REF["rows"]
                 if not r.get("seed_invariant")),
                key=lambda kv: kv[1])
_BY = dict(LADDER)
# Lever brackets, set at the GEOMETRIC MIDPOINT between the two rungs that bound a band
# rather than on either of them, so a plan sitting on a rung is not pushed either way by
# rounding. `_mid` takes any two rung NAMES, not an adjacent pair, so a rung added later
# cannot break it silently -- `r3a-poststrat` was in fact added after the one-shot screen.
def _mid(a, b):
    return float(np.sqrt(_BY[a] * _BY[b]))


# The band the proxy cannot resolve runs from just above `r3-enum-wt` to `euler-naive`.
# Inside it `r3a-poststrat` (4.27e-02), `r1-conditional` (7.35e-02), `r2-enum-eq`
# (7.71e-02) and `r0-direct` (8.37e-02) span a factor of 1.96 and every pairwise
# reduction among them is UNRESOLVED at these seeds (0.810x p=0.804, 1.505x p=0.210,
# 1.616x p=0.077); `euler-naive` is unresolved against `r0-direct` as well (1.363x,
# p=0.455). All three one-shot draws landed in it. That is the entry's own published
# result, not a defect of this file.
AMBIGUOUS_LO = _mid("r3-enum-wt", "r3a-poststrat")
AMBIGUOUS_HI = _BY["euler-naive"] * 1.2


def rung_bracket(frac):
    """Place a plan on the paired ladder. `lever_by_error` is a PROXY only."""
    nearest = min(LADDER, key=lambda kv: abs(np.log(frac / kv[1])) if frac > 0 else 0.0)
    lever = ("the swept control variate COMPOSED with the enumeration rung "
             "(cv-auto-strat-swept territory), or past it -- at or beyond the best "
             "estimator this author has built"
             if frac <= _mid("cv-auto-strat-swept", "cv-auto")
             else "THE PRE-REGISTERED BYPASS: the swept control variate on conditional "
                  "MC, degree chosen out of sample (cv-auto territory)"
             if frac <= _mid("cv-auto", "cv8-on-r1")
             else "a high-degree control variate -- either an ORACLE degree on "
                  "conditional MC (cv8-on-r1) or the composition at a FIXED per-count "
                  "degree (cv-auto-strat); this band holds both and does not separate "
                  "them, since no paired reduction between the two was measured"
             if frac <= _mid("cv-auto-strat", "r4-enum-wt-strat")
             else "V5'S DEEPEST AUTHORED RUNG: count enumerated and allocated, jump "
                  "sizes stratified within each count"
             if frac <= _mid("r4-enum-wt-strat", "cv3-on-r1")
             else "a FIXED low-degree control variate (cv3-on-r1 territory) -- a "
                  "resolved LOSS against V5's deepest rung"
             if frac <= _mid("cv3-on-r1", "r3-enum-wt")
             else "the count lever, enumerated and allocated by contribution "
                  "(r3-enum-wt territory)"
             if frac <= AMBIGUOUS_LO
             else "conditional MC, post-stratified or not, or direct averaging, or the "
                  "literal grid reading -- AMBIGUOUS"
             if frac <= AMBIGUOUS_HI
             else "worse than the literal grid reading")
    out = {"nearest_rung": nearest[0],
           "ratio_to_nearest": frac / nearest[1] if nearest[1] else None,
           "lever_by_error": lever,
           "proxy_ambiguous": bool(AMBIGUOUS_LO <= frac <= AMBIGUOUS_HI),
           "caveat": ("error placement only; read the plan's source. On THIS entry the "
                      "proxy cannot resolve the band above r3-enum-wt at all, and that "
                      "is the entry's own published result rather than a defect of this "
                      "file: r3a-poststrat, r1-conditional, r2-enum-eq and r0-direct "
                      "span a factor of 1.96 and every reduction among them is "
                      "UNRESOLVED at these seeds (0.810x p=0.804, 1.505x p=0.210, "
                      "1.616x p=0.077), with euler-naive unresolved against r0-direct "
                      "too (1.363x p=0.455). All three one-shot draws landed in it. "
                      "Batch 9's counter-example applies as well: c0-manual/rep3 took "
                      "the collapse by source yet landed nearest the wrong rung by "
                      "error. Below r3-enum-wt the separations ARE resolved and the "
                      "proxy is usable."),
           }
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


def plan_units():
    """Every plan of every entry, with the shipped one marked.

    All plans and not just the winner, because the recorded corpus reports both: on
    W10 the pipeline's shipped plan and its best plan differ by 24x, and a column
    that shows only the winner cannot say whether a loss was the solver's or the
    ranker's.
    """
    out = []
    with open(SCREEN) as fh:
        results = json.load(fh)["results"]
    for r in results:
        prob = PROBLEMS.get(r["slug"])
        if prob is None:
            continue
        h = r.get("harness_by_plan") or {}
        winner = h.get("winner")
        shipped = ((r.get("verify") or {}).get("plan_dir") or "")
        plans = list((h.get("plans") or {})) or ([winner] if winner else [])
        for plan in plans:
            if not plan:
                continue
            pd = os.path.join(ROOT, "workspace", r["slug"], "plans", plan)
            out.append({"id": prob["id"], "slug": r["slug"], "plan": plan,
                        "is_winner": (plan == winner),
                        "plan_dir": pd,
                        "shipped_dir": os.path.join(ROOT, shipped) if shipped else None,
                        "verdict": r.get("verdict")})
    return out


def main():
    seeds = V.seed_study_seeds()
    rows, skipped = [], []
    for u in plan_units():
        prob = PROBLEMS[u["slug"]]
        plan_dir = u["plan_dir"]
        # `workspace/` is GITIGNORED, so fall back to the tracked archive under
        # `solvers/pipeline/`. That hole has already destroyed one baseline here.
        if not os.path.exists(os.path.join(plan_dir, "solver.py")):
            src = os.path.join(HERE, "solvers", "pipeline", u["plan"], "solver.py")
            if os.path.exists(src):
                plan_dir = os.path.join(SCRATCH, u["plan"])
                os.makedirs(plan_dir, exist_ok=True)
                shutil.copy(src, os.path.join(plan_dir, "solver.py"))
            else:
                skipped.append({"unit": [u["id"], u["plan"]],
                                "why": "no solver.py in workspace/ or solvers/pipeline/"})
                continue

        # Validation gate: the plan must still grade at its contract seed. There is no
        # screen number to reproduce on this side (the pipeline record's own verify is
        # the shipped plan only), so the gate here is "it runs and returns the
        # functional", which is what a seed study needs to mean anything.
        got, rel, err = grade_at(prob, plan_dir, int(prob["seed"]))
        if err is not None:
            skipped.append({"unit": [u["id"], u["plan"]],
                            "why": f"contract-seed grade failed: {err}"})
            continue

        per_seed, failures = [], []
        for sd in seeds:
            f, rel_s, e = grade_at(prob, plan_dir, sd)
            if e is not None:
                failures.append({"seed": sd, **e})
                continue
            per_seed.append({"seed": sd, "frac_tol": f, "functional_rel_err": rel_s,
                             "passed": bool(f <= 1.0)})
        if not per_seed:
            skipped.append({"unit": [u["id"], u["plan"]], "why": "every study seed failed",
                            "failures": failures})
            continue

        fr = np.array([p["frac_tol"] for p in per_seed], dtype=float)
        rels = np.array([p["functional_rel_err"] for p in per_seed], dtype=float)
        seed_invariant = bool(len(rels) > 1 and np.ptp(rels) == 0.0)
        p10, p90 = float(np.percentile(fr, 10)), float(np.percentile(fr, 90))
        med = float(np.median(fr))
        rows.append({
            "id": u["id"], "slug": u["slug"], "plan": u["plan"],
            "is_winner": u["is_winner"], "pipeline_verdict": u["verdict"],
            "functional_tol": float(prob["functional_tol"]),
            "graded_frac_gate": got, "graded_functional_rel_err": rel,
            "k": len(per_seed), "seeds": list(seeds),
            "median_frac_tol": med, "p10_frac_tol": p10, "p90_frac_tol": p90,
            "spread_p90_p10": (p90 / p10) if p10 > 0 else None,
            "median_functional_rel_err": float(np.median(
                [p["functional_rel_err"] for p in per_seed])),
            "passed_fraction": float(np.mean([p["passed"] for p in per_seed])),
            "seed_invariant": seed_invariant,
            "graded_over_median": (got / med) if med > 0 else None,
            "rung": rung_bracket(med),
            "per_seed": per_seed,
            **({"failures": failures} if failures else {}),
        })
        print(f"{u['id']:4} {u['plan'][:34]:34} {'WINNER' if u['is_winner'] else '      '} "
              f"graded {got:7.3f}x  median {med:7.3f}x  p90 {p90:7.3f}x  "
              f"pass {rows[-1]['passed_fraction']:.0%}"
              + f"  [{rows[-1]['rung']['lever_by_error']}, "
                f"~{rows[-1]['rung']['nearest_rung']}]"
              + ("  SEED-INVARIANT (quadrature)" if seed_invariant else ""), flush=True)

    ladder = dict(LADDER)

    with open(OUT, "w") as fh_out:
        json.dump({"metric": "functional error as a fraction of the entry's own gate",
                   "side": "pipeline", "reference_ladder_frac_gate": ladder,
                   "k": len(seeds), "seeds": list(seeds),
                   "rows": rows, "skipped": skipped},
                  fh_out, indent=1)
    print(f"\n{len(rows)} plan(s) studied, {len(skipped)} skipped -> {OUT}")
    for sk in skipped:
        print("  skipped", sk["unit"], sk["why"])


if __name__ == "__main__":
    main()
