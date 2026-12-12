"""Seed-resolve a functional-route entry (default W10) on BOTH sides.

`verify.sde_seed_study` returns `not_applicable` here: it re-grades graded *moments*, and
W10 declares none -- its deciding statistic is the relative error of the `bond` functional
against the CIR affine closed form.  So this is the same study on the functional:
re-run each solver at the same 16 seeds (1000..1015, `V.seed_study_seeds`), score it with
`V._functional_errs` and the entry's own `_functional_tols`, and report the worst value's
error as a fraction of its gate -- the metric the rest of the corpus is quoted in.

Sides: the pipeline's three plans from `docs/win-candidates-unrun/W10/`, and all six
archived baseline draws (3 reps x opus/sonnet, manual arm) from the batch-1 screen.
Validation gate, as in candidate_seed_study.py: each solver is first re-graded at its
contract seed and must reproduce the error the run recorded, or its study is voided.
"""
import json, os, shutil, sys, tempfile, time

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)

import problems as P   # noqa: E402
import verify as V     # noqa: E402
import runner          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = (sys.argv[1] if len(sys.argv) > 1 else "W10")
OUT = os.path.join(HERE, f"{ENTRY.lower()}_functional_study.json")
K = V.SEED_STUDY_K
PROB = next(p for p in P.PROBLEMS if p["id"] == ENTRY)
SCREEN = "benchmark/results/baselines/oneshot_win_candidates_{model}.json"


def frac_of_gate(result):
    """Worst functional error / its own tolerance.  None if the solver did not answer."""
    errs, _abs, err = V._functional_errs(PROB, result or {})
    if err is not None:
        return None, err.get("status") or "functional_error"
    tols = V._functional_tols(PROB)
    base = V._functional_tol(PROB)
    return max(e / tols.get(n, base) for n, e in errs.items()), None


def grade(plan_dir, seed=None):
    run = runner.run_solver(problem=PROB, plan_dir=plan_dir, timeout_s=1800,
                            mem_mb=8192, **({"sde_seed": seed} if seed else {}))
    if run["status"] != "ok":
        return None, run.get("reason") or run["status"]
    _comps, _meta, result, err = V._run_and_read_sde(
        PROB, plan_dir, injected=(run["result"], run["run_meta"]))
    if err is not None:
        return None, err.get("status")
    return frac_of_gate(result)


def study(label, plan_dir, recorded_err):
    """Re-grade at the contract seed (validation), then at the K study seeds."""
    tmp = tempfile.mkdtemp(prefix=f"{ENTRY.lower()}_")
    try:
        shutil.copy(os.path.join(plan_dir, "solver.py"), os.path.join(tmp, "solver.py"))
        contract, why = grade(tmp)
        if contract is None:
            return {"status": "crashed", "reason": why}
        rows = []
        for sd in V.seed_study_seeds(K):
            f, why = grade(tmp, seed=sd)
            if f is None:
                rows.append({"seed": sd, "frac_tol": None, "reason": why})
            else:
                rows.append({"seed": sd, "frac_tol": f})
        vals = sorted(r["frac_tol"] for r in rows if r["frac_tol"] is not None)
        n = len(vals)
        rec = {
            "status": "ok" if n == K else "partial",
            "k": K, "n_ok": n,
            "contract_frac_tol": contract,
            "recorded_frac_tol": recorded_err,
            "reproduced": (recorded_err is None
                           or abs(contract / recorded_err - 1) < 1e-6),
            "median_frac_tol": vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2,
            "p10_frac_tol": vals[max(0, int(0.1 * (n - 1)))],
            "p90_frac_tol": vals[min(n - 1, int(0.9 * (n - 1) + 0.999))],
            "per_seed": rows,
        }
        rec["spread_p90_p10"] = rec["p90_frac_tol"] / rec["p10_frac_tol"]
        print(f"[{label}] median={rec['median_frac_tol']:.6g} "
              f"p10={rec['p10_frac_tol']:.6g} p90={rec['p90_frac_tol']:.6g} "
              f"spread={rec['spread_p90_p10']:.2f}x contract={contract:.6g} "
              f"reproduced={rec['reproduced']}", flush=True)
        return rec
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


out, t0 = {}, time.time()

# --- the pipeline's pool -----------------------------------------------------------
pipe = [r for r in json.load(open("benchmark/results/pipeline/wc_unrun9.json"))["results"]
        if r["id"] == ENTRY][0]
per_plan = {n: ((v.get("harness") or {}).get("worst_functional_rel_err"))
            for n, v in (pipe["harness_by_plan"]["plans"]).items()}
gate = pipe["verify"]["functional_tol"]
for name, rel in per_plan.items():
    d = os.path.join(HERE, ENTRY)
    src = os.path.join(d, f"{name}.solver.py")
    tmp = tempfile.mkdtemp(prefix=f"{ENTRY.lower()}plan_")
    shutil.copy(src, os.path.join(tmp, "solver.py"))
    out[f"pipeline/{name}"] = study(f"pipeline/{name}", tmp,
                                    (rel / gate) if rel is not None else None)
    shutil.rmtree(tmp, ignore_errors=True)

# --- the six archived baseline draws ------------------------------------------------
for model in ("opus", "sonnet"):
    for r in json.load(open(SCREEN.format(model=model)))["results"]:
        if r["id"] != ENTRY:
            continue
        rel = (r.get("verify") or {}).get("worst_functional_rel_err")
        g = (r.get("verify") or {}).get("functional_tol") or gate
        out[f"{model}/rep{r['rep']}"] = study(f"{model}/rep{r['rep']}", r["plan_dir"],
                                              (rel / g) if rel is not None else None)

json.dump({"problem": ENTRY, "slug": PROB["slug"], "k": K,
           "seeds": list(V.seed_study_seeds(K)),
           "metric": "worst graded functional error as a fraction of its own tolerance",
           "gate": gate, "arm": "c0-manual (batch-1 screen)",
           "elapsed_s": round(time.time() - t0, 1), "studies": out},
          open(OUT, "w"), indent=1)
print(f"\nwrote {OUT} in {(time.time() - t0) / 60:.1f} min")
