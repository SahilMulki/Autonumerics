"""Seed-resolve the archived naked one-shot solvers, so both sides of the
win-candidates-4 comparison are measured on the same axis.

`oneshot.py` ran the screen with `--seed-study 0`, so every baseline number in
README.md's head-to-head is a single seed, while the pipeline column is resolved at
k=16. That asymmetry is the only thing standing between those ratios and a verdict.

No API spend: the solvers are already on disk under `solvers/<model>/<slug>/rep*.py`.
This re-grades them through **the harness's own** `verify.sde_seed_study`, at the same
`SEED_STUDY_BASE..+16` seeds the pipeline side used, so the two columns cannot be
measured differently.

Validation gate: each solver is first re-graded at its *contract* seed and must
reproduce the fraction-of-gate error recorded in the screen JSON. A copied solver that
does not reproduce would void its own study, so nothing is reported until it does.
"""
import json, os, shutil, sys, tempfile, time

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)

import problems as P          # noqa: E402
import verify as V            # noqa: E402
import runner                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
K = V.SEED_STUDY_K
IDS = ("D01", "D02", "D04")          # the three with a pipeline column
MODELS = ("opus", "sonnet")
PROBLEMS = {p["id"]: p for p in P.PROBLEMS if p.get("suite") == "win-candidates-4"}


def recorded(model):
    """{(id, rep): fraction-of-gate} as the screen recorded it."""
    path = os.path.join(HERE, f"oneshot_wc4_screen_{model}.json")
    out = {}
    for r in json.load(open(path))["results"]:
        f = V.moment_frac_tol((r.get("verify") or {}).get("components"))
        if f is not None:
            out[(r["id"], r["rep"])] = f
    return out


def grade_at_contract_seed(problem, plan_dir):
    run = runner.run_solver(problem=problem, plan_dir=plan_dir, timeout_s=300, mem_mb=4096)
    if run["status"] != "ok":
        return None, run.get("reason")
    comps, run_meta, result, err = V._run_and_read_sde(
        problem, plan_dir, injected=(run["result"], run["run_meta"]))
    if err is not None:
        return None, err.get("status")
    scored = V._score_sde_moments(problem, comps, V._sde_moment_truth(problem),
                                  run_meta, reference=False, result=result)
    return V.moment_frac_tol(scored.get("components")), None


out, t0 = {}, time.time()
for model in MODELS:
    rec = recorded(model)
    for pid in IDS:
        problem = PROBLEMS[pid]
        for rep in (1, 2, 3):
            src = os.path.join(HERE, "solvers", model, problem["slug"], f"rep{rep}.py")
            if not os.path.exists(src):
                print(f"  MISSING {src}", flush=True)
                continue
            tmp = tempfile.mkdtemp(prefix=f"wc4_{model}_{pid}_r{rep}_")
            try:
                shutil.copyfile(src, os.path.join(tmp, "solver.py"))
                got, why = grade_at_contract_seed(problem, tmp)
                want = rec.get((pid, rep))
                ok = (got is not None and want is not None
                      and abs(got - want) / want <= 0.02)
                tag = "OK  " if ok else "MISMATCH"
                print(f"[{tag}] {model:6} {pid} rep{rep}  contract-seed "
                      f"{got!r} vs recorded {want!r}" + (f"  ({why})" if why else ""),
                      flush=True)
                if not ok:
                    out[f"{model}/{pid}/rep{rep}"] = {
                        "status": "validation_failed", "regraded": got,
                        "recorded": want, "reason": why}
                    continue
                ss = V.sde_seed_study(problem, tmp, k=K, timeout_s=300, mem_mb=4096,
                                      reference=False, graded_frac=got)
                out[f"{model}/{pid}/rep{rep}"] = ss
                if ss.get("status") in ("ok", "partial"):
                    print(f"         -> median {ss['median_frac_tol']:.6f} "
                          f"p10 {ss['p10_frac_tol']:.6f} p90 {ss['p90_frac_tol']:.6f} "
                          f"spread {ss['spread_p90_p10']:.2f}x "
                          f"pass {ss['passed_fraction']:.0%} "
                          f"graded/median {ss.get('graded_over_median'):.2f}", flush=True)
                else:
                    print(f"         -> {ss.get('status')}: {ss.get('reason')}", flush=True)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)

dest = os.path.join(HERE, "baseline_seed_study.json")
json.dump({"k": K, "seeds": list(V.seed_study_seeds(K)),
           "metric": "worst graded moment as a fraction of its own tolerance",
           "generated_at": time.strftime("%Y-%m-%d %H:%M"),
           "elapsed_s": round(time.time() - t0, 1),
           "studies": out}, open(dest, "w"), indent=1)
print(f"\nWrote {dest} in {(time.time()-t0)/60:.1f} min "
      f"({len(out)} solvers, {len(out)*K} seeded solves)")
