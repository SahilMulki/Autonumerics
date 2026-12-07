"""Seed-resolve the archived baseline solvers for every entry that has a baseline
column but no pipeline column: G01-G03 (win-candidates-3, naked) and C1-C2
(win-candidates-2, manual arm).

Same machinery, metric and seeds as docs/win-candidates-4/baseline_seed_study.py,
so the numbers are comparable with the wc4 column.  Validation gate: each solver is
re-graded at its contract seed first and must reproduce the fraction-of-gate error
the screen recorded, or its study is voided.
"""
import json, os, shutil, sys, tempfile, time

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)

import problems as P   # noqa: E402
import verify as V     # noqa: E402
import runner          # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "candidate_seed_study.json")
K = V.SEED_STUDY_K
PROBS = {p["id"]: p for p in P.PROBLEMS}

SCREENS = {
    "wc3": {"ids": ("G01", "G02", "G03"), "condition": "c0",
            "screen": "docs/win-candidates-3/oneshot_wc3_screen_{model}.json",
            "solver": "docs/win-candidates-3/solvers/{model}/{slug}/rep{rep}.py"},
    "wc2": {"ids": ("C1", "C2"), "condition": "c0-manual",
            "screen": "benchmark/results/baselines/oneshot_wc2_screen_{model}.json",
            "solver": None},   # taken from the screen's own plan_dir
}
MODELS = ("opus", "sonnet")


def recorded(path):
    out = {}
    for r in json.load(open(path))["results"]:
        f = V.moment_frac_tol((r.get("verify") or {}).get("components"))
        out[(r["id"], r["rep"])] = (f, r.get("plan_dir"))
    return out


def grade_at_contract_seed(problem, plan_dir):
    run = runner.run_solver(problem=problem, plan_dir=plan_dir, timeout_s=1800,
                            mem_mb=8192)
    if run["status"] != "ok":
        return None, run.get("reason")
    comps, run_meta, result, err = V._run_and_read_sde(
        problem, plan_dir, injected=(run["result"], run["run_meta"]))
    if err is not None:
        return None, err.get("status")
    scored = V._score_sde_moments(problem, comps, V._sde_moment_truth(problem),
                                  run_meta, reference=False, result=result)
    return V.moment_frac_tol(scored.get("components")), None


out, t0, solves = {}, time.time(), 0
for suite, cfg in SCREENS.items():
    for model in MODELS:
        rec = recorded(cfg["screen"].format(model=model))
        for pid in cfg["ids"]:
            problem = PROBS[pid]
            for rep in (1, 2, 3):
                want, plan_dir = rec.get((pid, rep), (None, None))
                if cfg["solver"]:
                    src = cfg["solver"].format(model=model, slug=problem["slug"],
                                               rep=rep)
                else:
                    src = os.path.join(plan_dir or "", "solver.py")
                if not os.path.exists(src):
                    print(f"  MISSING {src}", flush=True)
                    continue
                tmp = tempfile.mkdtemp(prefix=f"cand_{model}_{pid}_r{rep}_")
                key = f"{model}/{pid}/rep{rep}"
                try:
                    shutil.copyfile(src, os.path.join(tmp, "solver.py"))
                    got, why = grade_at_contract_seed(problem, tmp)
                    ok = (got is not None and want is not None
                          and abs(got - want) / max(want, 1e-12) <= 0.02)
                    print(f"[{'OK  ' if ok else 'MISMATCH'}] {suite} {model:6} {pid} "
                          f"rep{rep}  contract-seed {got!r} vs recorded {want!r}"
                          + (f"  ({why})" if why else ""), flush=True)
                    if not ok:
                        out[key] = {"suite": suite, "id": pid, "model": model,
                                    "rep": rep, "status": "void_gate_failed",
                                    "contract_seed": got, "recorded": want,
                                    "reason": why}
                        continue
                    st = V.sde_seed_study(problem, tmp, k=K, timeout_s=1800,
                                          mem_mb=8192, reference=False,
                                          graded_frac=got)
                    solves += st.get("k", 0)
                    st.update({"suite": suite, "id": pid, "model": model, "rep": rep,
                               "condition": cfg["condition"], "source": src})
                    out[key] = st
                    if st.get("status") in ("ok", "partial"):
                        print(f"         -> median {st['median_frac_tol']:.6f} "
                              f"p10 {st['p10_frac_tol']:.6f} p90 {st['p90_frac_tol']:.6f} "
                              f"spread {st['spread_p90_p10']:.2f}x "
                              f"pass {st['passed_fraction']:.0%} "
                              f"graded/median {st['graded_over_median']:.2f}", flush=True)
                    else:
                        print(f"         -> study {st.get('status')} "
                              f"{st.get('reason')}", flush=True)
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
                json.dump(out, open(OUT, "w"), indent=1)

json.dump(out, open(OUT, "w"), indent=1)
print(f"\nWrote {OUT} in {(time.time()-t0)/60:.1f} min "
      f"({len(out)} solvers, {solves} seeded solves)")
