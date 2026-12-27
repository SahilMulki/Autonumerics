"""Grade the reference solvers for L1 through the real verifier.

`verify.verify_sde` runs the solver itself and re-solves at `num_paths // 4`, so
this is the only way to exercise `_sde_functional_levels`' two-count
anti-hardcoding gate -- a probe cannot.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..', 'benchmark'))
import problems as P, verify as V

prob = [p for p in P.PROBLEMS if p['slug'] == 'sde_vol_mixture_quarters'][0]
here = os.path.dirname(os.path.abspath(__file__))
names = sys.argv[1:] or ["r0-naive", "r1-conditional", "r2-lhs", "r3-strat-v", "euler-naive"]
print(f"{'solver':16s} {'verdict':14s} {'hinge/gate':>11s} {'mom/gate':>9s}  levels")
for n in names:
    out = V.verify_problem(prob, workspace_dir=here, plan_dir=os.path.join(here, n),
                           sandbox=True, timeout_s=900, mem_mb=8192)
    fl = out.get("functional_levels") or {}
    rel = out.get("worst_functional_rel_err")
    frac = (rel / float(prob['functional_tol'])) if rel is not None else float('nan')
    mft = V.moment_frac_tol(out.get('components'))
    print(f"{n:16s} {str(out.get('verdict')):14s} {frac:11.4f} "
          f"{(mft if mft is not None else float('nan')):9.4f}  "
          f"moved={fl.get('moved')} ok={fl.get('ok')} "
          f"{str(fl.get('finding') or fl.get('note') or fl.get('status') or '')[:40]}")
