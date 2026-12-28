"""Copy R1's pipeline plans out of the gitignored `workspace/` into the tracked tree.

`workspace/` is gitignored, and that hole has already destroyed one baseline in this
programme, so the plans are archived before anything else reads them. Mirrors the shape
batch 6 used: `solvers/pipeline/<plan>/{solver.py,SOLUTION.md,evaluation.json}` plus the
conductor's own `STATE.md` and `REPORT.md`.

Every plan is archived, not only the winner. On W10 the shipped plan and the best plan
in the pool differ by 24x, and on P1 by 2753x, so a record that keeps only the winner
cannot tell a solver loss from a ranker loss. On R1 the ranker is expected to fail
outright: prediction 7 of `BUILD.md` registers that the accuracy component saturates at
`gate / 100 = 9e-05`, and the whole interesting part of this entry's ladder sits BELOW
that, so every plan should score 1.000 on accuracy whatever it reaches. Which plan was
shipped is therefore not a side note here -- it is a pre-registered defect.

**No API spend.**
"""
import json
import os
import shutil

ROOT = "/Users/sahilmulki/Autonumerics"
HERE = os.path.dirname(os.path.abspath(__file__))
SLUG = "sde_jump_series_probit"
DST = os.path.join(HERE, "solvers", "pipeline")


def main():
    with open(os.path.join(HERE, "pipeline_wc12.json")) as fh:
        rec = json.load(fh)
    r = next(x for x in rec["results"] if x["slug"] == SLUG)
    h = r.get("harness_by_plan") or {}
    winner = h.get("winner")
    plans = list(h.get("plans") or {}) or ([winner] if winner else [])
    src_root = os.path.join(ROOT, "workspace", SLUG, "plans")
    os.makedirs(DST, exist_ok=True)
    for plan in plans:
        s, d = os.path.join(src_root, plan), os.path.join(DST, plan)
        os.makedirs(d, exist_ok=True)
        for f in ("solver.py", "SOLUTION.md", "evaluation.json"):
            if os.path.exists(os.path.join(s, f)):
                shutil.copy(os.path.join(s, f), os.path.join(d, f))
        print(f"archived {plan}{'  (WINNER)' if plan == winner else ''}")
    # STATE.md and REPORT.md both. On P1 the REPORT carried the conductor's own
    # diagnosis of the ranking defect -- it recorded shipping the least accurate of
    # three certified plans, and declined to re-rank by hand -- which was the single
    # most informative paragraph of that column and lived nowhere else.
    for f in ("STATE.md", "REPORT.md"):
        st = os.path.join(ROOT, "workspace", SLUG, f)
        if os.path.exists(st):
            shutil.copy(st, os.path.join(DST, f))
            print(f"archived {f}")
    print(f"-> {DST}")


if __name__ == "__main__":
    main()
