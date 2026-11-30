"""Calibration protocol §7 step 2, as a measurement: grade the *real* candidate set
of a notable entry at whatever parameters `problems.py` currently declares.

`validate_ground_truth.py` already carries one correct scheme and one
one-decision-wrong control per entry, re-derived by hand there. That is step 3's
other half and it is not the same question. T1 (plan-harden-notable.md §3) asks
whether the *pool* separates, and T2 asks whether the *modal one-shot* scheme
acquires a decision it can get wrong -- and both are claims about schemes that were
actually written, not about schemes I would write now. So this module grades the
preserved sources:

  * the three pipeline plans of the frozen run, `docs/notable-frozen-v5/workspace/
    <slug>/plans/*/solver.py`;
  * the one-shot's three reps, `workspace_oneshot/opus/<slug>/c0-naked/rep*/solver.py`.

Each is run through `verify.verify_problem(sandbox=True)` -- the same entry point
`run.py` and `oneshot.py` grade with -- and reported as `harness_error`, the error
over its own gate, so 1.0 is the pass line on every route and the column is
comparable with the frozen record's.

**The parameter patch, and why it is fail-closed.** A solver written for the frozen
statement hard-codes the frozen parameters: N07's three plans all open with
`OMEGA, GAMMA, BETA = 4.0, ...`. Grading that source against a hardened spec would
measure a solver answering a different question, which is worse than measuring
nothing. So each hardened entry declares its substitution in `PARAM_PATCHES`, and a
candidate in which a declared pattern matches **nothing** is reported as
`patch_miss` and is not graded. A silent no-op would read as a scheme that failed
the hardening when in fact it was never asked the hardened question.

What the patch does *not* claim: that the model would have written this scheme at
the hardened parameters. It claims only that this scheme, at these parameters, lands
where the table says. That is what T1 and T2 are about -- whether the decision each
scheme embodies is still decidable -- and it is the most the preserved artifacts can
support.

    uv run python benchmark/harden_study.py --slug sde_langevin_baoab --show
    uv run python benchmark/harden_study.py --all --json docs/harden-calibration.json
"""

import argparse
import glob
import json
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oneshot as O  # noqa: E402  (extract_code: the baseline file is the artifact)
import problems as P  # noqa: E402
import run as R  # noqa: E402  (plan_harness_error: the frozen record's own column)
import verify as V  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN = os.path.join(REPO, "docs", "notable-frozen-v5", "workspace")
#: The one-shot's sources come from the **committed baseline file**, not from
#: `workspace_oneshot/`.
#:
#: That tree is gitignored and a re-run overwrites it, keyed on
#: (problem, condition, manuals, model, rep, arm) and nothing else -- which is exactly
#: what happened on 2026-11-29, when §7 step 5's re-run of N04, N07 and N08 replaced
#: their 2026-11-14 directories in place (plan-harden-notable.md §17). Nothing durable
#: was lost, because `run.result_text` reproduces each graded solver byte for byte and
#: `benchmark/tests/test_oneshot_provenance.py` pins that for all 27 units -- but a
#: study that reads the tree silently changes what it measured, which is worse than one
#: that fails.
ONESHOT_BASELINE = os.path.join(REPO, "docs", "notable-frozen-v5",
                                "oneshot_notable_scheme_matched.json")

#: Per-slug source substitutions that carry a frozen solver to the hardened
#: parameters. One entry per hardened parameter, as (pattern, replacement, note);
#: the pattern is matched per line against the candidate's source and a pattern that
#: matches nothing anywhere in a file makes that candidate a `patch_miss`.
#:
#: An entry absent from this table is graded unpatched, which is correct for a
#: hardening that changes only `T`, `dt`, `num_paths` or a tolerance -- those reach
#: the solver through its arguments, not through its source.
PARAM_PATCHES = {
    # N02 is deliberately absent: sigma was measured and refused (§16d), so the
    # entry carries its frozen parameters and its candidates are graded verbatim.
    # N07: omega 4 -> 7.25, so omega*dt 0.16 -> 0.29. Every candidate spells it as
    # an assignment whose first right-hand value is omega: `omega = 4.0`,
    # `omega, gamma, beta = 4.0, 1.0, 1.0`, `OMEGA, GAMMA, BETA = 4.0, 1.0, 1.0`.
    "sde_langevin_baoab": [
        (r"^(\s*(?:OMEGA|omega)\b[^=\n]*=\s*)4\.0\b", r"\g<1>7.25",
         "omega 4.0 -> 7.25"),
    ],
}


#: Entries whose spec is no longer the problem the preserved candidates answered, so
#: grading those sources against it measures nothing. N04 was replaced by its
#: three-allele form (§16g): a scalar solver returns the wrong shape and no
#: `allele_covariance`, and no substitution carries it to the 2-simplex. Recorded
#: rather than skipped silently, because an entry missing from the table would read as
#: one that was never measured.
REPLACED = {
    "sde_wright_fisher_mutation":
        "the entry was replaced by its three-allele form on the 2-simplex; the frozen "
        "candidates solve the scalar problem and cannot be carried to it, so T1 and T2 "
        "are unmeasurable before a run (§16g)",
}


def _baseline_units():
    """``{slug: {label: source}}`` -- every frozen one-shot unit's graded solver,
    recovered from the committed baseline's recorded final message."""
    try:
        with open(ONESHOT_BASELINE) as fh:
            results = json.load(fh).get("results") or []
    except (OSError, ValueError):
        return {}
    out = {}
    for rec in results:
        code = O.extract_code((rec.get("run") or {}).get("result_text") or "")
        if code:
            out.setdefault(rec["slug"], {})[f"oneshot:rep{rec['rep']}"] = code
    return out


def candidates(slug):
    """``[(label, source)]`` -- the frozen pool read off disk, then the one-shot's reps
    recovered from the committed baseline file.

    The two halves are preserved differently and that is deliberate (the asymmetry
    `test_oneshot_provenance.py` records): a pipeline plan is a directory that was
    snapshotted into `docs/notable-frozen-v5/workspace/`, while a one-shot unit carries
    its own source inside the results file."""
    out = []
    for path in sorted(glob.glob(os.path.join(FROZEN, slug, "plans", "*", "solver.py"))):
        with open(path) as fh:
            out.append((f"plan:{os.path.basename(os.path.dirname(path))}", fh.read()))
    reps = _baseline_units().get(slug, {})
    out.extend(sorted(reps.items()))
    return out


def patch(slug, source, *, apply_patches=True):
    """``(patched_source, applied, missed)`` for one candidate."""
    applied, missed = [], []
    for pattern, repl, note in (PARAM_PATCHES.get(slug, []) if apply_patches else []):
        new, n = re.subn(pattern, repl, source, flags=re.M)
        if n == 0:
            missed.append(note)
        else:
            applied.append(f"{note} ({n}x)")
            source = new
    # One parameter, several spellings: a slug's patterns are alternatives, so a
    # candidate is a miss only when *none* of them matched. Treating each pattern as
    # mandatory would call every candidate a miss as soon as a second spelling was
    # listed, which is the fail-closed rule firing on its own bookkeeping.
    if applied:
        missed = []
    return source, applied, missed


def grade(problem, label, source, *, timeout_s=600, mem_mb=8192, apply_patches=True):
    """Grade one candidate at the problem's current parameters."""
    source, applied, missed = patch(problem["slug"], source,
                                    apply_patches=apply_patches)
    rec = {"candidate": label,
           "source": ("docs/notable-frozen-v5/workspace" if label.startswith("plan:")
                      else os.path.relpath(ONESHOT_BASELINE, REPO)),
           "patched": applied}
    if missed:
        # Fail closed: a solver that still carries the frozen parameters would be
        # answering the frozen question, and its error would read as a verdict on
        # the hardening.
        return {**rec, "status": "patch_miss", "patch_missed": missed}
    tmp = tempfile.mkdtemp(prefix="harden-")
    try:
        plan_dir = os.path.join(tmp, "plans", "1-candidate")
        os.makedirs(plan_dir)
        with open(os.path.join(plan_dir, "solver.py"), "w") as fh:
            fh.write(source)
        out = V.verify_problem(problem, tmp, plan_dir=plan_dir, sandbox=True,
                               timeout_s=timeout_s, mem_mb=mem_mb,
                               work_precision=False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    err, margin = R.plan_harness_error(problem, out)
    rec.update({"status": out.get("status"), "passed": out.get("passed"),
                "verified_score": out.get("verified_score"),
                "harness_error": err, "harness_error_margin": margin,
                "reason": out.get("reason") or out.get("error")})
    for key in ("worst_variance_rel_err", "worst_mean_rel_err", "pathwise_rel_err",
                "pathwise_tol_used", "functional_errs"):
        if out.get(key) is not None:
            rec[key] = out[key]
    return rec


def study(slugs, **kw):
    rows = []
    for slug in slugs:
        problem = P.by_slug(slug)
        if slug in REPLACED:
            rows.append({"slug": slug, "id": problem["id"], "T": problem["T"],
                         "dt": problem["dt"], "num_paths": problem["num_paths"],
                         "verify_dt": V.sde_verify_dt(problem),
                         "pathwise_tol": problem.get("pathwise_tol"), "patches": [],
                         "replaced": REPLACED[slug], "candidates": []})
            continue
        found = candidates(slug)
        rows.append({"slug": slug, "id": problem["id"],
                     "T": problem["T"], "dt": problem["dt"],
                     "num_paths": problem["num_paths"],
                     "verify_dt": V.sde_verify_dt(problem),
                     "pathwise_tol": problem.get("pathwise_tol"),
                     "patches": [n for _, _, n in PARAM_PATCHES.get(slug, [])],
                     "candidates": [grade(problem, label, src, **kw)
                                    for label, src in found]})
    return rows


def show(rows):
    for row in rows:
        print(f"\n=== {row['id']} {row['slug']}  T={row['T']} dt={row['dt']} "
              f"paths={row['num_paths']}"
              + (f" pathwise_tol={row['pathwise_tol']}" if row['pathwise_tol'] else ""))
        if row.get("replaced"):
            print("    not graded: " + row["replaced"])
            continue
        if row["patches"]:
            print("    patches: " + "; ".join(row["patches"]))
        print(f"    {'candidate':34s} {'status':10s} {'pass':5s} {'score':5s} "
              f"{'err/gate':>9s} {'margin':>8s}")
        for c in row["candidates"]:
            err, mar = c.get("harness_error"), c.get("harness_error_margin")
            line = (f"    {c['candidate']:34s} {str(c.get('status')):10s} "
                    f"{str(c.get('passed')):5s} {str(c.get('verified_score')):5s} "
                    f"{(f'{err:.4f}' if isinstance(err, float) else '-'):>9s} "
                    f"{(f'{mar:.4f}' if isinstance(mar, float) else '-'):>8s}")
            if c.get("reason"):
                line += f"   {c['reason']}"
            if c.get("patch_missed"):
                line += f"   MISSED {c['patch_missed']}"
            print(line)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", action="append", default=[])
    ap.add_argument("--all", action="store_true", help="every notable entry")
    ap.add_argument("--json")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--no-patch", action="store_true",
                    help="grade the sources verbatim -- the baseline reading, valid "
                         "only while the spec still carries the frozen parameters")
    args = ap.parse_args(argv)
    slugs = args.slug or ([p["slug"] for p in P.notable_problems()] if args.all else [])
    if not slugs:
        ap.error("pass --slug or --all")
    rows = study(slugs, apply_patches=not args.no_patch)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=1, sort_keys=True)
        print(f"wrote {args.json}")
    if args.show or not args.json:
        show(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
