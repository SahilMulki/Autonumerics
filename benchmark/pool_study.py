"""Replay the pool-level checks over finished runs, and count what they would say.

`verifylib/pool.py` grades the **set** of plans against the problem they were written
for: a declared transition law nobody sampled exactly, a conditionally tractable
component nobody integrated out, a declared boundary fact nobody treated, and three
plans that are not three schemes. `verifylib/gate.py:162` already calls it on every
whole-problem gate, and every finding it returns is a `warning` by deliberate choice
-- "a thin pool is a fact about what the run established, never an invalid artifact".

Which means the findings are **recorded and not acted on**, and nothing counts them
across a suite. This file does, so that pool quality becomes a number a change can be
measured against instead of a remark in a log. It is the companion to
`rank_study.py`: that one prices a change to the **ranker** over recorded pools, this
one prices a change to **plan generation** over the same pools. Both are free -- no
model calls, no solver runs -- which is the whole point of
`docs/plan-harden-notable.md` §12c stage 0.

The count is `docs/plan-harden-notable.md`'s endpoint 2, and its per-check breakdown
carries endpoint 5 (`diversity`: how many of a pool's three plans are distinct
schemes). A generation change that works shows up here before a single solver runs.

Run:  uv run python benchmark/pool_study.py --corpus notable
      uv run python benchmark/pool_study.py --tree workspace --slugs sde_kubo_oscillator
      uv run python benchmark/pool_study.py --corpus notable --json out.json
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "benchmark")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import problems as _problems  # noqa: E402
import setup as _setup  # noqa: E402

from benchmark.rank_study import CORPORA, workspace_for  # noqa: E402
from verifylib import pool  # noqa: E402


def reconstructed_grading(pid, arm):
    """The `pool.GRADING_FILE` entry a run of ``pid`` under ``arm`` would have had.

    Workspaces staged before 2026-11-28 carry no sidecar, and `pool.check_terminal_law`
    and `pool.check_conditioning` now stand down where the staging forbids or cannot
    grade an exact-law draw. Replaying the old pools therefore needs the entry, and it
    is *reconstructed* rather than written into the snapshot: the route, the suite and
    the arm are properties of the problem and the run's config, so a frozen artifact
    does not have to be edited to say what it already was. ``None`` for an id this
    checkout does not know, which replays it unconditioned.
    """
    problem = next((p for p in _problems.PROBLEMS if p["id"] == pid), None)
    return None if problem is None else _setup.grading_entry(problem, arm=arm)


def corpus_problems(name):
    """``[(id, slug, problem_dir)]`` for a `rank_study` corpus, in id order.

    The directory comes from `rank_study.workspace_for`, so a corpus whose plans were
    snapshotted out of the gitignored `workspace/` is read from the snapshot and not
    from whatever the next run left in its place.
    """
    files, _ = CORPORA[name]
    out = {}
    for rel in files:
        path = ROOT / rel
        if not path.exists():
            continue
        tree = ROOT / workspace_for(rel)
        for record in json.loads(path.read_text())["results"]:
            # The arm comes from the record, not from a default: the whole point of the
            # grading sidecar is that a pool's findings cannot be read without knowing
            # which arm staged it, and the frozen run wrote the arm down per entry.
            out[record["id"]] = (record["slug"], tree / record["slug"],
                                 record.get("arm"))
    return [(pid, slug, d, arm) for pid, (slug, d, arm) in sorted(out.items())]


def tree_problems(tree):
    """``[(slug, slug, dir, None)]`` for every problem directory under one tree.

    No arm: a live tree carries its own `grading.json` where it was staged after
    2026-11-28, and nothing else here knows what staged it. ``None`` means "read the
    directory", which is the behaviour that file exists for."""
    base = ROOT / tree
    return [(d.name, d.name, d, None) for d in sorted(base.iterdir())
            if (d / "problem_spec.json").is_file()] if base.is_dir() else []


#: Which pool check a finding came from, derived from its `path`.
#:
#: Every finding `pool.py` returns carries the same `check` slug ("pool"), so the slug
#: cannot separate "nobody sampled the declared law" from "two of your three plans are
#: one scheme" -- and those are two different endpoints (2 and 5). The `path` does
#: separate them, and reading it here keeps the graded kernel untouched: re-slugging
#: `pool.py` mid-experiment would change the artifacts both arms are compared on.
def _kind(path):
    if path.startswith("verification.terminal_law"):
        return "unused-law"
    if path.startswith("verification.generator"):
        return "untractable"
    if path.startswith("plans/"):
        return "duplicate-scheme"
    return "boundary-fact" if path.startswith("verification.") else "other"


def study(problems, *, reconstruct=True):
    rows = []
    for pid, slug, directory, arm in problems:
        grade = (reconstructed_grading(pid, arm)
                 if reconstruct and arm is not None else None)
        found = pool.check_problem(str(directory), grade=grade)
        rows.append({
            "id": pid, "slug": slug, "dir": str(directory.relative_to(ROOT)),
            "exists": directory.is_dir(),
            "grading": grade or pool.grading(str(directory)) or None,
            "findings": [{**f.as_dict(), "kind": _kind(f.path)} for f in found],
        })
    return rows


def show(label, rows):
    print(f"\n=== {label}")
    for r in rows:
        if not r["exists"]:
            print(f"{r['id']:<5} {r['slug']:<30} (no directory at {r['dir']})")
            continue
        if not r["findings"]:
            print(f"{r['id']:<5} {r['slug']:<30} clean")
            continue
        print(f"{r['id']:<5} {r['slug']:<30} {len(r['findings'])}")
        for f in r["findings"]:
            print(f"        {f['severity']:<8} {f['check']:<18} "
                  f"[{f['path']}] {f['message']}")
    graded = [r for r in rows if r["exists"]]
    total = sum(len(r["findings"]) for r in graded)
    dirty = sum(1 for r in graded if r["findings"])
    by_check = collections.Counter(f["kind"] for r in graded for f in r["findings"])
    print(f"\n      {total} findings over {dirty}/{len(graded)} pools"
          + (f" -- {', '.join(f'{k} {v}' for k, v in sorted(by_check.items()))}"
             if by_check else ""))
    return {"pools": len(graded), "findings": total, "dirty_pools": dirty,
            "by_check": dict(sorted(by_check.items()))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", choices=sorted(CORPORA),
                    help="a `rank_study` corpus: its results files name the problems "
                         "and `WORKSPACES` names the tree their plans live in.")
    ap.add_argument("--tree", help="a workspace tree to walk instead of a corpus, "
                                   "e.g. `workspace` for the live one.")
    ap.add_argument("--slugs", nargs="*", help="restrict to these problem slugs.")
    ap.add_argument("--no-reconstruct", action="store_true",
                    help="do not reconstruct the grading sidecar for a corpus staged "
                         "before it existed; replays the obligations unconditioned, "
                         "which is what the findings looked like before 2026-11-28.")
    ap.add_argument("--json", metavar="PATH", help="write the rows to a JSON file")
    args = ap.parse_args(argv)

    if bool(args.corpus) == bool(args.tree):
        ap.error("pass exactly one of --corpus or --tree")
    label = f"corpus {args.corpus}" if args.corpus else f"tree {args.tree}"
    problems = (corpus_problems(args.corpus) if args.corpus
                else tree_problems(args.tree))
    if args.slugs:
        problems = [p for p in problems if p[1] in set(args.slugs)]
    if not problems:
        print(f"=== {label}: no problem directories found")
        return 0

    rows = study(problems, reconstruct=not args.no_reconstruct)
    summary = show(label, rows)
    if args.json:
        pathlib.Path(args.json).write_text(
            json.dumps({"label": label, "summary": summary, "rows": rows}, indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
