"""Reduce the manual-arm re-baseline exactly as docs/where-the-pipeline-wins.md 2.1/2.2 do.

The reduction is NOT reinvented: it is validated against the published tables
by reproducing them from the frozen naked files first. If that check fails the
script refuses to report new numbers.
"""
import json, math, os, statistics, sys

#: `benchmark/results/` is gitignored (.gitignore:31), so this directory holds the
#: durable copies of the three new files. Read from wherever the file actually is, so
#: the reduction reproduces from a fresh clone that has only the docs/ copies.
_DIRS = ("benchmark/results/baselines/", os.path.dirname(os.path.abspath(__file__)))

# --- the published tables, transcribed to be reproduced -------------------
BENCHOP_SHIP = {  # pipeline's shipped plan, from 2.1
    "B01": 0.0189, "B02": 0.0015, "B03": 0.0391, "B04": 0.0255, "B05": 0.2299,
    "B06": 0.0898, "B07": 0.0085, "B08": 0.0274, "B09": 0.2774, "B10": 0.2403,
}
BENCHOP_PUBLISHED_MEDIAN = {
    "B01": 0.0317, "B02": 0.1106, "B03": 0.0391, "B04": 0.0603, "B05": 0.2025,
    "B06": 0.2221, "B07": 0.1097, "B08": 0.0292, "B09": 0.2243, "B10": 0.1863,
}
SCIML_PIPE = {  # pipeline run 3, from 2.2
    "M01": 3.574e-05, "M02": 5.4292e-08, "M03": 2.663e-04, "M04": 2.159e-07,
    "M05": 5.364e-06, "M06": 1.451e-03, "M07": 8.576867e-04,
    "M08": 5.1359029582187105e-03, "M09": 9.466e-04,
}
SCIML_PUBLISHED_COLD = {
    "M01": 2.477e-03, "M02": 5.4299e-08, "M03": 1.938e-04, "M04": 3.248e-07,
    "M05": 3.338e-03, "M06": 6.256e-03, "M07": 8.576924e-04,
    "M08": 5.135902958218714e-03, "M09": 1.866e-03,
}


def load(name):
    for d in _DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return json.load(open(p))
    return None


def benchop_metric(rec):
    """Worst functional error as a fraction of its own gate (2.1's 'C0 draws')."""
    v = rec.get("verify") or {}
    e, t = v.get("worst_functional_rel_err"), v.get("functional_tol")
    if e is None or not t:
        return None
    return e / t


def sciml_metric(rec):
    """Raw error, as 2.2 reports it: pathwise where the entry is pathwise-graded,
    else the worst functional (weak-moment) error -- M09 is the functional one."""
    v = rec.get("verify") or {}
    e = v.get("pathwise_rel_err")
    if e is None:
        e = v.get("worst_functional_rel_err")
    return e


def by_id(d, metric, only_pass=False):
    out = {}
    for r in (d or {}).get("results", []):
        if only_pass and r.get("verdict") != "PASS":
            continue
        m = metric(r)
        out.setdefault(r["id"], []).append((r.get("rep"), m, r.get("verdict")))
    return out


def med(vals):
    xs = [v for v in vals if isinstance(v, (int, float))]
    return statistics.median(xs) if xs else None


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def check(label, got, want, rtol=0.02):
    bad = []
    for k, w in want.items():
        g = got.get(k)
        if g is None or w == 0 or abs(g - w) / abs(w) > rtol:
            bad.append(f"{k}: got {g!r} want {w!r}")
    print(f"[{'OK ' if not bad else 'FAIL'}] {label}: {len(want)-len(bad)}/{len(want)} reproduced")
    for b in bad:
        print("        ", b)
    return not bad
