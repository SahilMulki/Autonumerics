# Manual-arm re-baseline (2026-12-04)

Answers the question `docs/sde-win-candidates.md` §25a priced at $18-25 and ranked ahead
of authoring: the BENCHOP column was measured against **3 naked draws** and SciML's
against **one cold draw**, so both headlines were measured against the arm that §25
showed can carry a 622x artefact. Full findings and their corrections are in §26-§27 of
that document (gitignored); this directory holds the reproducible parts.

## What ran

75 units, 75 PASS, $16.45, C0 @ Opus. Each run's config is matched to the frozen naked
config it has to be comparable with (`c0_max_turns` is recorded in the results config
precisely so only runs sharing a cap get compared).

| run | suite / arm | manuals | reps | units | results file |
|---|---|---|---|---|---|
| 1 | benchop B01-B10 | manual | 3 | 30 | `oneshot_benchop_manual3.json` |
| 2 | sciml M01-M09, scheme-matched | manual | 3 | 27 | `oneshot_sciml_manual3.json` |
| 3 | sciml M01-M09, scheme-matched | naked | 2,3 (`--resume`) | 18 | `oneshot_sciml_naked3.json` |

Run 3 is a control, not padding: SciML's frozen baseline is one draw, and a median-of-3
manual column against a single naked draw would confound the manual's effect with the
median-over-reps reduction. It runs under `--resume` so the frozen rep1 record *and* its
`solver.py` stay untouched.

## Headline

At matched reduction (median of 3 both sides):

| suite | naked x3 | manual x3 | shrink |
|---|---|---|---|
| BENCHOP | 2.365x | 1.599x | **1.48x** |
| SciML | 6.196x (inv 0.161) | 4.078x (inv 0.245) | **1.52x** |

The margins survive at about two-thirds of their naked value, and the shrink is the same
on both suites despite their very different overlap with the manual's text -- so whatever
the manual does, it is not delivering suite-specific content.

Given the baseline its **best of 3** manual draws instead of its median, it beats the
pipeline on both suites (0.611x and 0.696x). That is *oracle* selection and is not a fair
baseline -- but the pipeline's ship is a blind pick among ~3 plans while the baseline gets
the median of 3 attempts, so the comparison is asymmetric in the pipeline's favour by more
than the margin it protects.

## `frozen-naked-artifacts/`

`code_text` is `null` on all 39 records of both frozen naked baselines, so every one of
those solvers existed **only** in `workspace_oneshot/`, which is gitignored. On a scheme
benchmark the solver source is the evidence -- it is what says which scheme was chosen --
so a re-run in place would have destroyed the thing the comparison is about. This is
`plan-sciml-benchmark.md` §9a's defect 6 again, which `_arm_tag` prevents for arms but
which the `manuals` axis avoids only because `c0-naked/` and `c0-manual/` happen to be
different paths. All 19 entries' artifacts were copied here before anything ran.

## Reproducing the reduction

`rebase_analyze.py` holds the two metrics and transcribes the published tables.
`validate.py` is the gate: it reproduces **19 of 19** published per-entry values from the
frozen files (all 30 BENCHOP draws; SciML's geomean to 0.238 exactly) and must pass before
any new number is believed. The two published tables use different conventions -- BENCHOP
is worst-functional-error over its own gate, SciML is the raw error -- and each is kept as
published.

    uv run python docs/rebaseline-manual-arm/validate.py     docs/rebaseline-manual-arm
    uv run python docs/rebaseline-manual-arm/report_rebase.py docs/rebaseline-manual-arm
    uv run python docs/rebaseline-manual-arm/draws.py         docs/rebaseline-manual-arm
    uv run python docs/rebaseline-manual-arm/best.py          docs/rebaseline-manual-arm

The argument is the directory holding `rebase_analyze.py`. `load()` looks in
`benchmark/results/baselines/` first and falls back to this directory, so the reduction
reproduces from a fresh clone that has only these copies -- verified by running it from
outside the repo. The four frozen files the validation gate needs
(`oneshot_benchop_c0_opus_naked3.json`, `oneshot_sciml_scheme_matched.json`, and §25's
`oneshot_m05_{manual,naked}_opus.json`) are copied here for the same reason.
