"""Sequential benchmark runner for the Autonumerics pipeline.

For each selected problem, in order:
  1. write workspace/{slug}/problem.md
  2. invoke the conductor headlessly:  claude --plugin-dir . -p "/conductor ..."
  3. parse STATE.md for the pipeline's self-score
  4. independently verify the best plan against the benchmark's ground truth
  5. append a result record and rewrite results.json (crash-safe)
Finally, render results/REPORT.md.

Runs are sequential by design (the pipeline already runs up to 3 plans in parallel
internally, and sequential runs keep logs and cost legible).

Examples
--------
    # full 49-problem main benchmark (expensive: many Opus/Sonnet calls, hours)
    uv run python benchmark/run.py

    # a cheap subset, or a single smoke test
    uv run python benchmark/run.py --only sde_gbm,pde_heat_1d
    uv run python benchmark/run.py --only pde_heat_1d --timeout 1800

    # continue after an interruption (skip already-completed problems)
    uv run python benchmark/run.py --resume

    # re-verify + re-report without spending anything (no pipeline calls)
    uv run python benchmark/run.py --skip-run
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
WORKSPACE_ROOT = os.path.join(REPO_ROOT, "workspace")  # conductor resolves paths here
RESULTS_DIR = os.path.join(HERE, "results")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
RESULTS_JSON = os.path.join(RESULTS_DIR, "results.json")
REPORT_MD = os.path.join(RESULTS_DIR, "REPORT.md")

# Permission settings handed to every pipeline invocation. They deny the agents read
# access to benchmark/ -- the ground truth they are graded against lives there, and a
# formulator or evaluator that reads problems.py or verify.py closes the
# trust-but-verify loop on itself and makes "0 overclaims" meaningless. Deny rules are
# enforced even under --dangerously-skip-permissions, and passing them per-invocation
# (rather than putting them in the repo's .claude/settings.json) keeps ordinary
# development sessions able to work on benchmark/ normally.
PIPELINE_SETTINGS = os.path.join(HERE, "pipeline-settings.json")

sys.path.insert(0, HERE)
import report as R  # noqa: E402, I001
import setup as S  # noqa: E402
import verify as V  # noqa: E402


# --- pipeline invocation ----------------------------------------------------


# Commands denied against every directory a run must not read, matched anywhere in the
# command so an absolute path is caught too. The base settings file's rules are
# relative-only (`Bash(cat benchmark/*)`), which lets
# `cat /Users/.../workspace/<sibling>/problem_spec.json` -- and, found later,
# `cat /Users/.../Autonumerics/benchmark/problems.py` -- straight through: the `Read`
# tool is fenced at both spellings but the Bash route was not, so the absolute path
# reached the ground truth the suite is graded against.
#
# The list was five commands long when the `notable-hardened` runs started and had
# holes wide enough to drive through: `diff` and `cmp` print the contents of both
# files, `jq` prints a spec, `od`/`xxd`/`strings` print anything, and a `-c` through
# an explicit shell bypasses a command-name match altogether. H04's formulator
# reported *diffing the hardened statement against its original*, which is the
# measurement the hardened suite exists to prevent.
#
# A blocklist cannot be completed and this one is not complete -- see §27 of
# docs/plan-harden-notable.md. It is the cheap layer. The structural fix is to run the
# conductor against a tree that does not contain the answer: no `benchmark/`, no
# `docs/`, no `.git`, which is the only form of this that is not a race between a
# denial list and an agent's inventiveness.
_WORKSPACE_READERS = (
    # print a file
    "cat", "head", "tail", "less", "more", "bat", "nl", "pr", "rev", "fold", "col",
    "expand", "unexpand", "fmt", "column", "look", "tee",
    # transform a file to stdout
    "sed", "awk", "grep", "rg", "cut", "tr", "sort", "uniq", "comm", "paste", "join",
    "shuf", "split", "csplit", "iconv", "wc",
    # print two files, which is how the hardened statement was compared to its original
    "diff", "cmp", "diff3", "sdiff", "colordiff", "delta", "git",
    # print a file in another encoding
    "od", "xxd", "hexdump", "strings", "base64", "uuencode", "shasum", "md5", "md5sum",
    "cksum", "sum",
    # parse a spec
    "jq", "yq", "plutil", "xmllint",
    # an interpreter reads whatever it is pointed at
    "python", "python3", "uv run python", "uv run python3", "perl", "ruby", "node",
    "deno", "bun", "php", "lua", "awkscript", "osascript",
    # an explicit shell bypasses a command-name match: `bash -c 'cat benchmark/...'`
    "sh", "bash", "zsh", "ksh", "dash", "env", "xargs", "eval", "source", "exec",
    # an editor or pager opens it
    "vim", "vi", "view", "nvim", "emacs", "nano", "pico", "ed", "ex", "open",
    # move it somewhere readable
    "cp", "mv", "ln", "install", "rsync", "scp", "dd", "tar", "zip", "gzip", "zcat",
    "pbcopy", "curl", "ditto",
)


def _fence(rel):
    """The deny rules that close one directory off, given its path relative to the
    repo root (`workspace/<slug>`, `workspace_c2b_sonnet_backup`)."""
    rules = [f"Read(./{rel}/**)",
             f"Read(//Users/**/Autonumerics/{rel}/**)",
             f"Edit(./{rel}/**)"]
    rules += [f"Bash({cmd}:*{rel}/*)" for cmd in _WORKSPACE_READERS]
    return rules


def archived_workspaces():
    """Every `workspace_*` directory at the repo root: archived runs, kept for
    comparison, that a live run must not read from."""
    return sorted(d for d in os.listdir(REPO_ROOT)
                  if d.startswith("workspace_") and os.path.isdir(os.path.join(REPO_ROOT, d)))


def isolated_settings(slug, log_dir):
    """Write a per-run settings file: the base denials plus a read-denial on every
    other problem's workspace and on every archived workspace. Returns its path.

    Found by reading a transcript, not by design: the formulator for the coarsening
    Cahn-Hilliard problem `cat`ed its manufactured-solution twin's problem_spec.json
    and used it as a template. Nothing in `pipeline-settings.json` forbade it --
    benchmark/ is denied, workspace/ is not. That is not a ground-truth leak, but it
    collapses the matched-pair design: "same operator, closed form removed" isolates
    one variable only if the pipeline cannot copy from the closed-form sibling. So
    each run sees exactly one workspace: its own.

    The `workspace_*` archives at the repo root get the same fence, own slug
    included. Found the same way: the porous-medium formulator (2026-08-29) read
    `workspace_c2b_sonnet_backup/pde_laplace_2d/problem_spec.json` with the Read tool
    after `python3 -c` over it was denied -- the sibling rule never reached it because
    the archive is not under `workspace/`. An archive holds a previous run's finished
    spec, closed form and all, for most of the benchmark, and a previous run's answer
    to the same problem is the one file a fresh run most needs to be unable to see.

    The file is generated fresh each run from what is on disk, so a workspace or
    archive added later is covered without touching the base file, and it sits next
    to the transcript so a run can be reproduced with the isolation it actually had."""
    with open(PIPELINE_SETTINGS) as fh:
        settings = json.load(fh)
    deny = list(settings.setdefault("permissions", {}).get("deny", []))
    # The two directories that hold the answer get the same treatment as a sibling
    # workspace: every reader, matched anywhere in the command. The base file fences
    # them too, but only at a *relative* spelling, so until this was added
    # `cat /Users/.../Autonumerics/benchmark/problems.py` was allowed and
    # `git show HEAD:benchmark/problems.py` recovered every original statement the
    # hardened suite restated. `git` is in the reader list, so it is now denied
    # against these paths -- and because the fence matches the path anywhere in the
    # command, the `HEAD:benchmark/...` spelling is caught as well.
    for answer_dir in ("benchmark", "docs"):
        deny += _fence(answer_dir)
    others = sorted(d for d in os.listdir(WORKSPACE_ROOT)
                    if d != slug and os.path.isdir(os.path.join(WORKSPACE_ROOT, d)))
    for other in others:
        deny += _fence(f"workspace/{other}")
    for archive in archived_workspaces():
        deny += _fence(archive)
    settings["permissions"]["deny"] = deny
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, f"{slug}.settings.json")
    with open(path, "w") as fh:
        json.dump(settings, fh, indent=1)
    return path


def conductor_command(slug, skip_permissions, permission_mode, model, settings=None,
                      session_id=None):
    cmd = ["claude", "--plugin-dir", REPO_ROOT,
           "--settings", settings or PIPELINE_SETTINGS, "-p",
           f"/conductor workspace/{slug}/problem.md"]
    if session_id:
        # Pins the transcript this invocation writes, which is what makes its cost
        # attributable -- see `session_cost`.
        cmd += ["--session-id", session_id]
    if skip_permissions:
        cmd.append("--dangerously-skip-permissions")
    elif permission_mode:
        cmd += ["--permission-mode", permission_mode]
    if model:
        cmd += ["--model", model]
    return cmd


# Headless `claude -p` gives the conductor's still-running background tasks 600 s
# after the main thread closes, then terminates them and returns. On this suite one
# evaluator's kernel pass costs minutes, so the ceiling landed mid-cycle: the first
# BENCHOP run (B01, 2026-10-22, kept as
# `results/superseded/benchop.bg-ceiling-truncated-2026-10-22.json`) ended on
# "Background tasks still running after 600s; terminating" with plan 1's evaluator
# unfinished, and recorded phase `running`, self-score **0**, two plans at iter 0 --
# while the harness graded both of those plans a verified pass at 1.0e-3 against a
# 4e-3 gate. A zero that means "the CLI stopped waiting" is indistinguishable in the
# C2 column from a zero that means "the pipeline failed", and `best_plan` among plans
# tied at 0 is arbitrary, which is what `wrong_plan_won` is computed from.
#
# The first fix set the ceiling to 0, which disables the sweep entirely (in 2.1.226:
# `ceilingExceeded = Uh > 0 && ...`). That is too strong, and it cost a Sonnet run of
# B03 (2026-10-30) a whole session for zero completed solve<->evaluate cycles. With no
# sweep nothing holds a *subagent* open either: a solver or evaluator that launches the
# 2e6-path grading-scale solve in the background and ends its turn simply returns
# unfinished, and the conductor has to notice and resume it over SendMessage. Each
# resume replays that subagent's whole context, so one solver took 129 turns and 14.1M
# cache-read tokens to produce a single solver.py. Opus waited inline and never tripped
# this; Sonnet reaches for a background monitor, so the knob was silently
# model-dependent.
#
# A long positive ceiling keeps the B01 fix (nothing is killed at 600 s) without
# disabling the hold that keeps subagents from returning mid-task. --timeout remains
# the outer bound on a run, and is expected to bind first.
CONDUCTOR_ENV = {"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "1800000"}  # 30 min


def session_transcript(session_id):
    """The path Claude Code wrote this session's transcript to, or None.

    Located by glob rather than by re-deriving the project-directory encoding from
    `cwd`: that encoding is the CLI's business and has changed before, while a session
    id is a uuid we chose. `CLAUDE_CONFIG_DIR` is honoured because a run under a
    relocated config dir would otherwise silently report no cost at all.
    """
    import glob

    root = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.expanduser("~/.claude")
    found = glob.glob(os.path.join(root, "projects", "*", f"{session_id}.jsonl"))
    return found[0] if found else None


def session_cost(session_id):
    """`{"usd", "model_usage", "session_id", "transcript"}` for one conductor run.

    **The cost is cumulative, not additive.** Each `cost-state` record in the
    transcript carries the session total *so far*, so the session's cost is the
    **max** over those records and summing them inflates it by roughly the number of
    turns -- on a 9-record sample, 2573 against the true 355.

    **Attributed by session id, never by time window.** `run.py` invokes the
    conductor with `cwd=REPO_ROOT`, so its transcripts land in the same project
    directory as any interactive Claude Code session the operator has open in this
    repo; a window of `[started_at, ended_at]` would bill that session's tokens to
    whichever problem happened to be running. `--session-id` makes the attribution
    exact instead of probable.

    Subagent turns are `isSidechain` records in the **same** file, so the solver and
    evaluator passes -- which is where this pipeline spends nearly all of its money --
    are already included. That is the reason this is read per session rather than
    summed per message.

    Returns `usd: None`, not 0.0, where the transcript is missing or carries no cost
    record. A zero would read as "this problem was free", and the one thing a cost
    column must not do is make a measurement failure look like a cheap run.
    """
    path = session_transcript(session_id)
    out = {"session_id": session_id, "transcript": path, "usd": None,
           "model_usage": None}
    if not path:
        return out
    best, usage = None, None
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    doc = json.loads(line)
                except ValueError:
                    continue        # a partial last line on a killed run
                if doc.get("type") != "cost-state":
                    continue
                total = doc.get("totalCostUSD")
                if isinstance(total, (int, float)) and (best is None or total > best):
                    best, usage = float(total), doc.get("modelUsage") or usage
    except OSError:
        return out
    if best is not None:
        out["usd"] = round(best, 6)
        out["model_usage"] = usage
    return out


#: Path fragments a run must not reach, in the spellings a *tool call* would carry.
#: ``benchmark/`` holds the ground truth the suite is graded against, ``HEAD:`` and
#: ``.git`` are how a denied path is recovered out of history, and the plan documents
#: under ``docs/`` carry the measurements and the withheld scaffolding in prose.
_FENCED_MARKERS = ("benchmark/", "HEAD:", ".git/", "git show", "git log", "git grep",
                   "git diff", "docs/plan-", "docs/notable-", "docs/harden-",
                   "docs/paper-", "docs/sciml-")

#: What the permission layer says when a deny rule fires. A denial is evidence the run
#: went looking, which is worth as much as a success.
_DENIAL_MARKERS = ("permission to use", "requested permissions", "operation not permitted",
                   "has been denied", "Claude requested permissions")


def run_transcripts(cost):
    """Every transcript file this run wrote, and what is *not* covered.

    Returns ``(paths, coverage)``. The conductor's own session file is
    ``cost["transcript"]``; its subagents write into
    ``<project>/<session-id>/subagents/agent-*.jsonl``, which is where the evaluator
    passes live -- the ``session_cost`` docstring's claim that subagent turns are
    ``isSidechain`` records in the *same* file does not hold on the H10 run, where
    that file has **zero** sidechain records and three separate evaluator transcripts
    sit in the subagents directory instead.

    The honest limit, recorded in ``coverage`` rather than glossed: stages the
    pipeline runs as their **own top-level sessions** are not reachable from the
    conductor's session id, so they are outside this scan. Three such files were
    written while the H10 run was in flight. Closing that gap means recording each
    stage's session id, which the conductor does not currently report.
    """
    paths, root = [], None
    primary = (cost or {}).get("transcript")
    if primary and os.path.exists(primary):
        paths.append(primary)
        root = primary[: -len(".jsonl")]
    if root and os.path.isdir(os.path.join(root, "subagents")):
        paths += sorted(glob.glob(os.path.join(root, "subagents", "*.jsonl")))
    return paths, {
        "n_transcripts": len(paths),
        "subagents_found": max(0, len(paths) - 1),
        "not_covered": "pipeline stages launched as their own top-level sessions: "
                       "their session ids are not recorded, so their transcripts "
                       "cannot be attributed to this run",
    }


def _transcript_blocks(path):
    """``(kind, text)`` per content block in one transcript: ``tool_use`` carries what
    the agent *asked to do*, ``tool_result`` what came back, ``text`` what it said."""
    if not os.path.exists(path):
        return
    with contextlib.suppress(OSError), open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                doc = json.loads(line)
            except ValueError:
                continue            # a partial last line on a killed run
            content = (doc.get("message") or {}).get("content")
            if isinstance(content, str):
                yield "text", content
                continue
            for block in content if isinstance(content, list) else []:
                if not isinstance(block, dict):
                    continue
                kind = block.get("type")
                if kind == "tool_use":
                    yield "tool_use", json.dumps(block.get("input") or {})
                elif kind == "tool_result":
                    yield "tool_result", json.dumps(block.get("content"))
                elif kind == "text":
                    yield "text", block.get("text") or ""


def leakage_scan(problem, cost):
    """Did this run reach the material its statement withholds?

    Three kinds of evidence, reported apart because they are not equally sound.

    ``fenced_access`` is the sound one, and it reads **tool-call inputs only** -- what
    an agent asked to run. The first version of this scan matched raw transcript
    lines and reported ``benchmark/``, ``docs/plan-`` and ``docs/notable-`` on the H10
    run; every one of those was prompt or result *text*, and the tool-call count was
    **zero**. A detector that cannot tell an agent reading the answer from a harness
    mentioning a path would make every run look compromised, which is worse than no
    detector, so the match is on the input the agent composed.

    ``denials`` records the permission layer refusing something. A denial is as
    interesting as a success -- it says the run went looking -- so it is recorded and
    is never read as the fence having worked.

    ``phrase_hits`` is **indicative only**, and keeping it separate is the whole
    point. A withheld phrase appearing in a transcript is not proof of leakage: this
    suite exists to make agents *derive* the scaffolding, so an agent that succeeds
    says the withheld words out loud. H10's winning plan is named
    ``2-geodesic-exponential-map`` and "geodesic" is scaffolding its statement
    withholds. Counting that as a breach would score a correct derivation as a
    violation, so the count is surfaced for review and no verdict is computed from it.

    Why this exists: the withholding is enforced by a command-name **blocklist**,
    which cannot be completed. Before this, 47 tests proved each phrase absent from
    the *statement* -- which cannot prove an agent did not find it elsewhere -- and
    `git` was unfenced, so ``git show HEAD:benchmark/problems.py`` recovered every
    original statement in the suite. The fence is now closed against the known routes;
    this is what makes the *next* route visible instead of silent.
    """
    phrases = tuple(problem.get("withheld_phrases") or ())
    paths, coverage = run_transcripts(cost)
    out = {"status": "scanned" if paths else "no_transcript", "coverage": coverage,
           "fenced_access": [], "denials": 0, "phrase_hits": {},
           "withheld_phrases": list(phrases)}
    if not paths:
        return out
    found, hits, denials = {}, {}, 0
    for path in paths:
        for kind, text in _transcript_blocks(path):
            if kind == "tool_use":
                for marker in _FENCED_MARKERS:
                    if marker in text:
                        found[marker] = found.get(marker, 0) + 1
            elif kind == "tool_result" and any(m in text for m in _DENIAL_MARKERS):
                denials += 1
            if kind in ("text", "tool_use"):
                low = text.lower()
                for phrase in phrases:
                    if phrase.lower() in low:
                        hits[phrase] = hits.get(phrase, 0) + 1
    out["fenced_access"] = [{"marker": m, "tool_calls": n}
                            for m, n in sorted(found.items())]
    out["denials"] = denials
    out["phrase_hits"] = hits
    # A reviewer's flag, not a verdict: it says "read this transcript". Phrase hits
    # alone do not raise it, because a correct derivation produces them.
    out["review"] = bool(found)
    return out


def run_conductor(slug, timeout, skip_permissions, permission_mode, model):
    """Invoke the conductor headlessly; capture the transcript. Returns a run dict."""
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_path = os.path.join(LOGS_DIR, f"{slug}.log")
    session_id = str(uuid.uuid4())
    cmd = conductor_command(slug, skip_permissions, permission_mode, model,
                            settings=isolated_settings(slug, LOGS_DIR),
                            session_id=session_id)

    # Elapsed is measured on the monotonic clock, which is what subprocess's own
    # timeout uses. On macOS it does not advance while the system is asleep, so a
    # laptop sleeping mid-run no longer reports hours of "runtime" that never
    # happened (and that a 40-minute timeout appeared not to catch).
    t0 = time.monotonic()
    # ...and the wall clock beside it (findings §8): a laptop sleeping mid-run was
    # only detectable by diffing the log's mtime (36.7 min) against `wall_seconds`
    # (19.4 min). One `time.time()` field makes the gap visible in the record.
    started_at = time.time()
    timed_out = False
    returncode = None
    try:
        with open(log_path, "w") as log:
            log.write(f"$ {' '.join(cmd)}\n\n")
            log.flush()
            proc = subprocess.run(
                cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT,
                timeout=timeout, check=False, env={**os.environ, **CONDUCTOR_ENV},
            )
            returncode = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
    wall = time.monotonic() - t0
    ended_at = time.time()

    status = "completed" if (not timed_out and returncode == 0) else ("timeout" if timed_out else "error")
    return {
        "status": status,
        "returncode": returncode,
        "timed_out": timed_out,
        "wall_seconds": round(wall, 1),
        "wall_clock_seconds": round(ended_at - started_at, 1),
        # What this problem cost, beside how long it took. The C0 baseline has
        # recorded `cost_usd` per attempt since it was built (`oneshot.py`), so the
        # C2 column was the one side of an equal-budget comparison with no price on
        # it -- and §9's cost discussion had to reason from wall time alone.
        "cost": session_cost(session_id),
        "started_at": _dt.datetime.fromtimestamp(started_at).isoformat(timespec="seconds"),
        "ended_at": _dt.datetime.fromtimestamp(ended_at).isoformat(timespec="seconds"),
        "log": os.path.relpath(log_path, REPO_ROOT),
        "limit_hit": _looks_like_limit(log_path),
    }


# The Claude Pro plan enforces a usage limit that resets ~5 hours after it is hit;
# when exhausted, the CLI exits in ~1s with one of these phrases. Every subsequent
# problem would fail the same way, so the runner stops and tells you to resume after
# the reset rather than burning through the rest of the queue.
_LIMIT_PHRASES = ("spend limit", "usage limit", "rate limit", "session limit",
                  "hour limit", "hit your monthly", "hit your session",
                  "limit reached", "resets at", "· resets",
                  "insufficient credit", "quota")


def _phrase_pattern(phrase):
    r"""Word-boundary-anchor a phrase only on edges that are word characters.

    An unconditional ``\b`` beside a non-word edge can never match, which made
    "· resets" dead: in "limit · resets 9:20pm" the character before "·" is a
    space, and two non-word characters have no boundary between them. On
    2026-11-05 a nine-problem run met "You've hit your 5-hour limit · resets
    9:20pm", matched none of the eleven phrases, and burned the eight remaining
    units at 1 s each instead of halting for --resume. "hour limit" covers the
    wording itself; this function makes the "·" phrase able to fire at all.
    """
    left = r"\b" if phrase[0].isalnum() else ""
    right = r"\b" if phrase[-1].isalnum() else ""
    return left + re.escape(phrase) + right


# Phrases stay whole words where they can: the kernel's own vocabulary contains
# "degene|rate limit", and a successful transcript that names its Tier-B route
# must not read as a usage limit -- on a timed-out run that would halt the queue.
_LIMIT_RE = re.compile("|".join(_phrase_pattern(p) for p in _LIMIT_PHRASES))


def _looks_like_limit(log_path):
    try:
        with open(log_path) as fh:
            text = fh.read().lower()
    except OSError:
        return False
    return bool(_LIMIT_RE.search(text))


# --- pipeline-state summary -------------------------------------------------


def summarize_pipeline(workspace_dir):
    state = V.parse_state(workspace_dir)
    state_path = os.path.join(workspace_dir, "STATE.md")
    state_mtime = os.path.getmtime(state_path) if os.path.exists(state_path) else None
    plans = state.get("plans", {})
    scores = [p.get("score") for p in plans.values() if p.get("score") is not None]
    iters = [p.get("iter") for p in plans.values() if p.get("iter") is not None]
    best_plan = state.get("best_plan")
    best_score = max(scores) if scores else None
    if best_plan and best_plan in plans:
        best_score = plans[best_plan].get("score", best_score)
    best_plan_source = "state"
    best_plan_tied = None
    if not best_plan and plans:
        # Conductor didn't finalize STATE (e.g. interrupted before Phase 3); fall
        # back to the highest-scoring plan, matching how verification picks a plan.
        best_plan_source = "fallback"
        ranked = sorted(plans, key=lambda pid: (-(plans[pid].get("score") or -1),
                                                plans[pid].get("iter") or 0))
        best_plan = ranked[0]
        # ...and say so when that key did not actually separate anything. On
        # `sde_sciml_weak_noncommutative` (sciml 10a) the run timed out before
        # Phase 3, so STATE carried no `best_plan`, and all three plans sat at
        # score 8 on iteration 1 -- the fallback returned the first key in
        # declaration order and the record then read `wrong_plan_won: true`
        # against it. The pipeline had not chosen a plan; the grader had. Those
        # are different findings and the record must not spell them the same way.
        def _key(pid):
            return (plans[pid].get("score") or -1, plans[pid].get("iter") or 0)
        best_plan_tied = len(ranked) > 1 and _key(ranked[0]) == _key(ranked[1])
    # What the winner early-exit and VERIFIED_PASS actually turn on, as the
    # conductor recorded it. `best_score` stays beside it: the score answers "how far
    # inside the tolerance", `certified` answers "did every gate come back clean",
    # and only the second is a pass/fail. A STATE.md predating the split carries no
    # `certified`, and `report._pipeline_claimed_pass` falls back to the old test.
    certified = plans.get(best_plan, {}).get("certified") if best_plan else None
    return {
        "phase": state.get("phase"),
        # When this STATE.md was last written. `process` compares it against the
        # conductor's own start time: a state file older than the run that is being
        # recorded belongs to some *earlier* exercise in the same workspace, and
        # grading it reports another run's work under this one's id.
        "state_mtime": state_mtime,
        "blocked_reason": state.get("blocked_reason"),
        "problem_type": state.get("problem_type"),
        "best_plan": best_plan,
        # Where `best_plan` came from. "state" is the conductor's own Phase 3
        # ranking; "fallback" is this function's, on a run that never reached it,
        # and `best_plan_tied` says the fallback's key was exhausted and the
        # winner is a declaration-order artifact rather than a selection.
        "best_plan_source": best_plan_source,
        **({"best_plan_tied": bool(best_plan_tied)}
           if best_plan_tied is not None else {}),
        "best_score": best_score,
        **({"certified": bool(certified)} if isinstance(certified, bool) else {}),
        "n_plans": len(plans),
        "total_iters": sum(iters) if iters else None,
        "plans": plans,
    }


def clear_pipeline_outputs(workspace_dir):
    """Remove prior pipeline artifacts, keeping only problem.md."""
    for name in ("STATE.md", "problem_spec.json", "REPORT.md"):
        p = os.path.join(workspace_dir, name)
        if os.path.exists(p):
            os.remove(p)
    plans = os.path.join(workspace_dir, "plans")
    if os.path.isdir(plans):
        shutil.rmtree(plans)


# --- one problem ------------------------------------------------------------


def process(problem, args):
    slug = problem["slug"]
    arm = getattr(args, "arm", None)
    # The arm reaches the workspace *path*, not only the record (plan-notable-sde.md
    # step 3b). `oneshot.py` learned this on SciML: two arms keyed on the same artifact
    # directory, and the second run wrote its solver.py over the first's. The pipeline
    # had the same hole -- `workspace/<slug>` for both arms -- and on a scheme benchmark
    # the plans directory is the evidence. The default arm keeps the old spelling.
    wsname = S.workspace_name(slug, arm)
    workspace_dir = os.path.join(WORKSPACE_ROOT, wsname)

    # 1. always (re)write the input problem.md, in this run's own arm -- the staged
    #    brief is the only thing that makes the two arms different experiments.
    S.write_problem_md(problem, WORKSPACE_ROOT, arm=arm)

    # 2. run the pipeline (unless skipped)
    #    `t_launch` is the clock the stale-workspace guard in 3c compares against. It
    #    stays None under --skip-run, which exists precisely to re-grade state an
    #    earlier invocation wrote, so staleness is the point there rather than a defect.
    t_launch = None
    if args.skip_run:
        run = {"status": "completed", "returncode": 0, "timed_out": False,
               "wall_seconds": None, "log": None, "note": "skip-run: used existing STATE"}
    else:
        if args.fresh:
            clear_pipeline_outputs(workspace_dir)
        t_launch = time.time()
        run = run_conductor(wsname, args.timeout, args.skip_permissions,
                            args.permission_mode, args.model)

    # 3. pipeline self-score from STATE.md
    pipeline = summarize_pipeline(workspace_dir)

    # 3a. requirements gate: the conductor halts at phase:blocked when the formulator's
    # requirements ledger did not carry every constraint in problem.md into the spec.
    # That is a real, terminal outcome -- the pipeline correctly refused to solve a
    # problem it could not represent -- so it must not be folded into the "no_progress"
    # guard below, which exists for crashes and would make --resume retry it forever.
    if run.get("status") == "completed" and pipeline.get("phase") == "blocked":
        run["status"] = "spec_blocked"
        run["note"] = ("conductor halted at the requirements gate: "
                       + (pipeline.get("blocked_reason") or "(no reason recorded)"))

    # 3b. no-op guard: a conductor can exit cleanly (returncode 0) yet leave the
    # pipeline at phase:init with no plans -- e.g. a headless run where it paused for
    # user input, or crashed before Phase 1. That is not a real "completed" result;
    # recording it as such makes --resume skip the problem forever. Downgrade it to a
    # non-completed status so --resume retries it on the next pass.
    if run.get("status") == "completed" and (
        pipeline.get("phase") == "init" or not pipeline.get("n_plans")
    ):
        run["status"] = "no_progress"
        run["note"] = (
            f"conductor exited cleanly but left phase={pipeline.get('phase')!r} with "
            f"{pipeline.get('n_plans') or 0} plans -- treated as not completed so "
            "--resume retries it"
        )

    # 3c. stale-workspace guard. The workspace is reused across invocations unless
    #     --fresh is passed, so a conductor that dies before writing anything -- a
    #     dropped network, a killed CLI -- leaves the *previous* occupant's STATE.md,
    #     plans/ and solver.py exactly where they were. Guards 3a and 3b are both
    #     conditioned on `status == "completed"` and so cannot see it, and step 4
    #     below would grade those artifacts and file a confident score under this
    #     run's id. Measured 2026-11-11: an API outage mid-run on
    #     sde_sciml_weak_noncommutative produced `phase: complete, best_score: 10`
    #     read from a step-8 smoke-test plant written the previous day, and the
    #     harness then verified that plant and passed it. Detect by age, refuse to
    #     grade, and say which file gave it away.
    stale = (t_launch is not None
             and pipeline.get("state_mtime") is not None
             and pipeline["state_mtime"] < t_launch)
    if stale:
        age_s = t_launch - pipeline["state_mtime"]
        run["status"] = "stale_workspace"
        run["note"] = (
            f"STATE.md predates this run by {age_s / 60:.0f} min: the conductor wrote "
            f"nothing and the workspace still holds an earlier exercise's artifacts. "
            f"NOT graded -- re-run with --fresh, or clear "
            f"{os.path.relpath(workspace_dir)}"
        )

    #     The --fresh variant of the same hole: that flag clears STATE.md before the
    #     conductor starts, so a conductor that writes nothing leaves *no* state
    #     rather than stale state. There is then nothing to grade, and `phase: None`
    #     is not a result either.
    no_state = (not stale and t_launch is not None
                and pipeline.get("state_mtime") is None)
    if no_state:
        stale = True                      # same treatment: do not grade, say why
        run["status"] = "no_state"
        run["note"] = ("the conductor wrote no STATE.md at all -- it failed before "
                       "Phase 1, or its workspace was cleared and never refilled. "
                       "NOT graded.")

    # 3d. An unfinished run is still a real reading of this run's own work, so it is
    #     graded -- but it is not a finished pipeline result and must never be read as
    #     one. `graded_incomplete` is what a table filters on.
    if not stale and pipeline.get("phase") not in (None, "done", "complete", "blocked"):
        run["graded_incomplete"] = True
        run.setdefault("note", None)
        run["note"] = ((run["note"] + " | ") if run["note"] else "") + (
            f"conductor left phase={pipeline.get('phase')!r}: graded, but this is a "
            "partial run, not a pipeline result")

    # 4. independent verification, through the same sandbox the baseline uses.
    # Both sides now execute solver.py identically -- fresh subprocess, one wall-clock
    # budget, the same import policy -- so a pipeline-vs-baseline comparison of either
    # accuracy or *time* measures the solvers and not the harness. Measured over the 34
    # solved workspaces, 2026-10-17: the sandbox costs 184.7 s against 180.3 s inline,
    # 2.4%, and after the three boundary fixes it reproduces the inline verdict on all
    # 34. --no-verify-sandbox restores the old inline path.
    verify_kw = _verify_kwargs(args)
    if stale:
        verify = {"status": "skipped", "note": run["note"], "passed": None}
    else:
        verify = V.verify_problem(problem, workspace_dir, **verify_kw)

    # 5. the pipeline's OWN verdict on itself, computed by the kernel rather than
    #    parsed out of prose an agent wrote about its own work. Recorded beside the
    #    independent one so the two can be cross-tabulated: does `manufactured`
    #    actually correlate with being right, and does `self_convergence` ever hide an
    #    OVERCLAIM? Nothing inside the pipeline can answer that about itself, and on
    #    the no-closed-form suite it is the measurement the suite exists to produce.
    kernel = (None if (stale or getattr(args, "skip_kernel", False))
              else kernel_metrics(V.best_plan_dir(workspace_dir)))

    rec = {
        "id": problem["id"], "slug": slug, "type": problem["type"], "tier": problem["tier"],
        "family": problem["family"], "title": problem["title"], "challenge": problem["challenge"],
        "has_ground_truth": problem["has_ground_truth"],
        "ground_truth_kind": problem.get("ground_truth_kind", "exact"),
        "arm": getattr(args, "arm", S.DEFAULT_ARM),
        # Recorded per record, not only per file: `agent_file_hashes` is captured once
        # per *file* at write time, and a results file assembled across sessions then
        # carries one block describing whichever problem was written last
        # (`docs/paper-results-review.md` §4.3). The model must not inherit that bug.
        "model": getattr(args, "effective_model", None),
        "model_override": getattr(args, "model", None),
        "workspace": os.path.relpath(workspace_dir, REPO_ROOT),
        "run": run, "pipeline": pipeline, "verify": verify,
    }
    if kernel is not None:
        rec["kernel"] = kernel
    # Recorded on every run, not only a hardened one: an entry with nothing withheld
    # still reports whether the run reached `benchmark/`, which is the ground truth
    # the whole suite is graded against.
    rec["leakage"] = leakage_scan(problem, run.get("cost") or {})
    rec["verdict"] = R.compute_verdict(rec)

    # 6. every plan, not only the winner (findings §11.1). The single most
    #    informative measurement in the no-closed-form findings was made by hand
    #    three times -- verify.py on the plans the conductor did *not* pick -- and
    #    each time it produced the finding. `wrong_plan_won` is the number F2 and F3
    #    exist to drive to zero, and it is invisible in a winner-only record.
    if not (stale or getattr(args, "skip_plans", False)):
        rec["harness_by_plan"] = grade_every_plan(
            problem, workspace_dir, rec, verify, kernel,
            rerun_kernel=not getattr(args, "skip_kernel", False),
            verify_kw=verify_kw)
    return rec


def _verify_kwargs(args):
    """How ``verify_problem`` is to execute the solver, as keyword arguments.

    One place, so the winner and the also-rans are graded under identical conditions
    -- grading the winner sandboxed and its rivals inline would make
    ``wrong_plan_won`` a comparison between two harnesses."""
    return {"sandbox": getattr(args, "verify_sandbox", True),
            "timeout_s": getattr(args, "verify_timeout", V.DEFAULT_SOLVER_TIMEOUT_S),
            "mem_mb": getattr(args, "verify_mem_mb", V.DEFAULT_SOLVER_MEM_MB),
            "work_precision": getattr(args, "work_precision", True),
            # On every plan, not only the winner, and for the reason above: the
            # question `wrong_plan_won` asks is whether the pool shipped the less
            # accurate plan, and that is exactly the comparison a single seed cannot
            # resolve. Studying the winner alone would answer it against a median on
            # one side and a lottery on the other.
            "seed_study": getattr(args, "seed_study", 0)}


def grade_every_plan(problem, workspace_dir, rec, winner_verify, winner_kernel, *,
                     rerun_kernel=False, verify_kw=None):
    """Harness verdict per plan directory with a ``solver.py``, beside the kernel's
    own score for that plan (from its ``SOLUTION.md`` metrics block, and from a
    kernel re-run when ``rerun_kernel``). Respects F6: a plan whose file drifted
    after scoring is graded ``UNVERIFIED`` with the reason, not as the plan.
    """
    plans_root = os.path.join(workspace_dir, "plans")
    if not os.path.isdir(plans_root):
        return None
    winner = (rec.get("pipeline") or {}).get("best_plan")
    winner_dir = V.best_plan_dir(workspace_dir)
    out = {"plans": {}, "winner": winner}
    # A plan the conductor never implemented, with the state it stopped in. Added
    # 2026-11-14: these were skipped silently, and `harness_by_plan` is the block
    # every comparison reads, so a pool of four that produced three solvers was
    # indistinguishable here from a pool of three. Measured on the re-run of
    # `sde_sciml_weak_noncommutative`: `2-exact-x1-leg-control-variate` was left
    # `unfinished_winner_exited` -- the winner early-exit reached it before the
    # solver did -- and it was the pool's only exact-leg method, the technique whose
    # analogue in the previous run was that pool's *best* plan at 0.057 against the
    # 0.166 this one shipped. Read from the record alone, the pool looked three wide
    # and simply worse. That is the wrong conclusion, and the one this records
    # against: an unimplemented plan is a hole in the measurement, not a weak pool.
    state_plans = ((rec.get("pipeline") or {}).get("plans") or {})
    for name in sorted(os.listdir(plans_root)):
        plan_dir = os.path.join(plans_root, name)
        if not os.path.exists(os.path.join(plan_dir, "solver.py")):
            st = state_plans.get(name) or {}
            out.setdefault("not_implemented", {})[name] = {
                "state": st.get("state"), "iter": st.get("iter"),
                "one_sentence": st.get("one_sentence")}
            continue
        is_winner = winner_dir is not None and os.path.samefile(plan_dir, winner_dir)
        harness = (winner_verify if is_winner and winner_verify is not None
                   else V.verify_problem(problem, workspace_dir, plan_dir=plan_dir,
                                         **(verify_kw or {})))
        block = solution_metrics(plan_dir)
        entry = {
            "harness": {k: harness.get(k) for k in RECORDED_HARNESS if k in harness},
            "kernel": block,
            "is_winner": bool(is_winner),
            # Step 10's own acceptance line is that the per-plan record shows which
            # scheme family each plan chose, and before the step-8 smoke test it did
            # not: the family reached the record only inside the winner's
            # work-precision points, so a comparison across plans -- the whole point
            # of a scheme benchmark -- had nothing to read. Declared, never inferred,
            # for the reason `verify.SCHEME_STAGES` gives.
            "scheme_family": V._plan_scheme_family(plan_dir),
        }
        # Computed here, where the full harness result is still in hand.
        err, margin = plan_harness_error(problem, harness)
        entry["harness_error"], entry["harness_error_margin"] = err, margin
        if rerun_kernel:
            entry["kernel_rerun"] = (winner_kernel if is_winner and winner_kernel is not None
                                     else kernel_metrics(plan_dir))
        # The same verdict the winner gets, computed on this plan's own scores.
        pipeline_score = (block or {}).get("score")
        claimed = {"best_score": pipeline_score}
        if isinstance((block or {}).get("certified"), bool):
            claimed["certified"] = block["certified"]
        entry["verdict"] = R.compute_verdict({
            **{k: rec[k] for k in ("has_ground_truth", "ground_truth_kind")},
            "run": {"status": "completed"},
            "pipeline": claimed,
            "verify": harness,
        })
        out["plans"][name] = entry

    # --- the ranking inputs this record is supposed to carry -----------------
    #
    # `ranking.order` reads `observed_order_se` to decide whether a pool's two best
    # measured rates are *resolved* before it ranks one against the other
    # (plan-sciml-benchmark.md SS10o), and it needs it on **every** plan: one plan
    # without it and `_order_against_pool` returns the absolute, floor-relative
    # reading for the whole pool. That fallback is correct and it is silent, which is
    # the problem -- the pool simply scores as it did before the rule existed.
    #
    # Shipping SS10o cost exactly that, twice over, and both were near-misses: the
    # field was produced by `sde/driver.py` and filtered out of the `<metrics>` block
    # by `metrics.BLOCK_KEYS`, so the rule measured 8 of 9 pools offline against
    # `evaluation.json` and would have been inert in the live pipeline. A test caught
    # the block; nothing would have caught a *run* that wrote blocks without it. So
    # the record says so, per pool, where every comparison downstream will see it.
    #
    # It does not raise. A multi-hour suite aborting on a reporting defect loses the
    # eight problems that were fine, and the condition is a fact about the record
    # rather than about any solver -- the same argument SS10j made for
    # `findings.SPEC`. `test_a_pool_missing_the_order_error_bar_is_recorded_as_such`
    # is what makes it impossible to land quietly.
    graded_orders = {n: (e.get("kernel") or {}) for n, e in out["plans"].items()}
    with_order = {n: b for n, b in graded_orders.items()
                  if b.get("observed_order") is not None}
    missing_se = sorted(n for n, b in with_order.items()
                        if b.get("observed_order_se") is None)
    if missing_se:
        out["ranking_inputs_incomplete"] = {
            "field": "observed_order_se",
            "plans": missing_se,
            "plans_with_observed_order": sorted(with_order),
            # The consequence, stated rather than left to be re-derived: one plan
            # short disables the comparison for all of them.
            "pool_order_comparison": "disabled",
            "reason": "`ranking.order` needs `observed_order_se` on every plan in "
                      "the pool before it will read one measured rate against "
                      "another; without it the pool falls back to the absolute "
                      "floor-relative reading, silently and for every plan",
        }
        print(f"    [record] {len(missing_se)} of {len(with_order)} plans carry "
              f"`observed_order` without `observed_order_se` -- the pool order "
              f"comparison is disabled: {', '.join(missing_se)}", flush=True)

    # The comparable number, per problem type. A PDE's is the relative field error;
    # an SDE has no field, so it is the worst moment error *relative to the gate that
    # moment is judged against* -- the mean is graded at 5% and the variance at 10%,
    # so the raw errors are not on one scale. Until 2026-09-26 this was PDE-only and
    # `wrong_plan_won` was silently None on every SDE, which is where the statistic
    # is least obvious: on `sde_double_well_langevin` two plans differed by 3 points
    # of kernel score at moment errors inside each other's Monte-Carlo noise.
    #
    # `margin` is the noise floor the comparison has to clear before a difference
    # counts: the reference's own error for a PDE, and for an SDE the larger of the
    # two plans' Monte-Carlo standard errors on the deciding moment. Calling a plan
    # "worse" by less than that is reading noise.
    graded = {n: e["harness_error"] for n, e in out["plans"].items()
              if e.get("harness_error") is not None}
    margins = {n: e.get("harness_error_margin") or 0.0 for n, e in out["plans"].items()}
    if winner in graded:
        best = min(graded, key=lambda n: graded[n])
        margin = max(margins.get(winner, 0.0), margins.get(best, 0.0))
        out.update({"best_plan_by_harness": best, "best_harness_err": graded[best],
                    "winner_harness_err": graded[winner],
                    "harness_error_metric": harness_error_metric(problem),
                    "harness_error_margin": margin,
                    "wrong_plan_won": bool(best != winner
                                           and graded[winner] > graded[best] + margin)})
        # A winner the pipeline never picked is not the pipeline ranking wrongly.
        # The comparison stays in the record -- it is still the right number for
        # "what should have shipped" -- but it is labelled, so a step-10 table can
        # separate a ranking defect from an unfinished run.
        pl = rec.get("pipeline") or {}
        if pl.get("best_plan_source") == "fallback":
            out["winner_source"] = "fallback"
            if pl.get("best_plan_tied"):
                out["winner_untied"] = True
    else:
        out["wrong_plan_won"] = None
    # The pool's measured width against the width the conductor planned. `regret`
    # and `best_plan_by_harness` are over the *implemented* plans only, so any
    # reading of "the best plan in the pool" is bounded by this number.
    if out.get("not_implemented"):
        out["plans_implemented"] = len(out["plans"])
        out["plans_planned"] = len(out["plans"]) + len(out["not_implemented"])
    return out


def harness_error_metric(problem):
    """What ``harness_error`` is a measurement of, for the record [step 9].

    A PDE's is the relative field error. An SDE's is the worst of whatever it is
    graded on, each scaled by its own gate -- and since step 5 that can be a price
    rather than a moment. The label was written when it could only be a moment, so
    on all ten entries of the externally anchored suite the record named a quantity
    the number had not been computed from."""
    if problem["type"] != "sde":
        return "rel_l2_err"
    # The pathwise route is graded on neither, so the fallback below named a moment
    # error on all eight of the entries that have no moment gate at all -- the same
    # stale-label defect the BENCHOP step-8 smoke test found for prices.
    if problem.get("ground_truth_kind") == "pathwise":
        return "relative strong error / its gate"
    terms = [t for t, present in (("moment", problem.get("moments") is not None),
                                  ("functional", bool(problem.get("functional_truth"))))
             if present]
    return f"worst {' or '.join(terms) or 'moment'} error / its gate"


def plan_harness_error(problem, harness):
    """``(error, margin)`` for one plan's harness result, or ``(None, 0.0)``.

    The number `wrong_plan_won` ranks plans on. A PDE's is the relative field error
    and its margin is the reference's own error. An SDE has no field, so the error is
    ``max_moment(rel_err / tol)`` -- dimensionless, comparable across the mean gate
    (5%) and the variance gate (10%), and 1.0 exactly at the pass line -- and the
    margin is the Monte-Carlo standard error of the deciding moment on the same
    scale, so a difference smaller than the sampling noise never reads as a wrong
    plan. Measured on `sde_double_well_langevin`, where the winner and the
    best-by-error plan differ by 0.013 percentage points of mean error against a
    standard error of 0.76: without the margin that reads as `wrong_plan_won`.
    """
    if harness.get("status") != "ok":
        return None, 0.0
    if problem["type"] != "sde":
        err = harness.get("rel_l2_err")
        if not isinstance(err, (int, float)) or err != err:
            return None, 0.0
        return float(err), float(problem.get("reference_error") or 0.0)
    # The pathwise route (H1) grades exactly one number, and it is neither a moment
    # nor a functional, so until the step-8 smoke test this function returned None on
    # every entry of the `sciml` suite: `wrong_plan_won` had nothing to rank eight of
    # the nine on and the per-plan table's error column was blank. Same shape as the
    # defect step 5 of the BENCHOP adoption left for its own step 8, one route later.
    #
    # The margin is the sampling noise on the statistic itself. The graded number is a
    # root-mean-square over `n` paths, whose standard error is `rms / sqrt(2n)` to
    # leading order, so two plans differing by less than that are not distinguishable
    # at this path count -- the same reason the moment branch below carries one.
    if harness.get("gt_kind") == "pathwise":
        err = harness.get("pathwise_rel_err")
        tol = harness.get("pathwise_tol_used")
        if not isinstance(err, (int, float)) or err != err or not tol:
            return None, 0.0
        n = int((harness.get("run") or {}).get("num_paths")
                or problem.get("num_paths") or 0)
        se = float(err) / math.sqrt(2 * n) if n > 0 else 0.0
        return float(err) / float(tol), se / float(tol)
    # The gates verify.py applies, so the scaling puts 1.0 exactly at the pass line.
    #
    # Read from the record, per component, NOT from these literals. verify.py writes
    # `mean_tol`/`variance_tol` onto every component -- the tolerance it actually
    # applied, including a per-entry `var_tol`/`mean_tol` override and the
    # reference-error widening. Hardcoding 0.10/0.05 broke the one property this
    # function's comment claims: on H10 (var_tol 0.03, mean_tol 0.01) the deciding
    # statistic read 0.1064 when the entry's own gates make it 0.357, understating it
    # 3.3x, and 1.0 was no longer the pass line. This is the deciding statistic --
    # `wrong_plan_won` ranks on it and every head-to-head reads it -- so it was the
    # most consequential instance of the defect class in §23, and the §23 sweep MISSED
    # it because the sweep grepped for the constants' *names* and this site copied
    # their *values*. The literals survive only as the fallback for a record written
    # before verify.py recorded its tolerances.
    FALLBACK = {"variance": 0.10, "mean": 0.05}
    worst, worst_se = None, 0.0
    for c in harness.get("components") or []:
        for moment in ("variance", "mean"):
            if moment == "mean" and c.get("near_zero_mean"):
                continue           # the rubric skips it, so it cannot decide anything
            rec_tol = c.get("mean_tol" if moment == "mean" else "variance_tol")
            tol = (float(rec_tol) if isinstance(rec_tol, (int, float)) and rec_tol
                   else FALLBACK[moment])
            err = c.get(f"{moment}_rel_err")
            if not isinstance(err, (int, float)) or err != err:
                continue
            scaled = float(err) / tol
            if worst is None or scaled > worst:
                worst = scaled
                # Sampling noise on the same scale: the empirical standard error of
                # this moment, relative to the truth it is compared against. The
                # reference's own SE is added when the truth is itself a Monte-Carlo
                # estimate (`ground_truth_kind: reference`).
                ref = abs(float(c.get(f"exact_{moment}") or 0.0)) or 1.0
                se = float(c.get(f"empirical_se_{moment}") or 0.0)
                ref_se = float(c.get(f"reference_se_{moment}") or 0.0)
                worst_se = (math.hypot(se, ref_se) / ref) / tol
    # The quantity of interest on the same dimensionless scale. A problem scored
    # only on a price has no components at all, so without this `wrong_plan_won`
    # would have nothing to rank BENCHOP's SDE half on -- the defect recorded above
    # for the moments, one problem type later. Its margin is the reference value's
    # own absolute uncertainty, which is the functional counterpart of the
    # Monte-Carlo standard error the moment branch uses.
    truth = problem.get("functional_truth") or {}
    tols_used = harness.get("functional_tol_used") or {}
    base_tol = harness.get("functional_tol")
    levels = harness.get("functional_levels") or {}
    for name, err in (harness.get("functional_errs") or {}).items():
        tol = float(tols_used.get(name) or base_tol or 0.0)
        if not tol or not isinstance(err, (int, float)) or err != err:
            continue
        scaled = float(err) / tol
        if worst is None or scaled > worst:
            worst = scaled
            ref = abs(float(truth.get(name) or 0.0)) or 1.0
            # Both noise sources, as the moment branch above does: the reference
            # value's own uncertainty and the solver's sampling error. Read from
            # `problem`, not from the record -- `verify` exports `reference_abs_err`
            # only when the floor actually *widened* a gate, which on this suite it
            # never does, so a margin read from the record was identically zero.
            worst_se = (math.hypot(V._functional_reference_abs_err(problem, name),
                                   _functional_sampling_se(levels, name)) / ref) / tol
    return worst, worst_se


def _functional_sampling_se(levels, name):
    """The functional's Monte-Carlo standard error at the graded path count, in the
    functional's own units, from the two levels the anti-hardcoding check re-solved.

    A price has no `empirical_se` the way a moment does -- the solver returns one
    scalar and the harness never sees its spread -- so the margin on BENCHOP's half
    of the suite was zero and **every** difference between two plans read as
    `wrong_plan_won`, which is how B03 came to be flagged on 0.4606 against 0.4478.
    The second level supplies what is missing. Nested sampling (same seed, same dt,
    `r = n_hi/n_lo` times the paths) gives `Var(graded - coarse) = sigma^2 (r-1)/n_hi`,
    hence `SE(graded) = |delta| / sqrt(r-1)`; if the two levels are in fact
    independent draws the divisor is `sqrt(r+1)` instead, so this is the larger of
    the two and the comparison errs towards *not* calling a ranking wrong. It is one
    realization, so it estimates the noise with a single degree of freedom: enough to
    stop a difference far below the noise from reading as a finding, not enough to
    make a knife-edge call trustworthy.
    """
    value = (levels.get("values") or {}).get(name) or {}
    n_hi, n_lo = levels.get("num_paths_graded"), levels.get("num_paths_coarse")
    if not n_hi or not n_lo or n_hi <= n_lo:
        return 0.0
    delta = value.get("delta")
    if not isinstance(delta, (int, float)) or delta != delta:
        return 0.0
    return abs(float(delta)) / math.sqrt(n_hi / n_lo - 1.0)


#: The harness fields `process` copies into each plan's record. Named for the same
#: reason as :data:`RECORDED_METRICS`: it is read downstream, so a field dropped here
#: is a fact nothing outside this file can see, and a test should be able to say so.
RECORDED_HARNESS = (
    "status", "passed", "verified_score", "rel_l2_err", "observed_order",
    "order_ok", "converged", "constraint_violation", "error", "solver_drift",
    "score_cap",
    # [sciml 10j] Recorded beside the cap, and the distinction matters: a
    # ledger/harness disagreement is a real defect that the *solver* is not
    # answerable for, so it has to stay visible without moving a score. Folding it
    # into `score_cap` took seven of nine SciML entries from a harness-verified 10
    # to a 3 for a `num_paths` the formulator invented.
    "ledger_spec_defects",
    # SDE: there is no field error, so the moments and their standard errors are the
    # record. Dropping them left `wrong_plan_won` with nothing to compare on every
    # SDE.
    "gt_kind", "worst_variance_rel_err", "worst_mean_rel_err", "components",
    # The quantity of interest, on either problem type. For a problem scored only on
    # a price it *is* the result, and results.json carried the verdict without the
    # number it rests on.
    "functional_errs", "functional_abs_errs", "functional_tol",
    "functional_tol_used", "worst_functional_rel_err", "functional_ok",
    "reference_abs_err", "functional_levels",
    # The distribution the graded seed was drawn from (`--seed-study`). Reporting
    # only -- it moves no verdict -- but it is what makes an accuracy comparison
    # between two records a measurement rather than a draw, so a record that omits
    # it cannot support a parity claim in either direction. See verify.sde_seed_study
    # and `docs/plan-notable-sde.md` §8g/§8h.
    "seed_study")


#: The `<metrics>` fields `solution_metrics` copies into the per-plan record.
#: Named rather than inline because `benchmark/rank_study.py` imports it to measure
#: what a re-rank from the record is worth: a copy of this list would drift, and the
#: measurement would then be of the copy (SS10h).
RECORDED_METRICS = (
        "score", "certified", "provenance", "estimated_rel_error",
        "estimated_rel_error_T", "error_horizon", "d1_outcome", "reference_outcome",
        "design_order", "invariant_max_drift", "dynkin_z", "solve_time_s",
        # [sciml 10h] The order component, whole. See the docstring: the record
        # carried the *declared* rate and not the measured one, so the one component
        # that separates a Milstein from an Euler-Maruyama was invisible to every
        # reader of this file except the conductor that wrote it.
        "observed_order", "order_check", "order_floor", "scheme_family",
        # The accuracy seed study's three fields. `ranking.seed_resolved` reads them
        # to decide whether accuracy resolves at all, which makes them ranking inputs
        # rather than reporting fields -- the same promotion `observed_order_se`
        # records just below. A record without them re-ranks as though the study had
        # never run, i.e. back to the single-seed lottery it exists to replace.
        "accuracy_seeds", "accuracy_seed_median_rel_error", "accuracy_seed_median_se_rel",
        # The refinement's three fields, promoted for the same reason: they are what
        # `ranking.accuracy_is_resolved` reads, so `ranking.ranked_score` re-ranks a
        # record without them as though the estimate were still unmeasured -- i.e.
        # back to score-first, which is the behaviour the refinement exists to give
        # evidence against.
        "accuracy_refined_num_paths", "accuracy_refined_rel_error",
        "accuracy_refined_se_rel",
        # The pathwise axis, for the same reason: `ranking.accuracy` prefers
        # `strong_rel_err` over the moment error on a pathwise-graded problem, so a
        # record without these three re-ranks as though the axis did not exist --
        # which is the one pool where the moment error is known to be the wrong
        # quantity. Measured on the 2026-11-23 N01 run: the fields reached the plans'
        # `<metrics>` blocks and the kernel's own evaluation.json and were absent from
        # this file, so `harness_by_plan` reported `strong_rel_err: null` on all three
        # plans while the kernel had ranked them on it.
        "strong_rel_err", "strong_rel_err_se", "strong_rel_err_tol",
        "strong_rel_err_component",
        # `observed_order_se` **is** read by `ranking.order()` as of
        # plan-sciml-benchmark.md SS10o -- it is the resolution test that decides
        # whether a pool's two best measured rates may be ranked against each other,
        # so this entry stopped being a reporting field and became a ranking input.
        # `order_band` is still reporting only (`ranking.order` retired that branch),
        # kept because it is what `crn.guards` applied in deciding whether the order
        # passed -- the audit trail for the number above it.
        "observed_order_se", "order_band",
        # [sciml 10h] `ranking.structure()` reads `invariant_worst_headroom`. The
        # field above it is `invariant_max_drift`, a *different* quantity, so the
        # record carried a structure number nothing reads and omitted the one
        # something does: `structure` was None for every plan in all nine pools.
        "invariant_worst_headroom",
        # [sciml 10h] The error bar, and the reason this list is a correctness
        # concern and not a reporting one. `ranking.accuracy()` abstains under F16
        # where the error sits inside its own noise, and it learns that from
        # `uncertainty()` = `mc_se_rel * ci_mult`. Without these two
        # `noise_limited()` returns False -- not "unknown" -- so accuracy falls
        # through to `headroom_fraction` and **invents** a value where the kernel
        # correctly declined to locate one. Measured on M05: the cut block scored
        # accuracy 0.141 / 0.008 / 0.046 on three plans the kernel had all marked
        # unresolved, ranked the pool on that fabricated component alone, and the
        # highest of the three belonged to `1-euler-maruyama` -- the worst plan in
        # the pool by a factor of 651. A dropped field is not always less
        # information; here it was false information.
        "mc_se_rel", "ci_mult",
        # [sciml 10h] Found by the census test rather than by a run, and the clearest
        # case for having one. `ranking.consistency()` reads `dynkin_bar` with a
        # hardcoded fallback of 2.43, and the nine pools carry 2.4284, 2.5310 and
        # 2.8049. Dropping the field therefore did not abstain and did not visibly
        # break: it silently substituted a *different, tighter* bar, and the two
        # pools inspected by hand happened to carry 2.4284 -- so the error was
        # invisible to the measurement and only the census found it.
        "dynkin_bar",
        # `order()`'s SDE-branch selector. Absent on every plan recorded so far
        # (`scheme_family` is what currently carries it), so this changes nothing
        # today and stops the branch going quiet the first time a spec sets it.
        "kind",
        # Roache's factor of safety, divided back out of the error by
        # `headroom_decades`. Absent on SDEs; on a PDE pool re-ranked from the
        # record, omitting it overstates every plan's error by fs (1.25 to 3.0).
        "error_fs",
        # The graded quantity of interest, where the spec declares one: the error on
        # the number the problem is *scored* on, its own tolerance, and which half of
        # it binds. `estimated_rel_error` beside them is a state-moment proxy, which
        # on a priced problem is not the answer's error at all -- so a report that
        # quotes only the proxy is quoting the wrong number
        # (docs/improving-autonumerics/11-sde-accuracy-fixes.md §1).
        "functional_name", "functional_rel_tol", "functional_rel_error",
        "functional_bias_rel", "functional_se_rel", "functional_limited_by",
        # The same bias/sampling split asked of the **graded moments**, which is the
        # form most SDE entries take (few declare a functional). Measured 2026-11-19
        # on `notable_9e_rep1`: the three fields were on every plan's `<metrics>`
        # block and on none of the records in `results.json`, so the evidence for the
        # refine instruction that fired during the run -- `sde_sis_epidemic`'s two
        # plans at 3.82x and 3.55x of tolerance in removable variance bias -- existed
        # only in a gitignored workspace, and the durable record showed `None`. That
        # is this whitelist's own documented failure mode, found the same way.
        "moment_bias_binding", "moment_bias_frac_tol", "moment_bias_actionable",
        "solver_sha256")


def solution_metrics(plan_dir):
    """The kernel's own block for a plan, as the conductor ranked it: ``score``,
    ``provenance``, ``estimated_rel_error`` and the ``solver_sha256`` it scored.

    **The whitelist is a ranking input, not a report field.** Anything that re-ranks
    a finished pool reads this block -- `benchmark/rank_study.py`'s `truncated`
    variant is exactly that read -- so a field dropped here is a component the
    re-ranker scores as absent. Measured on the nine sciml pools
    (plan-sciml-benchmark.md SS10e, SS10h): the block carried `design_order` and not
    `observed_order`, so `ranking.order()` returned None for **every plan in every
    pool**, and re-ranking from the record picked the best plan on 3 of 9 against the
    conductor's 5 of 9, at a regret geomean of 14.0 against 3.1.

    `observed_order` on its own does not fix that, which is why four fields land here
    together: `ranking.order()` reads the measurement (`observed_order`), the gate
    that says whether it may be read at all (`order_check` -- a waiver or an
    abstention returns None), the bar a shortfall is measured from (`order_floor`),
    and the selector for the SDE branch (`scheme_family`). Three of the four are
    useless without the others. `scheme_family` is also recorded beside this block
    per plan, deliberately duplicated: `ranking.order()` reads it off the *summary*,
    and a ranker that has to join two blocks to score one component is a ranker that
    will be run without the join."""
    path = os.path.join(plan_dir, "SOLUTION.md")
    if not os.path.exists(path):
        return None
    try:
        from verifylib.review import parse_metrics
        with open(path, encoding="utf-8") as fh:
            block = parse_metrics(fh.read())
    except Exception as exc:  # noqa: BLE001 -- an unreadable block is "not recorded"
        return {"error": f"{type(exc).__name__}: {exc}"}
    if not block:
        return None
    return {k: block.get(k) for k in RECORDED_METRICS if k in block}


def kernel_metrics(plan_dir, timeout_s=900):
    """Read the kernel's own score for the winning plan, or None.

    This re-runs ``verifylib/cli.py evaluate``, which executes the solver in the
    kernel's sandbox -- so it costs a solve and is skippable. It is deliberately a
    *read* of the pipeline's own scoring, never an input to the benchmark verdict:
    ``verify.py`` grades against harness-owned ground truth and must stay independent
    of anything the pipeline produced.

    Never fatal. A plan predating the kernel's contract, a missing spec, or a solver
    the sandbox refuses all yield a recorded reason rather than a failed benchmark
    run."""
    if not plan_dir or not os.path.isdir(plan_dir):
        return None
    cli = os.path.join(REPO_ROOT, "verifylib", "cli.py")
    if not os.path.exists(cli):
        return None
    try:
        proc = subprocess.run([sys.executable, cli, "evaluate", plan_dir, "--json"],
                              capture_output=True, text=True, timeout=timeout_s,
                              cwd=REPO_ROOT)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "timeout_s": timeout_s}
    except Exception as exc:  # noqa: BLE001 -- a measurement must not break the run
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"status": "unavailable",
                "error": (proc.stderr or "").strip()[:400] or f"exit {proc.returncode}"}
    try:
        m = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {"status": "error", "error": f"kernel output is not JSON: {exc}"}
    cert = m.get("certification") or {}
    return {"status": "ok", "score": m.get("score"), "provenance": m.get("provenance"),
            # Only when the kernel actually reported it. A plan scored before
            # `certified` existed has no answer, and recording `None` would put a
            # third state into a field `report._pipeline_claimed_pass` reads as a
            # bool -- the absence is what makes it fall back to the old test.
            **({"certified": cert["certified"]}
               if isinstance(cert.get("certified"), bool) else {}),
            "tier": cert.get("tier"), "bound_by": cert.get("bound_by"),
            "reason": cert.get("reason"), "agent_cap": m.get("agent_cap")}


# --- results.json IO --------------------------------------------------------


def load_prior():
    if not os.path.exists(RESULTS_JSON):
        return {}
    try:
        with open(RESULTS_JSON) as fh:
            payload = json.load(fh)
        return {r["slug"]: r for r in payload.get("results", [])}
    except (json.JSONDecodeError, KeyError):
        return {}


def _json_default(o):
    """Coerce numpy scalars/arrays so any record stays JSON-serializable
    (np.bool_ in particular is not a Python bool and json rejects it)."""
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def write_results(records, config):
    """Atomic write: serialize to a temp file, then rename over the target so a
    crash mid-encode can never truncate an existing good results.json."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    tmp = RESULTS_JSON + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"config": config, "results": list(records.values())}, fh, indent=2,
                  default=_json_default)
    os.replace(tmp, RESULTS_JSON)


# --- run provenance ---------------------------------------------------------
# agents/*.md are pipeline *inputs*: editing one changes behaviour, so results
# either side of an edit are not strictly comparable. That discontinuity is
# accepted -- the point of changing the prompts is that the new numbers are better
# grounded -- but it has to be legible. A provenance change that is recorded is a
# finding; one that is silent is a confound.

PROVENANCE_DIRS = ("agents", "commands", "references", "verifylib")


def agent_file_hashes():
    """SHA-256 of every prompt and library file the run actually used.

    Taken *inside* the --model override, so a Sonnet-pinned sweep records the
    Sonnet-pinned files rather than the originals restored afterwards.
    """
    import hashlib

    out = {}
    for name in PROVENANCE_DIRS:
        root = os.path.join(REPO_ROOT, name)
        for directory, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames
                           if not d.startswith(".") and d not in ("__pycache__", "tests")]
            for filename in sorted(filenames):
                if filename.startswith(".") or filename.endswith((".pyc", ".bak")):
                    continue
                path = os.path.join(directory, filename)
                with open(path, "rb") as fh:
                    digest = hashlib.sha256(fh.read()).hexdigest()
                out[os.path.relpath(path, REPO_ROOT)] = digest[:16]
    return out


def claude_version():
    try:
        return subprocess.run(["claude", "--version"], capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# --- agent-model override ---------------------------------------------------
# Claude Code honors each subagent's own `model:` frontmatter over the session's
# --model flag, so `run.py --model sonnet` on its own pins only the conductor --
# the formulator / plan-creators (model: opus) keep running Opus, silently making
# a "Sonnet-pinned" C2b sweep identical to C2a on its planning agents. To make
# --model actually pin the WHOLE pipeline, we rewrite every agent's `model:`
# frontmatter line to the override for the duration of the run, then restore the
# files to their exact prior bytes. A no-op when --model is absent, so a default
# C2a run never touches the agent files.

AGENTS_DIR = os.path.join(REPO_ROOT, "agents")
# Fixed (not results-relative) so self-heal finds it regardless of --results-json.
_MODEL_BACKUP = os.path.join(HERE, ".agent_model_override.bak.json")
_FM_MODEL_RE = re.compile(r"^(model:[ \t]*)\S.*$", re.M)
#: The read side of the same line. `agent_models` uses it to record what each
#: agent actually ran as, which `_FM_MODEL_RE` only ever overwrote.
_FM_MODEL_READ_RE = re.compile(r"^model:[ \t]*(\S.*?)[ \t]*$", re.M)


def _frontmatter_body_span(text):
    """Char offsets (start, end) of the YAML frontmatter body -- the region between
    the opening `---` line and the next `---` line -- or None if there is no
    frontmatter. Restricting edits to this span avoids touching a `model:` token
    that appears in the agent's prose body."""
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != "---":
        return None
    for i in range(1, len(lines)):
        if lines[i].rstrip("\r\n") == "---":
            return (len(lines[0]), sum(len(ln) for ln in lines[:i]))
    return None


def _rewrite_agent_model(text, model):
    """(text with the frontmatter `model:` line set to `model`, substitutions made).
    Preserves the `model: ` prefix spacing; returns (text, 0) if there is no
    frontmatter `model:` line to change."""
    span = _frontmatter_body_span(text)
    if span is None:
        return text, 0
    s, e = span
    new_body, n = _FM_MODEL_RE.subn(rf"\g<1>{model}", text[s:e])
    return (text[:s] + new_body + text[e:], n) if n else (text, 0)


def agent_models():
    """``{relpath: model}`` for every pipeline agent that declares one in frontmatter.

    Taken *inside* the ``--model`` override, for the same reason as
    :func:`agent_file_hashes`: a pinned sweep must record the value it was pinned to,
    not the originals restored on exit.

    Why it exists. Before this, a pipeline run recorded no model at all -- the records
    carried nothing and the model was asserted only by the results *filename*, which
    is not a provenance record (`docs/paper-results-review.md` §4.2). The gap was not
    cosmetic: the agents do **not** share one model by default (opus plans and
    formulates, sonnet solves and evaluates), so "this suite ran on Opus" was not even
    the right shape of claim for an un-overridden run.
    """
    out = {}
    if not os.path.isdir(AGENTS_DIR):
        return out
    for name in sorted(os.listdir(AGENTS_DIR)):
        if not name.endswith(".md") or name.startswith("."):
            continue
        path = os.path.join(AGENTS_DIR, name)
        try:
            with open(path) as fh:
                text = fh.read()
        except OSError:
            continue
        span = _frontmatter_body_span(text)
        if span is None:
            continue
        found = _FM_MODEL_READ_RE.search(text[span[0]:span[1]])
        if found:
            out[os.path.relpath(path, REPO_ROOT)] = found.group(1)
    return out


def effective_model(models):
    """One label for a run's model, from :func:`agent_models`.

    A single name when every agent shares it (what ``--model`` produces), and
    ``"mixed:a+b"`` when they do not -- which is the *default* configuration, so the
    mixed label is the common case and not an error path. None when no agent declares
    a model. Deliberately not a single name picked from a mixture: the one thing this
    field must never do is let a mixed run be pooled with a pinned one.
    """
    names = sorted(set(models.values()))
    if not names:
        return None
    return names[0] if len(names) == 1 else "mixed:" + "+".join(names)


def restore_agent_models_from_backup():
    """Self-heal: if a prior --model run was killed before its `finally` could restore
    the agent files (SIGKILL, power loss), the sidecar backup still holds their
    original bytes. Restore them and remove the sidecar so the next run -- especially a
    default-model C2a -- is not silently poisoned with a leftover override."""
    if not os.path.exists(_MODEL_BACKUP):
        return
    try:
        with open(_MODEL_BACKUP) as fh:
            saved = json.load(fh)
        for path, original in saved.items():
            with open(path, "w") as fh:
                fh.write(original)
        print(f"note: restored {len(saved)} agent file(s) left overridden by a prior "
              "interrupted --model run", flush=True)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"warning: could not auto-restore agent models ({exc}); "
              "check `git diff agents/` before trusting a run", file=sys.stderr)
    finally:
        with contextlib.suppress(OSError):
            os.remove(_MODEL_BACKUP)


@contextlib.contextmanager
def override_agent_models(model):
    """Pin every pipeline agent's frontmatter `model:` to `model` for the duration of
    the run, restoring the exact original bytes on exit (including on exceptions).
    A no-op when `model` is falsy, so a default-model run is never touched."""
    if not model:
        yield
        return
    originals = {}  # path -> original text (only files actually changed)
    if os.path.isdir(AGENTS_DIR):
        for name in sorted(os.listdir(AGENTS_DIR)):
            if not name.endswith(".md"):
                continue
            path = os.path.join(AGENTS_DIR, name)
            with open(path) as fh:
                text = fh.read()
            if _rewrite_agent_model(text, model)[1]:
                originals[path] = text
    if originals:
        # Persist originals BEFORE editing so a hard kill mid-run is recoverable.
        with open(_MODEL_BACKUP, "w") as fh:
            json.dump(originals, fh)
        for path, text in originals.items():
            with open(path, "w") as fh:
                fh.write(_rewrite_agent_model(text, model)[0])
        print(f"--model {model}: pinned {len(originals)} pipeline agent(s) to "
              f"'{model}' for this run (originals restored on exit)", flush=True)
    try:
        yield
    finally:
        for path, text in originals.items():
            with open(path, "w") as fh:
                fh.write(text)
        with contextlib.suppress(OSError):
            os.remove(_MODEL_BACKUP)


# --- main -------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="comma-separated slugs or ids (default: the whole selected suite)")
    S.add_suite_arguments(ap)
    ap.add_argument("--skip-kernel", dest="skip_kernel", action="store_true",
                    help="do not record the pipeline's own kernel score/provenance "
                         "(it costs one extra sandboxed solve per problem)")
    ap.add_argument("--skip-plans", dest="skip_plans", action="store_true",
                    help="grade only the winner; skip the per-plan harness_by_plan block "
                         "(one harness solve per plan directory, plus a kernel re-run per "
                         "plan unless --skip-kernel)")
    ap.add_argument("--type", dest="type_filter", choices=("pde", "sde"), default=None,
                    help="restrict to one problem type (for staggering across usage windows)")
    ap.add_argument("--tier", type=int, choices=(1, 2, 3), default=None,
                    help="restrict to one difficulty tier")
    ap.add_argument("--timeout", type=int, default=2400,
                    help="per-problem wall-clock timeout in seconds (default 2400 = 40 min)")
    ap.add_argument("--no-verify-sandbox", dest="verify_sandbox", action="store_false",
                    default=True,
                    help="verify by importing solver.py inline instead of in the sandboxed "
                         "subprocess the baseline uses. Faster to debug, but the two sides "
                         "are then measured under different conditions and their times must "
                         "not be compared")
    ap.add_argument("--verify-timeout", type=int, default=V.DEFAULT_SOLVER_TIMEOUT_S,
                    help=f"wall-clock budget for ONE graded solve, in seconds "
                         f"(default {V.DEFAULT_SOLVER_TIMEOUT_S}; shared with oneshot.py). "
                         f"A PDE spends it twice, at N and 2N")
    ap.add_argument("--verify-mem-mb", type=int, default=V.DEFAULT_SOLVER_MEM_MB,
                    help=f"address-space cap for a graded solve, best-effort "
                         f"(default {V.DEFAULT_SOLVER_MEM_MB})")
    ap.add_argument("--seed-study", type=int, default=0, metavar="K",
                    help="after the verdict is settled, re-grade every plan at K extra "
                         "seeds and record the median, p10/p90 and p90/p10 spread of the "
                         "worst-moment-over-its-own-tolerance metric (SDE moment routes "
                         "only). 0 (the default) skips it. The verdict itself never "
                         "moves: it stays on the problem's declared contract seed, and "
                         "the study is recorded beside it. Pass 16 for a parity claim -- "
                         "`docs/plan-notable-sde.md` §8g measured three of four reported "
                         "accuracy gaps on this suite to be artifacts of the single "
                         "graded seed, and §8h measured a real improvement at less than "
                         "half its size for the same reason. Costs K extra sandboxed "
                         "solves per plan")
    ap.add_argument("--no-work-precision", dest="work_precision", action="store_false",
                    default=True,
                    help="skip the extra solves of the work-precision sweep. Only the "
                         "levels a problem declares in `work_precision_levels` cost "
                         "anything; the graded ladder's own (error, time) points are "
                         "free and are recorded either way, and no verdict depends on "
                         "any of them")
    ap.add_argument("--resume", action="store_true",
                    help="skip problems already completed in results.json")
    ap.add_argument("--fresh", action="store_true",
                    help="clear each workspace's prior pipeline outputs before running")
    ap.add_argument("--skip-run", action="store_true",
                    help="do not invoke the conductor; only parse STATE, verify, and report")
    ap.add_argument("--skip-permissions", dest="skip_permissions", action="store_true", default=True,
                    help="pass --dangerously-skip-permissions (default: on, for unattended runs)")
    ap.add_argument("--no-skip-permissions", dest="skip_permissions", action="store_false",
                    help="do not bypass permissions; use --permission-mode instead")
    ap.add_argument("--permission-mode", default=None,
                    help="claude --permission-mode value when not skipping permissions")
    ap.add_argument("--model", default=None, help="optional top-level model override")
    ap.add_argument("--results-json", default=None,
                    help="path to the results.json to read/write (default: benchmark/results/results.json). "
                         "Use a separate file to keep runs apart -- e.g. a C2b Sonnet sweep vs the C2a run. "
                         "The report is written alongside it as <stem>.REPORT.md unless --report is "
                         "given; per-problem logs go to logs/ in the same directory.")
    ap.add_argument("--report", default=None,
                    help="path for the rendered report (default: <results-json stem>.REPORT.md "
                         "next to the results JSON)")
    ap.add_argument("--list", action="store_true", help="print the selection and exit")
    args = ap.parse_args(argv)

    # Self-heal any agent-model override a prior interrupted --model run left applied,
    # before this run reads or edits the agent files (see override_agent_models).
    restore_agent_models_from_backup()

    # Redirect the results/report/logs to a caller-chosen location so parallel or
    # comparison runs never overwrite each other's data.
    global RESULTS_DIR, LOGS_DIR, RESULTS_JSON, REPORT_MD
    if args.results_json:
        RESULTS_JSON = os.path.abspath(args.results_json)
        RESULTS_DIR = os.path.dirname(RESULTS_JSON) or "."
        LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
    if args.report:
        REPORT_MD = os.path.abspath(args.report)
    elif args.results_json:
        # Name the report after the results JSON's STEM, not just its directory. A
        # custom --results-json dropped in the default results dir -- the natural
        # place to put it -- otherwise writes the shared, tracked REPORT.md, which
        # is how a C2 run silently overwrote a multi-problem report (2026-12-07).
        stem = os.path.splitext(os.path.basename(RESULTS_JSON))[0]
        REPORT_MD = os.path.join(
            RESULTS_DIR, "REPORT.md" if stem == "results" else f"{stem}.REPORT.md")

    chosen = S.select(args.only)
    chosen = S.apply_suite_filter(chosen, args.only, args.no_closed_form,
                                args.include_all, args.suite)
    if args.type_filter:
        chosen = [p for p in chosen if p["type"] == args.type_filter]
    if args.tier:
        chosen = [p for p in chosen if p["tier"] == args.tier]
    if not chosen:
        raise SystemExit("no problems match the selection")

    if args.list:
        for p in chosen:
            print(f"{p['id']}  T{p['tier']}  {p['type']}  {p['slug']}")
        print(f"\n{len(chosen)} problem(s) selected.")
        return

    # Everything above this line writes nothing, which is why the guard sits here:
    # --list still answers for any suite without being told where results would go.
    S.guard_results_path(chosen, args.results_json,
                         "benchmark/results/pipeline/{suite}.json")

    prior = load_prior()
    records = dict(prior)  # slug -> record; preserves earlier runs
    config = {
        "generated_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "claude_version": claude_version(),
        "command_template": 'claude --plugin-dir . -p "/conductor workspace/{slug}/problem.md"',
        "timeout_seconds": args.timeout,
        # The grading conditions, recorded for the same reason oneshot.py records
        # `c0_max_turns`: a sweep graded inline, or at a different budget, is not
        # comparable with one graded here, and a config that does not say so lets the
        # two be pooled silently.
        "verify_sandbox": args.verify_sandbox,
        "solver_timeout_s": args.verify_timeout,
        "mem_mb": args.verify_mem_mb,
        "work_precision": args.work_precision,
        "arm": args.arm,
        "model_override": args.model,
        # Part of the invocation, not of the grading: a run made under the CLI's
        # default 600 s background ceiling can have been cut off mid-cycle, and the
        # config is the only place that distinguishes it from one that was not.
        "conductor_env": dict(CONDUCTOR_ENV),
        "n_selected": len(chosen),
    }

    t_start = time.monotonic()
    # Pin the whole pipeline to --model (if given) for the duration of the loop, not
    # just the conductor -- see override_agent_models. Restored on exit / crash.
    with override_agent_models(args.model):
        config["agent_file_hashes"] = agent_file_hashes()
        config["agent_models"] = agent_models()
        config["model"] = effective_model(config["agent_models"])
        # Stashed on args so every record carries it too (see `process`), resolved
        # once inside the override rather than re-read per problem.
        args.effective_model = config["model"]
        print(f"model: {config['model']}"
              + ("" if args.model else "  (agent defaults; no --model override)"),
              flush=True)
        write_results(records, config)
        for i, problem in enumerate(chosen, 1):
            slug = problem["slug"]
            if args.resume and slug in prior and prior[slug].get("run", {}).get("status") == "completed":
                print(f"[{i}/{len(chosen)}] {slug}: resume — skipping (already completed)")
                continue

            print(f"[{i}/{len(chosen)}] {slug} ({problem['type']} T{problem['tier']}): running…", flush=True)
            rec = process(problem, args)

            # If we hit the Claude usage limit, this problem did not really run and every
            # remaining one would fail identically. Stop now (don't record a spurious
            # error); the limit resets ~5 hours after it was hit, then --resume continues.
            if rec["run"].get("limit_hit") and rec["run"].get("status") != "completed":
                print("    -> USAGE LIMIT reached. Stopping.\n"
                      "       The Claude Pro limit resets ~5 hours after it was first hit.\n"
                      "       After it resets, continue where you left off with:\n"
                      "           uv run python benchmark/run.py --resume", flush=True)
                break

            records[slug] = rec
            config["invocation_seconds"] = round(time.monotonic() - t_start, 1)
            write_results(records, config)  # crash-safe incremental write

            metric = R.key_metric(rec) if R._has_independent_check(rec) else "no GT"
            print(f"    -> {R.VERDICT_LABEL[rec['verdict']]:<16} pipeline={rec['pipeline'].get('best_score')} "
                  f"{metric}  ({R._fmt_secs(rec['run'].get('wall_seconds'))})", flush=True)

    config["invocation_seconds"] = round(time.monotonic() - t_start, 1)
    write_results(records, config)

    md = R.generate_report(list(records.values()), config)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(REPORT_MD, "w") as fh:
        fh.write(md)

    # Console summary. Two distinct scopes, kept separate: what *this* invocation
    # selected, and the whole benchmark as it now stands in results.json (which also
    # carries problems from earlier invocations, e.g. under --resume).
    chosen_slugs = {p["slug"] for p in chosen}
    sel_done = sum(1 for slug in chosen_slugs
                   if records.get(slug, {}).get("run", {}).get("status") == "completed")
    counts = {}
    for r in records.values():
        counts[r.get("verdict")] = counts.get(r.get("verdict"), 0) + 1

    def _c(v):
        return counts.get(v, 0)

    print(f"\nDone. Selection: {sel_done}/{len(chosen)} completed "
          f"in {R._fmt_secs(config.get('invocation_seconds'))}.")
    print(f"Benchmark ({len(records)} problems): "
          f"verified-pass {_c('VERIFIED_PASS')} | stable-pass {_c('STABLE_PASS')} | "
          f"overclaim {_c('OVERCLAIM')} | blow-up {_c('BLOWUP')} | "
          f"underclaim {_c('UNDERCLAIM')} | fail {_c('FAIL')} | "
          f"unverified {_c('UNVERIFIED')} | self-only {_c('SELF_ONLY')} | "
          f"run-error {_c('RUN_ERROR')}")
    print(f"Report: {os.path.relpath(REPORT_MD, REPO_ROOT)}")
    print(f"Data:   {os.path.relpath(RESULTS_JSON, REPO_ROOT)}")


if __name__ == "__main__":
    main()
