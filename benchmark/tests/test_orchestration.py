"""The runner, the suite split and the report -- the parts of the harness that
decide *what* gets graded and *how the verdict is read*, none of which touch a
solver. Pure functions, monkeypatched where they would shell out.
"""
import json
import os
import subprocess
import time

import pytest

from .conftest import RUN, C, P, R, S, problem, record

# --- E1: the suite split ---------------------------------------------------------

def test_apply_suite_filter_partitions_the_suites():
    """Each suite runs on its own by default, so the baseline denominators the
    C0/C1/C2 rates are quoted against never move. There are three of them since
    step 7 added the externally anchored one, and the partition claim is the same
    claim -- every problem in exactly one suite, and the older two unchanged."""
    everything = list(P.PROBLEMS)
    parts = {name: S.apply_suite_filter(everything, "", suite=name) for name in S.SUITES}
    slugs = {name: {p["slug"] for p in part} for name, part in parts.items()}
    assert set().union(*slugs.values()) == {p["slug"] for p in everything}
    assert sum(map(len, slugs.values())) == len(everything)      # disjoint
    main, ncf = parts["main"], parts["no-closed-form"]
    # `--no-closed-form` is the older spelling and still selects the same suite.
    assert S.apply_suite_filter(everything, "", no_closed_form=True) == ncf
    assert S.apply_suite_filter(everything, "", no_closed_form=False) == main
    assert [p["slug"] for p in ncf] == [p["slug"] for p in P.no_closed_form_problems()]
    assert [p["slug"] for p in parts["benchop"]] == [p["slug"] for p in P.benchop_problems()]
    assert all(p.get("closed_form") is not False for p in main)
    # An explicit request always wins, whichever suite the problem is in.
    chosen = [problem("pde_kuramoto_sivashinsky"), problem("pde_heat_1d")]
    assert S.apply_suite_filter(chosen, "pde_kuramoto_sivashinsky,pde_heat_1d") == chosen
    assert S.apply_suite_filter(everything, "", include_all=True) == everything


def test_kuramoto_sivashinsky_moved_to_the_no_closed_form_suite():
    """It was the one SELF_ONLY problem in the 50; with a harness reference it is
    graded, and it lives in the suite whose denominators it belongs to."""
    ks = problem("pde_kuramoto_sivashinsky")
    assert ks["closed_form"] is False and ks["ground_truth_kind"] == "reference"
    assert ks["has_ground_truth"] is True


# --- E2: per-run isolation -------------------------------------------------------

def test_isolated_settings_denies_every_sibling_workspace_and_not_its_own(tmp_path, monkeypatch):
    """Found by reading a transcript: a formulator ``cat``ed its matched twin's
    ``problem_spec.json`` and used it as a template. That collapses the matched-pair
    design, so each run sees exactly one workspace."""
    ws = tmp_path / "workspace"
    for slug in ("alpha", "beta", "gamma"):
        (ws / slug).mkdir(parents=True)
    (ws / "not_a_dir.txt").write_text("")
    monkeypatch.setattr(RUN, "REPO_ROOT", str(tmp_path))
    monkeypatch.setattr(RUN, "WORKSPACE_ROOT", str(ws))
    with open(RUN.PIPELINE_SETTINGS) as fh:
        base = json.load(fh)["permissions"]["deny"]

    path = RUN.isolated_settings("beta", str(tmp_path / "logs"))
    assert path == str(tmp_path / "logs" / "beta.settings.json")
    with open(path) as fh:
        deny = json.load(fh)["permissions"]["deny"]

    assert deny[:len(base)] == base, "the base denials must survive verbatim, in order"
    extra = deny[len(base):]
    assert not any("workspace/beta/" in d for d in extra), "a run must see its own workspace"
    for other in ("alpha", "gamma"):
        assert f"Read(./workspace/{other}/**)" in extra
        assert f"Read(//Users/**/Autonumerics/workspace/{other}/**)" in extra
        assert f"Edit(./workspace/{other}/**)" in extra
        for cmd in RUN._WORKSPACE_READERS:
            assert f"Bash({cmd}:*workspace/{other}/*)" in extra, cmd
    assert not any("not_a_dir" in d for d in extra)


def test_isolated_settings_fences_every_archived_workspace_including_own_slug(tmp_path, monkeypatch):
    """Found by reading a transcript: the porous-medium formulator read
    ``workspace_c2b_sonnet_backup/pde_laplace_2d/problem_spec.json`` with the Read
    tool. The sibling rule is scoped to ``workspace/``, so an archive beside it was
    open -- and an archive holds a previous run's finished spec for the *same*
    problem, which is the one file a fresh run must not see."""
    ws = tmp_path / "workspace"
    (ws / "beta").mkdir(parents=True)
    for archive in ("workspace_old_backup", "workspace_oneshot"):
        (tmp_path / archive / "beta").mkdir(parents=True)
    (tmp_path / "workspace_notes.txt").write_text("")   # not a directory: no fence
    (tmp_path / "workspaces_unrelated").mkdir()          # no underscore prefix: no fence
    monkeypatch.setattr(RUN, "REPO_ROOT", str(tmp_path))
    monkeypatch.setattr(RUN, "WORKSPACE_ROOT", str(ws))

    assert RUN.archived_workspaces() == ["workspace_old_backup", "workspace_oneshot"]
    path = RUN.isolated_settings("beta", str(tmp_path / "logs"))
    with open(path) as fh:
        deny = json.load(fh)["permissions"]["deny"]

    for archive in ("workspace_old_backup", "workspace_oneshot"):
        assert f"Read(./{archive}/**)" in deny
        assert f"Read(//Users/**/Autonumerics/{archive}/**)" in deny
        assert f"Edit(./{archive}/**)" in deny
        for cmd in RUN._WORKSPACE_READERS:
            assert f"Bash({cmd}:*{archive}/*)" in deny, cmd
    assert not any("workspace_notes" in d or "workspaces_unrelated" in d for d in deny)
    assert not any(d.startswith(("Read(./workspace/", "Edit(./workspace/")) for d in deny), \
        "the run's live workspace stays readable; only the archived copy of it is fenced"


def test_isolated_settings_is_threaded_into_the_conductor_command(tmp_path):
    cmd = RUN.conductor_command("beta", False, None, None, settings=str(tmp_path / "s.json"))
    i = cmd.index("--settings")
    assert cmd[i + 1] == str(tmp_path / "s.json")
    assert RUN.conductor_command("beta", False, None, None)[i + 1] == RUN.PIPELINE_SETTINGS


# --- E3: the usage-limit detector ------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("Tier B route: degenerate limit validated the operator", False),
    ("the evaluator's rate limiter is not involved", False),
    ("You have hit your usage limit. Resets at 3pm.", True),
    ("error: rate limit exceeded", True),
    ("Insufficient credit balance", True),
    # The real message, verbatim, from the 2026-11-05 nine-problem run. It
    # matched none of the then-eleven phrases, so the driver did not halt and
    # burned the eight remaining units at 1 s each.
    ("You've hit your 5-hour limit · resets 9:20pm (America/New_York)", True),
    ("You've hit your 7-hour limit", True),
    # The "· resets" phrase on its own must be able to fire: an
    # unconditional \b beside the "·" made it dead for its whole life.
    ("limit · resets 9:20pm", True),
    # ... without becoming a bare-word match on unrelated prose.
    ("the solver resets the seed between replications", False),
    ("a four-hour wall-clock budget", False),
])
def test_looks_like_limit_matches_whole_words_only(tmp_path, text, expected):
    """'degene|rate limit' is the kernel's own vocabulary; a successful transcript
    that names its Tier-B route must not halt the whole queue."""
    log = tmp_path / "run.log"
    log.write_text(text)
    assert RUN._looks_like_limit(str(log)) is expected


def test_looks_like_limit_on_a_missing_log_is_false(tmp_path):
    assert RUN._looks_like_limit(str(tmp_path / "nope.log")) is False


# --- E4: the kernel read never breaks the run -------------------------------------

def test_kernel_metrics_never_raises_and_labels_each_failure(tmp_path, monkeypatch):
    assert RUN.kernel_metrics(None) is None
    assert RUN.kernel_metrics(str(tmp_path / "missing")) is None

    plan = tmp_path / "plan"
    plan.mkdir()

    class Proc:
        def __init__(self, code, out, err=""):
            self.returncode, self.stdout, self.stderr = code, out, err

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Proc(1, "", "boom " * 200))
    got = RUN.kernel_metrics(str(plan))
    assert got["status"] == "unavailable" and len(got["error"]) <= 400

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Proc(0, "not json"))
    assert RUN.kernel_metrics(str(plan))["status"] == "error"

    def timeout(*a, **k):
        raise subprocess.TimeoutExpired(cmd="x", timeout=1)
    monkeypatch.setattr(subprocess, "run", timeout)
    assert RUN.kernel_metrics(str(plan), timeout_s=1) == {"status": "timeout", "timeout_s": 1}

    good = json.dumps({"score": 9, "provenance": "manufactured_partial",
                       "certification": {"tier": "B", "bound_by": "certification",
                                         "reason": "one break"}, "agent_cap": None})
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Proc(0, good))
    got = RUN.kernel_metrics(str(plan))
    assert got == {"status": "ok", "score": 9, "provenance": "manufactured_partial",
                   "tier": "B", "bound_by": "certification", "reason": "one break",
                   "agent_cap": None}

    # A kernel that reports `certified` carries it through; one that does not (a plan
    # scored before the field existed) omits it rather than recording None, so
    # `report._pipeline_claimed_pass` can tell "did not certify" from "never asked".
    certified = json.loads(good)
    certified["certification"]["certified"] = True
    monkeypatch.setattr(subprocess, "run",
                        lambda *a, **k: Proc(0, json.dumps(certified)))
    assert RUN.kernel_metrics(str(plan))["certified"] is True


# --- E5: the verdict on the no-closed-form shapes ---------------------------------

@pytest.mark.parametrize("kind, best_score, verify, expected", [
    ("reference", 10, {"status": "ok", "passed": False}, "OVERCLAIM"),
    ("reference", 8, {"status": "ok", "passed": True}, "UNDERCLAIM"),
    ("reference", 10, {"status": "ok", "passed": True}, "VERIFIED_PASS"),
    ("reference", 8, {"status": "ok", "passed": False}, "FAIL"),
    ("reference", 10, {"status": "ok", "passed": False, "constraint_violation": True},
     "CONSTRAINT_VIOLATION"),
    ("reference", 10, {"status": "inconclusive", "error": "x"}, "UNVERIFIED"),
    ("reference", 10, {"status": "error", "error": "x"}, "UNVERIFIED"),
    ("exact", 10, {"status": "ok", "passed": False}, "OVERCLAIM"),
])
def test_compute_verdict_on_the_no_closed_form_shapes(kind, best_score, verify, expected):
    prob = {**problem("pde_kuramoto_sivashinsky"), "ground_truth_kind": kind}
    rec = record(prob, best_score=best_score, verify=verify)
    assert R.compute_verdict(rec) == expected


def test_an_underclaim_counts_as_a_pass_on_the_axis_the_baseline_shares():
    """The comparison has to be made on a quantity both sides possess (SS10i).

    `UNDERCLAIM` is "the harness passed it and the pipeline scored itself below 10".
    A baseline has no self-score, so `compute_oneshot_verdict` cannot return that
    verdict for any input -- it reads `PASS` off the same `verify` block. Counting
    the pipeline's `UNDERCLAIM` as a failure while counting the baseline's `PASS` as
    a success therefore charges the pipeline for a category the thing it is compared
    against is structurally incapable of entering, and in the one direction this
    benchmark exists to reward: being conservative about its own success.

    Measured on the sciml arm, that was a 4-entry deficit -- 5/9 against the
    one-shot's 9/9, where the harness independently passed 9 of 9 on both sides.
    """
    prob = problem("pde_kuramoto_sivashinsky")
    passed = {"status": "ok", "passed": True, "rel_l2_err": 1e-4}

    modest = record(prob, best_score=8, verify=passed)
    assert R.compute_verdict(modest) == "UNDERCLAIM"

    # The same evidence, scored as a baseline: there is no self-score to miss.
    assert R.compute_oneshot_verdict(modest) == "PASS"

    # So both sides of the comparison must agree, and that is the fix.
    assert C._pipeline_pass(modest), "an UNDERCLAIM is an independently-verified pass"
    assert C._oneshot_pass(modest)
    assert C._pipeline_pass(modest) == C._oneshot_pass(modest)


def test_no_baseline_record_can_ever_be_an_underclaim():
    """The asymmetry is structural, not a property of these nine runs.

    Sweeping the self-score over the whole range leaves the baseline verdict fixed,
    because `compute_oneshot_verdict` never reads it. If this ever fails, the two
    verdict functions have stopped being different and `_VERIFIED_VERDICTS` can go
    back to being a conjunction.
    """
    prob = problem("pde_kuramoto_sivashinsky")
    for score in (0, 1, 3, 8, 9, 10):
        for ok in (True, False):
            rec = record(prob, best_score=score,
                         verify={"status": "ok", "passed": ok, "rel_l2_err": 1e-4})
            assert R.compute_oneshot_verdict(rec) == ("PASS" if ok else "FAIL")
            assert R.compute_oneshot_verdict(rec) != "UNDERCLAIM"


def test_the_verified_set_admits_nothing_the_harness_did_not_pass():
    """`_VERIFIED_VERDICTS` widens what counts as a pass, so the guard is that it
    widens it only over verdicts the independent check already confirmed (SS10i).

    `UNDERCLAIM` is returned only where `verified_pass` is true, so it cannot smuggle
    an unverified run in; and the two exclusions are returned *before* the pass
    branches, so neither can reach the set.
    """
    assert set(R._VERIFIED_VERDICTS) == {"VERIFIED_PASS", "UNDERCLAIM", "STABLE_PASS"}
    for verdict in ("OVERCLAIM", "FAIL", "UNVERIFIED", "CONSTRAINT_VIOLATION",
                    "ANALYTIC_TRANSCRIPTION", "RUN_ERROR", "SPEC_BLOCKED",
                    "SELF_ONLY", "BLOWUP"):
        assert verdict not in R._VERIFIED_VERDICTS, verdict

    prob = problem("pde_kuramoto_sivashinsky")
    # Every verdict in the set implies the harness passed it -- checked by driving
    # `compute_verdict` rather than by reasoning about it.
    for score in (0, 8, 10):
        for ok in (True, False):
            rec = record(prob, best_score=score,
                         verify={"status": "ok", "passed": ok, "rel_l2_err": 1e-4})
            if R.compute_verdict(rec) in R._VERIFIED_VERDICTS:
                assert ok, f"score={score} admitted a run the harness failed"


def test_a_run_that_did_not_complete_is_never_a_verdict_about_the_solver():
    prob = problem("pde_kuramoto_sivashinsky")
    assert R.compute_verdict(record(prob, run_status="timeout")) == "RUN_ERROR"
    assert R.compute_verdict(record(prob, run_status="spec_blocked")) == "SPEC_BLOCKED"


def test_self_only_is_reserved_for_problems_with_no_truth_at_all():
    prob = {**problem("pde_kuramoto_sivashinsky"), "has_ground_truth": False}
    assert R.compute_verdict(record(prob)) == "SELF_ONLY"
    assert not any(not p["has_ground_truth"] for p in P.no_closed_form_problems())


# --- E6: the report renders the cross-table --------------------------------------

def test_report_renders_the_kernel_provenance_cross_table():
    """A ``manufactured`` 10 on an OVERCLAIM row is a rubric bug, and this table
    is the only place the kernel's claim meets an independent verdict."""
    prob = problem("pde_kuramoto_sivashinsky")
    over = record(prob, best_score=10, verify={"status": "ok", "passed": False, "rel_l2_err": 0.3},
                  kernel={"status": "ok", "score": 10, "provenance": "manufactured",
                          "tier": "B", "bound_by": "rubric", "reason": "r", "agent_cap": None})
    under = record(problem("pde_burgers_viscous_1d"), best_score=8,
                   verify={"status": "ok", "passed": True, "rel_l2_err": 1e-4},
                   kernel={"status": "ok", "score": 8, "provenance": "self_convergence",
                           "tier": "C", "bound_by": "certification", "reason": "r",
                           "agent_cap": None})
    text = R.generate_report([over, under], {})
    assert "## Kernel provenance vs the independent verdict" in text
    section = text.split("## Kernel provenance vs the independent verdict")[1]
    assert "manufactured" in section and "OVERCLAIM" in section
    assert "self_convergence" in section and "UNDERCLAIM" in section
    assert "pde_kuramoto_sivashinsky" in section and "pde_burgers_viscous_1d" in section

    plain = R.generate_report([record(prob)], {})
    assert "Kernel provenance vs" not in plain


def test_the_provenance_vocabulary_is_one_set_everywhere():
    """§9d: seven values, read by report.py, compare.py, run.py and the conductor.
    Change them in one pass -- so a test pins that no consumer names a tag the
    kernel does not emit, and that the two documents which spell out the order
    spell out the kernel's."""
    import re

    from verifylib.kernel.score import PROVENANCE_ORDER

    root = os.path.dirname(os.path.dirname(os.path.abspath(R.__file__)))
    tag = re.compile(r"\b([a-z]+_(?:unvalidated|partial|convergence))\b")
    for rel in ("benchmark/report.py", "benchmark/compare.py", "benchmark/run.py",
                "commands/conductor.md", "references/project_manual.md"):
        with open(os.path.join(root, rel)) as fh:
            text = fh.read()
        assert set(tag.findall(text)) <= set(PROVENANCE_ORDER), rel

    ordered = " > ".join(f"`{p}`" for p in PROVENANCE_ORDER)
    for rel in ("commands/conductor.md", "references/project_manual.md"):
        with open(os.path.join(root, rel)) as fh:
            text = re.sub(r"\s+", " ", fh.read())
        assert ordered in text, f"{rel} does not state the kernel's provenance order verbatim"


# --- E7: a non-main sweep cannot land in the standing results file (step 9) -------
#
# The accident `results/README.md` names: a sweep launched with no `--results-json`
# overwrote the live baseline, 44 units where there had been hundreds. What came out
# of it was a *convention*, which is to say a thing a person has to remember at the
# moment they are launching an expensive run. Step 9 made it a refusal.

def test_the_guard_refuses_a_suite_it_would_have_to_merge_into_main():
    for suite in ("benchop", "no-closed-form"):
        chosen = S.apply_suite_filter(list(P.PROBLEMS), "", suite=suite)
        with pytest.raises(SystemExit) as e:
            S.guard_results_path(chosen, None, "results/{suite}.json")
        assert suite in str(e.value) and "--results-json" in str(e.value)


def test_the_guard_names_a_path_that_follows_the_naming_convention():
    chosen = P.benchop_problems()
    with pytest.raises(SystemExit) as e:
        S.guard_results_path(chosen, None, "benchmark/results/pipeline/{suite}.json")
    assert "benchmark/results/pipeline/benchop.json" in str(e.value)
    # The hyphen in a suite name is not a filename this repo writes.
    with pytest.raises(SystemExit) as e:
        S.guard_results_path(S.apply_suite_filter(list(P.PROBLEMS), "", suite="no-closed-form"),
                             None, "benchmark/results/pipeline/{suite}.json")
    assert "pipeline/no_closed_form.json" in str(e.value)


def test_the_guard_leaves_every_main_suite_invocation_alone():
    """Including a one-problem smoke test, which is the invocation the convention
    was most likely to be forgotten on and the one least able to do harm."""
    main = S.apply_suite_filter(list(P.PROBLEMS), "", suite="main")
    assert S.guard_results_path(main, None, "x/{suite}.json") is None
    assert S.guard_results_path(main[:1], None, "x/{suite}.json") is None
    # An explicit path is the whole point: with one, anything may be written.
    assert S.guard_results_path(P.benchop_problems(), "somewhere.json",
                                "x/{suite}.json") is None


def test_a_mixed_selection_is_refused_too():
    """`--all-problems` runs the three suites together, so it has no single
    denominator at all and least of all the main one's."""
    with pytest.raises(SystemExit):
        S.guard_results_path(list(P.PROBLEMS), None, "x/{suite}.json")


def test_the_runner_refuses_before_it_reads_or_writes_anything(capsys):
    """Through `main`, not the helper: the guard has to sit after `--list` (which
    writes nothing and must keep working) and before `load_prior`."""
    with pytest.raises(SystemExit) as e:
        RUN.main(["--suite", "benchop"])
    assert "--results-json" in str(e.value)
    assert RUN.main(["--suite", "benchop", "--list"]) is None
    assert "10 problem(s) selected." in capsys.readouterr().out


def test_a_custom_results_json_does_not_clobber_the_shared_report(capsys):
    """The sibling of E7's accident, found the same way: a C2 run launched with
    `--results-json benchmark/results/pipeline_wc2_c2.json` overwrote the tracked
    `benchmark/results/REPORT.md`, because the report path was derived from the
    custom JSON's DIRECTORY alone -- and the default directory is the natural place
    to put it. The stem has to carry through."""
    keep = (RUN.RESULTS_JSON, RUN.RESULTS_DIR, RUN.LOGS_DIR, RUN.REPORT_MD)
    default_report = RUN.REPORT_MD
    try:
        custom = os.path.join(RUN.RESULTS_DIR, "pipeline_wc2_c2.json")
        assert RUN.main(["--suite", "main", "--list", "--results-json", custom]) is None
        capsys.readouterr()
        got = RUN.REPORT_MD
        assert got == os.path.join(RUN.RESULTS_DIR, "pipeline_wc2_c2.REPORT.md")
        assert got != default_report
        # `results.json` itself is the standing file and keeps the standing name.
        assert RUN.main(["--suite", "main", "--list",
                         "--results-json", keep[0]]) is None
        capsys.readouterr()
        standing = RUN.REPORT_MD
        assert standing == default_report
        # --report still wins outright.
        assert RUN.main(["--suite", "main", "--list", "--results-json", custom,
                         "--report", "/tmp/elsewhere.md"]) is None
        capsys.readouterr()
        assert RUN.REPORT_MD == "/tmp/elsewhere.md"
    finally:
        RUN.RESULTS_JSON, RUN.RESULTS_DIR, RUN.LOGS_DIR, RUN.REPORT_MD = keep


# --- E8: the conductor's background tasks are not swept mid-cycle (step 10) -------

def test_the_conductor_is_given_a_long_background_wait_not_none_at_all(monkeypatch, tmp_path):
    """Headless `claude -p` terminates still-running background tasks 600 s after
    the main thread closes. On this suite one evaluator pass costs minutes, so the
    first BENCHOP run came back with phase `running` and self-score 0 on a problem
    whose plans the harness then graded a verified pass -- a zero that says nothing
    about the pipeline.

    The ceiling has to be *long*, not absent. 0 disables the sweep, and with no sweep
    nothing holds a subagent open either: a Sonnet solver that backgrounded the
    grading-scale solve returned mid-task and had to be resumed over SendMessage,
    replaying its whole context each time. Both failures are ceiling bugs in opposite
    directions, so the assertion pins the interval rather than a single value."""
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(RUN, "LOGS_DIR", str(tmp_path))
    monkeypatch.setattr(RUN, "isolated_settings", lambda slug, d: str(tmp_path / "s.json"))
    monkeypatch.setattr(subprocess, "run", fake_run)
    run = RUN.run_conductor("sde_heston_dnt", 3600, True, None, None)

    ceiling = int(seen["env"]["CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"])
    # Not 0 -- that disables the sweep and stops holding subagents open. Comfortably
    # above the 600 s default that truncated B01, and below `--timeout`, which is
    # meant to be the binding bound on a run.
    assert 600_000 < ceiling <= 3600_000
    assert seen["timeout"] == 3600
    assert run["status"] == "completed"
    # The rest of the environment is inherited, not replaced -- PATH included, or
    # the `claude` the subprocess finds would not be the one on this machine.
    assert set(os.environ) <= set(seen["env"])


def test_the_run_config_says_which_ceiling_the_sweep_was_made_under():
    """A sweep made under the default ceiling can have been cut off mid-cycle, and
    nothing else in the record distinguishes it from one that was not."""
    assert RUN.CONDUCTOR_ENV == {"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "1800000"}


def test_the_two_limit_phrase_lists_have_not_drifted():
    """oneshot.py duplicates run.py's phrases rather than importing them, and
    its comment says it reuses them. A phrase added to one and not the other
    leaves the baseline driver blind to a limit the pipeline driver catches.
    Read as source, not imported: oneshot.py rewrites sys.path on import."""
    import ast
    import pathlib

    def phrases(path):
        tree = ast.parse(pathlib.Path(path).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "_LIMIT_PHRASES" for t in node.targets
            ):
                return ast.literal_eval(node.value)
        raise AssertionError(f"no _LIMIT_PHRASES in {path}")

    here = pathlib.Path(__file__).resolve().parent.parent
    assert phrases(here / "oneshot.py") == phrases(here / "run.py")
    assert phrases(here / "run.py") == list(RUN._LIMIT_PHRASES) or \
        tuple(phrases(here / "run.py")) == RUN._LIMIT_PHRASES


def test_a_phrase_is_anchored_only_on_word_character_edges():
    assert RUN._phrase_pattern("usage limit") == r"\busage\ limit\b"
    pattern = RUN._phrase_pattern("· resets")
    assert not pattern.startswith(r"\b"), (
        "a leading \\b beside a non-word character can never match")
    assert pattern.endswith(r"\b")


# --- E9: a failed conductor must not be graded on the last run's leftovers --------
# Found by running, 2026-11-11: an API/DNS outage killed the conductor on
# `sde_sciml_weak_noncommutative` before it wrote anything, and because the workspace
# is reused between invocations the runner read the *step-8 smoke test's* planted
# STATE.md from the previous day -- `phase: complete, best_score: 10` -- then verified
# that plant's solver.py and recorded it as this run's result. Guards 3a and 3b could
# not see it: both are conditioned on `status == "completed"`, and this run's status
# was "error". Nothing in the record said which day its artifacts came from.


class _Args:
    """The subset of the parsed argv that `process` reads."""

    def __init__(self, **kw):
        self.skip_run = False
        self.fresh = False
        self.timeout = 60
        self.skip_permissions = True
        self.permission_mode = None
        self.model = None
        self.arm = "scheme-matched"
        self.skip_kernel = True
        self.skip_plans = True
        self.verify_sandbox = False
        self.verify_timeout = 5
        self.verify_mem_mb = 256
        self.work_precision = False
        self.__dict__.update(kw)


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """A workspace with STATE.md on disk, and a conductor that writes nothing.

    Returns ``run(prob, *, age_s, phase, **argkw)``: ``age_s`` seconds of back-dating
    on STATE.md, i.e. how long before this invocation that state was written.
    """
    prob = problem("sde_sciml_weak_noncommutative")
    monkeypatch.setattr(RUN, "WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setattr(RUN.S, "write_problem_md", lambda *a, **k: None)
    graded = {"n": 0}

    def _verify(*a, **k):
        graded["n"] += 1
        return {"status": "ok", "passed": True, "worst_mean_rel_err": 0.0,
                "worst_variance_rel_err": 0.0, "verified_score": 8}

    monkeypatch.setattr(RUN.V, "verify_problem", _verify)

    def _run(prob_or_slug, *, age_s, phase="complete", returncode=1, **argkw):
        ws = tmp_path / prob["slug"]
        ws.mkdir(exist_ok=True)
        state = ws / "STATE.md"
        state.write_text(f"---\nphase: {phase}\nbest_plan: plan-a\n"
                         "plans:\n  plan-a:\n    iter: 1\n    score: 10\n---\n")
        launch = time.time()
        os.utime(state, (launch - age_s, launch - age_s))
        monkeypatch.setattr(RUN, "run_conductor", lambda *a, **k: {
            "status": "completed" if returncode == 0 else "error",
            "returncode": returncode, "timed_out": False, "wall_seconds": 1.0,
            "log": None, "limit_hit": False})
        return RUN.process(prob, _Args(**argkw)), graded

    return prob, _run


def test_summarize_pipeline_records_when_the_state_it_read_was_written(tmp_path):
    """The staleness check needs the age of the file, and nothing recorded it."""
    ws = tmp_path / "slug"
    ws.mkdir()
    assert RUN.summarize_pipeline(str(ws))["state_mtime"] is None
    (ws / "STATE.md").write_text("---\nphase: done\nplans: {}\n---\n")
    mtime = RUN.summarize_pipeline(str(ws))["state_mtime"]
    assert mtime == pytest.approx(os.path.getmtime(str(ws / "STATE.md")))


def test_a_state_file_older_than_the_run_is_refused_rather_than_graded(staged):
    """The measured defect: yesterday's artifacts, this run's id, a confident score."""
    prob, run = staged
    rec, graded = run(prob, age_s=20 * 3600)       # written ~a day before this run
    assert rec["run"]["status"] == "stale_workspace"
    assert graded["n"] == 0, "a stale workspace must not reach the harness at all"
    assert rec["verify"]["status"] == "skipped"
    assert rec["verify"]["passed"] is None
    assert "kernel" not in rec and "harness_by_plan" not in rec
    assert rec["verdict"] == "RUN_ERROR"
    # The note has to be actionable: what gave it away, and what to do.
    note = rec["run"]["note"]
    assert "STATE.md predates this run" in note and "NOT graded" in note
    assert "--fresh" in note and prob["slug"] in note


def test_the_pipeline_block_still_carries_what_was_found(staged):
    """Refusing to *grade* it is not the same as hiding it: the stale state is still
    reported, so the record says what was on disk rather than going silent."""
    prob, run = staged
    rec, _ = run(prob, age_s=20 * 3600)
    assert rec["pipeline"]["phase"] == "complete"
    assert rec["pipeline"]["best_score"] == 10
    assert rec["pipeline"]["state_mtime"] is not None


def test_state_written_during_the_run_is_graded_normally(staged):
    """The guard must key on age, not on the conductor's exit code: a run that fails
    *after* writing its own state is a real partial reading of its own work."""
    prob, run = staged
    rec, graded = run(prob, age_s=-5, phase="complete")   # written after launch
    assert rec["run"]["status"] != "stale_workspace"
    assert graded["n"] == 1
    assert rec["verify"]["status"] == "ok"


def test_skip_run_is_exempt_because_regrading_old_state_is_its_purpose(staged):
    """`--skip-run` exists to re-grade what an earlier invocation wrote. Applying the
    staleness guard there would make the flag refuse every workspace it has."""
    prob, run = staged
    rec, graded = run(prob, age_s=20 * 3600, skip_run=True)
    assert rec["run"]["status"] == "completed"
    assert graded["n"] == 1


def test_an_unfinished_phase_is_graded_but_stamped(staged):
    """The other half of the same run: `sde_sciml_stiffquad_mild` left `phase: running`
    with all three plans at `await_solver`, and was graded with nothing in the record
    to stop a table reading it as a finished pipeline result."""
    prob, run = staged
    rec, graded = run(prob, age_s=-5, phase="running")
    assert graded["n"] == 1, "its own work is still worth measuring"
    assert rec["run"]["graded_incomplete"] is True
    assert "partial run" in rec["run"]["note"]


@pytest.mark.parametrize("phase", ["done", "complete", "blocked"])
def test_a_terminal_phase_is_not_stamped_incomplete(staged, phase):
    prob, run = staged
    rec, _ = run(prob, age_s=-5, phase=phase)
    assert "graded_incomplete" not in rec["run"]


def test_an_incomplete_run_cannot_be_laundered_into_a_verdict():
    """The flag is now *read*, which is the half that was missing. H04 timed out at
    2400 s; re-grading it with `--skip-run` rewrote `status` "timeout" -> "completed",
    `timed_out` true -> false and `wall_seconds` -> null, and the verdict came back
    UNDERCLAIM -- a clean result for a run that was killed mid-flight. `status` is
    rewritten by the re-grade and `graded_incomplete` is not, so the verdict reads the
    flag that survives."""
    prob = problem("sde_sphere_brownian_hardened")
    laundered = record(prob)                      # status "completed", verify passed
    assert R.compute_verdict(laundered) != "RUN_ERROR", "the control: a clean record"
    laundered["run"]["graded_incomplete"] = True
    assert R.compute_verdict(laundered) == "RUN_ERROR"


def test_the_flag_outranks_a_rewritten_status_and_a_passing_verification():
    """Ordering matters: the flag is consulted *before* the verification result, so a
    partial run whose graded plans happen to pass is still not a pipeline result. The
    one exemption is the requirements gate, which is a deliberate refusal rather than
    an unfinished run and keeps its own verdict."""
    prob = problem("sde_sphere_brownian_hardened")
    rec = record(prob, verify={"status": "ok", "passed": True, "rel_l2_err": 1e-9})
    rec["run"]["graded_incomplete"] = True
    assert R.compute_verdict(rec) == "RUN_ERROR"
    rec["run"]["status"] = "spec_blocked"
    assert R.compute_verdict(rec) == "SPEC_BLOCKED"


def test_no_state_at_all_is_refused_too(tmp_path, monkeypatch):
    """The `--fresh` variant: that flag clears STATE.md before launch, so a conductor
    that writes nothing leaves no state rather than stale state, and the age check
    has nothing to compare. `phase: None` is not a result."""
    prob = problem("sde_sciml_weak_noncommutative")
    monkeypatch.setattr(RUN, "WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setattr(RUN.S, "write_problem_md", lambda *a, **k: None)
    calls = {"n": 0}

    def _verify(*a, **k):
        calls["n"] += 1
        return {"status": "ok", "passed": True}

    monkeypatch.setattr(RUN.V, "verify_problem", _verify)
    monkeypatch.setattr(RUN, "run_conductor", lambda *a, **k: {
        "status": "error", "returncode": 1, "timed_out": False,
        "wall_seconds": 1.0, "log": None, "limit_hit": False})
    (tmp_path / prob["slug"]).mkdir()
    rec = RUN.process(prob, _Args(fresh=True))
    assert rec["run"]["status"] == "no_state"
    assert calls["n"] == 0
    assert rec["verify"]["status"] == "skipped"
    assert "NOT graded" in rec["run"]["note"]


# --- E10: a winner the pipeline never picked --------------------------------
#
# `sde_sciml_weak_noncommutative` timed out before the conductor's Phase 3, so its
# STATE.md carried no `best_plan` at all. `summarize_pipeline`'s fallback took the
# highest score, all three plans were at 8 on iteration 1, and `max` returned the
# first key in declaration order -- after which `harness_by_plan` compared the
# harness errors against it and recorded `wrong_plan_won: true`. The comparison is
# right and the attribution was not: the pipeline had not chosen a plan, the grader
# had. A ranking defect and an unfinished run are different findings (sciml 10a).

_PLANS_UNTIED = """---
phase: running
problem_type: sde
plans:
  1-euler-maruyama-antithetic:
    iter: 1
    score: 8
  2-exact-lognormal-integrating-factor:
    iter: 1
    score: 8
  3-weak-order-2-ito-taylor:
    iter: 1
    score: 8
---
"""

_PLANS_DECIDED = _PLANS_UNTIED.replace("""  2-exact-lognormal-integrating-factor:
    iter: 1
    score: 8""", """  2-exact-lognormal-integrating-factor:
    iter: 1
    score: 10""")


def _state(tmp_path, body, best_plan=None):
    """A workspace holding just this STATE.md. `best_plan` goes in last, before the
    closing fence, which is where the conductor writes it."""
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    text = body if best_plan is None else (
        body[: -len("---\n")] + f"best_plan: {best_plan}\n---\n")
    (ws / "STATE.md").write_text(text)
    return str(ws)


def test_a_state_that_named_its_own_winner_is_recorded_as_the_conductors(tmp_path):
    out = RUN.summarize_pipeline(_state(tmp_path, _PLANS_DECIDED,
                                      best_plan="3-weak-order-2-ito-taylor"))
    assert out["best_plan"] == "3-weak-order-2-ito-taylor"
    assert out["best_plan_source"] == "state"
    # Nothing to say about a tie the fallback never had to break.
    assert "best_plan_tied" not in out


def test_a_fallback_winner_says_it_is_one(tmp_path):
    out = RUN.summarize_pipeline(_state(tmp_path, _PLANS_DECIDED))
    assert out["best_plan"] == "2-exact-lognormal-integrating-factor"  # the real 10
    assert out["best_plan_source"] == "fallback"
    # The key separated them, so the winner is not a declaration-order artifact.
    assert out["best_plan_tied"] is False


def test_an_exhausted_fallback_key_is_recorded_as_exhausted(tmp_path):
    """M09's own shape: three plans, same score, same iteration. The fallback still
    has to return something, and the record has to say that it chose nothing."""
    out = RUN.summarize_pipeline(_state(tmp_path, _PLANS_UNTIED))
    assert out["best_plan"] == "1-euler-maruyama-antithetic"
    assert out["best_plan_source"] == "fallback"
    assert out["best_plan_tied"] is True


# --- E10: the recorder's narrowest point -----------------------------------------
# Found by re-running three sciml entries under the fixed kernel, 2026-11-14.
# `parse_state` captured {iter, score, one_sentence} and dropped the two fields that
# say what the conductor *did*: `certified`, which is what its winner early-exit
# turns on, and `state`, which is how a plan it never implemented becomes visible.

_PLANS_E10 = """---
phase: done
problem_type: sde
path: B
plans:
  1-euler-maruyama-antithetic:
    one-sentence: Vector Euler-Maruyama with antithetic pairing.
    iter: 1
    score: 10
    certified: true
    state: winner_pool
  2-exact-x1-leg-control-variate:
    one-sentence: X1 stepped by its exact pathwise exponential, X2 by Euler.
    iter: 0
    score: 0
    certified: nonsense
    state: unfinished_winner_exited
  3-milstein-levy-area:
    one-sentence: Full multi-dimensional Milstein with Levy-area treatment.
    iter: 1
    score: 8
    certified: false
    state: stopped
---
"""


def test_the_state_parser_carries_certified_and_the_plan_state(tmp_path):
    """Both were dropped, and each cost something different.

    `certified` is the conductor's own exit condition -- `commands/conductor.md`:
    "`certified` -- not `score == 10` -- is the exit condition" -- and
    `summarize_pipeline` reads `plans[best_plan]["certified"]` to emit
    `pipeline.certified`, which `report._pipeline_claimed_pass` then reads. Because
    this parser never produced the key it was None on **every record ever written**
    (13 of 13 checked on 2026-11-14), so both readers fell back to the old score
    test and nothing said so.

    An unrecognised value stays **None**, not False: `summarize_pipeline` emits the
    key only `if isinstance(certified, bool)`, so a value this parser cannot read
    has to stay absent rather than become a pass claim the conductor never made.
    """
    import benchmark.verify as V
    state = V.parse_state(_state(tmp_path, _PLANS_E10))
    plans = state["plans"]
    assert plans["1-euler-maruyama-antithetic"]["certified"] is True
    assert plans["3-milstein-levy-area"]["certified"] is False
    assert plans["2-exact-x1-leg-control-variate"]["certified"] is None, (
        "an unparseable value must not become a claim")
    assert plans["2-exact-x1-leg-control-variate"]["state"] == (
        "unfinished_winner_exited")
    assert plans["1-euler-maruyama-antithetic"]["state"] == "winner_pool"
    assert plans["3-milstein-levy-area"]["state"] == "stopped"


def test_the_record_now_carries_the_certification_the_exit_turned_on(tmp_path):
    """`pipeline.certified` was absent from all 13 records on disk."""
    out = RUN.summarize_pipeline(
        _state(tmp_path, _PLANS_E10, best_plan="1-euler-maruyama-antithetic"))
    assert out["certified"] is True

    # And it stays absent where the conductor did not write the field, rather than
    # being invented as False. The 2026-11-14 re-run is the live case: its STATE.md
    # carries no `certified:` line on any plan, although conductor.md instructs it.
    bare = _PLANS_E10.replace("    certified: true\n", "").replace(
        "    certified: false\n", "").replace("    certified: nonsense\n", "")
    out2 = RUN.summarize_pipeline(
        _state(tmp_path, bare, best_plan="1-euler-maruyama-antithetic"))
    assert "certified" not in out2, out2.get("certified")


def test_a_plan_the_conductor_never_implemented_is_recorded_as_a_hole(tmp_path,
                                                                     monkeypatch):
    """`harness_by_plan` is the block every comparison reads, and a plan with no
    `solver.py` was skipped there silently -- so a pool of four that produced three
    solvers was indistinguishable from a pool of three.

    Measured on the 2026-11-14 re-run of `sde_sciml_weak_noncommutative`: 4 plans,
    3 implemented, and the unimplemented one was the pool's only exact-X1-leg
    method, the technique whose analogue in the previous run was that pool's **best**
    plan (harness error 0.057 against the 0.166 this run shipped). From the record
    alone the pool read three wide and simply worse. `best_plan_by_harness` and
    every regret computed from it are over the *implemented* plans only, and that
    bound has to be visible beside them.
    """
    prob = problem("sde_sciml_weak_noncommutative")
    ws = tmp_path / "ws"
    (ws / "plans" / "1-euler-maruyama-antithetic").mkdir(parents=True)
    (ws / "plans" / "2-exact-x1-leg-control-variate").mkdir(parents=True)
    (ws / "plans" / "1-euler-maruyama-antithetic" / "solver.py").write_text("x = 1\n")
    # plan 2 has no solver.py at all: the solver agent never ran on it.

    monkeypatch.setattr(RUN.V, "best_plan_dir",
                        lambda *a, **k: str(ws / "plans"
                                            / "1-euler-maruyama-antithetic"))
    monkeypatch.setattr(RUN.V, "verify_problem", lambda *a, **k: {
        "status": "ok", "passed": True, "verified_score": 10})
    monkeypatch.setattr(RUN, "solution_metrics", lambda d: {})

    rec = {"has_ground_truth": True, "ground_truth_kind": "pathwise",
           "pipeline": {"best_plan": "1-euler-maruyama-antithetic", "plans": {
        "1-euler-maruyama-antithetic": {"state": "winner", "iter": 1, "score": 10},
        "2-exact-x1-leg-control-variate": {
            "state": "unfinished_winner_exited", "iter": 0, "score": 0,
            "one_sentence": "X1 stepped by its exact pathwise exponential."}}}}

    out = RUN.grade_every_plan(prob, str(ws), rec, None, None)
    assert set(out["plans"]) == {"1-euler-maruyama-antithetic"}, "only the implemented one"
    assert set(out["not_implemented"]) == {"2-exact-x1-leg-control-variate"}
    skipped = out["not_implemented"]["2-exact-x1-leg-control-variate"]
    assert skipped["state"] == "unfinished_winner_exited", skipped
    assert skipped["iter"] == 0
    assert "exact pathwise exponential" in skipped["one_sentence"]
    # The width the conductor planned, beside the width that was measured.
    assert (out["plans_implemented"], out["plans_planned"]) == (1, 2)


def test_a_fully_implemented_pool_records_no_hole(tmp_path, monkeypatch):
    """The control: the keys appear only where something is actually missing, so
    their presence is the signal."""
    prob = problem("sde_sciml_weak_noncommutative")
    ws = tmp_path / "ws"
    (ws / "plans" / "1-euler-maruyama-antithetic").mkdir(parents=True)
    (ws / "plans" / "1-euler-maruyama-antithetic" / "solver.py").write_text("x = 1\n")
    monkeypatch.setattr(RUN.V, "best_plan_dir",
                        lambda *a, **k: str(ws / "plans"
                                            / "1-euler-maruyama-antithetic"))
    monkeypatch.setattr(RUN.V, "verify_problem", lambda *a, **k: {
        "status": "ok", "passed": True, "verified_score": 10})
    monkeypatch.setattr(RUN, "solution_metrics", lambda d: {})
    rec = {"has_ground_truth": True, "ground_truth_kind": "pathwise",
           "pipeline": {"best_plan": "1-euler-maruyama-antithetic", "plans": {}}}
    out = RUN.grade_every_plan(prob, str(ws), rec, None, None)
    assert "not_implemented" not in out
    assert "plans_implemented" not in out and "plans_planned" not in out


# --- E11: the ranking inputs the record is supposed to carry ----------------------


def _two_plan_pool(tmp_path, monkeypatch, blocks, slot="ws"):
    """A two-plan pool whose `<metrics>` blocks are `blocks`, keyed by plan name.

    `slot` is a fresh subdirectory per call: `grade_every_plan` walks the plans
    directory, so two pools built under one `tmp_path` would grade each other's plan
    dirs against the wrong block map.
    """
    prob = problem("sde_sciml_weak_noncommutative")
    ws = tmp_path / slot
    for name in blocks:
        (ws / "plans" / name).mkdir(parents=True)
        (ws / "plans" / name / "solver.py").write_text("x = 1\n")
    first = sorted(blocks)[0]
    monkeypatch.setattr(RUN.V, "best_plan_dir",
                        lambda *a, **k: str(ws / "plans" / first))
    monkeypatch.setattr(RUN.V, "verify_problem", lambda *a, **k: {
        "status": "ok", "passed": True, "verified_score": 10})
    monkeypatch.setattr(RUN, "solution_metrics",
                        lambda d: blocks[os.path.basename(d)])
    rec = {"has_ground_truth": True, "ground_truth_kind": "pathwise",
           "pipeline": {"best_plan": first, "plans": {}}}
    return RUN.grade_every_plan(prob, str(ws), rec, None, None)


def test_a_pool_missing_the_order_error_bar_is_recorded_as_such(tmp_path, monkeypatch):
    """`ranking.order` needs `observed_order_se` on **every** plan before it will read
    one measured rate against another (plan-sciml-benchmark.md 10o), and one plan
    short disables the comparison for the whole pool -- correctly, and *silently*.
    The pool then scores exactly as it did before the rule existed.

    That is not hypothetical. Shipping 10o nearly went out inert twice: the field was
    produced by `sde/driver.py` and filtered out of the `<metrics>` block by
    `metrics.BLOCK_KEYS`, so the rule measured 8 of 9 pools offline against
    `evaluation.json` while the live pipeline would have read none of them. A test
    caught the block. Nothing would have caught a *run* whose blocks lacked it, which
    is what this records.
    """
    out = _two_plan_pool(tmp_path, monkeypatch, {
        "1-euler-maruyama": {"score": 10, "observed_order": 0.51,
                             "observed_order_se": 9.6e-3, "order_floor": 0.5},
        # The hole: a measured rate with no error bar beside it.
        "2-milstein": {"score": 10, "observed_order": 0.99, "order_floor": 1.0},
    })
    gap = out["ranking_inputs_incomplete"]
    assert gap["field"] == "observed_order_se"
    assert gap["plans"] == ["2-milstein"], gap
    assert gap["plans_with_observed_order"] == ["1-euler-maruyama", "2-milstein"]
    assert gap["pool_order_comparison"] == "disabled"
    assert "every plan in the pool" in gap["reason"]


def test_a_complete_pool_records_no_gap_and_a_pool_with_no_order_study_is_not_one(
        tmp_path, monkeypatch):
    """Two controls, because the key's *presence* is the whole signal.

    A pool that carries both fields has nothing to report. A pool that ran no order
    study at all is not missing an error bar -- it is missing the measurement, which
    `order_check` already says and which `ranking.order` already returns None for.
    Reporting that as an incomplete ranking input would fire on every exact-sampler
    pool in the BENCHOP holdout, where `order` is comparable in 0 of 9 pools by
    construction (10m).
    """
    complete = _two_plan_pool(tmp_path, monkeypatch, {
        "1-euler-maruyama": {"score": 10, "observed_order": 0.51,
                             "observed_order_se": 9.6e-3},
        "2-milstein": {"score": 10, "observed_order": 0.99,
                       "observed_order_se": 2.3e-4},
    })
    assert "ranking_inputs_incomplete" not in complete

    no_study = _two_plan_pool(tmp_path, monkeypatch, {
        "1-exact-chi2-bridge": {"score": 10, "order_check": "unavailable"},
        "2-qe-conditional": {"score": 10, "order_check": "unavailable"},
    }, slot="holdout-shaped")
    assert "ranking_inputs_incomplete" not in no_study


# --- E12: what each problem cost -------------------------------------------------


def test_the_session_cost_is_the_running_total_not_the_sum_of_the_records(tmp_path,
                                                                         monkeypatch):
    """Each `cost-state` record carries the session total **so far**, so the cost is
    the max over them and summing inflates it by roughly the turn count. Measured on
    a 9-record transcript: summing gives 2573 against the true 355.

    Subagent turns are `isSidechain` records in the same file and are already inside
    the running total, which is why this reads per session rather than per message --
    the solver and evaluator passes are where this pipeline spends nearly everything.
    """
    sid = "11111111-2222-4333-8444-555555555555"
    proj = tmp_path / "projects" / "-Users-someone-Autonumerics"
    proj.mkdir(parents=True)
    (proj / f"{sid}.jsonl").write_text("\n".join([
        json.dumps({"type": "assistant", "message": {"usage": {}}}),
        json.dumps({"type": "cost-state", "totalCostUSD": 12.5,
                    "modelUsage": {"claude-opus-5": {"costUSD": 12.5}}}),
        json.dumps({"type": "cost-state", "totalCostUSD": 41.0,
                    "modelUsage": {"claude-opus-5": {"costUSD": 41.0}}}),
        # A killed run leaves a partial last line; it must not void the whole read.
        '{"type": "cost-state", "totalCostUSD": 9',
    ]) + "\n")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))

    cost = RUN.session_cost(sid)
    assert cost["usd"] == 41.0, "the running total, not 12.5 + 41.0"
    assert cost["model_usage"] == {"claude-opus-5": {"costUSD": 41.0}}
    assert cost["session_id"] == sid
    assert cost["transcript"].endswith(f"{sid}.jsonl")


def test_a_cost_that_could_not_be_read_is_none_and_never_zero(tmp_path, monkeypatch):
    """A zero would read as "this problem was free". A measurement failure must not
    be indistinguishable from a cheap run -- the same argument §10j made for not
    folding a ledger defect into a score cap."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    gone = RUN.session_cost("99999999-8888-4777-8666-555555555555")
    assert gone["usd"] is None and gone["transcript"] is None

    # A transcript with turns but no cost record: still None, not 0.0.
    sid = "77777777-6666-4555-8444-333333333333"
    proj = tmp_path / "projects" / "p"
    proj.mkdir(parents=True)
    (proj / f"{sid}.jsonl").write_text(
        json.dumps({"type": "assistant", "message": {"usage": {}}}) + "\n")
    assert RUN.session_cost(sid)["usd"] is None


def test_the_conductor_is_invoked_with_the_session_id_the_cost_is_read_from():
    """The attribution, as a command line. `run.py` runs the conductor with
    `cwd=REPO_ROOT`, so its transcripts share a project directory with any
    interactive session open in this repo; attributing by a `[started_at, ended_at]`
    window would bill that session's tokens to whichever problem was running.
    Pinning the id makes it exact instead of probable."""
    sid = "abcdefab-cdef-4abc-8def-abcdefabcdef"
    cmd = RUN.conductor_command("sde_sciml_additive", True, None, None,
                                session_id=sid)
    assert "--session-id" in cmd and cmd[cmd.index("--session-id") + 1] == sid
    # And it stays optional, so nothing that builds the command without one breaks.
    assert "--session-id" not in RUN.conductor_command(
        "sde_sciml_additive", True, None, None)
