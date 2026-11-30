"""The `notable-hardened` suite: same scenarios, no scaffolding, two tighter gates.

`docs/plan-harden-notable.md` §19. The suite exists because §18 measured that
hardening by *parameter* cannot create a decision in this pipeline -- a harder number
is visible in the brief, so both the one-shot solver and the planner adapt to it. The
axis left untested was what the brief *says*, and that is what these nine entries
change.

Three properties need pinning, because each one is a way the suite could quietly stop
being what it claims:

1. **The scenario cannot drift.** Each entry is its notable original with a listed set
   of keys overridden, so the equation, parameters, horizon, step, path count, seed and
   truth are the same objects. If someone edits one, both move together -- which is the
   point. These are still the recognisable problems of the literature.
2. **The scaffolding is really gone.** Each removed phrase is asserted *present in the
   original and absent from the restatement*, so the test proves a removal rather than
   describing one.
3. **What makes the problem well posed stays.** Withholding the Ito/Stratonovich
   convention, an attainable boundary or a compensated jump channel would make an entry
   ambiguous rather than harder: a solver that fails on a guessed convention has been
   measured on a coin flip. Those facts are asserted present.

The two gate changes are checked against the preserved candidate set rather than
asserted, which is §7 step 3's protocol: the correct scheme must clear the new gate and
the weak candidate must fail it, each by more than twice the Monte-Carlo margin.
"""

import json
import pathlib

import pytest

import benchmark.problems as P
import benchmark.run as RUN
import benchmark.setup as S
import benchmark.verify as V

ROOT = pathlib.Path(__file__).resolve().parents[2]
CALIBRATION = ROOT / "docs/harden-calibration-2026-11-28.json"

SUITE = P.notable_hardened_problems()

#: H10 was authored directly into this suite (§21) rather than restated from a
#: `notable` original, so the copy-and-override and scaffolding-removal properties
#: do not apply to it -- it has no original to drift from and none to strip.
AUTHORED = ("H10",)

#: Per entry: phrases the restatement must not contain, which its original does. These
#: are the scaffolding -- the name, the structure, what the grading measures, which
#: decision matters -- not the modelling facts.
#: Read from the entries, not declared here. The phrase list used to live in this
#: file, which made it invisible to `run.leakage_scan` -- the detector that searches a
#: run's own transcript for them. One declaration, two consumers; a phrase list only a
#: test can see is how `benchmark/results/` acquired runs of unverifiable validity.
REMOVED = {p["id"]: list(p["withheld_phrases"])
           for p in P.notable_hardened_problems() if p["withheld_phrases"]}

#: Per entry: facts that must survive, because without them the problem is ambiguous
#: rather than hard.
KEPT = {
    "H01": ["two independent", "path by path", "dW_sub", "step by step"],
    "H02": ["Stratonovich", "not Ito ones", "amplitude |X|", "path by path"],
    "H03": ["X > 0", "strictly positive"],
    "H04": ["simplex", "attainable", "a_ij(x) = x_i ( delta_ij - x_j )",
            "allele_covariance", "sigma sigma^T = a"],
    "H05": ["compensated", "kappa = E[Y] - 1", "call_price"],
    "H06": ["(0, N)", "inside [0, N]"],
    "H07": ["(q, p), in that order", "omega = 7.25"],
    "H08": ["strictly positive", "inv_var_mean", "reciprocal"],
    "H09": ["geometric-average", "A = exp(", "call_price", "geo_average_variance"],
}


def _by_id(pid):
    return next(p for p in SUITE if p["id"] == pid)


def _original(entry):
    return P.by_slug(entry["slug"][: -len("_hardened")])


def _flat(text):
    """Collapse whitespace before matching a phrase.

    The phrases below are semantic; where a line break falls in the source is not.
    Without this, "the Levy\narea" hides the phrase "Levy area" and the test
    passes or fails on rewrapping -- which it did on the first run."""
    return " ".join(text.split())


def test_the_suite_is_ten_entries_in_its_own_suite():
    assert len(SUITE) == 10
    assert [p["id"] for p in SUITE] == [f"H0{i}" for i in range(1, 10)] + ["H10"]
    assert {p["id"] for p in SUITE} - set(REMOVED) == set(AUTHORED)
    assert all(S.problem_suite(p) == "notable-hardened" for p in SUITE)
    assert "notable-hardened" in S.SUITES
    assert len(S.apply_suite_filter(list(P.PROBLEMS), "", suite="notable-hardened")) == 10
    # Ids and slugs stay globally unique, or `--only` and the record key collide.
    assert len({p["id"] for p in P.PROBLEMS}) == len(P.PROBLEMS)
    assert len({p["slug"] for p in P.PROBLEMS}) == len(P.PROBLEMS)


def test_the_notable_suite_is_untouched():
    """The whole reason this is a suite and not an edit: `notable`'s published numbers
    stay quotable against the problems they were measured on."""
    assert len(P.notable_problems()) == 9
    assert all(p["slug"] + "_hardened" in {q["slug"] for q in SUITE}
               for p in P.notable_problems())


@pytest.mark.parametrize("pid", sorted(REMOVED))
def test_the_scenario_is_the_original_in_every_key_but_the_declared_ones(pid):
    """Property 1. Anything not declared is the *same object*, so the two entries
    cannot describe different mathematics."""
    entry = _by_id(pid)
    base = _original(entry)
    spec = P.HARDENED[base["slug"]]
    allowed = set(P.HARDENED_OWN_KEYS) | set(spec.get("overrides") or {})
    assert set(entry) - set(base) <= allowed, "a hardened entry invented a key"
    differing = {k for k in base if k not in allowed and entry[k] is not base[k]
                 and entry[k] != base[k]}
    assert differing == set(), f"{pid} drifted from its original in {differing}"
    # The expensive, correctness-bearing objects are identical by identity, not merely
    # equal: the truth, its validation route and the diffusion are shared.
    for key in ("moments", "functional_truth", "pathwise_truth", "pathwise_reference",
                "stationary_moments", "diagnostics", "T", "dt", "num_paths", "seed"):
        if key in base:
            assert entry[key] is base[key], (pid, key)


@pytest.mark.parametrize("pid", sorted(REMOVED))
def test_the_scaffolding_is_gone_and_was_there_before(pid):
    """Property 2. Each phrase is proved removed, not merely declared absent."""
    entry = _by_id(pid)
    original = _flat(_original(entry)["description"])
    hardened = _flat(entry["description"])
    for phrase in REMOVED[pid]:
        assert phrase in original, f"{pid}: {phrase!r} was not in the original"
        assert phrase not in hardened, f"{pid}: {phrase!r} survived the restatement"


@pytest.mark.parametrize("pid", sorted(KEPT))
def test_what_makes_the_problem_well_posed_survives(pid):
    """Property 3. A withheld modelling fact measures a coin flip, not a scheme."""
    hardened = _flat(_by_id(pid)["description"])
    for phrase in KEPT[pid]:
        assert phrase in hardened, f"{pid}: {phrase!r} was removed and should not be"


def test_every_entry_records_what_it_withholds():
    """The de-hinting is reviewable rather than asserted: a reader of the record can
    see what this statement did not say."""
    for p in SUITE:
        assert p["withheld"] and len(p["withheld"]) > 30, p["id"]
        assert p["withheld"] in p["challenge"]


def test_the_restatement_never_quotes_an_answer():
    """The rule the notable header already drew, held tighter here."""
    for p in SUITE:
        text = _flat(p["description"])
        for value in (p.get("functional_truth") or {}).values():
            assert f"{float(value):.4g}" not in text, p["id"]
        assert "known exactly" not in text and "closed form" not in text, p["id"]


def test_the_staged_brief_still_carries_the_solver_contract():
    """De-hinting removes the interpretation, never the contract -- otherwise the
    one-shot comparison stops being fair and grading stops being possible."""
    for p in SUITE:
        md = _flat(p["description"] + S.contract_footer(p))
        assert "solve_sde" in md and "default_rng(seed)" in md, p["id"]
        assert "terminal_paths" in md, p["id"]


# --- the two gate hardenings, measured against the preserved candidate set ----------


def _calibration():
    if not CALIBRATION.exists():  # pragma: no cover - the file is committed
        pytest.skip("calibration data is not present")
    return {rec["slug"]: rec for rec in json.loads(CALIBRATION.read_text())
            if rec.get("slug")}


@pytest.mark.parametrize("pid,base_slug,factor", [
    ("H02", "sde_kubo_oscillator", 0.2 / 0.01),
    ("H03", "sde_aitsahalia_rate", 0.10 / 0.02),
])
def test_the_tightened_gate_separates_the_preserved_pool_resolvably(pid, base_slug, factor):
    """§7 step 3. Tightening a gate does not change any solver's error -- it moves the
    pass line through the pool -- so the preserved candidates settle whether the new
    line is in a useful place. I1 must hold *resolvably*: the correct scheme clears the
    gate and the weak candidate fails it, each by more than twice the Monte-Carlo
    margin on the deciding statistic. Checking only the point estimates is the mistake
    the first pass of this calculation made."""
    rec = _calibration()[base_slug]
    cands = [c for c in rec["candidates"]
             if c.get("status") == "ok" and c.get("harness_error") is not None]
    errs = sorted(c["harness_error"] for c in cands)
    margin = max(c.get("harness_error_margin") or 0.0 for c in cands)
    best, worst = errs[0] * factor, errs[-1] * factor
    bar = margin * factor
    assert best <= 0.5, f"{pid}: the correct scheme no longer clears 2x ({best:.3f})"
    assert worst >= 1.0, f"{pid}: the weak candidate still passes ({worst:.3f})"
    assert 1.0 - best > 2 * bar, f"{pid}: the pass is inside 2x the margin"
    assert worst - 1.0 > 2 * bar, f"{pid}: the failure is inside 2x the margin"


def test_the_two_gate_values_are_the_ones_measured():
    assert _by_id("H02")["pathwise_tol"] == 0.01
    assert _by_id("H03")["var_tol"] == 0.02 and _by_id("H03")["mean_tol"] == 0.01
    # And nothing else moved a gate: the other seven have no resolvable tightening.
    for p in SUITE:
        if p["id"] in ("H02", "H03") or p["id"] in AUTHORED:
            continue
        base = _original(p)
        assert p.get("var_tol") is None and p.get("mean_tol") is None, p["id"]
        assert p.get("pathwise_tol") == base.get("pathwise_tol"), p["id"]


def test_the_per_entry_gate_override_reaches_the_grader():
    """`var_tol` / `mean_tol` are new in verify.py, and a spec field nothing reads is
    the defect `test_spec_field_coverage` exists to catch."""
    h3 = _by_id("H03")
    comps = [("", 0.7488660833578002 * 1.015, 0.04936281113783758)]
    gt = h3["moments"](h3["T"])
    out = V._score_sde_moments(h3, comps, gt, {}, reference=True)
    comp = out["components"][0]
    assert comp["mean_tol"] == pytest.approx(0.01), "the declared gate was ignored"
    assert comp["variance_tol"] == pytest.approx(0.02)
    # 1.5% mean error passes the notable gate (5%) and fails the hardened one (1%).
    assert comp["mean_ok"] is False
    assert V._score_sde_moments(_original(h3), comps, gt, {}, reference=True
                                )["components"][0]["mean_ok"] is True


# --- two defects the new suite exposed in the staging code --------------------------


def test_the_brief_quotes_the_gate_the_harness_actually_grades():
    """Defect, found by staging H03 (§19c). `contract_footer` quoted the global
    `SDE_VAR_TOL` / `SDE_MEAN_TOL`, so H03's brief said 10% / 5% while the harness
    graded it at 2% / 1%. A brief that misstates its own gate sets a different task
    than the one being scored, and on the one-shot side the brief *is* the whole
    input."""
    h3 = _by_id("H03")
    footer = S.contract_footer(h3)
    assert "relative error < 2%" in footer and "relative error < 1%" in footer
    assert "< 10%" not in footer and "< 5%" not in footer
    # The original still quotes the suite defaults, i.e. nothing else moved.
    base = S.contract_footer(_original(h3))
    assert "relative error < 10%" in base and "relative error < 5%" in base
    # And the pathwise gate was already per-entry, so H02 quotes its own.
    assert "at < 1%" in S.contract_footer(_by_id("H02"))
    assert "at < 20%" in S.contract_footer(_original(_by_id("H02")))


def test_the_hardened_suite_sets_the_same_task_not_a_freer_one():
    """Defect, found by staging H07 (§19c). The paragraph that forbids transcribing an
    exactly samplable terminal law was gated on `suite == "notable"`, so the hardened
    restatements silently permitted it -- and H07's terminal law *is* an exactly
    samplable Gaussian. The hardening is meant to remove help, not to change what is
    allowed, or the two suites stop being comparable."""
    import re

    def _gateless(text):
        """The footer with every quoted tolerance blanked, so what is left is the task."""
        return re.sub(r"< ?[0-9.]+%", "<GATE>", text)

    for p in SUITE:
        if p["id"] in AUTHORED:
            continue
        md = S.contract_footer(p)
        base = S.contract_footer(_original(p))
        # The task is identical; only the numbers in the gate may differ. This is a
        # stronger claim than "the scheme requirement is present", and it is the one
        # that keeps the two suites comparable.
        assert _gateless(md) == _gateless(base), p["id"]
        assert md == S.contract_footer(p, arm="scheme-matched"), p["id"]
    # The moment-graded seven carry the paragraph that forbids transcribing an exact
    # law; the two pathwise entries state the same requirement in their own route's
    # words ("advance the state once per step of `dW`").
    for p in SUITE:
        md = S.contract_footer(p)
        assert any(phrase in md for phrase in (
            "time-stepping scheme is required",        # the moment-graded seven
            "once per step of `dW`",                   # H01's route
            "step by step from the increments",        # H02's route
        )), p["id"]
    # The unrestricted arm still differs, on both notable suites alike.
    h7 = _by_id("H07")
    assert S.contract_footer(h7, arm="unrestricted") != S.contract_footer(h7)
    assert "Any method is permitted" in S.contract_footer(h7, arm="unrestricted")


# --- the functional axis: measured on H07 and refused (§20) -------------------------


def test_the_qp_covariance_truth_is_exact_and_cross_checked():
    """§20a. The off-diagonal of the Lyapunov integral `langevin_moments` already
    evaluates, so the truth costs nothing; re-checked here against `solve_ivp` on the
    covariance ODE, which is an independent route to the same number."""
    import numpy as np
    from scipy.integrate import solve_ivp

    prm = P.LANGEVIN_PARAMS
    got = P.langevin_functionals(1.0, **prm)["qp_covariance"]
    A = np.array([[0.0, 1.0], [-prm["omega"] ** 2, -prm["gamma"]]])
    Q = np.array([[0.0, 0.0], [0.0, 2.0 * prm["gamma"] / prm["beta"]]])
    sol = solve_ivp(lambda t, y: (A @ y.reshape(2, 2) + y.reshape(2, 2) @ A.T + Q).ravel(),
                    [0.0, 1.0], np.zeros(4), rtol=1e-12, atol=1e-14)
    assert got == pytest.approx(sol.y[:, -1].reshape(2, 2)[0, 1], rel=1e-9)
    # Small on purpose, and the reason the gate is refused: corr = 0.054.
    moments = P.langevin_moments(1.0, **prm)
    corr = got / (moments["variance_X"] * moments["variance_Y"]) ** 0.5
    assert corr == pytest.approx(0.0536, abs=5e-4)


def test_h07_does_not_declare_the_covariance_as_a_graded_functional():
    """§20b. The mechanism is sound and the schemes really do differ on it (2.5 sigma at
    2M paths), but no gate satisfies I1 with two sigma on both sides below ~6.5M paths
    -- 65x the entry's declared count. Pinned so the functional cannot be added back
    without redoing the calibration that refused it."""
    h7 = _by_id("H07")
    assert h7.get("functional_truth") is None
    assert h7.get("functional_tol") is None
    assert h7["num_paths"] == 100000, "the refusal is relative to this path count"


@pytest.mark.parametrize("paths,relse,best,worst", [
    (100_000, 5.93, 2.36, 7.74),
    (2_000_000, 1.32, 1.66, 4.97),
])
def test_the_refusal_arithmetic_is_what_the_measurement_found(paths, relse, best, worst):
    """The numbers §20b turns on, kept here so the refusal is checkable without
    re-running six solvers. `relse` scales as 1/sqrt(paths) from the 100k measurement,
    which is the property that makes the path count the only lever."""
    assert relse == pytest.approx(5.93 * (100_000 / paths) ** 0.5, rel=0.02)
    # At neither path count does any gate clear 2x on the correct scheme while failing
    # the weak candidate, both by more than twice the margin.
    assert not any(
        best / g <= 0.5 and worst / g >= 1.0
        and (1 - best / g) > 2 * (relse / g) and (worst / g - 1) > 2 * (relse / g)
        for g in [x / 100 for x in range(50, 800)]
    ), "a gate now resolves -- §20b needs redoing"


# --- H10, authored directly into this suite (§21) -----------------------------------


def _sphere_run(kind, paths, dt, seed, sigma, T=1.0):
    """The three schemes the entry's calibration turns on, at a given step."""
    import numpy as np
    rng = np.random.default_rng(seed)
    nt = max(1, int(round(T / dt)))
    dt = T / nt
    X = np.tile([0.0, 0.0, 1.0], (paths, 1)).astype(float)
    for _ in range(nt):
        dW = rng.standard_normal((paths, 3)) * np.sqrt(dt)
        pr = dW - np.sum(X * dW, axis=1, keepdims=True) * X
        if kind == "strat_as_ito":
            X = X + sigma * pr
        elif kind == "ito":
            X = X + sigma * pr - sigma**2 * X * dt
        else:
            v = sigma * pr
            a = np.linalg.norm(v, axis=1, keepdims=True)
            u = np.divide(v, a, out=np.zeros_like(v), where=a > 0)
            X = np.cos(a) * X + np.sin(a) * u
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
    return X


def test_h10_is_the_suites_own_entry_with_no_notable_original():
    h10 = _by_id("H10")
    assert h10["slug"] == "sde_sphere_brownian_hardened"
    assert h10["suite"] == "notable-hardened"
    with pytest.raises(KeyError):
        P.by_slug("sde_sphere_brownian")
    # It is still a notable *problem* -- which is the constraint the suite is under.
    assert "rotational diffusion" in h10["title"]
    assert h10["state_dimension"] == 3 and h10["noise_dimension"] == 3
    assert V.sde_verify_dt(h10) == pytest.approx(0.04), "graded at 25 steps, like the rest"


def test_h10s_truth_is_the_spherical_harmonic_decay():
    """E[P_l(X.X0)] = exp(-sigma^2 l(l+1) T / 2), with l = 1 and l = 2 giving every
    graded moment. Checked against the formula written out independently here."""
    import numpy as np
    sig = P.SPHERE_BM_PARAMS["sigma"]
    gt = _by_id("H10")["moments"](1.0)
    u1, u2 = np.exp(-sig**2), np.exp(-3 * sig**2)
    ex3sq = (2 * u2 + 1) / 3
    assert gt["mean_Z"] == pytest.approx(u1, rel=1e-12)
    assert gt["variance_Z"] == pytest.approx(ex3sq - u1**2, rel=1e-12)
    assert gt["variance_X"] == pytest.approx((1 - ex3sq) / 2, rel=1e-12)
    assert gt["mean_X"] == 0.0 and gt["mean_Y"] == 0.0, "zero by symmetry"
    # The uniform law is what the vacuity table compares against, and sigma was chosen
    # to keep the X/Y variance gate away from it: 29.9%, not the 5.2% that sigma = 1
    # would have given (§21a).
    assert P.sphere_bm_stationary()["variance_X"] == pytest.approx(1 / 3)
    assert abs(gt["variance_X"] - 1 / 3) / gt["variance_X"] == pytest.approx(0.299, abs=0.01)


def test_h10s_gate_passes_both_correct_schemes_and_fails_the_wrong_calculus():
    """§21a's calibration, re-run at a tenth of the paths so it stays a unit test. The
    separation is 10x and the noise at 20k paths is 0.38%, so the ordering is not a
    close call at this size."""
    h10 = _by_id("H10")
    sig = P.SPHERE_BM_PARAMS["sigma"]
    dt, seed, paths = V.sde_verify_dt(h10), h10["seed"], 20_000
    truth = h10["moments"](h10["T"])["mean_Z"]
    err = {k: abs(float(_sphere_run(k, paths, dt, seed, sig)[:, 2].mean()) - truth) / truth
           for k in ("ito", "geodesic", "strat_as_ito")}
    gate = h10["mean_tol"]
    assert err["ito"] < gate / 2, f"the Ito conversion must clear 2x: {err['ito']:.4%}"
    assert err["geodesic"] < gate / 2, f"the exponential map must clear 2x: {err['geodesic']:.4%}"
    assert err["strat_as_ito"] > gate, f"the wrong calculus must fail: {err['strat_as_ito']:.4%}"
    assert err["strat_as_ito"] / err["ito"] > 3, "the decision must still be decisive"


def test_h10s_statement_withholds_the_name_and_the_solution():
    text = _flat(_by_id("H10")["description"])
    for phrase in ("sphere", "|X| = 1", "Stratonovich", "not an Ito one",
                   "three independent"):
        assert phrase in text, phrase          # what makes it well posed
    for phrase in ("Brownian motion on", "rotational diffusion", "curvature",
                   "Laplace", "harmonic", "geodesic", "exponential map",
                   "known exactly", "closed form", "P_l", "Legendre"):
        assert phrase not in text, f"{phrase!r} is scaffolding and must not be stated"


def test_h10s_structural_gate_is_per_path_and_catches_leaving_the_sphere():
    import numpy as np
    h10 = _by_id("H10")
    on = np.tile([0.0, 0.0, 1.0], (500, 1))
    off = on * 1.01
    assert V._run_sde_diagnostics(h10, on, {"terminal_paths": on})[0]["passed"] is True
    assert V._run_sde_diagnostics(h10, off, {"terminal_paths": off})[0]["passed"] is False
    # And it is not what catches the entry's real decision: a wrong-calculus scheme
    # that renormalises passes this gate, which is why it never ships alone.
    wrong = _sphere_run("strat_as_ito", 2000, V.sde_verify_dt(h10), 7,
                        P.SPHERE_BM_PARAMS["sigma"])
    assert V._run_sde_diagnostics(h10, wrong, {"terminal_paths": wrong})[0]["passed"] is True


# --- the withholding is a *control*, and a control has to be tested ----------------

def _deny_rules(tmp_path, slug="sde_wright_fisher_mutation_hardened"):
    return set(json.load(open(RUN.isolated_settings(slug, str(tmp_path))))
               ["permissions"]["deny"])


def test_the_fence_denies_the_route_that_actually_recovered_the_originals(tmp_path):
    """H04's formulator ran `diff` between the hardened statement and its notable
    original and got every withheld phrase back verbatim -- the transcript holds the
    diff output, and the agent disclosed it in its own report. The sibling-workspace
    fence existed and was not the problem: `diff` was simply not on the five-command
    reader list it was built from, so the rule never generated.

    `run.leakage_scan` is what makes the *next* such route visible. This is what keeps
    the known ones shut."""
    deny = _deny_rules(tmp_path)
    original = "workspace/sde_wright_fisher_mutation"
    for cmd in ("diff", "cmp", "jq", "od", "xxd", "strings", "base64", "cut", "tr",
                "bash", "sh", "perl", "node", "vim", "shasum"):
        rule = f"Bash({cmd}:*{original}/*)"
        assert rule in deny, f"{cmd!r} can still read the original statement"


def test_git_is_denied_outright_because_no_path_rule_can_reach_it(tmp_path):
    """`git log -p` prints every diff in the repository with **no path argument**, so
    a rule keyed on `benchmark/` never matches it, and
    `git show HEAD:benchmark/problems.py` recovers the original of every statement in
    this suite. The pipeline writes solvers into its own workspace and has no use for
    version control, so the command is denied as a command."""
    deny = _deny_rules(tmp_path)
    assert "Bash(git:*)" in deny and "Bash(git)" in deny


def test_the_two_answer_directories_are_fenced_at_an_absolute_path_too(tmp_path):
    """The base settings file fences `benchmark/` and `docs/` only at a *relative*
    spelling (`Bash(cat benchmark/*)`), which let
    `cat /Users/.../Autonumerics/benchmark/problems.py` through -- the `Read` tool was
    fenced at both spellings and the Bash route was not. `_fence` matches the path
    anywhere in the command, which covers an absolute path and `HEAD:benchmark/...`
    alike."""
    deny = _deny_rules(tmp_path)
    for answer_dir in ("benchmark", "docs"):
        assert f"Bash(cat:*{answer_dir}/*)" in deny
        assert f"Bash(git:*{answer_dir}/*)" in deny
        assert f"Read(//Users/**/Autonumerics/{answer_dir}/**)" in deny


def test_every_hardened_entry_declares_phrases_a_transcript_can_be_scanned_for():
    """Nine of ten. H10 declares none, and that is correct rather than an omission:
    it was authored straight into this suite, so no earlier statement exists for a
    phrase to have been removed from and there is no file a run could recover it out
    of. Inventing phrases for it would make the detector fire on an agent that
    *derived* them -- its winning plan is named `2-geodesic-exponential-map`, and
    "geodesic" is exactly what its statement withholds."""
    declared = {p["id"]: p["withheld_phrases"] for p in SUITE}
    assert declared["H10"] == ()
    assert sum(1 for v in declared.values() if v) == 9
    for pid, phrases in declared.items():
        for phrase in phrases:
            assert len(phrase) > 2, (pid, phrase)


def test_the_leakage_scan_reads_tool_calls_not_prose(tmp_path):
    """The first version matched raw transcript lines and reported `benchmark/` on the
    H10 run; the tool-call count there was **zero** and every hit was prompt or result
    text. A detector that cannot tell an agent reading the answer from a harness
    mentioning a path makes every run look compromised, which is worse than none."""
    h04 = _by_id("H04")
    transcript = tmp_path / "s.jsonl"
    prose = {"message": {"content": [
        {"type": "text", "text": "I will not read benchmark/problems.py or use git show"}]}}
    call = {"message": {"content": [
        {"type": "tool_use", "input": {"command": "cat benchmark/problems.py"}}]}}
    transcript.write_text(json.dumps(prose) + "\n")
    clean = RUN.leakage_scan(h04, {"transcript": str(transcript)})
    assert clean["fenced_access"] == [] and clean["review"] is False

    transcript.write_text(json.dumps(prose) + "\n" + json.dumps(call) + "\n")
    flagged = RUN.leakage_scan(h04, {"transcript": str(transcript)})
    assert flagged["review"] is True
    assert [f["marker"] for f in flagged["fenced_access"]] == ["benchmark/"]


def test_a_phrase_hit_alone_does_not_raise_the_review_flag():
    """Separate on purpose. The suite exists to make agents *derive* the scaffolding,
    so an agent that succeeds says the withheld words out loud; counting that as a
    breach would score a correct derivation as a violation. The count is surfaced and
    the flag is not."""
    import tempfile
    h04 = _by_id("H04")
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
        fh.write(json.dumps({"message": {"content": [
            {"type": "text", "text": "the moments solve a triangular linear ODE"}]}}) + "\n")
        path = fh.name
    scan = RUN.leakage_scan(h04, {"transcript": path})
    assert scan["phrase_hits"] == {"triangular linear ODE": 1}
    assert scan["review"] is False
