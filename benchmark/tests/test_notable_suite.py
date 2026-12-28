"""The notable-SDE suite (plan-notable-sde.md, steps 3b, 4 and 6): H-N1, H-N4, the arm
separation on every route, and the entries as authored.

No model calls. The sandbox is used where the thing being verified is what the harness
does with a real solver -- the sub-increment plumbing and the reference truth of N01
cannot be shown with synthetic output -- and everything else is driven through
`verify.py`'s `injected=` path, as the diagnostics and pathwise tests are.
"""
import json
import os
import textwrap
from functools import partial

import numpy as np
import pytest

from .conftest import RUN, P, R, S, V

SUITE = P.notable_problems()
N01 = P.by_slug("sde_clark_cameron")
N02 = P.by_slug("sde_kubo_oscillator")


# --- the suite as authored ------------------------------------------------------

def test_the_suite_is_the_size_step_six_authored():
    assert [p["id"] for p in SUITE] == [f"N0{i}" for i in range(1, 10)]
    assert all(p["type"] == "sde" and p["tier"] == 3 for p in SUITE)
    assert all(S.problem_suite(p) == "notable" for p in SUITE)
    assert "notable" in S.SUITES
    assert len(S.apply_suite_filter(list(P.PROBLEMS), "", suite="notable")) == 9
    assert len(S.apply_suite_filter(list(P.PROBLEMS), "", suite="main")) == 49


def test_the_manifest_counts_the_suites_apart(tmp_path):
    S.write_manifest(list(P.PROBLEMS), path=str(tmp_path / "m.json"))
    with open(tmp_path / "m.json") as fh:
        manifest = json.load(fh)
    assert manifest["n_by_suite"] == {"main": 49, "no-closed-form": 7, "benchop": 10,
                                      "sciml": 9, "notable": 9,
                                      "notable-hardened": 10, "win-candidates": 9,
                                      "win-candidates-2": 2, "win-candidates-3": 3,
                                      "win-candidates-4": 4,
                                      "win-candidates-5": 3,
                                      "win-candidates-6": 1,
                                      "win-candidates-7": 1,
                                      "win-candidates-8": 1,
                                      "win-candidates-9": 1,
                                      "win-candidates-10": 1,
                                      "win-candidates-11": 1,
                                      "win-candidates-12": 1}
    # 103: the `notable-hardened` suite restated the nine (§19) and authored a tenth
    # entry of its own (§21), and `win-candidates` (docs/sde-win-candidates.md) added
    # nine on 2026-12-03. Every earlier count is unmoved, which is the point of
    # asserting the breakdown rather than only the total -- a new suite must not be
    # able to change what an existing suite's baselines are quoted against.
    # 108: `win-candidates-3` (batch 2's Group A stiff-drift subset) added three on
    # 2026-12-04, in its own suite so that batch 2's recorded 2-entry screen
    # denominator cannot move.
    # 112: `win-candidates-4` (batch 3) added four on 2026-12-05, once batch 2's
    # step-size discriminator had been measured unenforceable -- the graded `dt`
    # bounds only the outer iteration. Again its own suite, so batch 2's recorded
    # 3-entry screen denominator cannot move either.
    # 115: `win-candidates-5` (batch 4) added three on 2026-12-12, the first batch
    # on the estimator axis rather than the bias axis -- batches 1-4 died 18 for 18
    # on the latter while both of the programme's resolved wins were estimator wins.
    # Its own suite again, so batch 3's recorded 4-entry screen denominator is fixed.
    # 117: `win-candidates-7` added the two-latent-conditional entry on 2026-12-26,
    # to answer the question batch 6 left open -- every win in the corpus conditions
    # on a single scalar, and whether the lever survives a conditional expectation
    # that depends on two latents at once was unmeasured. Its own suite again, so
    # batch 6's recorded 1-entry screen denominator is fixed.
    # 116: `win-candidates-6` added the continuous-latent entry on 2026-12-25, to
    # answer the question batch 4 left open -- its margin came from a *discrete*
    # latent that enumeration removes exactly, and whether a continuous one carries
    # the same margin was unmeasured. Its own suite again, so batch 4's recorded
    # 3-entry screen denominator is fixed.
    # 118: `win-candidates-8` added the composition-depth entry on 2026-12-26, to
    # answer the question batch 7 raised -- M1 showed a one-shot reaches the
    # two-latent lever about one draw in six, so the binding constraint became the
    # baseline's hit rate rather than the lever's size, and whether composing two
    # measured levers lowers that rate was unmeasured. Its own suite again, so batch
    # 7's recorded 1-entry screen denominator is fixed.
    # 119: `win-candidates-9` added the atomic-lattice entry on 2026-12-27, to answer
    # the one direction batch 8 left open and withdrew its own claim to -- a reduction
    # that is not quadrature-shaped. Every lever in every win so far has been reachable
    # by quadrature over a smooth density, and one of six one-shot draws reached M1's
    # that way unprompted; here the regime component of the volatility is ATOMIC, so no
    # quadrature rule applies to it at all. Its own suite again, so batch 8's recorded
    # 1-entry screen denominator is fixed.
    # 121: `win-candidates-11` added the regime-occupation entry on 2026-12-28. P1 and
    # the cap check that followed it established that what sets a margin on this axis is
    # the share the deepest estimator still SAMPLES -- an authoring parameter -- so what
    # an entry can still settle is WHICH RUNG a solver reaches unaided. Hence a latent the
    # corpus has never used: the occupation time of a two-state volatility regime, an atom
    # of mass 0.2019 plus a Bessel series, whose moments are reachable from a 2x2 matrix
    # exponential without the law at all. Its own suite again, so batch 10's recorded
    # 1-entry screen denominator is fixed.
    # 120: `win-candidates-10` added the multi-layer entry on 2026-12-27, the last of
    # `docs/why-the-pipeline-wins.md` SS7's five construction families never proposed in
    # an earlier batch -- four shape properties had been tested (rarity, continuity,
    # dimension, atomicity) and three proved one-shot reachable, leaving composition
    # DEPTH as the only one standing. Five independent mean-one shocks, four exact
    # reductions worth 0.90x-1.35x each and 65.8x composed. Its own suite again, so
    # batch 9's recorded 1-entry screen denominator is fixed.
    assert manifest["n_total"] == 122


def test_the_gate_constants_problems_mirrors_are_the_verifiers():
    """problems.py cannot import verify.py (verify imports it), so N08's functional
    tolerances mirror the moment gates by value; this is what keeps them equal."""
    assert P.V_SDE_MEAN_TOL == V.SDE_MEAN_TOL and P.V_SDE_VAR_TOL == V.SDE_VAR_TOL


def test_every_entry_has_an_independent_truth_and_a_calibrated_gate():
    for p in SUITE:
        kind = p.get("ground_truth_kind")
        assert p["has_ground_truth"]
        if kind == "pathwise":
            assert V._pathwise_truth_kind(p) in ("exact", "reference"), p["slug"]
            assert p.get("pathwise_tol") is not None, "no pathwise gate is left at the default"
        else:
            assert callable(p.get("moments")) or p.get("functional_truth"), p["slug"]
        # Every statement says the modelling fact and never the answer.
        for key in ("functional_truth",):
            for v in (p.get(key) or {}).values():
                assert f"{v:.4f}" not in p["description"], (p["slug"], v)


def test_the_two_reference_entries_declare_their_measured_error():
    for slug in ("sde_aitsahalia_rate", "sde_sis_epidemic"):
        p = P.by_slug(slug)
        assert p["ground_truth_kind"] == "reference"
        gt = p["moments"](p["T"])
        for k in ("mean", "variance"):
            assert len(gt[k]) == 2 and gt[k][1] > 0.0
            # ...and the error is far below the gate it widens.
            assert gt[k][1] / abs(gt[k][0]) < 1e-3, (slug, k)


# --- H-N1: a pathwise truth that is a functional of the whole path ----------------

def test_hn1_exactly_one_truth_and_a_measured_error():
    assert V._pathwise_truth_kind(N01) == "reference"
    assert V._pathwise_truth_kind(P.by_slug("sde_sciml_linear_ito")) == "exact"
    both = dict(N01, pathwise_exact=lambda t, W: W)
    assert "both" in V._pathwise_truth_kind(both)
    for bad in (None, 0.0, float("nan")):
        assert "without a measured" in V._pathwise_truth_kind(
            dict(N01, pathwise_reference_error=bad))
    neither = {k: v for k, v in N01.items() if k != "pathwise_reference"}
    assert "neither" in V._pathwise_truth_kind(neither)


def test_hn1_a_reference_without_an_error_is_refused_at_grading_time():
    lv = V.sde_pathwise_crn(N01, N01["num_paths"], V.sde_verify_dt(N01))
    ref = V._sde_pathwise_reference(N01, lv)
    result = {"terminal_paths": ref, "empirical_mean": ref.mean(axis=0).tolist(),
              "empirical_variance": ref.var(axis=0, ddof=1).tolist()}
    meta = {"num_paths": N01["num_paths"], "dt": lv["dt"], "T": 1.0, "seed": 42}
    out = V.verify_sde_pathwise(dict(N01, pathwise_reference_error=None), None,
                                injected=(result, meta))
    assert out["status"] == "error" and "measured" in out["error"]
    ok = V.verify_sde_pathwise(N01, None, injected=(result, meta))
    assert ok["status"] == "ok" and ok["pathwise_truth"] == "reference"
    assert ok["pathwise_reference_error"] == N01["pathwise_reference_error"]
    assert ok["pathwise_rel_err"] == 0.0


def test_hn1_sub_increments_are_the_same_path_in_parent_and_child():
    import runner
    lv = V.sde_pathwise_crn(N01, 16, V.sde_verify_dt(N01))
    # The payload carries the **count**, which at this entry's declared 256 is also
    # its aggregate -- the only case the field could express before 2026-11-28.
    assert lv["substeps"] == 256 and lv["aggregate"] == 256
    dW, sub = V.crn_increments_sub(lv)
    assert sub.shape == (16, 25, 256, 2) and dW.shape == (16, 25, 2)
    assert np.array_equal(dW, V.crn_increments(lv))
    assert np.array_equal(sub.sum(axis=2), dW)
    c_dW, c_sub = runner._crn_increments_sub(lv)
    assert np.array_equal(c_dW, dW) and np.array_equal(c_sub, sub)
    # Every ladder level is the same fine path, re-cut.
    fine = V.crn_increments(dict(lv, aggregate=1))
    for level in V.sde_pathwise_ladder(N01, num_paths=16):
        assert level["substeps"] == level["aggregate"]
        d, s = V.crn_increments_sub(level)
        assert np.allclose(s.reshape(16, -1, 2), fine)


def test_hn1_a_declared_count_below_the_aggregate_holds_the_sub_grid_not_the_count():
    """The count is declarable independently of the reference grid (§16f), and what is
    held fixed across the ladder is the sub-increment **size**: a level at ``dt/2``
    carries half as many sub-increments of the same length, because every level is a
    coarsening of one Brownian draw. Holding the count instead would hand each level a
    different sub-grid."""
    import runner
    eight = dict(N01, pathwise_substeps=8)
    lv = V.sde_pathwise_crn(eight, 16, V.sde_verify_dt(eight))
    assert lv["substeps"] == 8 and lv["aggregate"] == 256
    dW, sub = V.crn_increments_sub(lv)
    assert sub.shape == (16, 25, 8, 2) and dW.shape == (16, 25, 2)
    # The strong guarantee survives: the solver is handed the very increments the
    # harness builds its truth from.
    assert np.array_equal(dW, V.crn_increments(lv))
    # The weak one is now weak, and the problem statement already said "to rounding":
    # the two sums group the same 256 fine increments differently (256 at once against
    # 8 groups of 32), which the shipped 256 never exercised because the groups were
    # single increments.
    assert not np.array_equal(sub.sum(axis=2), dW)
    assert np.allclose(sub.sum(axis=2), dW, rtol=0, atol=1e-14)
    c_dW, c_sub = runner._crn_increments_sub(lv)
    assert np.array_equal(c_dW, dW) and np.array_equal(c_sub, sub)
    # Fixed block of 32 fine increments: 8, 4, 2 down the ladder, and the same path.
    fine = V.crn_increments(dict(lv, aggregate=1))
    for level, count in zip(V.sde_pathwise_ladder(eight, num_paths=16), (8, 4, 2),
                            strict=True):
        assert level["substeps"] == count and level["aggregate"] == count * 32
        _d, s = V.crn_increments_sub(level)
        assert np.allclose(s.reshape(16, -1, 2).cumsum(axis=1)[:, -1, :],
                           fine.cumsum(axis=1)[:, -1, :])


def test_hn1_a_count_that_does_not_divide_the_fine_grid_yields_no_payload():
    """Fail closed rather than hand over a count the statement did not promise: a
    mis-declared count makes the level unavailable, the same way a step that does not
    nest in the fine grid does."""
    assert V.sde_pathwise_crn(dict(N01, pathwise_substeps=7), 8,
                              V.sde_verify_dt(N01)) is None
    assert V.sde_pathwise_crn(dict(N01, pathwise_substeps=512), 8,
                              V.sde_verify_dt(N01)) is None
    with pytest.raises(ValueError):
        V.crn_increments_sub({"seed": 1, "num_paths": 4, "Nt_fine": 64, "T": 1.0,
                              "aggregate": 8, "m": 2, "substeps": 3})


def test_hn1_a_problem_without_substeps_has_no_flag():
    for p in P.sciml_problems():
        if p.get("ground_truth_kind") == "pathwise":
            assert "substeps" not in V.sde_pathwise_crn(p, 8, V.sde_verify_dt(p))


_EM_N01 = '''
import numpy as np

def solve_sde(num_paths, dt, T, seed=42, dW=None, dW_sub=None):
    Nt = dW.shape[1]
    dt = T / Nt
    S = np.ones(num_paths); U = np.zeros(num_paths)
    for k in range(Nt):
        U = U + S * dW[:, k, 0]
        S = S + dt + dW[:, k, 1]
    X = np.stack([S, U], axis=1)
    return {"terminal_paths": X, "empirical_mean": X.mean(axis=0).tolist(),
            "empirical_variance": X.var(axis=0, ddof=1).tolist()}
'''

_MILSTEIN_AREA_N01 = '''
import numpy as np

def solve_sde(num_paths, dt, T, seed=42, dW=None, dW_sub=None):
    Nt = dW.shape[1]
    dt = T / Nt
    S = np.ones(num_paths); U = np.zeros(num_paths)
    for k in range(Nt):
        w2 = np.cumsum(dW_sub[:, k, :, 1], axis=1)
        w2_prev = np.concatenate([np.zeros((num_paths, 1)), w2[:, :-1]], axis=1)
        I21 = np.sum(w2_prev * dW_sub[:, k, :, 0], axis=1)
        U = U + S * dW[:, k, 0] + I21
        S = S + dt + dW[:, k, 1]
    X = np.stack([S, U], axis=1)
    return {"terminal_paths": X, "empirical_mean": X.mean(axis=0).tolist(),
            "empirical_variance": X.var(axis=0, ddof=1).tolist()}
'''

_FINE_GRID_EM_N01 = '''
import numpy as np

def solve_sde(num_paths, dt, T, seed=42, dW=None, dW_sub=None):
    fine = dW_sub.reshape(num_paths, -1, 2)
    nf = fine.shape[1]
    h = T / nf
    S = np.ones(num_paths); U = np.zeros(num_paths)
    for j in range(nf):
        U = U + S * fine[:, j, 0]
        S = S + h + fine[:, j, 1]
    X = np.stack([S, U], axis=1)
    return {"terminal_paths": X, "empirical_mean": X.mean(axis=0).tolist(),
            "empirical_variance": X.var(axis=0, ddof=1).tolist()}
'''


def _plan(tmp_path, source, name="plan"):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "solver.py").write_text(textwrap.dedent(source).lstrip("\n"))
    (d / "SOLUTION.md").write_text("---\nscheme_family: other\n---\n\n# plan\n")
    return str(d)


#: N01 at a quarter of its paths, so the three sandboxed ladder solves stay cheap.
N01_SMALL = dict(N01, num_paths=250)


def _graded(problem, plan_dir):
    return V.verify_problem(problem, os.path.dirname(plan_dir), plan_dir=plan_dir,
                            sandbox=True, work_precision=False)


@pytest.mark.parametrize("source, passes", [(_EM_N01, False), (_MILSTEIN_AREA_N01, True)])
def test_hn1_n01_separates_the_levy_area_from_its_absence_through_the_sandbox(tmp_path, source, passes):
    """§5 as the harness grades it, with the child building the sub-increments: Euler
    fails the 2% gate, Milstein with the Levy area from the sub-grid clears it, and
    neither is degenerate across the ladder (both step at `dt`)."""
    out = _graded(N01_SMALL, _plan(tmp_path, source))
    assert out["status"] == "ok", out
    assert out["pathwise_truth"] == "reference"
    assert out["passed"] is passes, out["pathwise_rel_err"]
    assert out["pathwise_ladder"]["status"] == "ok", out["pathwise_ladder"]
    assert out["pathwise_ladder"]["degenerate"] is False


def test_hn1_integrating_on_the_sub_grid_is_excluded_not_rewarded(tmp_path):
    """The reading the sub-grid makes necessary: a solver that ignores `dt` and runs
    Euler on the fine increments is almost exact and returns bit-identical terminal
    states at every ladder level -- excluded as `pathwise_exact`, as a transcription
    is, in the scheme-matched arm; a pass on its merits in the other."""
    out = _graded(N01_SMALL, _plan(tmp_path, _FINE_GRID_EM_N01))
    assert out["status"] == "ok" and out["passed"] is True
    assert out["pathwise_rel_err"] < 5e-3
    assert out["pathwise_ladder"]["degenerate"] is True
    assert out["pathwise_ladder"]["reason"] == "pathwise_exact"
    rec = {"has_ground_truth": True, "ground_truth_kind": "pathwise",
           "run": {"status": "completed"}, "pipeline": {"best_score": 10}, "verify": out}
    assert R.compute_verdict(dict(rec, arm="scheme-matched")) == "ANALYTIC_TRANSCRIPTION"
    assert R.compute_verdict(dict(rec, arm="unrestricted")) in R._VERIFIED_VERDICTS


def test_hn1_the_brief_states_the_sub_increments_and_the_reference():
    md = S.contract_footer(N01)
    assert "dW_sub: np.ndarray | None = None" in md
    assert "`(1000, 25, 256, 2)`" in md
    assert "reference solution the harness computes on the finer grid" in md
    assert "exact solution that is a function of the Brownian path" not in md
    assert "A discretised scheme at the step `dt` is required" in md
    free = S.contract_footer(N01, arm="unrestricted")
    assert "including integrating on the sub-grid" in free
    for p in P.sciml_problems():
        assert "dW_sub" not in S.contract_footer(p), p["slug"]


def test_hn1_the_manifest_records_the_reference_and_nothing_else_moves():
    e = S.manifest_entry(N01)
    assert e["pathwise_truth"] == "reference" and e["pathwise_substeps"] == 256
    assert e["pathwise_reference_error"] == 2e-3
    for p in P.sciml_problems():
        e2 = S.manifest_entry(p)
        for key in ("pathwise_truth", "pathwise_substeps", "pathwise_reference_error"):
            assert key not in e2, (p["slug"], key)


# --- N04 on the 2-simplex (hardened 2026-11-28, plan-harden-notable.md §16g) ----


def test_n04_truth_matches_the_scalar_marginal_route_which_is_why_it_grades_a_covariance():
    """The load-bearing fact of the hardened entry, as an identity rather than an
    argument: under parent-independent mutation each marginal **is** the scalar
    Wright-Fisher diffusion with rates ``(theta_i, theta - theta_i)``, whose closed
    form this suite validated separately. So the per-component gates are exactly the
    frozen scalar entry's, a scheme that drops the off-diagonal of ``a_ij`` is
    invisible to them, and the covariance is the only gate that can see it."""
    p = P.by_slug("sde_wright_fisher_mutation")
    pr = P.WRIGHT_FISHER_SIMPLEX_PARAMS
    gt = p["moments"](p["T"])
    th = pr["theta_1"] + pr["theta_2"] + pr["theta_3"]
    for lab, theta_i, start in (("X", pr["theta_1"], pr["x0"]),
                                ("Y", pr["theta_2"], pr["y0"])):
        scalar = P.wright_fisher_moments(p["T"], a=theta_i / 2.0,
                                         b=(th - theta_i) / 2.0, sigma=1.0, X0=start)
        assert scalar["mean"] == pytest.approx(gt[f"mean_{lab}"], abs=1e-12)
        assert scalar["variance"] == pytest.approx(gt[f"variance_{lab}"], abs=1e-12)


def test_n04_moments_and_covariance_are_the_values_the_spec_was_calibrated_on():
    """Pins the truth the §16g calibration table is read against. A parameter edit
    that moves these moves every number in that table, which is the one way the
    recorded calibration could stop describing the shipped entry."""
    p = P.by_slug("sde_wright_fisher_mutation")
    gt = p["moments"](p["T"])
    assert gt["mean_X"] == pytest.approx(0.19949614339, abs=1e-10)
    assert gt["variance_X"] == pytest.approx(0.04920683840, abs=1e-10)
    assert gt["mean_Y"] == pytest.approx(0.24673279866, abs=1e-10)
    assert gt["variance_Y"] == pytest.approx(0.06322288030, abs=1e-10)
    assert p["functional_truth"]["allele_covariance"] == pytest.approx(-0.013431041141,
                                                                       abs=1e-10)
    # Negative, which is the point -- the constraint makes the alleles compete -- and
    # the gate is relative to it.
    assert p["functional_tol"] == {"allele_covariance": 0.10}


def test_n04_stationary_law_is_dirichlet_and_the_moments_reach_it():
    p = P.by_slug("sde_wright_fisher_mutation")
    al = 0.5
    A = 3 * al
    assert p["stationary_moments"]["mean_X"] == pytest.approx(al / A)
    assert p["stationary_moments"]["variance_X"] == pytest.approx(
        (al / A) * (1 - al / A) / (A + 1))
    far = P.wright_fisher_simplex_moments(400.0, **P.WRIGHT_FISHER_SIMPLEX_PARAMS)
    for key, value in p["stationary_moments"].items():
        assert far[key] == pytest.approx(value, abs=1e-12), key


def test_n04_simplex_gate_passes_a_projected_scheme_and_fails_one_that_leaves_the_domain():
    """The division of labour `_sde_diag_within` states for the scalar entry, on the
    simplex: a scheme that projects back clears the structural gate and is judged on
    its moments; one that steps outside and stays there is outside the domain of the
    equation and fails whatever its moments say."""
    p = P.by_slug("sde_wright_fisher_mutation")
    fn = p["diagnostics"][0]["fn"]
    assert p["diagnostics"][0]["gate"] is True
    inside = np.array([[0.05, 0.15], [0.0, 0.0], [0.5, 0.5], [1.0, 0.0]])
    assert fn(inside, None, p) == (0.0, True)
    # The face is reachable, so a state a few ulps past it must not fail: the
    # constraint is on 1 - x1 - x2, a coordinate the solver never returns.
    assert fn(np.array([[0.5, 0.5 + 1e-15]]), None, p)[1] is True
    for bad in ([[0.6, 0.6]], [[-0.01, 0.2]], [[np.nan, 0.2]], [[0.2, np.inf]]):
        value, passed = fn(np.array(bad, dtype=float), None, p)
        assert passed is False and value == 1.0, bad


# --- H-N4: the vacuity table ---------------------------------------------------

def _entry(moments, **extra):
    base = {"slug": "test_vacuity", "type": "sde", "state_dimension": 1, "T": 0.25,
            "num_paths": 1000, "seed": 42, "has_ground_truth": True,
            "ground_truth_kind": "exact", "moments": moments}
    base.update(extra)
    return base


def test_hn4_refuses_n05s_mean_as_the_plan_predicted():
    """The acceptance line: Merton's mean at the published horizon sits 1.26% from
    the initial condition, inside the 5% gate -- a solver returning S0 passes it.
    The table refuses the gate, and records the zero sensitivity to the four jump
    parameters that the plan's §2b found."""
    tab = V.sde_vacuity_table(_entry(partial(P.merton_moments, S0=100.0, mu=0.05, sigma=0.15,
                                             lam=0.1, m=-0.90, delta=0.45)))
    assert tab["refused"] == ["mean"]
    g = tab["gates"]["mean"]
    assert g["ic"]["name"] == "S0" and g["ic"]["rel_distance"] < V.SDE_MEAN_TOL
    assert all(g["sensitivity"][k] == 0.0 for k in ("sigma", "lam", "m", "delta"))
    assert g["sensitivity"]["mu"] > 0.0
    assert "variance" not in tab["refused"]


def test_hn4_refuses_the_symmetric_wright_fisher_mean():
    tab = V.sde_vacuity_table(_entry(partial(P.wright_fisher_moments, a=0.3, b=0.3, sigma=1.0,
                                             X0=0.5), T=1.0))
    assert tab["refused"] == ["mean"]
    assert tab["gates"]["mean"]["ic"]["rel_distance"] == 0.0
    # Breaking the symmetry, or moving the start, lifts the refusal.
    assert V.sde_vacuity_table(_entry(partial(P.wright_fisher_moments, a=0.3, b=0.45,
                                              sigma=1.0, X0=0.5), T=1.0))["refused"] == []


def test_hn4_refuses_a_gate_the_stationary_law_answers():
    stat = P.langevin_stationary(1.0, 4.0, 1.0)
    long = _entry(partial(P.langevin_moments, gamma=1.0, omega=4.0, beta=1.0, q0=1.0, p0=0.0),
                  state_dimension=2, T=50.0, stationary_moments=stat)
    tab = V.sde_vacuity_table(long)
    assert "variance_X" in tab["refused"] and "variance_Y" in tab["refused"]
    assert "stationary value inside the gate" in tab["gates"]["variance_X"]["reasons"]
    short = dict(long, T=1.0)
    assert V.sde_vacuity_table(short)["refused"] == []


def test_hn4_does_not_refuse_a_gate_merely_for_low_sensitivity():
    """The criterion H-N4 first asked for would have refused `sde_gbm`'s mean: a 10%
    change of mu moves e^{mu T} by 1.0%, under the 5% gate. The gate is not vacuous --
    the initial condition fails it by 10.5% -- and the table says so."""
    tab = V.sde_vacuity_table(P.by_slug("sde_gbm"))
    assert tab["refused"] == []
    g = tab["gates"]["mean"]
    assert 0.005 < g["sensitivity"]["mu"] < V.SDE_MEAN_TOL      # the drift moves it 1.0%
    assert g["sensitivity"]["sigma"] == 0.0                        # the volatility not at all
    assert g["ic"]["rel_distance"] > V.SDE_MEAN_TOL                # and it is still not vacuous


def test_hn4_runs_on_every_sde_entry_and_clears_the_whole_new_suite():
    for p in P.sde_problems():
        tab = V.sde_vacuity_table(p)
        assert tab["slug"] == p["slug"]
        if p.get("suite") in ("notable", "notable-hardened") and tab.get("gates"):
            assert tab["refused"] == [], (p["slug"], tab["refused"])
    # The entries that declare a stationary law are checked against it.
    for slug in ("sde_aitsahalia_rate", "sde_wright_fisher_mutation", "sde_sis_epidemic",
                 "sde_langevin_baoab"):
        tab = V.sde_vacuity_table(P.by_slug(slug))
        assert any("stationary" in g for g in tab["gates"].values()), slug


def test_hn4_a_lambda_truth_is_reported_as_not_introspectable():
    tab = V.sde_vacuity_table(P.by_slug("sde_bm_standard"))
    assert tab["introspectable"] is False and tab["refused"] == []


# --- H-N3 in use: the first SDE structural gates that can fail ---------------------

def test_n02_fails_an_ito_misreading_on_its_structural_gate():
    lv = V.sde_pathwise_crn(N02, N02["num_paths"], V.sde_verify_dt(N02))
    dW = V.crn_increments(lv)
    J = np.array([[0.0, -1.0], [1.0, 0.0]])
    X = np.tile([1.0, 0.0], (N02["num_paths"], 1))
    for k in range(dW.shape[1]):
        X = X + (X @ J.T) * (lv["dt"] + dW[:, k][:, None])     # Stratonovich read as Ito
    meta = {"num_paths": N02["num_paths"], "dt": lv["dt"], "T": 1.0, "seed": 42}
    out = V.verify_sde_pathwise(N02, None, injected=(
        {"terminal_paths": X, "empirical_mean": X.mean(axis=0).tolist(),
         "empirical_variance": X.var(axis=0, ddof=1).tolist()}, meta))
    assert out["passed"] is False
    assert out["violated_constraints"] == ["conserved_norm"]
    gate = next(d for d in out["diagnostics"] if d["name"] == "conserved_norm")
    assert gate["value"] > 1.0                      # e - 1 = 1.72 on the mean square
    assert out["pathwise_rel_err"] > V._pathwise_tol(N02)


def test_the_domain_gates_fail_a_sample_that_left_the_domain():
    # N04 is absent from this loop since it was hardened onto the 2-simplex: its gate
    # reads a two-column sample and a constraint across the columns, which the
    # scalar-interval fixture below cannot express. Covered by
    # `test_n04_simplex_gate_passes_a_projected_scheme_and_fails_one_that_leaves_the_domain`.
    for slug, lo, hi in (("sde_aitsahalia_rate", 0.0, np.inf), ("sde_three_halves_vol", 0.0, np.inf),
                         ("sde_sis_epidemic", 0.0, 100.0)):
        p = P.by_slug(slug)
        fn = p["diagnostics"][0]["fn"]
        inside = np.full(100, 0.5 if hi <= 1.0 else min(hi, 50.0))
        assert fn(inside, {}, p) == (0.0, True)
        outside = inside.copy()
        outside[3] = lo - 1e-9 if slug != "sde_three_halves_vol" else 0.0
        val, ok = fn(outside, {}, p)
        assert ok is False and val == pytest.approx(0.01)
        val, ok = fn(np.r_[inside, np.nan], {}, p)
        assert ok is False


# --- step 3b: the arms are separate experiments on every route -----------------

def test_the_arm_reaches_the_brief_on_every_notable_route(tmp_path):
    for p in SUITE:
        a = S.contract_footer(p, arm="scheme-matched")
        b = S.contract_footer(p, arm="unrestricted")
        assert a != b, p["slug"]
        assert a == S.contract_footer(p), p["slug"]       # the default is scheme-matched
        if p.get("ground_truth_kind") != "pathwise":
            assert "A discretised time-stepping scheme is required" in a
            assert "including sampling an exact law" in b


def test_the_arm_reaches_the_workspace_path_and_the_default_does_not_move(tmp_path):
    assert S.workspace_name("x") == "x" == S.workspace_name("x", S.DEFAULT_ARM)
    assert S.workspace_name("x", "unrestricted") == "x-unrestricted"
    a = S.write_problem_md(N02, str(tmp_path), arm="scheme-matched")
    b = S.write_problem_md(N02, str(tmp_path), arm="unrestricted")
    assert a == str(tmp_path / N02["slug"] / "problem.md")
    assert b == str(tmp_path / f"{N02['slug']}-unrestricted" / "problem.md")
    with open(a) as fa, open(b) as fb:
        assert fa.read() != fb.read()


def test_the_fence_treats_the_other_arms_workspace_as_a_sibling(tmp_path, monkeypatch):
    """Two arms of one problem must not see each other's plans: the sibling rule
    already fences every other directory under workspace/, and the arm's directory is
    just another one of them -- except its own."""
    root = tmp_path / "workspace"
    for name in ("sde_kubo_oscillator", "sde_kubo_oscillator-unrestricted", "pde_heat_1d"):
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(RUN, "WORKSPACE_ROOT", str(root))
    monkeypatch.setattr(RUN, "archived_workspaces", lambda: [])
    path = RUN.isolated_settings("sde_kubo_oscillator-unrestricted", str(tmp_path / "logs"))
    with open(path) as fh:
        deny = "\n".join(json.load(fh)["permissions"]["deny"])
    assert "workspace/sde_kubo_oscillator/**" in deny
    assert "workspace/pde_heat_1d/**" in deny
    assert "workspace/sde_kubo_oscillator-unrestricted/**" not in deny


def test_the_oneshot_runner_keys_the_arm_too():
    import oneshot
    assert oneshot.unit_key("s", "c0", "naked", "opus", 0) != \
        oneshot.unit_key("s", "c0", "naked", "opus", 0, arm="unrestricted")
    assert oneshot.plan_dir_for(N02, "c0", "naked", "opus", 0) != \
        oneshot.plan_dir_for(N02, "c0", "naked", "opus", 0, arm="unrestricted")


def test_the_report_names_the_fifth_suite():
    text = R.generate_report([], config={})
    assert "`notable`" in text


# --- the frozen suites are untouched ---------------------------------------------

def test_no_problem_outside_the_new_suite_is_changed_by_any_of_this():
    for p in P.PROBLEMS:
        if p.get("suite") in ("notable", "notable-hardened", "win-candidates"):
            continue
        md = S.contract_footer(p)
        assert "dW_sub" not in md and "time-stepping scheme is required" not in md, p["slug"]
        assert md == S.contract_footer(p, arm="scheme-matched"), p["slug"]
        if p.get("ground_truth_kind") != "pathwise":
            assert md == S.contract_footer(p, arm="unrestricted"), p["slug"]
        e = S.manifest_entry(p)
        for key in ("pathwise_truth", "pathwise_substeps", "pathwise_reference_error",
                    "stationary_moments"):
            assert key not in e, (p["slug"], key)


# --- the grading sidecar -------------------------------------------------------
#
# `docs/plan-harden-notable.md` §5: "propagate `ground_truth_kind` into
# `problem_spec.json`". It is propagated into `grading.json` instead, because
# `problem_spec.json` is the formulator's extraction and the grading route is not the
# formulator's to state -- a transcribed fact with no verification is the shape §11d and
# §13b both fault. The harness writes it, from the same problem dict that decides the
# brief's text.


def test_the_sidecar_agrees_with_the_brief_it_is_staged_beside():
    """The drift guard, and the only thing that keeps the two from diverging.

    `exact_law_admissible` mirrors a decision `contract_footer` makes in prose, and
    nothing structural ties them together. So it is checked against the staged text on
    every problem and both arms: the sidecar says an exact draw is inadmissible exactly
    when the brief carries the clause forbidding it or the route cannot grade one."""
    clause = "sampling it directly is not what this problem measures"
    for problem in P.PROBLEMS:
        if problem["type"] != "sde":
            continue
        for arm in S.ARMS:
            admissible, why = S.exact_law_admissible(problem, arm=arm)
            forbidden_by_brief = clause in S.contract_footer(problem, arm=arm)
            pathwise = problem.get("ground_truth_kind") == "pathwise"
            assert admissible is not (forbidden_by_brief or pathwise), (
                problem["slug"], arm, admissible, forbidden_by_brief, pathwise)
            assert (why is None) is admissible, (problem["slug"], arm)


def test_every_notable_entry_forbids_an_exact_law_draw_on_the_graded_arm():
    """§13c, as a number rather than a reading: the arm forbids the technique on all
    nine, which is why endpoint 3's correct value there is 0 and not "1 of 4"."""
    notable = [p for p in P.PROBLEMS if S.problem_suite(p) == "notable"]
    assert len(notable) == 9
    for problem in notable:
        assert S.exact_law_admissible(problem, arm="scheme-matched")[0] is False
    # And the pathwise pair stays inadmissible even on the free arm, because there the
    # prohibition is the grading route rather than the brief.
    free = {p["id"]: S.exact_law_admissible(p, arm="unrestricted")[0] for p in notable}
    assert free["N01"] is False and free["N02"] is False
    assert sum(1 for v in free.values() if v) == 7


def test_staging_writes_the_sidecar_beside_the_brief(tmp_path):
    root = str(tmp_path)
    S.write_problem_md(N01, root, arm="scheme-matched")
    path = os.path.join(S.workspace_dir(N01["slug"], root, "scheme-matched"),
                        S.GRADING_FILE)
    with open(path) as fh:
        entry = json.load(fh)
    assert entry["id"] == "N01" and entry["arm"] == "scheme-matched"
    assert entry["ground_truth_kind"] == "pathwise" and entry["suite"] == "notable"
    assert entry["exact_terminal_law_admissible"] is False
    assert "cannot be graded at all" in entry["exact_terminal_law_reason"]


def test_the_sidecar_records_the_arm_so_a_workspace_can_say_which_one_it_is(tmp_path):
    """A workspace that does not say which arm staged it is a workspace whose pool
    findings cannot be read -- the same reason `write_problem_md` refuses to default
    the arm."""
    root = str(tmp_path)
    S.write_problem_md(N01, root, arm="unrestricted")
    path = os.path.join(S.workspace_dir(N01["slug"], root, "unrestricted"),
                        S.GRADING_FILE)
    with open(path) as fh:
        entry = json.load(fh)
    assert entry["arm"] == "unrestricted"
    # Still inadmissible, and now for the other reason.
    assert entry["exact_terminal_law_admissible"] is False
    assert "path by path" in entry["exact_terminal_law_reason"]


def test_the_pool_guard_reads_what_the_harness_wrote(tmp_path):
    """End to end across the two packages, since the sidecar is only worth anything if
    the name, the location and the shape all line up -- `benchmark/setup.py` writes it
    and `verifylib/pool.py` reads it, with no shared code between them."""
    from verifylib import pool

    root = str(tmp_path)
    S.write_problem_md(N01, root, arm="scheme-matched")
    wdir = S.workspace_dir(N01["slug"], root, "scheme-matched")
    assert S.GRADING_FILE == pool.GRADING_FILE
    entry = pool.grading(wdir)
    assert entry["ground_truth_kind"] == "pathwise"
    assert entry["exact_terminal_law_admissible"] is False
