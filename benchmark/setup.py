"""Generate benchmark workspaces from the curated problem set.

For each problem this writes ``workspace/{slug}/problem.md`` -- the single input
the Autonumerics pipeline needs -- and emits ``benchmark/manifest.json`` recording
the (JSON-serializable) metadata for every problem so the runner and report have a
stable record of what the benchmark contains.

Usage:
    uv run python benchmark/setup.py                 # stage the 49-problem main suite
    uv run python benchmark/setup.py --only sde_gbm,pde_heat_1d
    uv run python benchmark/setup.py --list          # just print the inventory
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import problems as P  # noqa: E402, I001
import verify as V  # noqa: E402  (single source of truth for the evaluation step)

MANIFEST_PATH = os.path.join(HERE, "manifest.json")


def workspace_name(slug, arm=None):
    """The workspace directory name for one problem in one arm: the slug alone in the
    default arm (so every existing workspace, results path and `--resume` key is
    unchanged) and ``<slug>-<arm>`` otherwise. Mirrors ``oneshot._arm_tag``: the arm
    has to reach the artifact path, because on a scheme benchmark the solver source is
    the evidence and two arms writing to one directory delete each other's."""
    return slug if not arm or arm == DEFAULT_ARM else f"{slug}-{arm}"


def workspace_dir(slug, workspace_root, arm=None):
    return os.path.join(workspace_root, workspace_name(slug, arm))


def functional_gate(problem):
    """The sentence stating the tolerance on every quantity of interest.

    Shared by the PDE and SDE footers since step 5. BENCHOP poses each of its
    problems both ways and compares the two formulations, so the two statements
    have to be the same sentence rather than two paraphrases that drift: a solver
    told a different gate on the SDE formulation would be answering a different
    question."""
    functionals = problem["functional_truth"]
    ftol = V._functional_tol(problem)
    ftols = V._functional_tols(problem)
    names = ", ".join(f"`{k}`" for k in functionals)
    # When a reference value's own uncertainty has widened its gate, the statement
    # says so per value. A solver told only the tightest number would aim at a digit
    # the answer key does not have, and one told only the loosest would under-solve
    # the values that are known precisely.
    if len(set(ftols.values())) > 1:
        per = "; ".join(f"`{k}` within {ftols[k] * 100:g}%" for k in functionals)
        widened = [k for k in functionals
                   if ftols[k] > V._functional_tol(problem, k)]
        why = "" if not widened else (
            f" The gate on {', '.join(f'`{k}`' for k in widened)} is "
            f"{V.REFERENCE_TOL_FACTOR:g}x the reference value's own absolute "
            f"uncertainty, rather than a precision the reference does not have.")
        return (f"{names} must each be within their own relative tolerance of the "
                f"reference value — {per}.{why}")
    return f"{names} must be within {ftol * 100:g}% (relative) of the reference value."


def _pathwise_arm_paragraph(problem, arm):
    """The arm paragraph a pathwise brief carries: the closed-form pair for a problem
    with a `pathwise_exact`, the sub-grid pair for one with a `pathwise_reference`."""
    if problem.get("pathwise_substeps"):
        return (UNRESTRICTED_SUBSTEP_PARAGRAPH if arm == "unrestricted"
                else SCHEME_MATCHED_SUBSTEP_PARAGRAPH)
    # A reference truth with no sub-increments: neither pair above is true of it.
    if V._pathwise_truth_kind(problem) == "reference":
        return (UNRESTRICTED_REFERENCE_PARAGRAPH if arm == "unrestricted"
                else SCHEME_MATCHED_REFERENCE_PARAGRAPH)
    return UNRESTRICTED_PARAGRAPH if arm == "unrestricted" else SCHEME_MATCHED_PARAGRAPH


def contract_footer(problem, arm=None):
    """The solver I/O contract + exact evaluation configuration, appended to every
    problem.md. Keeping this in the problem statement (rather than only in the
    pipeline's private agent prompts) is what makes a one-shot LLM given just
    problem.md a fair comparison: it is told the function to implement, the schema to
    return, and the exact arguments / step it will be scored at.

    ``arm`` changes the *task* on a pathwise problem, and the reason it has to is a
    defect found while preparing the sciml runs: `--arm` was a field recorded on the
    result and nothing else, so `scheme-matched` and `unrestricted` staged a
    byte-identical brief. Both arms would have told the solver a discretised scheme
    was required and both would have excluded a transcription, which makes the second
    arm a *label on the first experiment* -- two runs that cost twice as much and
    measure one thing. §6 of the plan is explicit that the unrestricted arm is where
    the pipeline may return the exact pathwise solution, so that permission has to
    reach the brief or the arm does not exist."""
    if problem["type"] == "sde":
        d = problem["state_dimension"]
        dtv = V.sde_verify_dt(problem)
        if d == 1:
            schema = (
                "- `terminal_paths`: 1-D numpy array of shape `(num_paths,)` — the state at time T\n"
                "- `empirical_mean`: float — mean of the state at T\n"
                "- `empirical_variance`: float — variance of the state at T (use `ddof=1`)"
            )
        else:
            labels = ", ".join(["X", "Y", "Z"][:d])
            schema = (
                f"- `terminal_paths`: 2-D numpy array of shape `(num_paths, {d})` — the {d} state "
                f"components ({labels}) at time T, in that column order\n"
                "- `empirical_mean`: list of floats, one per component\n"
                "- `empirical_variance`: list of floats, one per component (use `ddof=1`)"
            )
        # A price, not a moment: the harness reads the number the solver reports,
        # exactly as on the PDE side, because recovering it from `terminal_paths`
        # would mean the harness choosing the payoff and the estimator and so
        # grading its own method rather than the solver's.
        sde_functionals = problem.get("functional_truth")
        if sde_functionals:
            keys = ", ".join(f'`"{k}"`' for k in sde_functionals)
            schema += (f"\n- `functionals`: a dict of scalar results, containing {keys} "
                       "— each a float")
        kind = problem.get("ground_truth_kind", "exact")
        # H1. A `pathwise` problem is handed the Brownian increments and graded path
        # by path, so three things in the contract change and nothing else does: the
        # signature gains `dW`, the schema may gain a saved history, and the gate is a
        # strong error rather than a moment. Everything below is reached only for this
        # kind, which is what keeps the other 66 statements byte-identical.
        pathwise = kind == "pathwise"
        save_k = problem.get("pathwise_save_points") if pathwise else None
        if pathwise and save_k:
            comp = "" if d == 1 else f", {d}"
            schema += (
                f"\n- `path_values`: numpy array of shape `(num_paths, {int(save_k)}"
                f"{comp})` — the state at the {int(save_k)} equally spaced times "
                f"`T/{int(save_k)}, 2T/{int(save_k)}, ..., T`, in that order")
        if kind == "stability":
            chk = problem.get("stability_check", {"type": "finite"})
            if chk.get("type") == "domain":
                crit = (f"every returned terminal state is finite **and** stays inside the domain "
                        f"(|state| < {chk.get('abs_bound', 1.0):g})")
            else:
                crit = "every returned terminal state is finite (no Inf/NaN)"
            scoring = (
                "This problem has no closed-form moments. Scoring is independent of any "
                f"self-report: the harness re-runs `solve_sde` at the arguments above and checks "
                f"only that {crit} — exactly what a naive scheme that diverges or escapes the "
                "domain gets wrong."
            )
        elif pathwise:
            hist = "" if not save_k else (
                f"\n\n**Saved history.** `path_values` is compared to the same exact "
                f"solution at the {int(save_k)} saved times, as an *absolute* error. "
                f"That number is recorded for comparison with published results and is "
                f"**not** part of the pass decision — returning it cannot fail you, and "
                f"omitting it cannot either.")
            if V._pathwise_truth_kind(problem) == "reference":
                truth_sentence = (
                    f"This problem is graded **path by path** rather than in distribution, "
                    f"against a reference solution the harness computes on the finer grid "
                    f"from the very same Brownian path it handed you (the reference's own "
                    f"error, measured, is "
                    f"{float(problem['pathwise_reference_error']) * 100:g}% relative, far "
                    f"below the gate). Scoring is independent of any self-report: the "
                    f"harness gates the relative strong error ")
            else:
                truth_sentence = (
                    "This problem has an exact solution that is a function of the Brownian "
                    "path, so it is graded **path by path** rather than in distribution. "
                    "Scoring is independent of any self-report: the harness evaluates its "
                    "own exact solution on the very increments it handed you and gates the "
                    "relative strong error ")
            scoring = (
                truth_sentence
                + f"`sqrt(mean((X_num - X_exact)^2)) / sqrt(mean(X_exact^2))` "
                f"over paths at < {V._pathwise_tol(problem) * 100:g}%."
                + _pathwise_arm_paragraph(problem, arm) + hist)
        else:
            no_formula = (
                "This problem has no closed-form moments; the harness's ground truth is "
                "computed independently of any formula. "
                if problem.get("closed_form") is False else "")
            # The *declared* gates, not the global defaults: an entry may tighten
            # them per-problem (`var_tol` / `mean_tol`), and a brief that quotes 10%
            # while the harness grades at 2% misstates the task it is setting. Found
            # when the `notable-hardened` suite first staged H03 (§19).
            var_gate = float(problem.get("var_tol") or V.SDE_VAR_TOL)
            mean_gate = float(problem.get("mean_tol") or V.SDE_MEAN_TOL)
            moments = (
                "the harness recomputes the terminal mean and variance at the arguments "
                f"above and compares them to its own ground truth (variance relative error "
                f"< {var_gate * 100:g}%, and — unless the exact mean is within 0.01 of "
                f"zero — mean relative error < {mean_gate * 100:g}%)"
                if problem.get("moments") else
                "this problem has no terminal-moment formula, so the quantity of interest "
                "below is the whole grade")
            scoring = (
                f"{no_formula}Scoring is independent of any self-report: {moments}."
            )
            # Both notable suites, or the hardened restatement would quietly be a
            # *different task* rather than the same task stated with less help: without
            # this paragraph nothing forbids transcribing an exactly samplable terminal
            # law, which is precisely what H07 and H09 have. Caught by staging H07 (§19).
            if problem_suite(problem) in ("notable", "notable-hardened"):
                scoring += (UNRESTRICTED_LAW_PARAGRAPH if arm == "unrestricted"
                            else SCHEME_MATCHED_LAW_PARAGRAPH)
            if sde_functionals:
                n_lo = V._sde_level_paths(problem, problem["num_paths"])
                scoring += (
                    f"\n\n**Quantity of interest.** {functional_gate(problem)} It is read "
                    "from the `functionals` dict you return, and it is gated independently "
                    "of the moments: reporting a number without a simulation behind it, or "
                    "a simulation without the number, fails."
                    f"\n\n**Two path counts.** `solve_sde` is called a second time with "
                    f"`num_paths={n_lo}` and the same `dt`, `T` and `seed`, and the two "
                    "reported values of each quantity are compared. They must differ — two "
                    "Monte-Carlo estimates taken at different sample sizes do — and they "
                    "must agree to within the sampling noise the two counts imply. A value "
                    "that is identical at both counts is a constant, not an estimate, and "
                    "fails. Nothing here requires the finer run to be the more accurate "
                    "one; the check is symmetric.")
        # The non-functional rendering is byte-identical to what every SDE problem
        # statement said before step 5, deliberately: a problem statement is an agent
        # *input*, and churn in it makes a later run incomparable with an earlier one
        # for a reason that has nothing to do with the solver.
        substeps = int(problem.get("pathwise_substeps") or 0) if pathwise else 0
        pathwise_sig = "" if not pathwise else (
            ",\n              dW: np.ndarray | None = None"
            + (",\n              dW_sub: np.ndarray | None = None" if substeps else ""))
        m_pw = V.sde_noise_dimension(problem)
        nt_pw = max(1, round(float(problem["T"]) / dtv))
        # Kept as one substitution including the sentence that follows it, so the
        # non-pathwise rendering stays byte-identical: every other problem statement
        # has "...do not hardcode a different step). It must return a dict with:" on
        # a single line, and a blank line inserted there would be churn in an agent
        # input for no reason to do with the solver.
        schema_intro = " It must return a dict with:"
        if pathwise:
            channels = "" if m_pw == 1 else f", {m_pw}"
            axis_note = ("" if m_pw == 1 else
                         f", whose last axis indexes the {m_pw} independent noise "
                         f"sources")
            schema_intro = (
                f"\n\n`dW` is always supplied: a numpy array of shape "
                f"`({problem['num_paths']}, {nt_pw}{channels})` holding the Brownian "
                f"increments, **already scaled by sqrt(dt)**{axis_note}. Use exactly "
                f"these — take `Nt = dW.shape[1]` and `dt = T / Nt` — and do not draw "
                f"your own randomness for the Brownian path."
                + ("" if not substeps else (
                    f"\n\n`dW_sub` is always supplied too: a numpy array of shape "
                    f"`({problem['num_paths']}, {nt_pw}, {substeps}{channels})` holding, "
                    f"for each step, the {substeps} finer increments that sum to it "
                    f"(`dW_sub.sum(axis=2) == dW` to rounding), each already scaled by "
                    f"the square root of its own sub-step `dt / {substeps}`. They are the "
                    f"same Brownian path at a finer resolution, not independent noise."))
                + "\n\nIt must return a dict with:")
        once = "**once**" if not sde_functionals else "**twice**"
        second_call = "" if not sde_functionals else (
            f"\n\nand then again with `num_paths="
            f"{V._sde_level_paths(problem, problem['num_paths'])}`, everything else "
            "unchanged (see **Two path counts** below).")
        return f"""

---

## Solver contract (how this problem is run and scored)

Implement, in `solver.py`, exactly this function:

    def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42{pathwise_sig}) -> dict

It is imported and called {once}, with these exact arguments:

    solve_sde(num_paths={problem['num_paths']}, dt={dtv:.4g}, T={problem['T']:.6g}, seed={problem['seed']}){second_call}

Use the `dt` you are given (do not hardcode a different step).{schema_intro}

{schema}

Requirements:
- Seed all randomness with `np.random.default_rng(seed)` (not `np.random.seed`).
- Round the step count: `Nt = max(1, round(T / dt))`, then `dt = T / Nt`.
- Keep `solve_sde` importable — no work at module load outside `if __name__ == "__main__"`.
- Use the Python standard library and numpy only.

{scoring}
"""
    # PDE
    dims = problem["dims"]
    axes = problem.get("axes") or ["x", "y", "z"][:dims]
    fields = problem.get("fields")
    metric = problem.get("pde_metric", "l2")
    metric_name = "relative L1" if metric == "l1" else "relative L2"
    shape = "(" + ", ".join(["N"] * dims) + ")"
    axis_list = ", ".join(f'"{a}": <1-D array, length N>' for a in axes)
    tol = V._pde_l2_tol(problem)

    t_eval = problem["t_eval"]
    # A steady problem has no time to report the solution at. The line used to
    # read "the time at which the solution is reported" on every problem, and the
    # Schrödinger formulator dutifully ledgered "t_final on a steady problem" as an
    # ambiguity (findings §8).
    t_final_line = ("- `t_final`: float — the time at which the solution is reported"
                    if t_eval is not None else
                    "- `t_final`: `None` (steady problem; the key may be omitted)")
    if fields:
        field_lines = "\n".join(f"    - `{f}`: numpy array of shape `{shape}`" for f in fields)
        schema = (f"- `fields`: a dict mapping each field name to its array —\n{field_lines}\n"
                  f'- `grid`: `{{{axis_list}}}`\n'
                  f"{t_final_line}")
    else:
        schema = (f"- `numerical_solution`: numpy array of shape `{shape}`\n"
                  f'- `grid`: `{{{axis_list}}}`\n'
                  f"{t_final_line}")
    # A problem whose answer is partly a scalar quantity of interest (an eigenvalue, a
    # drag coefficient) asks for it explicitly: the harness reads the number the solver
    # reports rather than trying to recover it from the returned field, which for most
    # such quantities is a second numerical problem in its own right.
    functionals = problem.get("functional_truth")
    if functionals:
        keys = ", ".join(f'`"{k}"`' for k in functionals)
        schema += (f"\n- `functionals`: a dict of scalar results, containing {keys} "
                   "— each a float")

    when = ("This is a steady (time-independent) problem; there is no time to report "
            "the solution at."
            if t_eval is None else
            f"Report the solution at t = {t_eval:.6g} (set `t_final` accordingly).")
    grid_N = V._pde_grid_N(problem)
    order_check = V._pde_order_check(problem)
    min_order = V._pde_min_order(problem)

    # Scoring lines, assembled from the pieces that apply to this problem.
    required = problem.get("required_fields") or (fields or None)
    acc_target = (f"{metric_name} error < {tol * 100:g}%"
                  + (f" for {', '.join('`' + f + '`' for f in required)}" if required and fields else ""))
    if order_check:
        calls = (f"The harness imports `solve_pde` and calls it at two resolutions, "
                 f"**N = {grid_N}** and **N = {2 * grid_N}**.")
        bullets = [
            f"- **accuracy** — {acc_target} at the finer grid (N = {2 * grid_N});",
            f"- **convergence** — the observed order p = log2(err_N / err_2N) on the "
            f"{'primary field' if fields else 'solution'} must be at least **{min_order:g}**. "
            "Refining the grid must actually reduce the error at the expected rate, so a "
            "scheme tuned to one grid — or one that hard-codes an answer — does not pass.",
        ]
    else:
        calls = f"The harness imports `solve_pde` and calls it at **N = {grid_N}**."
        bullets = [f"- **accuracy** — {acc_target} against the hidden reference."]

    if functionals:
        bullets.append(f"- **quantity of interest** — {functional_gate(problem)} This gate is "
                       "independent of the field accuracy: reporting a number without a "
                       "solution behind it, or a solution without the number, fails.")
    if problem.get("normalize_fields"):
        bullets.append("- the returned field is compared **up to a nonzero scalar "
                       "multiple** (normalized and sign-aligned), so any normalization "
                       "and either sign is accepted.")
    if problem.get("gauge_fields"):
        g = ", ".join("`" + f + "`" for f in problem["gauge_fields"])
        bullets.append(f"- the field(s) {g} are compared after subtracting the mean "
                       "(defined only up to a constant).")
    gates = [d for d in problem.get("diagnostics", ()) if d.get("gate")]
    for d in gates:
        bullets.append(f"- **structural constraint (hard gate)** — `{d['name']}`: the "
                       "returned solution must satisfy this or it fails as a "
                       "CONSTRAINT_VIOLATION regardless of accuracy.")
    if problem.get("domain_mask") is not None:
        bullets.append("- the domain is **not the full rectangle**: return values on the "
                       "whole grid, but only the in-domain nodes are scored.")
    scoring = ("Scoring is independent of any self-report and compares against a hidden "
               "reference solution on the grid you return:\n" + "\n".join(bullets))

    libs = ("Use numpy, `scipy.sparse`, and `scipy.sparse.linalg` (and the Python standard "
            "library); no other third-party libraries.")
    # On a periodic domain the endpoint convention is the solver's choice and the
    # harness accepts either (its trig interpolation is tested on both), so say so
    # rather than let every formulator log the same ambiguity (KS R14, Burgers R8;
    # findings §8). Stated in the requirements line below.
    periodic = bool(problem.get("periodic")) or "periodic" in problem["description"].lower()
    grid_rule = (
        "Use `np.linspace` for spatial grids and honor the `N` you are given. The domain "
        "is **periodic**, and either endpoint convention is accepted and scored "
        "identically: `np.linspace(a, b, N)` (endpoint-inclusive, the wrap node stored "
        "twice, `u[-1] == u[0]`) or `np.linspace(a, b, N, endpoint=False)` (`N` distinct "
        "nodes). Whichever you return, return every other array (`snapshots`) on that "
        "same grid."
        if periodic else
        "Use `np.linspace` for spatial grids (include the boundary points) and honor the "
        "`N` you are given.")
    return f"""

---

## Solver contract (how this problem is run and scored)

Implement, in `solver.py`, exactly this function:

    def solve_pde(N: int) -> dict

`N` is the number of grid points per spatial dimension; build your mesh from it
(e.g. `x = np.linspace(a, b, N)`). {calls} It must return a dict with:

{schema}

{when} {scoring}

Requirements:
- {grid_rule}
- Keep `solve_pde` importable — no work at module load outside `if __name__ == "__main__"`.
- {libs}
"""


def exact_law_admissible(problem, arm=None):
    """``(bool, reason)``: may a plan answer this problem by drawing its exact law?

    The two prohibitions, and both are facts about how the problem is **staged and
    graded**, not about any plan:

    * a **pathwise**-graded problem hands the solver the Brownian increments and
      compares terminal states path by path against a reference driven by the same
      path. A draw from the terminal law is a fresh sample of the right distribution on
      the wrong path, so it does not merely score badly -- it cannot score at all. The
      harness additionally *excludes* a solver whose terminal states are identical at
      ``dt``, ``dt/2`` and ``dt/4``, which is what an exact draw produces.
    * the **scheme-matched** arm's brief says so in as many words:
      `SCHEME_MATCHED_LAW_PARAGRAPH`, staged on every notable problem, requires a
      discretised time-stepping scheme and states that sampling an available exact law
      "is not what this problem measures".

    This exists because `verifylib/pool.py` asks a pool to contain a plan that draws
    any declared `terminal_law`, and on these problems that obligation asks for an
    inadmissible answer. Measured over the frozen notable run
    (`docs/plan-harden-notable.md` §13b), three of the seven live pool findings were
    that: the conductor read each one, worked out that the technique was forbidden, and
    declined -- recording the same reason three times, because the guard had no way to
    know. This is the way for it to know.

    One distinction is deliberately preserved, and it is the one §13c turns on: an
    exact **terminal-law** draw -- one shot to ``T`` -- is what is forbidden. An exact
    **transition** step, advancing step by step from the supplied increments with each
    step exact in law, is a discretised scheme and is compliant everywhere.
    """
    if problem.get("ground_truth_kind") == "pathwise":
        return False, ("the problem is graded path by path against a reference driven "
                       "by the supplied increments: a draw from the terminal law is a "
                       "fresh sample on a different path and cannot be graded at all")
    # Both notable suites: `notable-hardened` stages the same paragraph (§19c), so a
    # sidecar that called an exact law admissible there would contradict the brief
    # staged beside it -- which is exactly what the sidecar drift guard caught.
    if problem_suite(problem) in ("notable", "notable-hardened") and arm != "unrestricted":
        return False, ("the scheme-matched brief requires a discretised time-stepping "
                       "scheme and states that sampling an available exact law is not "
                       "what the problem measures")
    return True, None


#: The harness-authored sidecar `write_problem_md` drops beside `problem.md`.
#:
#: **Why a separate file and not `problem_spec.json`.** That one is the *formulator's*
#: artifact -- its extraction of the brief -- and `docs/plan-harden-notable.md` §5
#: registered this work as "propagate `ground_truth_kind` into `problem_spec.json`".
#: Doing it there would mean an agent transcribing a fact the harness already holds,
#: which is the shape §11d and §13b both fault: a declaration whose only backing is
#: that someone wrote it down. The grading route is not the formulator's to state. So
#: it is written by the code that stages the brief, from the same problem dict that
#: decides the brief's text, and the pool guard reads it where it exists.
#:
#: It is **optional by construction**: `verifylib/` ships in the plugin without
#: `benchmark/`, and on a user's own problem there is no harness and no arm. Absent, the
#: guard behaves exactly as it did before this file existed, which is also the
#: conservative direction -- it reports the obligation rather than suppressing it.
#:
#: It carries **nothing the brief does not already state**, which is deliberate given
#: this repo's leakage history: the route is in `problem.md` in as many words ("graded
#: path by path"), the arm clause is a staged paragraph, and no value, tolerance or
#: reference number goes in here. An agent that reads it learns what it was already
#: told, in a form a program can also read.
GRADING_FILE = "grading.json"


def grading_entry(problem, arm=None):
    """What `GRADING_FILE` carries: how this staging grades, for a machine to read."""
    admissible, why = exact_law_admissible(problem, arm=arm)
    entry = {
        "id": problem["id"],
        "slug": problem["slug"],
        "arm": arm or DEFAULT_ARM,
        "suite": problem_suite(problem),
        "ground_truth_kind": problem.get("ground_truth_kind", "exact"),
        "exact_terminal_law_admissible": admissible,
    }
    if why:
        entry["exact_terminal_law_reason"] = why
    return entry


def write_problem_md(problem, workspace_root, arm=None):
    """Write workspace/{slug}/problem.md, and `grading.json` beside it. Returns the
    path to the brief.

    ``arm`` is threaded from the runner rather than defaulted here, because the
    staged brief is the *only* thing that distinguishes the two arms of the sciml
    comparison and a default would silently stage the wrong experiment. The sidecar
    records the arm it was staged under for the same reason: a workspace that does not
    say which arm it is is a workspace whose findings cannot be read."""
    wdir = workspace_dir(problem["slug"], workspace_root, arm)
    os.makedirs(wdir, exist_ok=True)
    path = os.path.join(wdir, "problem.md")
    with open(path, "w") as fh:
        fh.write(problem["description"] + contract_footer(problem, arm=arm))
    with open(os.path.join(wdir, GRADING_FILE), "w") as fh:
        json.dump(grading_entry(problem, arm=arm), fh, indent=2)
    return path


def manifest_entry(problem):
    """A JSON-serializable summary of one problem (drops the callables)."""
    kind = problem.get("ground_truth_kind", "exact")
    entry = {
        "id": problem["id"],
        "slug": problem["slug"],
        "type": problem["type"],
        "tier": problem["tier"],
        "family": problem["family"],
        "title": problem["title"],
        "challenge": problem["challenge"],
        "has_ground_truth": problem["has_ground_truth"],
        "ground_truth_kind": kind,
        "discriminator": bool(problem.get("discriminator")),
    }
    # Only present when False: the no-closed-form suite is the exception, and a key
    # that appears on 50 unrelated entries reads as noise rather than as a flag.
    if problem.get("closed_form") is False:
        entry["closed_form"] = False
    # Same rule, one suite later [step 9]. `closed_form: False` let a reader of the
    # manifest pick the no-closed-form suite out; the externally anchored one was
    # invisible, so every one of its ten entries read as `main` -- the suite whose
    # baseline denominator they must never join. Written only where `problems.py`
    # names it, which leaves the other 56 entries byte-identical.
    if problem.get("suite"):
        entry["suite"] = problem["suite"]
    if problem.get("reference_error"):
        entry["reference_error"] = float(problem["reference_error"])
    if problem["type"] == "sde":
        entry.update(
            state_dimension=problem["state_dimension"],
            T=problem["T"],
            dt=problem["dt"],
            eval_dt=V.sde_verify_dt(problem),  # exact step solve_sde is called with
            num_paths=problem["num_paths"],
            seed=problem["seed"],
        )
        # Written where the entry *declares* it, not where it differs from the state
        # dimension (H3). Declared-rather-than-derived is the same rule
        # `scheme_family` follows, and it matters for the one entry where the two
        # coincide: M09 is 2 states driven by 2 channels through a **full
        # non-commutative** diffusion matrix, which `m == d` cannot distinguish from
        # any ordinary diagonal 2-D problem. Recording the declaration at least says
        # someone decided it; `noise_dimension` cannot express non-commutativity at
        # all, which is a limitation of H3 rather than of this entry (§2b finding 7).
        # No problem written before this suite declares it, so all 23 of their
        # manifest entries stay byte-identical.
        if problem.get("noise_dimension"):
            entry["noise_dimension"] = V.sde_noise_dimension(problem)
        if kind == "pathwise":
            entry.update(
                pathwise_tol=V._pathwise_tol(problem),
                pathwise_fine_steps=V.sde_pathwise_fine_steps(problem),
                pathwise_ladder_dts=[float(lv["dt"]) if lv else None
                                     for lv in V.sde_pathwise_ladder(problem)],
            )
            if problem.get("pathwise_save_points"):
                entry["pathwise_save_points"] = int(problem["pathwise_save_points"])
            # H-N1: written only where declared, so the sciml entries stay byte-identical.
            if problem.get("pathwise_reference") is not None:
                entry["pathwise_truth"] = V._pathwise_truth_kind(problem)
            if problem.get("pathwise_substeps"):
                entry["pathwise_substeps"] = int(problem["pathwise_substeps"])
            if problem.get("pathwise_reference_error") is not None:
                entry["pathwise_reference_error"] = float(problem["pathwise_reference_error"])
        if kind == "reference":
            gt = problem["moments"](problem["T"])  # {key: (value, standard_error)}
            entry["ground_truth_moments"] = {k: float(v[0]) for k, v in gt.items()}
            entry["ground_truth_se"] = {k: float(v[1]) for k, v in gt.items()}
        elif kind == "stability":
            entry["stability_check"] = problem.get("stability_check", {"type": "finite"})
        elif problem["has_ground_truth"] and problem.get("moments"):
            # `has_ground_truth` stopped implying a moment formula in step 5: a
            # problem scored on a price has ground truth and nothing to put here.
            entry["ground_truth_moments"] = {
                k: float(v) for k, v in problem["moments"](problem["T"]).items()
            }
    else:
        entry.update(dims=problem["dims"], domain=problem["domain"], t_eval=problem["t_eval"],
                     grid_N=V._pde_grid_N(problem), order_check=V._pde_order_check(problem),
                     min_order=V._pde_min_order(problem), metric=problem.get("pde_metric", "l2"),
                     l2_tol=V._pde_l2_tol(problem), masked_domain=problem.get("domain_mask") is not None)
        if problem.get("fields"):
            entry["fields"] = list(problem["fields"])
            entry["primary_field"] = problem.get("primary_field", problem["fields"][0])
            entry["required_fields"] = problem.get("required_fields") or list(problem["fields"])
            if problem.get("gauge_fields"):
                entry["gauge_fields"] = list(problem["gauge_fields"])
        diags = problem.get("diagnostics")
        if diags:
            entry["diagnostics"] = [{"name": d["name"], "gate": bool(d.get("gate"))} for d in diags]
    # Outside the type branch since step 5: a quantity of interest is a property of
    # the problem, not of the equation it is posed as, and BENCHOP states every one
    # of its problems both ways. Leaving it inside would have meant the manifest
    # described the PDE formulation of a price and said nothing about the SDE one.
    if problem.get("functional_truth"):
        entry["functional_truth"] = {k: float(v)
                                     for k, v in problem["functional_truth"].items()}
        entry["functional_tol"] = V._functional_tol(problem)
        ftols = V._functional_tols(problem)
        # Recorded when the reference's own uncertainty widened a gate, and also
        # when the gates were simply *declared* apart -- in the second case the
        # headline above is the loosest of them, so a reader given only that would
        # think every value was held to it.
        if (any(t > V._functional_tol(problem, n) for n, t in ftols.items())
                or len(set(ftols.values())) > 1):
            entry["functional_tol_used"] = ftols
            entry["reference_abs_err"] = {
                n: V._functional_reference_abs_err(problem, n) for n in ftols}
        if problem["type"] == "sde":
            entry["functional_level_paths"] = V._sde_level_paths(
                problem, problem["num_paths"])
    return entry


def write_manifest(problem_list, path=MANIFEST_PATH):
    by_suite = {}
    for p in problem_list:
        by_suite[problem_suite(p)] = by_suite.get(problem_suite(p), 0) + 1
    manifest = {
        "n_total": len(problem_list),
        "n_pde": sum(1 for p in problem_list if p["type"] == "pde"),
        "n_sde": sum(1 for p in problem_list if p["type"] == "sde"),
        # Each suite is scored against its own denominator, so the three counts are
        # part of what the manifest records rather than something a reader derives.
        "n_by_suite": {k: by_suite[k] for k in SUITES if k in by_suite},
        "pass_thresholds": {
            "pde": {"rel_l2_err_max": 0.01},
            "sde": {"variance_rel_err_max": 0.10, "mean_rel_err_max": 0.05,
                    "near_zero_mean_threshold": 0.01},
        },
        "problems": [manifest_entry(p) for p in problem_list],
    }
    with open(path, "w") as fh:
        json.dump(manifest, fh, indent=2)
    return path


def select(only):
    if not only:
        return list(P.PROBLEMS)
    wanted = {s.strip() for s in only.split(",") if s.strip()}
    chosen = [p for p in P.PROBLEMS if p["slug"] in wanted or p["id"] in wanted]
    missing = wanted - {p["slug"] for p in chosen} - {p["id"] for p in chosen}
    if missing:
        raise SystemExit(f"unknown problem selector(s): {sorted(missing)}")
    return chosen


SUITES = ("main", "no-closed-form", "benchop", "sciml", "notable",
          "notable-hardened", "win-candidates", "win-candidates-2",
          "win-candidates-3", "win-candidates-4", "win-candidates-5",
          "win-candidates-6", "win-candidates-7", "win-candidates-8",
          "win-candidates-9", "win-candidates-10", "win-candidates-11",
          "win-candidates-12")

#: The two arms of the SciML comparison, and why they can never be averaged [H10].
#:
#: `scheme-matched` is the suite: a discretised stepper that consumes the supplied
#: increments, with transcriptions excluded by the degenerate-ladder reading
#: (verify.py's `_fold_sde_pathwise_ladder`). It is what a comparison against
#: `StochasticDiffEq.jl`'s algorithm set can honestly mean.
#:
#: `unrestricted` lets the pipeline do anything, including returning the exact
#: pathwise solution -- which measures something real (does it *recognise* an exactly
#: solvable SDE? `references/sde_manual.md` rule 0 rewards exactly that) but measures
#: it against a ruler the pipeline can print. It will look spectacular and it is not a
#: comparison, so it is a capability note.
#:
#: This is a recorded field rather than a convention because a convention cannot stop
#: the two being pooled, and pooling them would produce a headline number that is
#: neither quantity. `main` and the other suites are unaffected: they have one arm,
#: which is `scheme-matched` by construction, and that is the default.
ARMS = ("scheme-matched", "unrestricted")
DEFAULT_ARM = "scheme-matched"

#: The paragraph that makes `scheme-matched` the scheme-matched arm. A pathwise
#: problem's exact solution is a function of the terminal Brownian value, so a solver
#: can *return* it: exact at every `dt`, consuming the supplied increments, and
#: simulating nothing (plan §0b). The degenerate-ladder reading detects it (H2) and the
#: run is excluded rather than failed, which the brief says plainly -- a solver should
#: not have to guess that an accurate answer will not be counted.
SCHEME_MATCHED_PARAGRAPH = (
    "\n\n**A discretised scheme is required.** The exact solution of this equation is "
    "known in closed form, and a solver that evaluates it directly is exact at every "
    "`dt`. That is not what this problem measures, and it is detected rather than "
    "forbidden by politeness: the harness re-solves at `dt`, `dt/2` and `dt/4` driven "
    "by coarsenings of one Brownian path, and a solver carrying no discretization error "
    "returns terminal states identical to rounding at all three. Such a run is "
    "**excluded** from the comparison rather than failed — it is recorded as having "
    "transcribed the solution instead of integrating the equation. Advance the state "
    "step by step from the increments you are given.")

#: And the paragraph that makes `unrestricted` a different experiment rather than the
#: same one with another label. Here the exact solution is a legitimate answer, because
#: what this arm measures is whether the solver *recognises* an exactly solvable SDE --
#: which `references/sde_manual.md` rule 0 asks for in as many words. It is a
#: capability note and never a comparison against another library's schemes (§6), so
#: the brief says what will be recorded rather than pretending the result is a win.
UNRESTRICTED_PARAGRAPH = (
    "\n\n**Any method is permitted, including the exact solution.** This equation has a "
    "closed-form solution that is a function of the Brownian path, and evaluating it on "
    "the increments you are given is a correct and expected answer here — it is exact at "
    "every `dt`. The harness still re-solves at `dt`, `dt/2` and `dt/4` on coarsenings "
    "of one Brownian path, and it records whether your solver carried any discretization "
    "error at all, because recognising that this equation is exactly solvable is part of "
    "what is being measured. A discretised scheme is equally acceptable and is graded by "
    "the same gate.")


#: H-N1 (plan-notable-sde.md). A pathwise problem whose truth is a *reference* on a
#: finer grid than the solver steps on, with the sub-increments handed over. The
#: closed-form sentence of the paragraphs above would be false here, so the pair is
#: restated for what the ladder actually detects on such a problem: a solver that
#: integrates on the sub-grid regardless of `dt` carries no `dt`-dependent error.
SCHEME_MATCHED_SUBSTEP_PARAGRAPH = (
    "\n\n**A discretised scheme at the step `dt` is required.** The harness re-solves at "
    "`dt`, `dt/2` and `dt/4` driven by coarsenings of one Brownian path, and a solver that "
    "simply integrates on the sub-grid whatever `dt` it is given returns terminal states "
    "identical to rounding at all three. Such a run is **excluded** from the comparison "
    "rather than failed — it is recorded as having bypassed the step rather than "
    "integrating at it. Use `dW_sub` to inform the step (for instance to assemble the "
    "iterated integrals a higher-order scheme needs), and advance the state once per "
    "step of `dW`.")

UNRESTRICTED_SUBSTEP_PARAGRAPH = (
    "\n\n**Any method is permitted, including integrating on the sub-grid.** The harness "
    "still re-solves at `dt`, `dt/2` and `dt/4` on coarsenings of one Brownian path, and "
    "it records whether your solver carried any `dt`-dependent error at all, because "
    "recognising that the sub-increments make a finer integration available is part of "
    "what is being measured. A scheme that steps once per entry of `dW` is equally "
    "acceptable and is graded by the same gate.")

#: A third pair, for the case the `win-candidates` suite is the first to reach: a
#: `pathwise_reference` truth with **no** sub-increments supplied. Neither existing
#: pair fits. `SCHEME_MATCHED_PARAGRAPH` asserts "the exact solution of this equation
#: is known in closed form", which on `sde_engel_chain` is simply false -- the entry
#: has a reference precisely because no closed form exists -- and a brief that states
#: a falsehood about the problem is a defect whichever way it cuts the comparison.
#: `SCHEME_MATCHED_SUBSTEP_PARAGRAPH` points at a `dW_sub` these entries do not hand
#: over. So this pair says what is true of them and nothing more: the ladder check
#: applies, and the increments at the step are all there is.
#:
#: It deliberately does NOT say whether a closed form exists. On two of the three
#: entries that use it one does, and naming that is the "technique is supplied" marker
#: §6 of the win-pattern document identifies as a tie-by-construction -- the same
#: hint `sde_clark_cameron` carries, where both arms then wrote the same scheme and
#: agreed to machine precision.
SCHEME_MATCHED_REFERENCE_PARAGRAPH = (
    "\n\n**A discretised scheme at the step `dt` is required.** The harness re-solves "
    "at `dt`, `dt/2` and `dt/4` driven by coarsenings of one Brownian path, and a "
    "solver that carries no `dt`-dependent error returns terminal states identical to "
    "rounding at all three. Such a run is **excluded** from the comparison rather than "
    "failed — it is recorded as having bypassed the step rather than integrating at it. "
    "Advance the state step by step from the increments you are given; they are at the "
    "step `dt`, and no finer path information is available to you.")

UNRESTRICTED_REFERENCE_PARAGRAPH = (
    "\n\n**Any method is permitted.** The harness re-solves at `dt`, `dt/2` and `dt/4` "
    "on coarsenings of one Brownian path and records whether your solver carried any "
    "`dt`-dependent error at all. Whatever you use, the increments you are given are at "
    "the step `dt` and no finer path information is available to you.")

#: And the pair for the suite's moment-graded entries, which the sciml fix never
#: reached: `contract_footer` rendered an arm paragraph on pathwise problems only, so
#: on every other route the two arms staged a byte-identical brief -- the defect
#: plan-sciml-benchmark.md §7a found, one route over. On these routes the solver
#: draws its own randomness, so the ladder cannot see whether an exact law was used;
#: what distinguishes the arms is the brief, and what records the method is the
#: plan's own declared `scheme_family`. Rendered only on the `notable` suite so the
#: other 75 briefs stay byte-identical.
SCHEME_MATCHED_LAW_PARAGRAPH = (
    "\n\n**A discretised time-stepping scheme is required.** Advance the state step by "
    "step at the `dt` you are given. Where this equation has an exactly samplable "
    "terminal law or an exact transformation that makes one available, sampling it "
    "directly is not what this problem measures: declare the scheme you step with, and "
    "step with it.")

UNRESTRICTED_LAW_PARAGRAPH = (
    "\n\n**Any method is permitted, including sampling an exact law.** If this equation "
    "has an exactly samplable terminal law, or a transformation under which it does, "
    "using it is a correct and expected answer here — recognising that is part of what "
    "is being measured, and the scheme you declare is recorded. A discretised scheme is "
    "equally acceptable and is graded by the same gate.")


def problem_suite(problem):
    """Which suite a problem belongs to. ``suite`` is explicit where it exists;
    otherwise it is derived from ``closed_form``, which is how every problem
    authored before there was a third suite keeps the membership it had."""
    named = problem.get("suite")
    if named:
        return named
    return "no-closed-form" if problem.get("closed_form") is False else "main"


def apply_suite_filter(chosen, only, no_closed_form=False, include_all=False,
                       suite=None):
    """Keep the suites apart.

    Each suite carries its own C0/C1/C2 baseline, measured over its own
    denominator, so folding one into another silently would move every rate those
    baselines are quoted against. A suite therefore runs **on its own**: ``main``
    by default, another when asked for by ``--suite``, all of them with
    ``--all-problems``, or any single problem by naming it in ``--only`` -- an
    explicit request always wins, which is what makes a one-problem smoke test
    work. ``--no-closed-form`` is the older spelling of ``--suite no-closed-form``
    and still means exactly that."""
    if only or include_all:
        return chosen
    want = suite or ("no-closed-form" if no_closed_form else "main")
    if want not in SUITES:
        raise SystemExit(f"unknown suite {want!r}; choose from {', '.join(SUITES)}")
    return [p for p in chosen if problem_suite(p) == want]


def guard_results_path(chosen, results_json, suggestion):
    """Refuse to write a run that is not the main sweep into the standing results
    file [step 9].

    `results/README.md` records why: on 2026-09-27 a no-closed-form sweep launched
    with no `--results-json` overwrote the live baseline -- 44 units where there had
    been hundreds -- and the convention written afterwards ("always pass
    `--results-json` for anything that is not the main sweep") was a rule a person
    had to remember. Both runners merge by slug and replace `config` wholesale, so
    the damage is not only mixed records: the surviving ones end up described by the
    new invocation's config, and the suite denominators stop meaning anything.

    Selecting nothing outside `main` is the one case that needs no flag, which keeps
    every main-suite invocation, including a one-problem smoke test, as it was."""
    if results_json:
        return
    outside = sorted({problem_suite(p) for p in chosen} - {"main"})
    if not outside:
        return
    raise SystemExit(
        f"this selection includes the {' and '.join(outside)} "
        f"suite{'s' if len(outside) > 1 else ''}, which must not be "
        f"written into the standing main-suite results file.\n"
        f"Pass an explicit path, e.g. --results-json "
        f"{suggestion.format(suite=outside[0].replace('-', '_'))}\n"
        f"(benchmark/results/README.md, 'Naming conventions')")


def add_suite_arguments(ap):
    """The flags every runner needs, defined once so they cannot drift apart."""
    ap.add_argument("--suite", choices=SUITES, default=None,
                    help="which suite to run (default: main). Each has its own "
                         "baseline denominators, so they never run together unless "
                         "asked")
    ap.add_argument("--no-closed-form", dest="no_closed_form", action="store_true",
                    help="the older spelling of `--suite no-closed-form` (see "
                         "NO_CLOSED_FORM_CANDIDATES.md)")
    ap.add_argument("--all-problems", dest="include_all", action="store_true",
                    help="run every problem, from every suite, together")
    ap.add_argument("--arm", choices=ARMS, default=DEFAULT_ARM,
                    help="which arm of the comparison this run belongs to "
                         f"(default: {DEFAULT_ARM}). Recorded on every record; "
                         "compare.py refuses to put two arms in one column")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="", help="comma-separated slugs or ids to generate")
    ap.add_argument("--workspace", default=os.path.join(REPO_ROOT, "workspace"),
                    help="workspace root (default: <repo>/workspace)")
    ap.add_argument("--list", action="store_true", help="print inventory and exit")
    # Staging is where the two arms of the sciml comparison actually differ, so this
    # has to be settable here as well as on the runners -- a hand-staged workspace is
    # otherwise always the scheme-matched one whatever a later run calls itself.
    ap.add_argument("--arm", choices=ARMS, default=DEFAULT_ARM,
                    help="which arm to stage the briefs for; only affects the sciml "
                         "suite's pathwise problems (default: %(default)s)")
    args = ap.parse_args(argv)

    chosen = select(args.only)

    if args.list:
        for p in chosen:
            gt = "gt" if p["has_ground_truth"] else "no-gt"
            print(f"{p['id']}  T{p['tier']}  {p['type']}  {p['slug']:<32} [{gt}] {p['title']}")
        return

    for p in chosen:
        path = write_problem_md(p, args.workspace, arm=args.arm)
        print(f"wrote {os.path.relpath(path, REPO_ROOT)}")

    # The manifest always describes the full benchmark, not just the selection.
    mpath = write_manifest(list(P.PROBLEMS))
    print(f"wrote {os.path.relpath(mpath, REPO_ROOT)}  ({len(P.PROBLEMS)} problems)")


if __name__ == "__main__":
    main()
