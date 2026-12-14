"""A time step whose Newton solve fails is retried with a smaller step.

The failure is injected in the residual assembly, in the middle of a Newton solve.
PETSc then leaves a vector of the solver locked, so a retry with the same solver
fails at once: the retry must start from a new solver.
"""
from functools import partial

import pytest
import festim as F
from dolfinx.fem.petsc import assemble_residual
from petsc4py import PETSc

from hisp.festim_models.new_mb_model import make_dynamic_mb_model
from hisp.new_model import CUTBACK_FACTOR, retry_failed_steps

DT = 1.0
FINAL_TIME = 4.0


@pytest.fixture
def model(fake_bin, T_fn, flux_fn, tmp_path):
    model, _ = make_dynamic_mb_model(
        bin=fake_bin,
        temperature=T_fn,
        deuterium_ion_flux=flux_fn,
        tritium_ion_flux=flux_fn,
        deuterium_atom_flux=flux_fn,
        tritium_atom_flux=flux_fn,
        final_time=FINAL_TIME,
        folder=str(tmp_path),
        exports=False,
        profile_export=False,
    )
    model.settings.stepsize = F.Stepsize(initial_value=DT)
    model.show_progress_bar = False
    model.initialise()
    return model


def fail_once_mid_solve(model, at_time=None):
    """Make the current solver's residual assembly raise once, at its second call of the
    solve at ``at_time`` (any time if None), i.e. after the first Newton iteration."""
    solver = model.solver
    residual = partial(assemble_residual, model.u, solver.F, solver.J, model.bc_forms)
    calls = []

    def failing_residual(snes, x, b):
        if at_time is None or float(model.t) == pytest.approx(at_time):
            calls.append(float(model.t))
            if len(calls) == 2:
                raise RuntimeError("injected failure")
        residual(snes, x, b)

    solver.solver.setFunction(failing_residual, solver.b)
    return calls


def test_failed_step_is_retried_with_smaller_step(model, capsys):
    calls = fail_once_mid_solve(model, at_time=2 * DT)
    retry_failed_steps(model)
    model.run()

    assert len(calls) == 2  # the failure happened, and the old solver was not used again
    assert float(model.t) >= FINAL_TIME - 1e-9
    # the step is redone from t = DT with a smaller step, then goes on
    assert model.timesteps[:3] == pytest.approx([0.0, DT, DT + CUTBACK_FACTOR * DT])
    assert model.timesteps.count(DT) == 1
    out = capsys.readouterr().out
    assert out.count("Newton did not converge") == 1
    assert f"retrying with dt={CUTBACK_FACTOR * DT:.4g} s" in out


def test_retry_gives_up_after_max_retries(model):
    retry_failed_steps(model, max_retries=2)
    original_create_solver = model.create_solver

    def create_failing_solver():
        original_create_solver()
        fail_once_mid_solve(model)

    model.create_solver = create_failing_solver
    fail_once_mid_solve(model)
    with pytest.raises(PETSc.Error):
        model.iterate()
    assert float(model.t) == pytest.approx(DT * CUTBACK_FACTOR**2)
