"""Run the FESTIM model of one PFC-TT bin over a scenario."""

from typing import Callable, Dict, Tuple

import festim as F
import numpy as np
from petsc4py import PETSc

from hisp.festim_models.new_mb_model import make_model_with_scenario

# Adaptive time stepping: the step grows when Newton needs fewer than
# TARGET_NB_ITERATIONS iterations and is cut back when it needs more. With FESTIM 2.2
# (PETSc SNES) Newton takes about one iteration more per step than with FESTIM 2.0b2
# (dolfinx 0.9 Newton solver), so 4 gives ~25 % more steps than before. Do not raise
# it to 5: the larger steps let the trapping fronts of high-flux bins become unstable
# (trapped concentrations far above the trap density, divertor bin of the
# analytical_benchmark case).
GROWTH_FACTOR = 1.1
CUTBACK_FACTOR = 0.3
TARGET_NB_ITERATIONS = 4
# Milestones are hit when within this relative tolerance (1e-4 s at t = 1e6 s)
MILESTONE_TOLERANCE = 1e-10
# A step whose Newton solve fails is retried with a smaller step this many times
MAX_STEP_RETRIES = 10


def _reset_solver_after_failure(problem):
    """Clean up after a failed solve before it is retried.

    A Newton failure raised inside PETSc's residual callback leaves the solver's vectors locked for read-only
    access, and the next solve then fails at once ("Vector ... was locked for read-only access", PETSc error 73).
    A new solver (same form, boundary conditions and settings) has new vectors.
    """
    problem.create_solver()


def _failure_reason(problem, error) -> str:
    """Short description of why a time step failed, for the log."""
    try:
        reason = problem.solver.solver.getConvergedReason()
    except Exception:  # the solver may be unusable after the error
        reason = None
    if isinstance(error, PETSc.Error):
        what = f"PETSc error {error.ierr}"
        cause = error.__cause__ or error.__context__
        if cause is not None:
            what += f" from {type(cause).__name__}: {str(cause).splitlines()[0] if str(cause) else ''}"
    else:
        what = str(error).splitlines()[0] if str(error) else type(error).__name__
    return what if reason is None else f"{what}; SNES reason {reason}"


def retry_failed_steps(problem, cutback=CUTBACK_FACTOR, max_retries=MAX_STEP_RETRIES):
    """Make ``problem`` retry a time step with a smaller step when Newton fails.

    FESTIM stops the run when the Newton solver does not converge. With this, the
    solution and time go back to the previous step and the step is tried again
    ``cutback`` times smaller (up to ``max_retries`` times). Steps that converge are
    not affected.
    """
    iterate = problem.iterate

    def iterate_with_retries():
        for retry in range(max_retries + 1):
            t, dt = float(problem.t), float(problem.dt)
            try:
                return iterate()
            except (PETSc.Error, AssertionError) as error:
                if retry == max_retries:
                    raise
                reason = _failure_reason(problem, error)  # read from the failed solver
                _reset_solver_after_failure(problem)
                problem.t.value = t
                problem.u.x.array[:] = problem.u_n.x.array
                problem.dt.value = dt * cutback
                if problem.timesteps and problem.timesteps[-1] == t:
                    problem.timesteps.pop()
                if getattr(problem, "progress_bar", None) is not None:
                    problem.progress_bar.update(-min(dt, problem.settings.final_time - t))
                print(
                    f"[hisp] Newton did not converge at t={t + dt:.10g} s (dt={dt:.4g} s; {reason}), "
                    f"retrying with dt={dt * cutback:.4g} s",
                    flush=True,
                )

    problem.iterate = iterate_with_retries


class NewModel:
    """Runs the FESTIM model of the bins of a reactor over a scenario."""

    def __init__(
        self,
        reactor,
        scenario,
        plasma_data_handling,
        coolant_temp: float = 343.0,
        bins_meshes: Dict = None,
        temperature_model_overrides: Dict[str, Callable] | None = None,
    ):
        """
        Args:
            reactor: PFC-TT Reactor with the bins
            scenario: PFC-TT Scenario
            plasma_data_handling: PFC-TT PlasmaDataHandling
            coolant_temp: coolant temperature (K)
            bins_meshes: optional {sim_id: mesh object with a ``mesh`` attribute (vertices)}
            temperature_model_overrides: optional {material name: custom temperature model}
        """
        self.reactor = reactor
        self.scenario = scenario
        self.plasma_data_handling = plasma_data_handling
        self.coolant_temp = coolant_temp
        self.bins_meshes = bins_meshes or {}
        self.temperature_model_overrides = temperature_model_overrides or {}

    def run_bin(self, bin, exports: bool = False, folder: str = None) -> Tuple[F.HydrogenTransportProblem, Dict]:
        """Build and run the FESTIM model of ``bin``.

        Args:
            bin: PFC-TT Bin
            exports: write a checkpoint of all species at the final time
            folder: folder of the checkpoint (default: results_bin_<bin number>)

        Returns:
            (model, quantities), quantities maps names to the FESTIM exports
        """
        print(f"\n{'=' * 60}")
        print(f"Running bin flux_id={bin.flux_id} (sim_id={bin.sim_id})")
        print(f"  Material: {bin.material.name}, mode: {bin.mode}, location: {bin.location}")
        print(f"  Thickness: {bin.thickness * 1e3:.2f} mm, surface area: {bin.surface_area:.4f} m2")
        print(f"{'=' * 60}")

        mesh = self.bins_meshes[bin.sim_id].mesh if bin.sim_id in self.bins_meshes else None
        final_time = self.scenario.get_maximum_time()
        milestone_offset = 1e-3 if bin.material.name == "B" else 1e-2
        milestones = sorted(set(self._make_milestones(milestone_offset) + [final_time]))

        my_model, quantities = make_model_with_scenario(
            bin=bin,
            scenario=self.scenario,
            plasma_data_handling=self.plasma_data_handling,
            coolant_temp=self.coolant_temp,
            mesh=mesh,
            exports=exports,
            profile_export=True,
            milestones=milestones,
            folder=folder,
            temperature_model_overrides=self.temperature_model_overrides,
        )

        # maximum step: FP active phase (ramps + steady state) / waiting, BAKE and others
        bin_config = bin.bin_configuration
        fp_max_dt = bin_config.fp_max_stepsize
        no_fp_max_dt = bin_config.max_stepsize_no_fp
        scenario = self.scenario

        def max_stepsize(t):
            pulse = scenario.get_pulse(t)
            if pulse.pulse_type in ("FP", "FP_D"):
                t_rel = (t - scenario.get_time_start_current_pulse(t)) % pulse.total_duration
                if t_rel < pulse.duration_no_waiting:
                    return fp_max_dt
            return no_fp_max_dt

        my_model.settings.stepsize = F.Stepsize(
            initial_value=my_model.settings.stepsize.initial_value,
            growth_factor=GROWTH_FACTOR,
            cutback_factor=CUTBACK_FACTOR,
            target_nb_iterations=TARGET_NB_ITERATIONS,
            max_stepsize=max_stepsize,
            milestones=milestones,
            milestone_tolerance=MILESTONE_TOLERANCE,
        )
        print(f"[model] Max stepsize: FP={fp_max_dt:.1f} s, no-FP/BAKE={no_fp_max_dt:.1f} s")

        print("Initializing FESTIM model...")
        my_model.initialise()
        retry_failed_steps(my_model)
        print(f"Running simulation (final_time={final_time:.0f} s)...")
        my_model.run()
        print(f"Simulation complete for bin {bin.bin_number}")
        return my_model, quantities

    def _make_milestones(self, offset: float) -> list:
        """Times the time stepping must hit (also the profile export times).

        For every pulse: its start, ``offset`` after its start, the end of the ramp up
        and the start of the ramp down; with a waiting period, its start and 10 s and 2 s
        before its end. Plus the RISP onset, the GDC sub-pulse of Bake+GDC pulses and
        every breakpoint of timing pulses (and ``offset`` after it).
        """
        milestones = []
        row_start = 0.0
        for pulse in self.scenario.pulses:
            period = pulse.total_duration
            waiting = period - pulse.duration_no_waiting
            if 0 < waiting < 10:
                raise ValueError(f"waiting periods must be 0 or at least 10 s, got {waiting} s")
            for i in range(pulse.nb_pulses):
                start = row_start + i * period
                milestones += [
                    start + offset,
                    start + pulse.ramp_up,
                    start + pulse.ramp_up + pulse.steady_state,
                    start + period,
                ]
                if waiting > 0:
                    milestones += [start + pulse.duration_no_waiting, start + period - 10, start + period - 2]
                if pulse.pulse_type == "RISP":
                    milestones += [start + 95, start + 95.001]
                if pulse.pulse_type == "Bake+GDC" and None not in (
                    pulse.gdc_ramp_up,
                    pulse.gdc_steady_state,
                    pulse.gdc_ramp_down,
                ):
                    gdc_end = start + pulse.gdc_ramp_up + pulse.gdc_steady_state + pulse.gdc_ramp_down
                    milestones += [
                        start + pulse.gdc_ramp_up,
                        start + pulse.gdc_ramp_up + pulse.gdc_steady_state,
                        gdc_end,
                        gdc_end + offset,
                    ]
                if getattr(pulse, "pulse_def", None) == "timing":
                    for breakpoint in list(pulse.timing_flux) + list(pulse.timing_heat):
                        milestones += [start + breakpoint, start + breakpoint + 1e-2]
            row_start += pulse.nb_pulses * period
        return sorted(np.unique(milestones).tolist())
