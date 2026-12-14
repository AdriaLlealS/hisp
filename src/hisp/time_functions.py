"""Time-dependent inputs of a bin, built from a PFC-TT scenario.

Every input that varies in time (particle fluxes, heat flux, temperature, implantation
range, analytical surface concentration) is written once here, as a function of time
``t`` that works with two backends:

- a UFL backend, used when ``t`` is a UFL expression such as FESTIM's time constant.
  FESTIM builds the forms from these expressions once and only updates the value of
  ``t`` afterwards, so no Python is called during the time loop;
- a numpy backend, used when ``t`` is a number. It gives the same values in Python,
  e.g. to record the temperature that the solver saw.

A scenario is a list of rows (PFC-TT ``Pulse`` objects), each repeated ``nb_pulses``
times. Within a pulse every quantity is ``value * f(t_rel)`` where ``f`` is a
piecewise-linear shape (``classic``, ``steps`` or ``timing``), so a row is described by
one amplitude and the breakpoints of ``f``. PFC-TT's ``PlasmaDataHandling`` remains the
reference for the amplitudes; ``tests/test_time_functions.py`` checks these functions
against it.
"""

from dataclasses import dataclass
from math import floor, log2

import numpy as np
import ufl

# --------------------------------------------------------------------------- backends


class _NumpyOps:
    """Numpy versions of the operations used to build time functions."""

    conditional = staticmethod(np.where)
    ge = staticmethod(np.greater_equal)
    gt = staticmethod(np.greater)
    le = staticmethod(np.less_equal)
    lt = staticmethod(np.less)
    And = staticmethod(np.logical_and)
    exp = staticmethod(np.exp)
    sqrt = staticmethod(np.sqrt)
    max_value = staticmethod(np.maximum)

    @staticmethod
    def mod(a, b):
        return np.mod(a, b)


class _UFLOps:
    """UFL versions of the operations used to build time functions."""

    conditional = staticmethod(ufl.conditional)
    ge = staticmethod(ufl.ge)
    gt = staticmethod(ufl.gt)
    le = staticmethod(ufl.le)
    lt = staticmethod(ufl.lt)
    And = staticmethod(ufl.And)
    exp = staticmethod(ufl.exp)
    sqrt = staticmethod(ufl.sqrt)
    max_value = staticmethod(ufl.max_value)
    mod = None  # UFL has no modulo, see _phase


def ops_for(*values):
    """UFL operations if any of ``values`` is a UFL expression, numpy otherwise."""
    if any(isinstance(v, ufl.core.expr.Expr) for v in values):
        return _UFLOps
    return _NumpyOps


def interp(x, xp, fp):
    """Piecewise-linear interpolation, as ``numpy.interp``, for numbers or UFL expressions.

    Outside [xp[0], xp[-1]] the end values are returned. Meant for custom temperature
    models, e.g. surface and rear temperatures tabulated against the heat flux.
    """
    order = np.argsort(xp)
    xp = [float(xp[i]) for i in order]
    fp = [float(fp[i]) for i in order]
    ops = ops_for(x)
    if ops is _NumpyOps:
        return np.interp(x, xp, fp)
    value = fp[0]
    for a, b, fa, fb in zip(xp[:-1], xp[1:], fp[:-1], fp[1:]):
        if b > a:
            value = ops.conditional(ops.ge(x, a), fa + (fb - fa) / (b - a) * (x - a), value)
    return ops.conditional(ops.ge(x, xp[-1]), fp[-1], value)


# --------------------------------------------------------------------------- pulse shapes


@dataclass(frozen=True)
class Shape:
    """Piecewise-linear shape f(t_rel) of one pulse, 0 outside the breakpoints.

    Attributes:
        times: breakpoint times relative to the start of the pulse (s)
        values: shape value at each breakpoint
        right_closed: if True, segments are (a, b] (``timing`` pulses, as in PFC-TT);
            otherwise [a, b) (``classic`` and ``steps``)
    """

    times: tuple
    values: tuple
    right_closed: bool = False

    def segments(self):
        """(a, b, f_a, f_b) for every segment of non-zero length."""
        pts = list(zip(self.times, self.values))
        return [(a, b, fa, fb) for (a, fa), (b, fb) in zip(pts[:-1], pts[1:]) if b > a]

    def __call__(self, t_rel, ops=None):
        """Value of the shape at ``t_rel`` (UFL expression or number)."""
        ops = ops or ops_for(t_rel)
        total = 0.0
        segments = self.segments()
        for k, (a, b, fa, fb) in enumerate(segments):
            if fa == 0.0 and fb == 0.0:
                continue
            if self.right_closed:
                # PFC-TT's timing pulses: f(t0) at t0, then (t_i, t_i+1] intervals
                lower = ops.ge(t_rel, a) if k == 0 else ops.gt(t_rel, a)
                inside = ops.And(lower, ops.le(t_rel, b))
            else:
                inside = ops.And(ops.ge(t_rel, a), ops.lt(t_rel, b))
            if fa == fb:
                value = fa
            else:
                value = fa + (fb - fa) / (b - a) * (t_rel - a)
            total = total + ops.conditional(inside, value, 0.0)
        return total

    def reference_time(self):
        """A time inside the segment where the shape is largest (None if f == 0).

        Used to read the amplitude of a pulse from PlasmaDataHandling, which returns
        ``amplitude * f(t_rel)``. The middle of a segment avoids the breakpoints, where
        open and closed intervals could disagree.
        """
        best, best_value = None, 0.0
        for a, b, fa, fb in self.segments():
            mid_value = 0.5 * (fa + fb)
            if abs(mid_value) > abs(best_value):
                best, best_value = 0.5 * (a + b), mid_value
        return best


def classic_shape(ramp_up, steady_state, ramp_down):
    """Trapezoid 0 -> 1 (ramp up) -> 1 (steady state) -> 0 (ramp down)."""
    t1 = ramp_up
    t2 = t1 + steady_state
    t3 = t2 + ramp_down
    return Shape(times=(0.0, t1, t2, t3), values=(0.0, 1.0, 1.0, 0.0))


def pulse_shape(pulse, quantity: str) -> Shape:
    """Shape of ``quantity`` within one pulse, as defined by PFC-TT.

    Args:
        pulse: a PFC-TT Pulse
        quantity: "flux" or "heat" (follow ``pulse.pulse_def``, as PFC-TT's
            ``periodic_pulse_function``), or "bake" (the baking temperature, which
            always follows the classic ramp_up / steady_state / ramp_down trapezoid)

    Returns:
        the Shape
    """
    if quantity == "bake":
        return classic_shape(pulse.ramp_up, pulse.steady_state, pulse.ramp_down)

    if quantity == "flux" and pulse.pulse_type == "Bake+GDC":
        # the GDC flux of a Bake+GDC pulse follows its own sub-pulse timing
        if pulse.gdc_ramp_up is None or pulse.gdc_steady_state is None or pulse.gdc_ramp_down is None:
            raise ValueError("Bake+GDC pulses need gdc_ramp_up, gdc_steady_state and gdc_ramp_down")
        return classic_shape(pulse.gdc_ramp_up, pulse.gdc_steady_state, pulse.gdc_ramp_down)

    pulse_def = getattr(pulse, "pulse_def", "classic")
    if pulse_def == "classic":
        return classic_shape(pulse.ramp_up, pulse.steady_state, pulse.ramp_down)

    if pulse_def == "steps":
        times, values, t = [0.0], [0.0], 0.0
        for transition, steady, fraction in zip(pulse.transition, pulse.steady_STATE, pulse.fraction):
            t += transition
            times.append(t)
            values.append(fraction)
            t += steady
            times.append(t)
            values.append(fraction)
        t += pulse.transition[-1]
        times.append(t)
        values.append(0.0)
        return Shape(times=tuple(times), values=tuple(values))

    if pulse_def == "timing":
        if quantity == "flux":
            times, values = pulse.timing_flux, pulse.fraction_flux
        elif quantity == "heat":
            times, values = pulse.timing_heat, pulse.fraction_heat
        else:
            raise ValueError(f"unknown quantity {quantity!r}")
        return Shape(times=tuple(times), values=tuple(values), right_closed=True)

    raise ValueError(f"unknown pulse_def {pulse_def!r}")


# --------------------------------------------------------------------------- scenario rows


@dataclass(frozen=True)
class Row:
    """One row of a scenario: ``pulse`` repeated ``nb_pulses`` times from ``start``."""

    pulse: object
    start: float
    period: float
    nb_pulses: int

    @property
    def end(self):
        return self.start + self.nb_pulses * self.period


def scenario_rows(scenario) -> list[Row]:
    rows, start = [], 0.0
    for pulse in scenario.pulses:
        row = Row(pulse=pulse, start=start, period=pulse.total_duration, nb_pulses=pulse.nb_pulses)
        rows.append(row)
        start = row.end
    return rows


def _phase(t_rel_row, row: Row, ops):
    """Time since the start of the current pulse of ``row`` (t_rel_row mod period).

    UFL has no modulo or floor, so the number of completed pulses is removed by binary
    decomposition: about log2(nb_pulses) conditionals, whatever the number of pulses.
    """
    if ops is _NumpyOps:
        return ops.mod(t_rel_row, row.period)
    if row.nb_pulses <= 1:
        return t_rel_row
    remainder = t_rel_row
    for j in reversed(range(int(floor(log2(row.nb_pulses))) + 1)):
        step = 2**j * row.period
        remainder = remainder - ops.conditional(ops.ge(remainder, step), step, 0.0)
    return remainder


def piecewise_in_rows(t, rows: list[Row], row_function):
    """sum over rows of [start <= t < end] * row_function(row, t_rel, t).

    ``t_rel`` is the time since the start of the current pulse of the row. As in PFC-TT
    (``Scenario.get_row``), times after the end of the scenario belong to the last row.

    Rows for which ``row_function`` returns None are skipped (zero contribution).
    """
    ops = ops_for(t)
    if ops is _NumpyOps and np.ndim(t) == 0:
        # a number: only the row containing t (the last one after the end)
        row = next((r for r in rows[:-1] if t < r.end), rows[-1])
        value = row_function(row, _phase(t - row.start, row, ops), t)
        return 0.0 if value is None else value
    total = 0.0
    for k, row in enumerate(rows):
        t_rel = _phase(t - row.start, row, ops)
        value = row_function(row, t_rel, t)
        if value is None:
            continue
        inside = ops.ge(t, row.start)
        if k < len(rows) - 1:
            inside = ops.And(inside, ops.lt(t, row.end))
        total = total + ops.conditional(inside, value, 0.0)
    return total


# --------------------------------------------------------------------------- amplitudes


def _amplitude(get_value, pulse, shape: Shape) -> float:
    """Amplitude A of a quantity returned by PFC-TT as A * f(t_rel)."""
    t_ref = shape.reference_time()
    if t_ref is None:
        return 0.0
    return float(get_value(pulse, float(t_ref))) / float(shape(t_ref, _NumpyOps))


def isotope_fraction(pulse, isotope: str) -> float:
    """Fraction of the incident hydrogen flux of a pulse carried by ``isotope``."""
    tritium = pulse.tritium_fraction
    hydrogen = getattr(pulse, "hydrogen_fraction", 0.0)
    if isotope == "T":
        return tritium
    if isotope == "H":
        return hydrogen
    if isotope == "D":
        return 1 - tritium - hydrogen
    raise ValueError(f"unknown isotope {isotope!r}")


# --------------------------------------------------------------------------- functions of t


def make_particle_flux_function(scenario, plasma_data_handling, bin, ion: bool, isotope: str):
    """Incident flux (m^-2 s^-1) of ``isotope`` ions (or atoms) on ``bin``, a function of t.

    Same values as PFC-TT's ``PlasmaDataHandling.get_particle_flux`` multiplied by the
    isotope fraction of the pulse.
    """
    rows = scenario_rows(scenario)
    terms = {}
    for row in rows:
        shape = pulse_shape(row.pulse, "flux")
        amplitude = _amplitude(
            lambda p, t_rel: plasma_data_handling.get_particle_flux(p, bin, t_rel, ion=ion),
            row.pulse,
            shape,
        ) * isotope_fraction(row.pulse, isotope)
        terms[id(row)] = (amplitude, shape)

    def flux(t):
        def row_value(row, t_rel, _t):
            amplitude, shape = terms[id(row)]
            if amplitude == 0.0:
                return None
            return amplitude * shape(t_rel)

        return piecewise_in_rows(t, rows, row_value)

    return flux


def make_heat_flux_function(scenario, plasma_data_handling, bin):
    """Surface heat flux (W/m2) on ``bin``, a function of t (0 during baking)."""
    rows = scenario_rows(scenario)
    terms = {}
    for row in rows:
        if row.pulse.pulse_type in ("BAKE", "Bake+GDC"):
            terms[id(row)] = (0.0, None)
            continue
        shape = pulse_shape(row.pulse, "heat")
        amplitude = _amplitude(
            lambda p, t_rel: plasma_data_handling.get_heat(p, bin, t_rel), row.pulse, shape
        )
        terms[id(row)] = (amplitude, shape)

    def heat_flux(t):
        def row_value(row, t_rel, _t):
            amplitude, shape = terms[id(row)]
            if amplitude == 0.0:
                return None
            return amplitude * shape(t_rel)

        return piecewise_in_rows(t, rows, row_value)

    return heat_flux


def make_implantation_range_function(scenario, plasma_data_handling, bin, isotope, ion_range, atom_range):
    """Implantation range of ``isotope`` (m) for the analytical surface concentration.

    In each scenario row, the ion and atom ranges are averaged with the ion and atom
    fluxes of the pulse as weights (taken in the steady state, as before). Rows without
    flux use the ion range.
    """
    rows = scenario_rows(scenario)
    ranges = {}
    for row in rows:
        pulse = row.pulse
        if pulse.pulse_type == "Bake+GDC" and pulse.gdc_steady_state is not None:
            t_rel = pulse.gdc_ramp_up + pulse.gdc_steady_state / 2
        elif pulse.steady_state > 0:
            t_rel = pulse.ramp_up + pulse.steady_state / 2
        else:
            t_rel = pulse.total_duration / 2
        fraction = isotope_fraction(pulse, isotope)
        ion = plasma_data_handling.get_particle_flux(pulse, bin, t_rel, ion=True) * fraction
        atom = plasma_data_handling.get_particle_flux(pulse, bin, t_rel, ion=False) * fraction
        if ion + atom > 0:
            ranges[id(row)] = (atom * atom_range + ion * ion_range) / (ion + atom)
        else:
            ranges[id(row)] = ion_range

    def implantation_range(t):
        return piecewise_in_rows(t, rows, lambda row, _t_rel, _t: ranges[id(row)])

    return implantation_range


# Boltzmann constant and eV, as in the previous implementation
kB_J = 1.380649e-23  # J/K
eV_to_J = 1.602176634e-19  # J/eV


def surface_concentration(flux, flux_total, T_surface, D_0, E_D, implantation_range, K_r0=None, E_Kr=0.0):
    """Analytical mobile concentration at the plasma-facing surface (m^-3).

    c = flux * R_p / D(T) + flux / sqrt(2 K_r(T) * flux_total)

    The second term is the concentration at which recombination releases the implanted
    flux, with the release law of the Robin option (FESTIM 2 SurfaceReactionBC, with 2 K_r
    for mixed isotope pairs): K_r c_tot^2 molecules, i.e. isotope i leaves at
    2 K_r c_i c_tot atoms. With sum_i 2 K_r c_i c_tot = flux_total and
    c_i / c_tot = flux / flux_total, c_i = flux / sqrt(2 K_r flux_total). The same K_r
    then gives the same surface concentration with both options. (FESTIM 1's
    ImplantationDirichlet had no factor 2: its RecombinationFlux released K_r c^2 atoms.)
    The second term is only added if ``K_r0`` is given and is zero without flux.

    Args:
        flux: flux of the isotope entering the material (m^-2 s^-1)
        flux_total: flux of all isotopes (m^-2 s^-1)
        T_surface: surface temperature (K)
        D_0, E_D: diffusivity pre-factor (m2/s) and activation energy (eV)
        implantation_range: R_p (m)
        K_r0, E_Kr: recombination pre-factor (m4/s) and activation energy (eV)

    All arguments may be UFL expressions or numbers.
    """
    ops = ops_for(flux, flux_total, T_surface, implantation_range)
    D = D_0 * ops.exp(-E_D * eV_to_J / (kB_J * T_surface))
    value = flux * implantation_range / D
    if K_r0 is not None:
        K_r = K_r0 * ops.exp(-(E_Kr or 0.0) * eV_to_J / (kB_J * T_surface))
        # the unused branch must stay finite when there is no flux
        has_flux = ops.gt(flux_total, 0.0)
        recombination = flux / ops.sqrt(2.0 * K_r * ops.conditional(has_flux, flux_total, 1.0))
        value = value + ops.conditional(has_flux, recombination, 0.0)
    return value
