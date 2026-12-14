"""Tests for hisp.time_functions and hisp.temperature.

The pulse shapes are checked against hand-computed values, the assembly of a
scenario (rows, repeated pulses, isotope fractions, bake) with the fakes of
conftest.py, and the UFL version of every function against its numpy version.
The comparison with PFC-TT's own PlasmaDataHandling is in PFC-Tritium-Transport
(tests/test_hisp_interface.py).
"""
import numpy as np
import pytest
import ufl

from tests.conftest import FakeBin, FakeMaterial, FakePlasmaData, FakePulse, FakeScenario
from hisp.temperature import (
    calculate_temperature_B,
    calculate_temperature_SS,
    calculate_temperature_W,
    make_temperature_function,
)
from hisp.time_functions import (
    Row,
    Shape,
    _phase,
    _UFLOps,
    classic_shape,
    interp,
    make_heat_flux_function,
    make_implantation_range_function,
    make_particle_flux_function,
    pulse_shape,
    surface_concentration,
)

# --------------------------------------------------------------------------- shapes


def test_classic_shape_is_a_trapezoid():
    shape = classic_shape(400, 600, 400)
    for t_rel, expected in [(0, 0), (200, 0.5), (400, 1), (700, 1), (999.9, 1), (1200, 0.5), (1400, 0), (3000, 0)]:
        assert shape(float(t_rel)) == pytest.approx(expected)


def test_classic_shape_without_ramps_is_a_step():
    shape = classic_shape(0, 10, 0)
    assert shape(0.0) == 1.0 and shape(9.99) == 1.0 and shape(10.0) == 0.0


def test_steps_shape():
    pulse = FakePulse(pulse_def="steps", transition=[100, 50, 200], steady_STATE=[300, 400], fraction=[0.6, 1.0])
    shape = pulse_shape(pulse, "flux")
    for t_rel, expected in [(0, 0), (50, 0.3), (250, 0.6), (425, 0.8), (600, 1), (950, 0.5), (1050, 0), (1100, 0)]:
        assert shape(float(t_rel)) == pytest.approx(expected)


def test_timing_shape_includes_both_ends():
    pulse = FakePulse(
        pulse_def="timing",
        timing_flux=[0.0, 300.0, 900.0, 1300.0], fraction_flux=[0.2, 1.0, 1.0, 0.5],
        timing_heat=[0.0, 1300.0], fraction_heat=[1.0, 1.0],
    )
    flux = pulse_shape(pulse, "flux")
    for t_rel, expected in [(0, 0.2), (150, 0.6), (600, 1), (1100, 0.75), (1300, 0.5), (1300.1, 0)]:
        assert flux(float(t_rel)) == pytest.approx(expected)
    assert pulse_shape(pulse, "heat")(650.0) == pytest.approx(1.0)


def test_bake_shape_is_classic_whatever_the_pulse_definition():
    pulse = FakePulse(pulse_type="BAKE", ramp_up=100, steady_state=200, ramp_down=100, pulse_def="steps",
                      transition=[1, 1], steady_STATE=[1], fraction=[0.5])
    assert pulse_shape(pulse, "bake")(50.0) == pytest.approx(0.5)
    assert pulse_shape(pulse, "bake")(250.0) == pytest.approx(1.0)


def test_bake_gdc_flux_follows_the_gdc_sub_pulse():
    pulse = FakePulse(pulse_type="Bake+GDC", ramp_up=1000, steady_state=3000, ramp_down=1000,
                      gdc_ramp_up=100, gdc_steady_state=2000, gdc_ramp_down=100)
    flux = pulse_shape(pulse, "flux")
    assert flux(50.0) == pytest.approx(0.5) and flux(1000.0) == 1.0 and flux(2300.0) == 0.0
    with pytest.raises(ValueError, match="gdc_ramp_up"):
        pulse_shape(FakePulse(pulse_type="Bake+GDC"), "flux")


def test_reference_time_is_inside_the_largest_segment():
    shape = Shape(times=(0.0, 10.0, 20.0), values=(0.0, 1.0, 0.5))
    assert shape.reference_time() == pytest.approx(15.0)
    assert Shape(times=(0.0, 1.0), values=(0.0, 0.0)).reference_time() is None


def test_interp_is_np_interp():
    xp, fp = [3.5e5, 0.0, 1e6], [523.15, 343.0, 700.0]
    for x in [-1.0, 0.0, 1e5, 3.5e5, 6e5, 1e6, 2e6]:
        assert interp(x, xp, fp) == pytest.approx(np.interp(x, sorted(xp), [343.0, 523.15, 700.0]))


# --------------------------------------------------------------------------- scenario functions

FP = FakePulse(pulse_type="FP", nb_pulses=3, tritium_fraction=0.3, hydrogen_fraction=0.2)  # period 5000 s
TIMED = FakePulse(pulse_type="FP_D", nb_pulses=2, pulse_def="timing", waiting=700, tritium_fraction=0.0,
                  timing_flux=[0.0, 300.0, 900.0, 1300.0], fraction_flux=[0.0, 1.0, 1.0, 0.0],
                  timing_heat=[0.0, 200.0, 1000.0, 1300.0], fraction_heat=[0.0, 1.0, 1.0, 0.0])  # period 2000 s
BAKE = FakePulse(pulse_type="BAKE", ramp_up=5000, steady_state=20000, ramp_down=4000, waiting=1000, tritium_fraction=0.0)
T_TIMED = 3 * 5000.0  # start of the timing row
T_BAKE = T_TIMED + 2 * 2000.0  # start of the bake


def _scenario():
    return FakeScenario([FP, TIMED, BAKE], baking_temp=493.15)


def _plasma_data():
    return FakePlasmaData(
        ion={"FP": 1e20, "FP_D": 4e19},
        atom={"FP": 1e19, "FP_D": 2e18},
        heat={"FP": 1e6, "FP_D": 5e5},
    )


@pytest.mark.parametrize("isotope, fraction", [("D", 0.5), ("T", 0.3), ("H", 0.2)])
def test_particle_flux_over_the_scenario(isotope, fraction):
    flux = make_particle_flux_function(_scenario(), _plasma_data(), FakeBin(), ion=True, isotope=isotope)
    expected = {
        200.0: 0.5 * 1e20 * fraction,  # pulse 1, middle of the ramp up
        5000.0 + 700.0: 1e20 * fraction,  # pulse 2, steady state
        10000.0 + 1200.0: 0.5 * 1e20 * fraction,  # pulse 3, middle of the ramp down
        10000.0 + 3000.0: 0.0,  # pulse 3, waiting
        T_TIMED + 2000.0 + 150.0: 0.5 * 4e19 * (1.0 if isotope == "D" else 0.0),  # timing row, 2nd pulse
        T_BAKE + 10000.0: 0.0,  # bake
    }
    for t, value in expected.items():
        assert float(flux(t)) == pytest.approx(value), t
    atom = make_particle_flux_function(_scenario(), _plasma_data(), FakeBin(), ion=False, isotope=isotope)
    assert float(atom(5700.0)) == pytest.approx(1e19 * fraction)


def test_heat_flux_over_the_scenario():
    heat = make_heat_flux_function(_scenario(), _plasma_data(), FakeBin())
    assert float(heat(5000.0 + 700.0)) == pytest.approx(1e6)
    assert float(heat(T_TIMED + 100.0)) == pytest.approx(0.5 * 5e5)
    assert float(heat(T_BAKE + 10000.0)) == 0.0


def test_temperature_follows_the_material_law_and_the_bake():
    scenario, bin = _scenario(), FakeBin()
    T = make_temperature_function(scenario, _plasma_data(), bin, coolant_temp=343.0)
    x = np.linspace(0, bin.thickness, 4)
    expected_steady = calculate_temperature_W(x, 1e6, 343.0, bin.thickness, bin.copper_thickness)
    assert np.allclose(T(np.array([x]), 5000.0 + 700.0), expected_steady)
    assert np.allclose(T(np.array([x]), 10000.0 + 3000.0), 343.0)  # waiting: no heat flux
    assert np.allclose(T(np.array([x]), T_BAKE + 2500.0), (343.0 + 493.15) / 2)  # middle of the bake ramp
    assert np.allclose(T(np.array([x]), T_BAKE + 10000.0), 493.15)


@pytest.mark.parametrize(
    "material, law",
    [
        ("SS", lambda x, q, bin: calculate_temperature_SS(x, q, 343.0, bin.thickness)),
        ("B", lambda x, q, bin: calculate_temperature_B(q, 343.0) + 0 * x),
    ],
)
def test_other_built_in_materials(material, law):
    bin = FakeBin(material=FakeMaterial(name=material))
    T = make_temperature_function(_scenario(), _plasma_data(), bin, coolant_temp=343.0)
    x = np.linspace(0, bin.thickness, 4)
    assert np.allclose(T(np.array([x]), 5700.0), law(x, 1e6, bin))


def test_custom_temperature_model_gets_the_documented_arguments():
    scenario, bin = _scenario(), FakeBin()
    seen = {}

    def model(x, heat_flux, heat_flux_peak, coolant_temp, thickness, pulse, t, t_abs):
        seen.update(heat_flux=heat_flux, heat_flux_peak=heat_flux_peak, t=t, t_abs=t_abs, pulse=pulse)
        return coolant_temp + 1e-4 * heat_flux + 0 * x

    T = make_temperature_function(scenario, _plasma_data(), bin, 343.0, {"w": model})
    t = 10000.0 + 200.0  # third FP pulse, middle of the ramp up
    assert T(np.array([[0.0]]), t)[0] == pytest.approx(343.0 + 1e-4 * 0.5e6)
    assert seen["pulse"] is FP
    assert seen["t_abs"] == t and seen["t"] == pytest.approx(200.0)
    assert seen["heat_flux_peak"] == pytest.approx(1e6)


def test_numpy_only_custom_model_gets_a_clear_error():
    def model(x, heat_flux, coolant_temp):
        return np.full_like(x, coolant_temp) + np.sqrt(heat_flux)

    T = make_temperature_function(_scenario(), _plasma_data(), FakeBin(), 343.0, {"W": model})
    mesh = _unit_mesh()
    with pytest.raises(TypeError, match="ufl functions"):
        T(ufl.SpatialCoordinate(mesh), _time_constant(mesh))


def test_unsupported_material_raises():
    with pytest.raises(ValueError, match="temperature_models.py"):
        make_temperature_function(_scenario(), _plasma_data(), FakeBin(material=FakeMaterial(name="Be")), 343.0)


def test_implantation_range_weights_ion_and_atom_fluxes():
    R = make_implantation_range_function(_scenario(), _plasma_data(), FakeBin(), "D", 3e-9, 1e-9)
    assert float(R(100.0)) == pytest.approx((1e20 * 3e-9 + 1e19 * 1e-9) / (1e20 + 1e19))
    assert float(R(T_BAKE + 10.0)) == pytest.approx(3e-9)  # no flux: ion range


# --------------------------------------------------------------------------- UFL = numpy


def _unit_mesh():
    from dolfinx import mesh
    from mpi4py import MPI

    return mesh.create_unit_interval(MPI.COMM_WORLD, 4)


def _time_constant(msh):
    from dolfinx import fem

    return fem.Constant(msh, 0.0)


def _evaluate_ufl(builder, times):
    """Values at the mesh vertices of ``builder(x, t)`` compiled once, for each t."""
    from dolfinx import fem

    msh = _unit_mesh()
    t = _time_constant(msh)
    x = ufl.SpatialCoordinate(msh)
    V = fem.functionspace(msh, ("P", 1))
    u = fem.Function(V)
    zero = fem.Constant(msh, 0.0)  # puts constant expressions on the mesh
    expression = fem.Expression(builder(x, t) + zero, V.element.interpolation_points)
    values = []
    for value in times:
        t.value = value
        u.interpolate(expression)
        values.append(u.x.array.copy())
    return V.tabulate_dof_coordinates()[:, 0], np.array(values)


def _sample_times(n=300, seed=0):
    t_max = _scenario().get_maximum_time()
    return list(np.random.default_rng(seed).uniform(0, t_max, n)) + [200.0, 5700.0, T_TIMED + 150.0, T_BAKE + 2500.0]


def test_ufl_flux_and_temperature_equal_numpy():
    scenario, bin = _scenario(), FakeBin()
    flux = make_particle_flux_function(scenario, _plasma_data(), bin, ion=True, isotope="D")
    T = make_temperature_function(scenario, _plasma_data(), bin, coolant_temp=343.0)
    times = _sample_times()

    _, flux_ufl = _evaluate_ufl(lambda x, t: flux(t), times)
    assert np.allclose(flux_ufl[:, 0], [float(flux(t)) for t in times], rtol=1e-12, atol=1e-6)

    coords, T_ufl = _evaluate_ufl(lambda x, t: T((x[0] * bin.thickness,), t), times)
    for k, t in enumerate(times):
        assert np.allclose(T_ufl[k], T(np.array([coords * bin.thickness]), t), rtol=1e-12)


def test_ufl_interp_equals_numpy():
    xp, fp = [0.0, 3.5e5, 1e6], [343.0, 523.15, 700.0]
    times = [0.0, 1e5, 3.5e5, 6e5, 1e6, 2e6]
    _, values = _evaluate_ufl(lambda x, t: interp(t, xp, fp), times)
    assert np.allclose(values[:, 0], np.interp(times, xp, fp))


def test_ufl_phase_of_many_pulses_is_exact():
    """The binary decomposition gives t mod period for any number of pulses."""
    row = Row(pulse=None, start=0.0, period=5000.0, nb_pulses=1000)
    times = [0.0, 1.0, 4999.0, 5000.0, 5001.0, 123456.0, 999 * 5000.0 + 17.0, 4_999_999.0]
    _, values = _evaluate_ufl(lambda x, t: _phase(t, row, _UFLOps), times)
    assert np.allclose(values[:, 0], np.mod(times, 5000.0), rtol=0, atol=1e-9)


# --------------------------------------------------------------------------- surface concentration


def _reference_surface_concentration(phi, phi_tot, T, D0, E_eV, R_p, Kr0=None, E_Kr=None):
    """The previous hisp implementation (make_surface_concentration_time_function), with
    2 K_r in the recombination term (the release law of the Robin option)."""
    kB_J, eV_to_J = 1.380649e-23, 1.602176634e-19
    if phi == 0:
        return 0.0
    D = D0 * np.exp(-float(E_eV) * eV_to_J / (kB_J * T))
    value = phi * R_p / D
    if Kr0 is not None and phi_tot > 0:
        K_r = Kr0 * np.exp(-(float(E_Kr) * eV_to_J if E_Kr is not None else 0.0) / (kB_J * T))
        value += phi / np.sqrt(2 * K_r * phi_tot)
    return value


@pytest.mark.parametrize("Kr0, E_Kr", [(None, None), (7.94e-17, -2.0), (3e-25, 0.0)])
@pytest.mark.parametrize("phi, phi_tot", [(0.0, 0.0), (1e20, 2e20), (5e19, 5e19)])
@pytest.mark.parametrize("T", [343.0, 800.0])
def test_surface_concentration_matches_reference(Kr0, E_Kr, phi, phi_tot, T):
    value = surface_concentration(phi, phi_tot, T, 4.1e-7, 0.39, 3e-9, K_r0=Kr0, E_Kr=E_Kr)
    expected = _reference_surface_concentration(phi, phi_tot, T, 4.1e-7, 0.39, 3e-9, Kr0, E_Kr)
    assert float(value) == pytest.approx(expected, rel=1e-14)


def test_surface_concentration_balances_the_robin_release():
    """Without the diffusion term (R_p = 0), the surface concentrations of a D/T mixture
    are those at which the Robin option (K_r for like pairs, 2 K_r for mixed pairs)
    releases each implanted flux: flux_i = 2 K_r c_i c_tot."""
    K_r, flux = 3e-25, {"D": 1e20, "T": 3e19}
    flux_total = sum(flux.values())
    c = {iso: float(surface_concentration(f, flux_total, 800.0, 4.1e-7, 0.39, 0.0, K_r0=K_r, E_Kr=0.0))
         for iso, f in flux.items()}
    c_total = sum(c.values())
    for iso in flux:
        assert 2 * K_r * c[iso] * c_total == pytest.approx(flux[iso], rel=1e-12)


def test_surface_concentration_without_flux_is_zero_in_ufl():
    _, values = _evaluate_ufl(
        lambda x, t: surface_concentration(0.0 * t, 0.0 * t, 500.0 + 0.0 * t, 4.1e-7, 0.39, 3e-9, 7.94e-17, -2.0),
        [1.0],
    )
    assert np.all(values == 0.0)
