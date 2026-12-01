"""Tests for hisp.time_functions and hisp.temperature.

The time functions are checked against PFC-TT, which remains the reference:
- particle and heat fluxes against PlasmaDataHandling.get_particle_flux / get_heat
- the temperature against the previous numpy implementation (pulse lookup with
  Scenario.get_pulse, heat flux from get_heat, material law)
and their UFL version against their numpy version.
"""
import numpy as np
import pytest
import ufl

from hisp.temperature import calculate_temperature_W, make_temperature_function
from hisp.time_functions import (
    Shape,
    classic_shape,
    make_heat_flux_function,
    make_implantation_range_function,
    make_particle_flux_function,
    pulse_shape,
    surface_concentration,
)

pd = pytest.importorskip("pandas")
scenario_module = pytest.importorskip("scenario", reason="needs PFC-TT on PFC_TT_PATH")
pdh_module = pytest.importorskip("plasma_data_handling", reason="needs PFC-TT on PFC_TT_PATH")
from plasma_data_handling.helpers import periodic_pulse_function  # noqa: E402

Pulse, Scenario = scenario_module.Pulse, scenario_module.Scenario
PlasmaDataHandling = pdh_module.PlasmaDataHandling


class FakeMaterial:
    name = "W"


class FakeBin:
    flux_id = 1
    ion_scaling_factor = 0.8
    atom_view_factor = 0.5
    is_divertor = False
    thickness = 6e-3
    copper_thickness = 2e-3
    cu_thickness = 2e-3
    material = FakeMaterial()


def _data(scale):
    return pd.DataFrame(
        {
            "Bin_Index": [0, 1, 2],
            "Flux_Ion": [1e20 * scale, 2e20 * scale, 3e20 * scale],
            "Flux_Atom": [4e19 * scale, 5e19 * scale, 6e19 * scale],
            "heat_total": [1e6 * scale, 2e6 * scale, 3e6 * scale],
            "heat_ion": [1e5 * scale, 2e5 * scale, 3e5 * scale],
        }
    )


@pytest.fixture
def plasma_data_handling():
    return PlasmaDataHandling(
        pulse_type_to_data={"FP": _data(1.0), "FP_D": _data(0.5), "GDC": _data(0.01), "BAKE": _data(0.0)}
    )


def _scenario():
    """All pulse definitions, repeated pulses, a bake and a Bake+GDC."""
    return Scenario(
        pulses=[
            Pulse(pulse_type="FP", nb_pulses=5, ramp_up=400, steady_state=600, ramp_down=400, waiting=3600,
                  tritium_fraction=0.5, heat_scaling=0.7, flux_scaling=0.9),
            Pulse(pulse_type="FP_D", nb_pulses=3, pulse_def="steps", transition=[100, 50, 200],
                  steady_STATE=[300, 400], fraction=[0.6, 1.0], waiting=1000, tritium_fraction=0.0),
            Pulse(pulse_type="FP", nb_pulses=2, pulse_def="timing",
                  timing_flux=[0.0, 300.0, 900.0, 1300.0], fraction_flux=[0.0, 1.0, 1.0, 0.0],
                  timing_heat=[0.0, 200.0, 1000.0, 1300.0], fraction_heat=[0.0, 1.0, 1.0, 0.0],
                  waiting=700, tritium_fraction=0.3, hydrogen_fraction=0.2),
            Pulse(pulse_type="BAKE", nb_pulses=1, ramp_up=5000, steady_state=20000, ramp_down=4000,
                  waiting=1000, tritium_fraction=0.0),
            Pulse(pulse_type="Bake+GDC", nb_pulses=2, ramp_up=1000, steady_state=3000, ramp_down=1000,
                  waiting=500, tritium_fraction=0.0, gdc_ramp_up=100, gdc_steady_state=2000,
                  gdc_ramp_down=100),
        ],
        baking_temp=493.15,
    )


def _sample_times(scenario, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    t_max = scenario.get_maximum_time()
    times = list(rng.uniform(0, t_max, n))
    # plus every breakpoint of every pulse (and just around it)
    start = 0.0
    for pulse in scenario.pulses:
        for i in range(pulse.nb_pulses):
            s = start + i * pulse.total_duration
            for shape in (pulse_shape(pulse, "flux"), pulse_shape(pulse, "heat")):
                for tb in shape.times:
                    times += [s + tb - 1e-3, s + tb + 1e-3]
        start += pulse.nb_pulses * pulse.total_duration
    return [t for t in times if 0 <= t < t_max]


def _reference_flux(scenario, pdh, bin, ion, isotope, t):
    pulse = scenario.get_pulse(t)
    t_rel = (t - scenario.get_time_start_current_pulse(t)) % pulse.total_duration
    flux = pdh.get_particle_flux(pulse=pulse, bin=bin, t_rel=t_rel, ion=ion)
    fraction = {
        "T": pulse.tritium_fraction,
        "H": pulse.hydrogen_fraction,
        "D": 1 - pulse.tritium_fraction - pulse.hydrogen_fraction,
    }[isotope]
    return flux * fraction


def _reference_heat(scenario, pdh, bin, t):
    pulse = scenario.get_pulse(t)
    if pulse.pulse_type in ("BAKE", "Bake+GDC"):
        return 0.0
    t_rel = (t - scenario.get_time_start_current_pulse(t)) % pulse.total_duration
    return pdh.get_heat(pulse, bin, t_rel)


def _reference_temperature(scenario, pdh, bin, coolant_temp, x, t):
    """The previous hisp implementation (numpy, pulse looked up at every call)."""
    pulse = scenario.get_pulse(t)
    t_rel = (t - scenario.get_time_start_current_pulse(t)) % pulse.total_duration
    if pulse.pulse_type in ("BAKE", "Bake+GDC"):
        value, off = scenario.baking_temp, coolant_temp
        if t_rel < pulse.ramp_up:
            T = (value - off) / pulse.ramp_up * t_rel + off
        elif t_rel < pulse.ramp_up + pulse.steady_state:
            T = value
        else:
            T = max(value - (value - off) / pulse.ramp_down * (t_rel - pulse.ramp_up - pulse.steady_state), off)
        return np.full_like(x, T)
    heat = pdh.get_heat(pulse, bin, t_rel)
    return calculate_temperature_W(x, heat, coolant_temp, bin.thickness, bin.copper_thickness)


# --------------------------------------------------------------------------- shapes


@pytest.mark.parametrize("quantity", ["flux", "heat"])
@pytest.mark.parametrize("pulse_index", [0, 1, 2])
def test_shapes_match_pfctt(quantity, pulse_index):
    pulse = _scenario().pulses[pulse_index]
    shape = pulse_shape(pulse, quantity)
    for t_rel in np.linspace(0, pulse.total_duration, 2001)[:-1]:
        expected = periodic_pulse_function(t_rel, pulse=pulse, quant=quantity, value=1.0, value_off=0)
        assert shape(float(t_rel)) == pytest.approx(expected, abs=1e-12)


def test_classic_shape_without_ramps_is_a_step():
    shape = classic_shape(0, 10, 0)
    assert shape(0.0) == 1.0 and shape(9.99) == 1.0 and shape(10.0) == 0.0


def test_reference_time_is_inside_the_largest_segment():
    shape = Shape(times=(0.0, 10.0, 20.0), values=(0.0, 1.0, 0.5))
    assert shape.reference_time() == pytest.approx(15.0)
    assert Shape(times=(0.0, 1.0), values=(0.0, 0.0)).reference_time() is None


# --------------------------------------------------------------------------- vs PFC-TT


@pytest.mark.parametrize("ion", [True, False])
@pytest.mark.parametrize("isotope", ["D", "T", "H"])
def test_particle_flux_matches_pfctt(plasma_data_handling, ion, isotope):
    scenario, bin = _scenario(), FakeBin()
    flux = make_particle_flux_function(scenario, plasma_data_handling, bin, ion=ion, isotope=isotope)
    times = _sample_times(scenario)
    expected = np.array([_reference_flux(scenario, plasma_data_handling, bin, ion, isotope, t) for t in times])
    values = np.array([float(flux(t)) for t in times])
    # relative to the peak: at the end of a ramp the flux itself is close to 0
    assert np.allclose(values, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())


def test_heat_flux_matches_pfctt(plasma_data_handling):
    scenario, bin = _scenario(), FakeBin()
    heat = make_heat_flux_function(scenario, plasma_data_handling, bin)
    times = _sample_times(scenario)
    expected = np.array([_reference_heat(scenario, plasma_data_handling, bin, t) for t in times])
    values = np.array([float(heat(t)) for t in times])
    assert np.allclose(values, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())


def test_temperature_matches_previous_implementation(plasma_data_handling):
    scenario, bin = _scenario(), FakeBin()
    T = make_temperature_function(scenario, plasma_data_handling, bin, coolant_temp=343.0)
    x = np.linspace(0, bin.thickness, 5)
    for t in _sample_times(scenario, n=1500):
        expected = _reference_temperature(scenario, plasma_data_handling, bin, 343.0, x, t)
        assert np.allclose(T(np.array([x]), t), expected, rtol=1e-12, atol=1e-9), t


def test_custom_temperature_model_gets_the_documented_arguments(plasma_data_handling):
    scenario, bin = _scenario(), FakeBin()
    seen = {}

    def model(x, heat_flux, heat_flux_peak, coolant_temp, thickness, pulse, t, t_abs):
        seen.update(heat_flux=heat_flux, heat_flux_peak=heat_flux_peak, t=t, t_abs=t_abs, pulse=pulse)
        return coolant_temp + 1e-4 * heat_flux + 0 * x

    T = make_temperature_function(scenario, plasma_data_handling, bin, 343.0, {"w": model})
    t = 2 * 5000.0 + 700.0  # third FP pulse, steady state
    value = T(np.array([[0.0]]), t)
    pulse = scenario.pulses[0]
    heat = plasma_data_handling.get_heat(pulse, bin, 700.0)
    assert value[0] == pytest.approx(343.0 + 1e-4 * heat)
    assert seen["pulse"] is pulse
    assert seen["t_abs"] == t and seen["t"] == pytest.approx(700.0)
    assert seen["heat_flux_peak"] == pytest.approx(plasma_data_handling.get_heat(pulse, bin, 700.0))


def test_numpy_only_custom_model_gets_a_clear_error(plasma_data_handling):
    scenario, bin = _scenario(), FakeBin()

    def model(x, heat_flux, coolant_temp):
        return np.full_like(x, coolant_temp) + np.sqrt(heat_flux)

    T = make_temperature_function(scenario, plasma_data_handling, bin, 343.0, {"W": model})
    mesh = _unit_mesh()
    with pytest.raises(TypeError, match="ufl functions"):
        T(ufl.SpatialCoordinate(mesh), _time_constant(mesh))


def test_unsupported_material_raises(plasma_data_handling):
    bin = FakeBin()
    bin.material = type("M", (), {"name": "Be"})()
    with pytest.raises(ValueError, match="temperature_models.py"):
        make_temperature_function(_scenario(), plasma_data_handling, bin, 343.0)


def test_implantation_range_weights_ion_and_atom_fluxes(plasma_data_handling):
    scenario, bin = _scenario(), FakeBin()
    R = make_implantation_range_function(scenario, plasma_data_handling, bin, "D", 3e-9, 1e-9)
    ion = 2e20 * 0.8 * 0.9
    atom = 5e19 * 0.5 * 0.9
    assert float(R(100.0)) == pytest.approx((ion * 3e-9 + atom * 1e-9) / (ion + atom))
    # the bake has no flux: ion range
    t_bake = 5 * 5000.0 + 3 * 2050.0 + 2 * 2000.0 + 10.0
    assert float(R(t_bake)) == pytest.approx(3e-9)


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


def test_ufl_flux_and_temperature_equal_numpy(plasma_data_handling):
    scenario, bin = _scenario(), FakeBin()
    flux = make_particle_flux_function(scenario, plasma_data_handling, bin, ion=True, isotope="D")
    T = make_temperature_function(scenario, plasma_data_handling, bin, coolant_temp=343.0)
    times = _sample_times(scenario, n=300)

    _, flux_ufl = _evaluate_ufl(lambda x, t: flux(t), times)
    assert np.allclose(flux_ufl[:, 0], [float(flux(t)) for t in times], rtol=1e-12, atol=1e-6)

    coords, T_ufl = _evaluate_ufl(lambda x, t: T((x[0] * bin.thickness,), t), times)
    for k, t in enumerate(times):
        assert np.allclose(T_ufl[k], T(np.array([coords * bin.thickness]), t), rtol=1e-12)


def test_ufl_phase_of_many_pulses_is_exact():
    """The binary decomposition gives t mod period for any number of pulses."""
    from hisp.time_functions import Row, _phase, _UFLOps

    row = Row(pulse=None, start=0.0, period=5000.0, nb_pulses=1000)
    times = [0.0, 1.0, 4999.0, 5000.0, 5001.0, 123456.0, 999 * 5000.0 + 17.0, 4_999_999.0]
    _, values = _evaluate_ufl(lambda x, t: _phase(t, row, _UFLOps), times)
    assert np.allclose(values[:, 0], np.mod(times, 5000.0), rtol=0, atol=1e-9)


# --------------------------------------------------------------------------- surface concentration


def _previous_surface_concentration(phi, phi_tot, T, D0, E_eV, R_p, Kr0=None, E_Kr=None):
    """The previous hisp implementation (make_surface_concentration_time_function)."""
    kB_J, eV_to_J = 1.380649e-23, 1.602176634e-19
    if phi == 0:
        return 0.0
    D = D0 * np.exp(-float(E_eV) * eV_to_J / (kB_J * T))
    value = phi * R_p / D
    if Kr0 is not None and phi_tot > 0:
        K_r = Kr0 * np.exp(-(float(E_Kr) * eV_to_J if E_Kr is not None else 0.0) / (kB_J * T))
        value += phi / np.sqrt(K_r * phi_tot)
    return value


@pytest.mark.parametrize("Kr0, E_Kr", [(None, None), (7.94e-17, -2.0), (3e-25, 0.0)])
@pytest.mark.parametrize("phi, phi_tot", [(0.0, 0.0), (1e20, 2e20), (5e19, 5e19)])
@pytest.mark.parametrize("T", [343.0, 800.0])
def test_surface_concentration_matches_previous(Kr0, E_Kr, phi, phi_tot, T):
    value = surface_concentration(phi, phi_tot, T, 4.1e-7, 0.39, 3e-9, K_r0=Kr0, E_Kr=E_Kr)
    expected = _previous_surface_concentration(phi, phi_tot, T, 4.1e-7, 0.39, 3e-9, Kr0, E_Kr)
    assert float(value) == pytest.approx(expected, rel=1e-14)


def test_surface_concentration_without_flux_is_zero_in_ufl():
    _, values = _evaluate_ufl(
        lambda x, t: surface_concentration(0.0 * t, 0.0 * t, 500.0 + 0.0 * t, 4.1e-7, 0.39, 3e-9, 7.94e-17, -2.0),
        [1.0],
    )
    assert np.all(values == 0.0)
