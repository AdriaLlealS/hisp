"""Temperature of a bin: material temperature laws and the scenario temperature T(x, t).

``make_temperature_function`` returns T(x, t) for the whole scenario. As the functions
of :mod:`hisp.time_functions`, it gives a UFL expression when called with UFL arguments
(what FESTIM does) and numbers when called with numbers.

Custom temperature models (``temperature_models.py`` in a PFC-TT input folder) are
called once per scenario row with UFL arguments, so they must only use arithmetic and
``ufl`` functions (``ufl.exp``, ``ufl.conditional``...), not numpy functions.
"""

import inspect

import numpy as np
import scipy.stats

from hisp.time_functions import (
    _NumpyOps,
    _amplitude,
    ops_for,
    piecewise_in_rows,
    pulse_shape,
    scenario_rows,
)

# --------------------------------------------------------------------------- material laws

# rear temperature of the W layer as a function of the heat flux
# data from E.A. Hodille et al 2021 Nucl. Fusion 61 126003 10.1088/1741-4326/ac2abc (Table I)
heat_fluxes_hodille = [10e6, 5e6, 1e6]  # W/m2
T_rears_hodille = [552, 436, 347]  # K
slope_T_rear, _intercept, *_ = scipy.stats.linregress(heat_fluxes_hodille, T_rears_hodille)


def tungsten_slab_temperature(q_front, D_W, D_Cu, T_cool):
    """Front and back temperatures of a W slab cooled through a Cu slab (T. Wauters).

    Args:
        q_front: heat flux on the front surface (W/m2)
        D_W: W thickness (m)
        D_Cu: Cu thickness (m)
        T_cool: cooling water temperature (K)

    Returns:
        (T_w_surf, T_w_interface): W front surface and W/Cu interface temperatures (K)
    """
    k_W = 170  # W/m/K, tungsten thermal conductivity
    k_Cu = 400  # W/m/K, copper thermal conductivity
    h_Cu_water = 10_000  # W/m2/K, copper to water heat transfer coefficient

    delta_T_W = (q_front * D_W) / k_W
    delta_T_Cu = (q_front * D_Cu) / k_Cu
    delta_T_interface = q_front / h_Cu_water

    T_w_interface = T_cool + delta_T_interface + delta_T_Cu
    T_w_surf = T_w_interface + delta_T_W
    return T_w_surf, T_w_interface


def calculate_temperature_W(x, heat_flux, coolant_temp, thickness, copper_thickness):
    """Temperature in the W layer, linear between the surface and the rear (K).

    With a Cu layer, surface and rear come from :func:`tungsten_slab_temperature`;
    otherwise from Delaporte-Mathurin et al. Sci Rep 10, 17798 (2020)
    (10.1038/s41598-020-74844-w) and Hodille et al. 2021 (rear).

    Args:
        x: depth (m)
        heat_flux: heat flux (W/m2)
        coolant_temp: coolant temperature (K)
        thickness: W thickness (m)
        copper_thickness: Cu thickness (m) or None
    """
    if copper_thickness is not None and copper_thickness > 0:
        T_surface, T_rear = tungsten_slab_temperature(
            q_front=heat_flux, D_W=thickness, D_Cu=copper_thickness, T_cool=coolant_temp
        )
    else:
        T_surface = 1.1e-4 * heat_flux + coolant_temp
        T_rear = slope_T_rear * heat_flux + coolant_temp
    return (T_rear - T_surface) / thickness * x + T_surface


def calculate_temperature_SS(x, heat_flux, coolant_temp, thickness):
    """Temperature in the SS layer, linear between the surface and the rear (K).

    At 0.35 MW/m2 the plasma-facing surface is at 250 C and the rear at 175 C
    (70 C coolant); both scale linearly with the heat flux.
    """
    T_plasma_surface = heat_flux / 3.5e5 * (250 - 70) + coolant_temp
    T_rear = heat_flux / 3.5e5 * (175 - 70) + coolant_temp
    return (T_rear - T_plasma_surface) / thickness * x + T_plasma_surface


def calculate_temperature_B(heat_flux, coolant_temp):
    """Homogeneous temperature of the boron layer (K): T_B = R_c * q + T_surface_W.

    References:
    - Delaporte-Mathurin et al. Sci Rep 10, 17798 (2020) 10.1038/s41598-020-74844-w
    - Jae-Sun Park et al 2023 Nucl. Fusion 63 076027 10.1088/1741-4326/acd9d9
    """
    T_surf_tungsten = 1.1e-4 * heat_flux + coolant_temp
    R_c_jet = 5e-4  # m2 K/W, from JET-ILW (JPN#98297)
    return R_c_jet * heat_flux + T_surf_tungsten


# --------------------------------------------------------------------------- scenario T(x, t)


def _call_custom_model(model, **available):
    """Call ``model`` with the keyword arguments it accepts."""
    parameters = inspect.signature(model).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return model(**available)
    return model(**{k: v for k, v in available.items() if k in parameters})


def _material_name(bin):
    return bin.material.name if hasattr(bin.material, "name") else bin.material


def make_temperature_function(scenario, plasma_data_handling, bin, coolant_temp, temperature_model_overrides=None):
    """Temperature T(x, t) of ``bin`` over the whole scenario (K).

    - BAKE and Bake+GDC rows: uniform temperature ramping between ``coolant_temp`` and
      ``scenario.baking_temp`` (ramp_up, steady_state, ramp_down of the pulse)
    - other rows: the temperature law of the material (or the custom model) for the
      heat flux of the pulse

    Args:
        scenario: PFC-TT Scenario
        plasma_data_handling: PFC-TT PlasmaDataHandling
        bin: PFC-TT Bin
        coolant_temp: coolant temperature (K)
        temperature_model_overrides: optional {material name: callable}. The callable
            may take any of: x, heat_flux, heat_flux_peak, coolant_temp, thickness,
            copper_thickness, bin, pulse, t (time since the start of the pulse),
            t_abs, scenario, plasma_data_handling.

    Returns:
        T(x, t): x is a position vector (only x[0], the depth, is used). Returns a UFL
        expression for UFL arguments, a numpy array of the shape of x[0] otherwise.
    """
    custom_models = {
        str(name).upper(): fn for name, fn in (temperature_model_overrides or {}).items() if callable(fn)
    }
    material = _material_name(bin)
    custom = custom_models.get(str(material).upper())
    if custom is None and material not in ("W", "SS", "B"):
        raise ValueError(
            f"Unsupported material {material!r}: no built-in temperature law, "
            "give one in temperature_models.py"
        )
    copper_thickness = getattr(bin, "copper_thickness", getattr(bin, "cu_thickness", None))

    rows = scenario_rows(scenario)
    row_data = {}
    for row in rows:
        pulse = row.pulse
        if pulse.pulse_type in ("BAKE", "Bake+GDC"):
            if scenario.baking_temp is None:
                raise ValueError(
                    f"{pulse.pulse_type} pulse in the scenario but scenario.baking_temp is None. "
                    "Set baking_temp in the Scenario constructor."
                )
            row_data[id(row)] = ("bake", pulse_shape(pulse, "bake"))
            continue
        shape = pulse_shape(pulse, "heat")
        amplitude = _amplitude(lambda p, t_rel: plasma_data_handling.get_heat(p, bin, t_rel), pulse, shape)
        # as before: the heat flux in the middle of the steady state
        heat_flux_peak = float(plasma_data_handling.get_heat(pulse, bin, pulse.ramp_up + pulse.steady_state / 2))
        row_data[id(row)] = ("heat", shape, amplitude, heat_flux_peak)

    def T(x, t):
        depth = x[0]
        ops = ops_for(depth, t)

        def row_value(row, t_rel, t_abs):
            data = row_data[id(row)]
            if data[0] == "bake":
                f = data[1](t_rel, ops)
                return scenario.baking_temp * f + coolant_temp * (1 - f)
            _, shape, amplitude, heat_flux_peak = data
            heat_flux = amplitude * shape(t_rel, ops)
            if custom is not None:
                try:
                    return _call_custom_model(
                        custom,
                        x=depth,
                        heat_flux=heat_flux,
                        heat_flux_peak=heat_flux_peak,
                        coolant_temp=coolant_temp,
                        thickness=bin.thickness,
                        copper_thickness=copper_thickness,
                        bin=bin,
                        pulse=row.pulse,
                        t=t_rel,
                        t_abs=t_abs,
                        scenario=scenario,
                        plasma_data_handling=plasma_data_handling,
                    )
                except Exception as e:
                    if ops is _NumpyOps:
                        raise
                    raise TypeError(
                        f"The custom temperature model for {material!r} failed with UFL "
                        "arguments. Write it with arithmetic and ufl functions "
                        "(ufl.exp, ufl.conditional, ...) instead of numpy ones."
                    ) from e
            if material == "W":
                return calculate_temperature_W(depth, heat_flux, coolant_temp, bin.thickness, copper_thickness)
            if material == "SS":
                return calculate_temperature_SS(depth, heat_flux, coolant_temp, bin.thickness)
            return calculate_temperature_B(heat_flux, coolant_temp)

        value = piecewise_in_rows(t, rows, row_value)
        if ops is _NumpyOps:
            # numpy: one value per position, even where T does not depend on x
            value = np.asarray(value, dtype=float) + np.zeros_like(np.asarray(depth, dtype=float))
        return value

    return T


def surface_temperature(temperature):
    """T(t) at the plasma-facing surface (x = 0) of a T(x, t) function."""
    return lambda t: temperature((0.0,), t)


__all__ = [
    "tungsten_slab_temperature",
    "calculate_temperature_W",
    "calculate_temperature_SS",
    "calculate_temperature_B",
    "make_temperature_function",
    "surface_temperature",
]
