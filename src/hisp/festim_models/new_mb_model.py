"""FESTIM model of one bin, built from its PFC-TT Bin, Material and Scenario.

The model is a plain ``festim.HydrogenTransportProblem``. Temperature, particle sources
and the analytical surface concentration are UFL expressions of time built once from the
scenario (see :mod:`hisp.time_functions` and :mod:`hisp.temperature`); FESTIM only
updates the time constant during the run.
"""

import math
from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Callable, Dict, List, Optional, Tuple

import dolfinx
import festim as F
import numpy as np
import ufl
from dolfinx import fem

from hisp.temperature import (  # noqa: F401  (re-exported for PFC-TT and older scripts)
    calculate_temperature_B,
    calculate_temperature_SS,
    calculate_temperature_W,
    make_temperature_function,
    surface_temperature,
    tungsten_slab_temperature,
)
from hisp.time_functions import (
    make_implantation_range_function,
    surface_concentration,
)
from hisp.time_functions import make_particle_flux_function as _flux_function

# Default implantation parameters (used when the bin has none)
implantation_range = 3e-9  # m
width = 1e-9  # m (sigma of the implantation distribution)

# Hydrogen isotopes, in species order. H is only added to a model when hydrogen
# fluxes are given (see make_dynamic_mb_model), so D-T runs keep their cost.
ISOTOPES = ("H", "D", "T")
# Atomic masses (u), used to scale the diffusivity from one isotope to another
ISOTOPE_MASSES = {"H": 1.00782503, "D": 2.01410178, "T": 3.01604928}

# --------------------------------------------------------------------------- diffusivity


@dataclass
class IsotopeDiffusion:
    """Diffusion and trapping parameters of one hydrogen isotope in a material."""

    D0: float  # m^2/s
    E_D: float  # eV
    # Trapping follows the diffusivity (k_0 = D0 / (lambda^2 * s * n), with lambda, s and n
    # independent of the isotope): k_0 is multiplied by k_0_factor = D0 / D0_ref and E_k is
    # shifted by E_k_shift = E_D - E_D_ref, relative to the table values of the reference isotope.
    k_0_factor: float
    E_k_shift: float
    source: str  # where D0 and E_D come from


def get_isotope_diffusion(material, isotopes=ISOTOPES) -> Dict[str, IsotopeDiffusion]:
    """Diffusion parameters of each isotope in ``isotopes``.

    - ``material.D_dataset_values`` (an htm dataset): isotopes in the dataset use
      its values. ``material.D0_isotope`` names the isotope the trap k_0 / E_k refer to.
    - otherwise ``material.D0`` / ``material.E_D`` belong to ``material.D0_isotope``.
    - isotopes without a value are scaled from the closest-mass isotope that has
      one, D0_i = D0 * sqrt(m_src / m_i) with the same E_D.
    - neither set: every isotope uses ``material.D0`` and ``material.E_D``.
    """
    ref = getattr(material, "D0_isotope", None)
    if ref is not None:
        ref = str(ref).strip().upper()
        if ref not in ISOTOPE_MASSES:
            raise ValueError(f"D0_isotope must be one of {tuple(ISOTOPE_MASSES)}, got {ref!r}")
    dataset = getattr(material, "D_dataset_values", None)

    if dataset:
        if ref is None or ref not in dataset:
            raise ValueError(
                f"D0_isotope ({ref!r}) must be one of the isotopes in {material.D_dataset}: {tuple(dataset)}"
            )
        known = {iso: (vals["D0"], vals["E_D"], f"dataset {material.D_dataset}") for iso, vals in dataset.items()}
    elif ref is None:
        return {
            iso: IsotopeDiffusion(material.D0, material.E_D, 1.0, 0.0, "materials table (same for all isotopes)")
            for iso in isotopes
        }
    else:
        known = {ref: (material.D0, material.E_D, "materials table")}

    table = {}
    for iso in ISOTOPES:
        if iso in known:
            table[iso] = known[iso]
        else:
            src = min(known, key=lambda s: abs(math.log(ISOTOPE_MASSES[s] / ISOTOPE_MASSES[iso])))
            D0_src, E_D_src, _ = known[src]
            table[iso] = (
                D0_src * math.sqrt(ISOTOPE_MASSES[src] / ISOTOPE_MASSES[iso]),
                E_D_src,
                f"scaled from {src} with sqrt(m_{src}/m_{iso})",
            )

    D0_ref, E_D_ref, _ = table[ref]
    return {
        iso: IsotopeDiffusion(
            D0=table[iso][0],
            E_D=table[iso][1],
            k_0_factor=table[iso][0] / D0_ref,
            E_k_shift=table[iso][1] - E_D_ref,
            source=table[iso][2],
        )
        for iso in isotopes
    }


# --------------------------------------------------------------------------- mesh, sources


def graded_vertices(L, h0, r):
    """Vertices from 0 to L, the first cell of size h0 and each next one r times larger."""
    xs = [0.0]
    h = h0
    while xs[-1] + h < L:
        xs.append(xs[-1] + h)
        h *= r
    if xs[-1] < L:
        xs.append(L)
    return np.array(xs)


def gaussian_implantation_ufl(Rp, sigma, axis=0, thickness=None):
    """Gaussian implantation profile (m^-1) centred on ``Rp`` with width ``sigma``.

    With ``thickness``, the profile is renormalised over [0, thickness] so that the whole
    incident flux enters the domain.

    Returns:
        callable x -> UFL expression
    """
    if thickness is None:
        norm = 1.0 / (np.sqrt(2.0 * np.pi) * sigma)
    else:
        a = (0.0 - Rp) / (sigma * math.sqrt(2.0))
        b = (thickness - Rp) / (sigma * math.sqrt(2.0))
        in_domain = max(0.5 * (math.erf(b) - math.erf(a)), 1e-12)
        norm = (1.0 / np.sqrt(2.0 * np.pi) / sigma) / in_domain

    def value(x):
        z = (x[axis] - Rp) / sigma
        return norm * ufl.exp(-0.5 * z * z)

    return value


def _on_mesh(value, zero, x):
    """``value`` as a UFL expression defined on the mesh, which FESTIM can interpolate.

    Time functions of constant inputs give numbers or UFL expressions without a mesh;
    adding ``zero``, a ``fem.Constant`` on the mesh, attaches it (``0 * x`` would be
    simplified away by UFL). Evaluated with numbers (``x`` not UFL), ``value`` is
    returned unchanged.
    """
    if not isinstance(x, ufl.core.expr.Expr):
        return value
    if isinstance(value, ufl.core.expr.Expr) and ufl.domain.extract_unique_domain(value) is not None:
        return value
    return value + zero


# --------------------------------------------------------------------------- species


def create_species_and_traps(
    material,
    volume_subdomain: F.VolumeSubdomain1D,
    isotopes: Tuple[str, ...] = ("D", "T"),
) -> Tuple[List[F.Species], List[F.ArrheniusReaction]]:
    """Mobile and trapped species of each isotope and the trapping reactions.

    Every trap has one trapped species per isotope, sharing one empty-trap species.
    """
    mobile = {iso: F.Species(iso) for iso in isotopes}
    species_list = list(mobile.values())
    diffusion = get_isotope_diffusion(material, isotopes)

    print(f"\n=== Material {material.name!r} ===")
    for iso, d in diffusion.items():
        scaling = (
            f"  (trapping k_0 x {d.k_0_factor:.4g}, E_k {d.E_k_shift:+.4g} eV)"
            if d.k_0_factor != 1.0 or d.E_k_shift != 0.0
            else ""
        )
        print(f"  Diffusion {iso}: D0={d.D0:.4e} m2/s, E_D={d.E_D:.4f} eV [{d.source}]{scaling}")
    if getattr(material, "K_R", None) is not None:
        print(f"  Recombination: K_R={material.K_R:.4e}, E_R={getattr(material, 'E_R', None)}")
    print(f"  Mat_density={material.Mat_density:.4e} atoms/m3, N_traps={material.N_traps}")

    reactions_list = []
    for i in range(1, material.N_traps + 1):
        trap = material.traps[i - 1]
        trap_density = trap.Trap_density * material.Mat_density  # atomic fraction -> m^-3
        print(
            f"  Trap {i}: n={trap_density:.4e} m^-3 ({trap.Trap_density} at.fr.), "
            f"k_0={trap.k_0}, E_k={trap.E_k}, p_0={trap.p_0}, E_p={trap.E_p}"
        )
        trapped = {iso: F.Species(f"trap{i}_{iso}", mobile=False) for iso in isotopes}
        species_list.extend(trapped.values())
        empty_trap = F.ImplicitSpecies(n=trap_density, others=list(trapped.values()), name=f"empty_trap{i}")
        # one trapping reaction per isotope; k_0 and E_k follow the isotope's diffusivity
        for iso in isotopes:
            reactions_list.append(
                F.ArrheniusReaction(
                    k_0=trap.k_0 * diffusion[iso].k_0_factor,
                    E_k=trap.E_k + diffusion[iso].E_k_shift,
                    p_0=trap.p_0,
                    E_p=trap.E_p,
                    volume=volume_subdomain,
                    reactant=[mobile[iso], empty_trap],
                    product=trapped[iso],
                )
            )
    return species_list, reactions_list


# --------------------------------------------------------------------------- model


def make_dynamic_mb_model(
    bin,
    temperature: Callable,
    deuterium_ion_flux: Callable,
    tritium_ion_flux: Callable,
    deuterium_atom_flux: Callable,
    tritium_atom_flux: Callable,
    final_time: float,
    folder: str,
    mesh=None,
    exports: bool = True,
    profile_export: bool = True,
    milestones: list = None,
    hydrogen_ion_flux: Callable = None,
    hydrogen_atom_flux: Callable = None,
    implantation_ranges: Dict[str, Callable] = None,
) -> Tuple[F.HydrogenTransportProblem, Dict[str, object]]:
    """FESTIM model of a bin.

    Args:
        bin: PFC-TT Bin (material, thickness, bin_configuration, implantation_params)
        temperature: T(x, t) in K, returning a UFL expression for UFL x and t
        deuterium_ion_flux, tritium_ion_flux, deuterium_atom_flux, tritium_atom_flux:
            incident fluxes (m^-2 s^-1), functions of t returning UFL expressions for a
            UFL t (or constants)
        final_time: final time (s)
        folder: folder of the checkpoint export
        mesh: vertices of the 1D mesh (default: graded mesh from 0.1 nm, ratio 1.05)
        exports: write a checkpoint of all species at the final time
        profile_export: record 1D profiles of all species at ``milestones``
            (every time step if None)
        milestones: profile export times
        hydrogen_ion_flux, hydrogen_atom_flux: protium fluxes; with them the model also
            has the H species (mobile H and trapped trap{i}_H)
        implantation_ranges: {isotope: R_p(t)} for the analytical surface concentration
            (default: the ion implantation range)

    Returns:
        (model, quantities): quantities maps names (D, trap1_T, D_inlet_flux,
        T_profile, ...) to the FESTIM exports
    """
    if (hydrogen_ion_flux is None) != (hydrogen_atom_flux is None):
        raise ValueError("hydrogen_ion_flux and hydrogen_atom_flux must be given together")
    isotopes = ISOTOPES if hydrogen_ion_flux is not None else ("D", "T")

    my_model = F.HydrogenTransportProblem(element_immobile="DG")

    # --- implantation parameters (incident fluxes are reduced by the reflection) ---
    params = getattr(bin, "implantation_params", None) or {}
    ion = params.get("ion", {})
    atom = params.get("atom", {})
    ion_range = ion.get("implantation_range", implantation_range)
    ion_width = ion.get("width", width)
    atom_range = atom.get("implantation_range", implantation_range)
    atom_width = atom.get("width", width)
    ion_reflection = ion.get("reflection_coefficient", 0.0)
    atom_reflection = atom.get("reflection_coefficient", 0.0)
    print(f"\n=== Implantation (bin {bin.bin_number}) ===")
    print(f"  Ion range: {ion_range*1e9:.3f} nm, width: {ion_width*1e9:.3f} nm, reflection: {ion_reflection:.4f}")
    print(f"  Atom range: {atom_range*1e9:.3f} nm, width: {atom_width*1e9:.3f} nm, reflection: {atom_reflection:.4f}")

    ion_fluxes = {"D": deuterium_ion_flux, "T": tritium_ion_flux, "H": hydrogen_ion_flux}
    atom_fluxes = {"D": deuterium_atom_flux, "T": tritium_atom_flux, "H": hydrogen_atom_flux}

    def net_ion_flux(iso):
        return lambda t: ion_fluxes[iso](t) * (1.0 - ion_reflection)

    def net_atom_flux(iso):
        return lambda t: atom_fluxes[iso](t) * (1.0 - atom_reflection)

    def net_flux(iso):
        return lambda t: net_ion_flux(iso)(t) + net_atom_flux(iso)(t)

    # --- mesh and material ---
    L = bin.thickness
    vertices = mesh if mesh is not None else graded_vertices(L=L, h0=1e-10, r=1.05)
    print(f"Mesh: {len(vertices)} vertices ({'provided' if mesh is not None else 'graded'})")
    my_model.mesh = F.Mesh1D(vertices)
    zero = fem.Constant(my_model.mesh.mesh, dolfinx.default_scalar_type(0.0))

    material = bin.material
    diffusion = get_isotope_diffusion(material, isotopes)
    if getattr(material, "D0_isotope", None) is None and not getattr(material, "D_dataset_values", None):
        D_0, E_D = material.D0, material.E_D  # a single diffusivity for all isotopes
    else:
        D_0 = {iso: diffusion[iso].D0 for iso in isotopes}
        E_D = {iso: diffusion[iso].E_D for iso in isotopes}
    festim_material = F.Material(D_0=D_0, E_D=E_D, name=material.name)

    volume_subdomain = F.VolumeSubdomain1D(id=1, borders=[0, L], material=festim_material)
    inlet = F.SurfaceSubdomain1D(id=1, x=0)
    outlet = F.SurfaceSubdomain1D(id=2, x=L)
    my_model.subdomains = [volume_subdomain, inlet, outlet]

    species_list, reactions_list = create_species_and_traps(material, volume_subdomain, isotopes)
    my_model.species = species_list
    my_model.reactions = reactions_list
    mobile = {iso: next(s for s in species_list if s.name == iso) for iso in isotopes}

    my_model.temperature = lambda x, t: _on_mesh(temperature(x, t), zero, x)

    # --- boundary conditions and sources ---
    bc_plasma_facing = bin.bin_configuration.bc_plasma_facing_surface
    bc_rear = bin.bin_configuration.bc_rear_surface

    def implantation_sources():
        distribution_ion = gaussian_implantation_ufl(ion_range, ion_width, thickness=L)
        distribution_atom = gaussian_implantation_ufl(atom_range, atom_width, thickness=L)

        def source(flux, distribution, species):
            return F.ParticleSource(
                value=lambda x, t: flux(t) * distribution(x), volume=volume_subdomain, species=species
            )

        sources = []
        for iso in isotopes:
            sources.append(source(net_ion_flux(iso), distribution_ion, mobile[iso]))
            sources.append(source(net_atom_flux(iso), distribution_atom, mobile[iso]))
        return sources

    def surface_reactions(subdomain):
        """Recombination of every pair of isotopes (HH, HD, ..., TT) on ``subdomain``.

        The molecule flux is K_R c^2, with c the sum of the mobile isotopes. FESTIM's
        SurfaceReactionBC([A, A]) removes 2 k_r c_A^2 atoms of A, and [A, B] removes
        k_r c_A c_B atoms of A and of B, so mixed pairs get k_r = 2 K_R: isotope i then
        leaves at 2 K_R c_i c, and a mixture recombines like a single isotope at the same
        total concentration. (No dissociation: gas_pressure = 0.)
        """
        k_r0 = getattr(material, "K_R", 7.94e-17)
        E_kr = getattr(material, "E_R", -2.0)
        return [
            F.SurfaceReactionBC(
                reactant=[mobile[a], mobile[b]],
                gas_pressure=0,
                k_r0=k_r0 if a == b else 2.0 * k_r0,
                E_kr=E_kr,
                k_d0=getattr(material, "k_d0", 0.0),
                E_kd=getattr(material, "E_kd", 0.0),
                subdomain=subdomain,
            )
            for a, b in combinations_with_replacement(isotopes, 2)
        ]

    boundary_conditions = []
    if bc_plasma_facing == "Robin - Surf. Rec. + Implantation":
        my_model.sources = implantation_sources()
        boundary_conditions += surface_reactions(inlet)
    elif bc_plasma_facing == "Dirichlet - 0 concentration + Implantation":
        my_model.sources = implantation_sources()
        boundary_conditions += [
            F.FixedConcentrationBC(subdomain=inlet, value=0.0, species=mobile[iso]) for iso in isotopes
        ]
    elif bc_plasma_facing == "Dirichlet - Analyttical implantation approximation":
        T_surface = surface_temperature(temperature)
        ranges = implantation_ranges or {}
        K_r0 = getattr(material, "K_R")
        E_Kr = getattr(material, "E_R", 0.0)

        def flux_total(t):
            return sum(net_flux(iso)(t) for iso in isotopes)

        def c_surface(iso):
            R_p = ranges.get(iso, lambda t: ion_range)
            # x is unused, but makes FESTIM interpolate the value as a UFL expression of t
            return lambda x, t: _on_mesh(
                surface_concentration(
                    flux=net_flux(iso)(t),
                    flux_total=flux_total(t),
                    T_surface=T_surface(t),
                    D_0=diffusion[iso].D0,
                    E_D=diffusion[iso].E_D,
                    implantation_range=R_p(t),
                    K_r0=K_r0,
                    E_Kr=E_Kr,
                ),
                zero,
                x,
            )

        boundary_conditions += [
            F.FixedConcentrationBC(subdomain=inlet, value=c_surface(iso), species=mobile[iso]) for iso in isotopes
        ]
    else:
        raise ValueError(f"Unsupported plasma-facing BC: {bc_plasma_facing!r}")

    if bc_rear == "Dirichlet - 0 concentration":
        boundary_conditions += [
            F.FixedConcentrationBC(subdomain=outlet, value=0.0, species=mobile[iso]) for iso in isotopes
        ]
    elif bc_rear == "Neumann - no flux":
        pass  # the natural boundary condition
    elif bc_rear == "Robin - Surf. Rec.":
        boundary_conditions += surface_reactions(outlet)
    else:
        raise ValueError(f"Unsupported rear BC: {bc_rear!r}")
    my_model.boundary_conditions = boundary_conditions
    print(
        f"BCs: plasma-facing={bc_plasma_facing!r}, rear={bc_rear!r}: "
        f"{len(boundary_conditions)} BCs, {len(my_model.sources)} volumetric sources"
    )

    # --- exports ---
    quantities = {}
    my_model.exports = []
    if exports:
        my_model.exports.append(
            F.SpeciesExport(
                filename=f"{folder}/checkpoint_sim_{bin.sim_id}_flux_{bin.flux_id}.bp",
                field=my_model.species,
                subdomain=volume_subdomain,
                format="checkpoint",
                times=[final_time],
            )
        )
    for species in my_model.species:
        quantities[species.name] = F.TotalVolume(field=species, volume=volume_subdomain)
        if profile_export:
            # FESTIM consumes the times it exports at, so each export gets its own list
            times = sorted(milestones) if milestones is not None else None
            quantities[f"{species.name}_profile"] = F.Profile1DExport(
                field=species, subdomain=volume_subdomain, times=times
            )
        if species.mobile:
            quantities[f"{species.name}_inlet_flux"] = F.SurfaceFlux(field=species, surface=inlet)
            quantities[f"{species.name}_outlet_flux"] = F.SurfaceFlux(field=species, surface=outlet)
    my_model.exports += list(quantities.values())

    # --- settings ---
    bin_config = bin.bin_configuration
    my_model.settings = F.Settings(
        atol=bin_config.atol,
        rtol=bin_config.rtol,
        max_iterations=1000,
        final_time=final_time,
    )
    # smaller initial step for boron (thinner layers, stiffer problem)
    my_model.settings.stepsize = F.Stepsize(initial_value=1e-4 if material.name == "B" else 1e-3)

    return my_model, quantities


def make_particle_flux_function(scenario, plasma_data_handling, bin, ion: bool, tritium: bool, hydrogen: bool = False):
    """Incident particle flux (m^-2 s^-1) of one isotope on ``bin``, a function of t.

    Args:
        ion: ion flux if True, atom flux otherwise
        tritium: T flux (if not ``hydrogen``)
        hydrogen: H flux. With neither, the D flux.

    The function accepts a number (returns a number) or a UFL expression.
    """
    isotope = "H" if hydrogen else ("T" if tritium else "D")
    flux = _flux_function(scenario, plasma_data_handling, bin, ion=ion, isotope=isotope)

    def particle_flux(t):
        value = flux(t)
        return float(value) if isinstance(t, (int, float)) else value

    return particle_flux


def make_model_with_scenario(
    bin,
    scenario,
    plasma_data_handling,
    coolant_temp: float,
    mesh=None,
    exports: bool = False,
    profile_export: bool = False,
    milestones: list = None,
    folder: str = None,
    temperature_model_overrides: Optional[Dict[str, Callable]] = None,
) -> Tuple[F.HydrogenTransportProblem, Dict[str, object]]:
    """FESTIM model of ``bin`` with temperature and fluxes from ``scenario``.

    Args:
        bin: PFC-TT Bin
        scenario: PFC-TT Scenario
        plasma_data_handling: PFC-TT PlasmaDataHandling
        coolant_temp: coolant temperature (K)
        mesh: vertices of the 1D mesh (default: graded mesh)
        exports: write a checkpoint of all species at the final time
        profile_export: record 1D profiles at ``milestones``
        milestones: profile export times
        folder: folder of the checkpoint (default: results_bin_<bin number>)
        temperature_model_overrides: optional {material name: custom temperature model}

    Returns:
        (model, quantities), see :func:`make_dynamic_mb_model`
    """
    temperature = make_temperature_function(
        scenario=scenario,
        plasma_data_handling=plasma_data_handling,
        bin=bin,
        coolant_temp=coolant_temp,
        temperature_model_overrides=temperature_model_overrides,
    )

    # protium is only modelled if some pulse contains it
    include_hydrogen = any(getattr(p, "hydrogen_fraction", 0.0) > 0 for p in scenario.pulses)
    isotopes = ISOTOPES if include_hydrogen else ("D", "T")

    def flux(isotope, ion):
        return _flux_function(scenario, plasma_data_handling, bin, ion=ion, isotope=isotope)

    fluxes = {
        "deuterium_ion_flux": flux("D", True),
        "deuterium_atom_flux": flux("D", False),
        "tritium_ion_flux": flux("T", True),
        "tritium_atom_flux": flux("T", False),
    }
    if include_hydrogen:
        fluxes["hydrogen_ion_flux"] = flux("H", True)
        fluxes["hydrogen_atom_flux"] = flux("H", False)

    implantation_ranges = None
    if bin.bin_configuration.bc_plasma_facing_surface == "Dirichlet - Analyttical implantation approximation":
        params = getattr(bin, "implantation_params", None) or {}
        ion_range = params.get("ion", {}).get("implantation_range", implantation_range)
        atom_range = params.get("atom", {}).get("implantation_range", implantation_range)
        implantation_ranges = {
            iso: make_implantation_range_function(scenario, plasma_data_handling, bin, iso, ion_range, atom_range)
            for iso in isotopes
        }

    return make_dynamic_mb_model(
        bin=bin,
        temperature=temperature,
        final_time=scenario.get_maximum_time(),
        folder=folder if folder is not None else f"results_bin_{bin.bin_number}",
        mesh=mesh,
        exports=exports,
        profile_export=profile_export,
        milestones=milestones,
        implantation_ranges=implantation_ranges,
        **fluxes,
    )
