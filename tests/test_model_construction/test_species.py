"""Tests for species and trap creation in make_dynamic_mb_model.

Verifies that mobile species (D, T) and trapped species (trap1_D, trap1_T, ...)
are created with correct names and counts based on the number of traps
in the material definition.
"""
import pytest
import numpy as np
import festim as F
from hisp.festim_models.new_mb_model import (
    make_dynamic_mb_model,
    get_isotope_diffusion,
    ISOTOPES,
    ISOTOPE_MASSES,
)


@pytest.fixture
def simple_model(fake_bin, T_fn, flux_fn):
    """Build a model without running it."""
    model, quantities = make_dynamic_mb_model(
        bin=fake_bin,
        temperature=T_fn,
        deuterium_ion_flux=flux_fn,
        tritium_ion_flux=flux_fn,
        deuterium_atom_flux=flux_fn,
        tritium_atom_flux=flux_fn,
        final_time=100.0,
        folder="/tmp/test_species",
        exports=False,
        profile_export=False,
    )
    return model, quantities


class TestModelSpecies:
    def test_species_count(self, simple_model):
        """Total species = 2 mobile (D,T) + 2×N_traps (trapped D+T per trap)."""
        model, _ = simple_model
        n_traps = 1  # default FakeBin has 1 trap
        assert len(model.species) == 2 + 2 * n_traps

    def test_mobile_species_names(self, simple_model):
        """Mobile species are named 'D' and 'T'."""
        model, _ = simple_model
        mobile_names = [s.name for s in model.species if s.mobile]
        assert "D" in mobile_names
        assert "T" in mobile_names
        assert len(mobile_names) == 2

    def test_trapped_species_naming(self, simple_model):
        """Trapped species follow naming convention 'trap{i}_{isotope}'."""
        model, _ = simple_model
        trapped = [s for s in model.species if not s.mobile]
        names = {s.name for s in trapped}
        assert "trap1_D" in names
        assert "trap1_T" in names

    def test_multiple_traps(self, fake_bin, T_fn, flux_fn, fake_material_2traps):
        """With 2 traps: 2 mobile + 4 trapped = 6 species total."""
        fake_bin.material = fake_material_2traps
        model, _ = make_dynamic_mb_model(
            bin=fake_bin,
            temperature=T_fn,
            deuterium_ion_flux=flux_fn,
            tritium_ion_flux=flux_fn,
            deuterium_atom_flux=flux_fn,
            tritium_atom_flux=flux_fn,
            final_time=100.0,
            folder="/tmp/test_species_2traps",
            exports=False,
            profile_export=False,
        )
        assert len(model.species) == 6
        trapped_names = {s.name for s in model.species if not s.mobile}
        assert "trap1_D" in trapped_names
        assert "trap1_T" in trapped_names
        assert "trap2_D" in trapped_names
        assert "trap2_T" in trapped_names


def _build_with_hydrogen(fake_bin, T_fn, flux_fn, **kwargs):
    return make_dynamic_mb_model(
        bin=fake_bin,
        temperature=T_fn,
        deuterium_ion_flux=flux_fn,
        tritium_ion_flux=flux_fn,
        deuterium_atom_flux=flux_fn,
        tritium_atom_flux=flux_fn,
        hydrogen_ion_flux=flux_fn,
        hydrogen_atom_flux=flux_fn,
        final_time=100.0,
        folder="/tmp/test_species_H",
        exports=False,
        profile_export=False,
        **kwargs,
    )


class TestHydrogenSpecies:
    def test_hydrogen_species_added(self, fake_bin, T_fn, flux_fn):
        """With H fluxes: 3 mobile (H,D,T) + 3×N_traps trapped species."""
        model, quantities = _build_with_hydrogen(fake_bin, T_fn, flux_fn)
        names = {s.name for s in model.species}
        assert {"H", "D", "T", "trap1_H", "trap1_D", "trap1_T"} == names
        assert "H" in quantities and "trap1_H" in quantities
        assert "H_inlet_flux" in quantities

    def test_one_trapping_reaction_per_isotope(self, fake_bin, T_fn, flux_fn):
        model, _ = _build_with_hydrogen(fake_bin, T_fn, flux_fn)
        assert len(model.reactions) == 3  # 1 trap × (H, D, T)

    def test_hydrogen_fluxes_must_come_together(self, fake_bin, T_fn, flux_fn):
        with pytest.raises(ValueError, match="given together"):
            make_dynamic_mb_model(
                bin=fake_bin,
                temperature=T_fn,
                deuterium_ion_flux=flux_fn,
                tritium_ion_flux=flux_fn,
                deuterium_atom_flux=flux_fn,
                tritium_atom_flux=flux_fn,
                hydrogen_ion_flux=flux_fn,
                final_time=100.0,
                folder="/tmp/test_species_H",
            )


class TestIsotopeDiffusivity:
    def test_no_reference_isotope_shares_D0(self, fake_material):
        """Legacy: no D0_isotope and no dataset gives the same D0, E_D and unscaled trapping."""
        diffusion = get_isotope_diffusion(fake_material)
        for iso in ISOTOPES:
            d = diffusion[iso]
            assert (d.D0, d.E_D, d.k_0_factor, d.E_k_shift) == (fake_material.D0, fake_material.E_D, 1.0, 0.0)

    @pytest.mark.parametrize("ref", ["H", "D", "T"])
    def test_scaling_from_reference_isotope(self, fake_material, ref):
        """D0_i = D0 * sqrt(m_ref / m_i): the reference keeps D0, heavier isotopes are slower."""
        fake_material.D0_isotope = ref
        diffusion = get_isotope_diffusion(fake_material)
        assert diffusion[ref].D0 == pytest.approx(fake_material.D0)
        for iso in ISOTOPES:
            expected = fake_material.D0 * np.sqrt(ISOTOPE_MASSES[ref] / ISOTOPE_MASSES[iso])
            assert diffusion[iso].D0 == pytest.approx(expected)
            assert diffusion[iso].E_D == fake_material.E_D
            # trapping follows the diffusivity, and is untouched for the reference isotope
            assert diffusion[iso].k_0_factor == pytest.approx(expected / fake_material.D0)
            assert diffusion[iso].E_k_shift == 0.0
        assert diffusion[ref].k_0_factor == 1.0
        assert diffusion["H"].D0 > diffusion["D"].D0 > diffusion["T"].D0

    def test_invalid_reference_isotope(self, fake_material):
        fake_material.D0_isotope = "He"
        with pytest.raises(ValueError, match="D0_isotope"):
            get_isotope_diffusion(fake_material)

    def test_dataset_values_used_and_missing_isotope_scaled(self, fake_material):
        """Isotopes in the dataset keep their own D0 and E_D; T is scaled from the closest mass (D)."""
        fake_material.D0_isotope = "H"
        fake_material.D_dataset = "htm:tungsten/holzner_2020"
        fake_material.D_dataset_values = {
            "H": {"D0": 2.0e-7, "E_D": 0.28},
            "D": {"D0": 1.6e-7, "E_D": 0.30},
        }
        diffusion = get_isotope_diffusion(fake_material)
        assert (diffusion["H"].D0, diffusion["H"].E_D) == (2.0e-7, 0.28)
        assert (diffusion["D"].D0, diffusion["D"].E_D) == (1.6e-7, 0.30)
        assert diffusion["T"].D0 == pytest.approx(1.6e-7 * np.sqrt(ISOTOPE_MASSES["D"] / ISOTOPE_MASSES["T"]))
        assert diffusion["T"].E_D == 0.30
        assert "scaled from D" in diffusion["T"].source
        assert "dataset" in diffusion["H"].source
        # trapping is relative to the reference isotope (H)
        assert diffusion["H"].k_0_factor == 1.0 and diffusion["H"].E_k_shift == 0.0
        assert diffusion["D"].k_0_factor == pytest.approx(1.6e-7 / 2.0e-7)
        assert diffusion["D"].E_k_shift == pytest.approx(0.02)

    def test_dataset_needs_reference_isotope_in_dataset(self, fake_material):
        fake_material.D_dataset = "htm:tungsten/holzner_2020"
        fake_material.D_dataset_values = {"H": {"D0": 2.0e-7, "E_D": 0.28}}
        with pytest.raises(ValueError, match="D0_isotope"):
            get_isotope_diffusion(fake_material)  # no D0_isotope
        fake_material.D0_isotope = "T"
        with pytest.raises(ValueError, match="D0_isotope"):
            get_isotope_diffusion(fake_material)  # T not in the dataset

    def test_festim_material_gets_per_isotope_D0(self, fake_bin, T_fn, flux_fn):
        fake_bin.material.D0_isotope = "D"
        model, _ = _build_with_hydrogen(fake_bin, T_fn, flux_fn)
        festim_material = model.subdomains[0].material
        D0 = fake_bin.material.D0
        assert festim_material.D_0["D"] == pytest.approx(D0)
        assert festim_material.D_0["H"] == pytest.approx(D0 * np.sqrt(ISOTOPE_MASSES["D"] / ISOTOPE_MASSES["H"]))
        assert festim_material.D_0["T"] == pytest.approx(D0 * np.sqrt(ISOTOPE_MASSES["D"] / ISOTOPE_MASSES["T"]))
        assert festim_material.E_D == {iso: fake_bin.material.E_D for iso in ISOTOPES}

    def test_trapping_reactions_follow_isotope_diffusivity(self, fake_bin, T_fn, flux_fn):
        """k_0 of the trapping reaction scales with D0_i / D0_ref; the reference isotope is unchanged."""
        fake_bin.material.D0_isotope = "D"
        k_0 = fake_bin.material.traps[0].k_0
        model, _ = _build_with_hydrogen(fake_bin, T_fn, flux_fn)
        k_by_isotope = {r.reactant[0].name: r.k_0 for r in model.reactions}
        assert k_by_isotope["D"] == pytest.approx(k_0)
        assert k_by_isotope["H"] == pytest.approx(k_0 * np.sqrt(ISOTOPE_MASSES["D"] / ISOTOPE_MASSES["H"]))
        assert k_by_isotope["T"] == pytest.approx(k_0 * np.sqrt(ISOTOPE_MASSES["D"] / ISOTOPE_MASSES["T"]))

    def test_trapping_unscaled_without_reference_isotope(self, fake_bin, T_fn, flux_fn):
        k_0 = fake_bin.material.traps[0].k_0
        model, _ = _build_with_hydrogen(fake_bin, T_fn, flux_fn)
        assert {r.k_0 for r in model.reactions} == {k_0}

    def test_festim_material_uses_dataset_E_D_per_isotope(self, fake_bin, T_fn, flux_fn):
        fake_bin.material.D0_isotope = "H"
        fake_bin.material.D_dataset = "htm:test/x_2000"
        fake_bin.material.D_dataset_values = {
            "H": {"D0": 2.0e-7, "E_D": 0.28},
            "D": {"D0": 1.6e-7, "E_D": 0.30},
            "T": {"D0": 1.3e-7, "E_D": 0.31},
        }
        model, _ = _build_with_hydrogen(fake_bin, T_fn, flux_fn)
        festim_material = model.subdomains[0].material
        assert festim_material.D_0 == {"H": 2.0e-7, "D": 1.6e-7, "T": 1.3e-7}
        assert festim_material.E_D == {"H": 0.28, "D": 0.30, "T": 0.31}
        # E_k of the trapping reactions shifts with E_D relative to the reference isotope
        E_k = fake_bin.material.traps[0].E_k
        E_k_by_isotope = {r.reactant[0].name: r.E_k for r in model.reactions}
        assert E_k_by_isotope["H"] == pytest.approx(E_k)
        assert E_k_by_isotope["D"] == pytest.approx(E_k + 0.02)
        assert E_k_by_isotope["T"] == pytest.approx(E_k + 0.03)

    def test_analytical_bc_uses_isotope_diffusivity(self, fake_bin, T_fn, flux_fn):
        """Analytical surface concentration c_s = φ·Rp/D_i is higher for the slower isotope."""
        fake_bin.material.D0_isotope = "D"
        fake_bin.material.K_R = None  # no recombination term, so c_s ∝ 1/D_i exactly
        fake_bin.bin_configuration.bc_plasma_facing_surface = "Dirichlet - Analyttical implantation approximation"
        model, _ = _build_with_hydrogen(fake_bin, T_fn, flux_fn)
        c_s = {
            bc.species.name if hasattr(bc.species, "name") else bc.species: bc.value((0.0,), 1.0)
            for bc in model.boundary_conditions
            if isinstance(bc, F.FixedConcentrationBC) and callable(bc.value) and bc.subdomain.id == 1
        }
        assert c_s["H"] / c_s["D"] == pytest.approx(np.sqrt(ISOTOPE_MASSES["H"] / ISOTOPE_MASSES["D"]))
        assert c_s["T"] / c_s["D"] == pytest.approx(np.sqrt(ISOTOPE_MASSES["T"] / ISOTOPE_MASSES["D"]))


class TestHydrogenSurfaceRecombination:
    def test_robin_has_reaction_for_every_isotope_pair(self, fake_bin, T_fn, flux_fn):
        """H, D, T give 6 recombination pairs (HH, HD, HT, DD, DT, TT) and 6 sources."""
        fake_bin.bin_configuration.bc_plasma_facing_surface = "Robin - Surf. Rec. + Implantation"
        model, _ = _build_with_hydrogen(fake_bin, T_fn, flux_fn)
        reactions = [bc for bc in model.boundary_conditions if isinstance(bc, F.SurfaceReactionBC)]
        pairs = {tuple(sorted(r.name for r in bc.reactant)) for bc in reactions}
        assert pairs == {("H", "H"), ("D", "H"), ("H", "T"), ("D", "D"), ("D", "T"), ("T", "T")}
        assert len(model.sources) == 6  # ion + atom for H, D, T

    def test_mixture_recombines_like_one_isotope(self, fake_bin, T_fn, flux_fn):
        """Mixed pairs get 2 K_R, so the atom flux is 2 K_R (c_H + c_D + c_T)^2, as for a
        single isotope at the same total concentration."""
        fake_bin.bin_configuration.bc_plasma_facing_surface = "Robin - Surf. Rec. + Implantation"
        model, _ = _build_with_hydrogen(fake_bin, T_fn, flux_fn)
        reactions = [bc for bc in model.boundary_conditions if isinstance(bc, F.SurfaceReactionBC)]
        K_R = next(bc.k_r0 for bc in reactions if bc.reactant[0].name == bc.reactant[1].name)
        c = {"H": 0.2, "D": 0.5, "T": 0.3}
        # SurfaceReactionBC([a, b]) removes k_r c_a c_b atoms of a and of b (2 k_r c_a^2 if a == b)
        atoms = {iso: 0.0 for iso in c}
        for bc in reactions:
            a, b = (r.name for r in bc.reactant)
            atoms[a] += bc.k_r0 * c[a] * c[b]
            atoms[b] += bc.k_r0 * c[a] * c[b]
        c_total = sum(c.values())
        for iso in c:
            assert atoms[iso] == pytest.approx(2 * K_R * c[iso] * c_total)
        assert sum(atoms.values()) == pytest.approx(2 * K_R * c_total**2)
