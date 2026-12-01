"""Integration tests using real Bin and Material objects from PFC-Tritium-Transport.

Verifies that make_dynamic_mb_model works with real PFC-TT classes
(Bin, Material, BinConfiguration, Trap) rather than fake/mock objects.
"""
import pytest
import numpy as np
import tempfile

# Trigger PFC-TT path resolution so PFC-TT packages become importable
import hisp.bin  # noqa: F401

from bins_from_csv.csv_bin import Bin, BinConfiguration
from materials.materials import Material, Trap
from hisp.festim_models.new_mb_model import make_dynamic_mb_model


def _make_real_bin():
    """Build a real PFC-TT Bin with a W material and 1 trap."""
    material = Material(
        name="W",
        Mat_density=6.3e28,
        D0=4.1e-7,
        E_D=0.39,
        K_R=7.94e-17,
        E_R=-2.0,
        N_traps=1,
        traps=[Trap(Trap_density=1e-3, k_0=8.96e-17, E_k=0.2, p_0=1e13, E_p=0.87)],
    )
    config = BinConfiguration(
        rtol=1e-10,
        atol=1e10,
        fp_max_stepsize=5.0,
        max_stepsize_no_fp=100.0,
        bc_plasma_facing_surface="Dirichlet - 0 concentration + Implantation",
        bc_rear_surface="Dirichlet - 0 concentration",
    )
    return Bin(
        flux_id=0,
        material=material,
        thickness=6e-3,
        cu_thickness=2e-3,
        mode="high_wetted",
        parent_bin_surf_area=26.0,
        surface_area=0.886,
        f_ion_flux_fraction=0.919,
        location="FW",
        bin_configuration=config,
        calculate_implantation_params=False,
    )


@pytest.mark.integration
class TestWithRealBin:
    """Integration tests using real PFC-TT Bin/Material objects."""

    def test_real_bin_has_required_attributes(self):
        """PFC-TT Bin exposes the attributes make_dynamic_mb_model needs."""
        bin_ = _make_real_bin()
        assert hasattr(bin_, "material")
        assert hasattr(bin_, "thickness")
        assert hasattr(bin_, "bin_configuration")
        assert hasattr(bin_, "bin_number")
        assert bin_.material.N_traps == 1

    def test_real_bin_model_construction(self):
        """Full model builds from a real PFC-TT Bin without crashing."""
        bin_ = _make_real_bin()
        T_fn = lambda x, t: np.full_like(x[0], 500.0)
        flux_fn = lambda t: 1e20

        with tempfile.TemporaryDirectory() as tmpdir:
            model, quantities = make_dynamic_mb_model(
                bin=bin_,
                temperature=T_fn,
                deuterium_ion_flux=flux_fn,
                tritium_ion_flux=flux_fn,
                deuterium_atom_flux=flux_fn,
                tritium_atom_flux=flux_fn,
                final_time=100.0,
                folder=tmpdir,
                exports=False,
                profile_export=False,
            )

        assert model is not None
        assert len(model.species) >= 2
        assert "D" in quantities
        assert "T" in quantities

    def test_real_bin_model_initialises(self):
        """Model initialises and its internals reflect the bin properties."""
        bin_ = _make_real_bin()
        T_fn = lambda x, t: np.full_like(x[0], 500.0)
        flux_fn = lambda t: 1e20

        with tempfile.TemporaryDirectory() as tmpdir:
            model, _ = make_dynamic_mb_model(
                bin=bin_,
                temperature=T_fn,
                deuterium_ion_flux=flux_fn,
                tritium_ion_flux=flux_fn,
                deuterium_atom_flux=flux_fn,
                tritium_atom_flux=flux_fn,
                final_time=100.0,
                folder=tmpdir,
                exports=False,
                profile_export=False,
            )

            model.initialise()

            # Mesh spans [0, bin.thickness]
            assert model.mesh.vertices[0] == 0.0
            assert np.isclose(model.mesh.vertices[-1], bin_.thickness)

            # Material diffusivity matches bin material
            vol = model.subdomains[0]
            assert vol.material.D_0 == bin_.material.D0
            assert vol.material.E_D == bin_.material.E_D

            # Species count: 2 mobile + 2 × N_traps
            n_traps = bin_.material.N_traps
            assert len(model.species) == 2 + 2 * n_traps

            # Solver tolerances match bin configuration
            assert model.settings.rtol == bin_.bin_configuration.rtol
            assert model.settings.atol == bin_.bin_configuration.atol


@pytest.mark.integration
class TestIsotopeInputs:
    """Hydrogen fraction in Pulse/Scenario and D0_isotope in Material/materials.csv."""

    def test_pulse_hydrogen_fraction_defaults_to_zero(self):
        from scenario import Pulse
        assert Pulse(pulse_type="FP", nb_pulses=1).hydrogen_fraction == 0.0

    def test_pulse_rejects_fractions_summing_above_one(self):
        from scenario import Pulse
        with pytest.raises(ValueError, match="sum to at most 1"):
            Pulse(pulse_type="FP", nb_pulses=1, tritium_fraction=0.7, hydrogen_fraction=0.4)

    def test_scenario_file_round_trip_keeps_hydrogen_fraction(self, tmp_path):
        from scenario import Pulse, Scenario
        scenario = Scenario([
            Pulse(pulse_type="FP", nb_pulses=2, ramp_up=1, steady_state=2, ramp_down=1,
                  waiting=4, tritium_fraction=0.3, hydrogen_fraction=0.2),
        ])
        path = tmp_path / "scenario.csv"
        scenario.to_txt_file(str(path))
        pulse = Scenario.from_txt_file(str(path)).pulses[0]
        assert pulse.hydrogen_fraction == pytest.approx(0.2)
        assert pulse.tritium_fraction == pytest.approx(0.3)

    def test_old_scenario_file_without_hydrogen_column(self, tmp_path):
        from scenario import Scenario
        path = tmp_path / "old.csv"
        path.write_text(
            "pulse_type,nb_pulses,ramp_up,steady_state,ramp_down,waiting,tritium_fraction\n"
            "FP,1,1,2,1,4,0.5\n"
        )
        assert Scenario.from_txt_file(str(path)).pulses[0].hydrogen_fraction == 0.0

    def test_particle_flux_is_split_between_three_isotopes(self):
        from unittest.mock import MagicMock
        from scenario import Pulse, Scenario
        from hisp.festim_models.new_mb_model import make_particle_flux_function

        scenario = Scenario([
            Pulse(pulse_type="FP", nb_pulses=1, ramp_up=0, steady_state=10, ramp_down=0,
                  waiting=10, tritium_fraction=0.3, hydrogen_fraction=0.2),
        ])
        pdh = MagicMock()
        pdh.get_particle_flux = MagicMock(return_value=1e20)

        def flux(**kwargs):
            return make_particle_flux_function(scenario, pdh, MagicMock(), ion=True, **kwargs)(5.0)

        assert flux(tritium=False, hydrogen=True) == pytest.approx(0.2e20)
        assert flux(tritium=True) == pytest.approx(0.3e20)
        assert flux(tritium=False) == pytest.approx(0.5e20)

    def test_material_parses_D0_isotope(self):
        base = dict(name="W", Mat_density=6.3e28, D0=1e-7, E_D=0.3)
        assert Material.from_dict(base).D0_isotope is None
        assert Material.from_dict({**base, "D0_isotope": "t"}).D0_isotope == "T"
        assert Material.from_dict({**base, "D0_isotope": ""}).D0_isotope is None
        with pytest.raises(ValueError, match="D0_isotope"):
            Material.from_dict({**base, "D0_isotope": "He"})

    def test_materials_csv_with_and_without_D0_isotope_row(self, tmp_path):
        from materials.materials_loader import load_materials

        rows = [
            "Material_name,W,,Material_name,SS",
            "Mat_density,6.3E+28,,Mat_density,8.4E+28",
            "D0,2.0E-07,,D0,1.4E-06",
            "E_D,0.28,,E_D,0.59",
            "{iso_row}",
            "K_R,7.9E-17,,K_R,1.7E-24",
            "E_R,-2,,E_R,-0.59",
            "N_traps,1,,N_traps,1",
            "Trap_density,1E-04,,Trap_density,8E-04",
            "k_0,3.5E-16,,k_0,6.7E-26",
            "E_k,0.28,,E_k,0.59",
            "p_0,1E+13,,p_0,1E+13",
            "E_p,0.85,,E_p,0.7",
        ]
        with_row = tmp_path / "with_row.csv"
        with_row.write_text("\n".join(rows).format(iso_row="D0_isotope,D,,D0_isotope,T") + "\n")
        without_row = tmp_path / "without_row.csv"
        without_row.write_text("\n".join(r for r in rows if "{iso_row}" not in r) + "\n")

        materials = load_materials(with_row)
        assert materials["W"].D0_isotope == "D"
        assert materials["SS"].D0_isotope == "T"
        # the rows after the optional one still parse in place
        assert materials["W"].K_R == pytest.approx(7.9e-17)
        assert materials["SS"].traps[0].E_p == pytest.approx(0.7)

        legacy = load_materials(without_row)
        assert legacy["W"].D0_isotope is None
        assert legacy["W"].K_R == pytest.approx(7.9e-17)


@pytest.mark.integration
class TestHTMDatasets:
    """htm:<material>/<author>_<year>[#N] references in the D0 cell."""

    @pytest.fixture(autouse=True)
    def _need_htm(self):
        pytest.importorskip("h_transport_materials")

    def test_resolve_reports_every_isotope_of_the_paper(self):
        from materials.materials_loader import resolve_htm_dataset

        dataset = resolve_htm_dataset("htm:tungsten/holzner_2020")
        assert set(dataset.entries) == {"H", "D"}  # no tritium in this paper
        assert dataset.entries["H"].D0 == pytest.approx(2.06e-7)
        assert dataset.entries["H"].E_D == pytest.approx(0.28)
        assert dataset.entries["D"].D0 == pytest.approx(1.6e-7)
        assert dataset.entries["H"].T_range == (1600.0, 2600.0)

    def test_ambiguous_reference_lists_candidates_to_pick_from(self):
        from materials.materials_loader import resolve_htm_dataset

        with pytest.raises(ValueError, match="ambiguous") as err:
            resolve_htm_dataset("htm:tungsten/zhou_2024")
        assert "htm:tungsten/zhou_2024#1" in str(err.value)
        first = resolve_htm_dataset("htm:tungsten/zhou_2024#1")
        second = resolve_htm_dataset("htm:tungsten/zhou_2024#2")
        assert set(first.entries) == {"H", "D", "T"}
        assert first.entries["H"].D0 != second.entries["H"].D0

    def test_unknown_reference_lists_what_is_available(self):
        from materials.materials_loader import resolve_htm_dataset

        with pytest.raises(ValueError, match="holzner_2020"):
            resolve_htm_dataset("htm:tungsten/nobody_1999")
        with pytest.raises(ValueError, match="Available materials"):
            resolve_htm_dataset("htm:unobtainium/holzner_2020")
        with pytest.raises(ValueError, match="Invalid dataset reference"):
            resolve_htm_dataset("htm:tungsten")

    @staticmethod
    def _load_w(tmp_path, d0, e_d="", isotope="H"):
        """Load a one-material (W) materials.csv with the given D0 / E_D / D0_isotope cells."""
        from materials.materials_loader import load_materials

        path = tmp_path / "materials.csv"
        path.write_text("\n".join([
            "Material_name,W",
            "Mat_density,6.3E+28",
            f"D0,{d0}",
            f"E_D,{e_d}",
            f"D0_isotope,{isotope}",
            "K_R,7.9E-17",
            "E_R,-2",
            "N_traps,1",
            "Trap_density,1E-04",
            "k_0,3.5E-16",
            "E_k,0.28",
            "p_0,1E+13",
            "E_p,0.85",
        ]) + "\n")
        return load_materials(path)["W"]

    def test_material_takes_values_from_dataset_and_ignores_manual(self, tmp_path, capsys):
        material = self._load_w(tmp_path, "htm:tungsten/holzner_2020", e_d="0.99", isotope="H")
        assert material.D0 == pytest.approx(2.06e-7)
        assert material.E_D == pytest.approx(0.28)  # the manual 0.99 is ignored
        assert material.D_dataset == "htm:tungsten/holzner_2020"
        assert material.D_dataset_values["D"] == {"D0": pytest.approx(1.6e-7), "E_D": pytest.approx(0.28)}
        # the rest of the table is parsed as usual
        assert material.K_R == pytest.approx(7.9e-17)
        assert material.traps[0].E_p == pytest.approx(0.85)
        out = capsys.readouterr().out
        assert "htm dataset htm:tungsten/holzner_2020" in out
        assert "manual E_D=0.99 ignored" in out
        assert "T: not in the dataset" in out

    def test_dataset_reference_requires_D0_isotope(self, tmp_path):
        with pytest.raises(ValueError, match="D0_isotope"):
            self._load_w(tmp_path, "htm:tungsten/holzner_2020", isotope="")
        with pytest.raises(ValueError, match="not in dataset"):
            self._load_w(tmp_path, "htm:tungsten/holzner_2020", isotope="T")

    def test_manual_material_reports_its_source(self, tmp_path, capsys):
        material = self._load_w(tmp_path, "2.06E-07", e_d="0.28", isotope="H")
        assert material.D0 == pytest.approx(2.06e-7) and material.D_dataset is None
        out = capsys.readouterr().out
        assert "materials table" in out and "given for H" in out
