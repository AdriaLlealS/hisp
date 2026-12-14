"""The two plasma-facing options with recombination retain the same amount.

"Robin - Surf. Rec. + Implantation" implants at R_p and lets the surface recombine
(K_r for like isotope pairs, 2 K_r for mixed pairs: K_r c_tot^2 molecules).
"Dirichlet - Analyttical implantation approximation" imposes the quasi-steady
concentration at R_p, c_i = flux_i R_p / D_i + flux_i / sqrt(2 K_r flux_total). With the
same K_r both give the same concentration behind the implantation zone, hence the same
inventory, once the near-surface region is quasi-steady.
"""
import festim as F
import numpy as np
import pytest

from hisp.festim_models.new_mb_model import make_dynamic_mb_model
from tests.conftest import FakeBin, FakeBinConfig, FakeMaterial

FINAL_TIME = 10.0
DEPTH = 1e-7  # m, behind the implantation zone (R_p = 3 nm) and quasi-steady at 10 s


def _run(bc_plasma_facing, tmp_path):
    material = FakeMaterial(K_R=1e-25, E_R=0.0)  # recombination-limited at 500 K
    bin_ = FakeBin(
        material=material,
        bin_configuration=FakeBinConfig(bc_plasma_facing_surface=bc_plasma_facing,
                                        bc_rear_surface="Neumann - no flux"),
    )
    model, quantities = make_dynamic_mb_model(
        bin=bin_,
        temperature=lambda x, t: 500.0 + 0.0 * x[0],
        deuterium_ion_flux=lambda t: 1e20,
        tritium_ion_flux=lambda t: 5e19,
        deuterium_atom_flux=lambda t: 0.0,
        tritium_atom_flux=lambda t: 0.0,
        final_time=FINAL_TIME,
        folder=str(tmp_path),
        exports=False,
        profile_export=True,
    )
    model.settings.stepsize = F.Stepsize(initial_value=1e-4, growth_factor=1.2, cutback_factor=0.5,
                                         target_nb_iterations=4, max_stepsize=1.0)
    model.show_progress_bar = False
    model.initialise()
    model.run()
    inventory, c_depth = {}, {}
    for iso in ("D", "T"):
        inventory[iso] = sum(e.data[-1] for name, e in quantities.items()
                             if isinstance(e, F.TotalVolume) and name.split("_")[-1] == iso)
        profile = quantities[f"{iso}_profile"]
        c_depth[iso] = np.interp(DEPTH, np.array(profile.x), np.array(profile.data[-1]))
    return inventory, c_depth


def test_analytical_option_retains_like_robin(tmp_path):
    inv_robin, c_robin = _run("Robin - Surf. Rec. + Implantation", tmp_path / "robin")
    inv_ana, c_ana = _run("Dirichlet - Analyttical implantation approximation", tmp_path / "analytical")
    for iso in ("D", "T"):
        # within 1 % (inventory: +0.5 % at 10 s, +0.15 % at 100 s, the analytical surface
        # being quasi-steady from t = 0; the old formula without 2 K_r gave +22 %)
        assert inv_ana[iso] == pytest.approx(inv_robin[iso], rel=1e-2)
        assert c_ana[iso] == pytest.approx(c_robin[iso], rel=1e-2)
