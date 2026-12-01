# HISP

Hydrogen Inventory Simulations for PFCs (HISP) is a series of code that uses FESTIM to simulate deuterium and tritium inventories in a fusion tokamak first wall and divertor PFCs.

**This fork** reworks HISP to serve as the FESTIM orchestrator for [PFC-Tritium-Transport](https://github.com/iterorganization/PFC-Tritium-Transport) (PFC-TT): it receives bin objects, material properties, scenarios, and plasma data from PFC-TT and builds the corresponding FESTIM simulations. PFC-TT owns all physics definitions, inputs, and user control.

HISP can also be used outside PFC-TT's input-folder workflow: bins and scenarios can be defined directly in Python and passed to HISP to build and solve a simulation. The [HISP paper example](https://github.com/iterorganization/PFC-Tritium-Transport/tree/main/tutorials/hisp_paper_example) in PFC-TT does exactly that.

For more advanced use cases — including flexible input handling, detailed physics control, or large parameter studies — users are encouraged to work directly with https://github.com/iterorganization/PFC-Tritium-Transport, which provides a more complete and streamlined way to set up and run simulations.

## What HISP Does

For each bin it builds a FESTIM simulation (a plain `festim.HydrogenTransportProblem`): it translates the bin geometry (thickness, optional Cu layer) into the 1D domain, assigns the material diffusivities (per isotope, optionally from h-transport-materials) and traps, builds the boundary conditions (Robin recombination, Dirichlet, or the analytical surface concentration) and implantation sources, and runs it with adaptive time stepping that hits every pulse edge. The per-bin outputs (inventories, surface fluxes, concentration profiles) are returned to PFC-TT, which writes them to JSON.

Everything that changes in time (particle fluxes, heat flux, temperature, analytical surface concentration) is built once from the PFC-TT scenario as a UFL expression of time (`hisp/time_functions.py`, `hisp/temperature.py`). FESTIM then only updates the time during the run. The same functions return numbers when called with numbers, which PFC-TT uses to record the surface temperature.

Custom temperature models (`temperature_models.py` in a PFC-TT input folder) are therefore called with UFL arguments: write them with arithmetic, `ufl` functions and `hisp.interp` (`numpy.interp` for numbers and UFL expressions), not numpy functions.

## Dependencies

- [FESTIM](https://github.com/festim-dev/festim) 2.2 (with FEniCS-DOLFINx 0.10) — finite element solver for hydrogen transport
- [h-transport-materials](https://github.com/RemDelaporteMathurin/h-transport-materials) >= 0.18.3
- [PFC-Tritium-Transport](https://github.com/iterorganization/PFC-Tritium-Transport) — provides bins, materials, scenarios and plasma data. HISP does not import it: it works with any objects with the same attributes, so it needs no path to PFC-TT.

## How to Install

Follow the installation instructions of [PFC-Tritium-Transport](https://github.com/iterorganization/PFC-Tritium-Transport). In summary:

```bash
git clone --branch main https://github.com/iterorganization/PFC-Tritium-Transport.git
conda env create -f PFC-Tritium-Transport/PFC-TT.yml
conda activate PFC-TT
pip install --no-deps git+https://github.com/AdriaLlealS/hisp.git@main
```

`environment.yml` in this repository is the same environment (named `hisp`). To develop HISP, install your clone in editable mode: `pip install --no-deps -e .`

## Example

The example of the HISP paper ([Dunnell et al., 2026](https://arxiv.org/abs/2604.04751)), a full simulation of deuterium and tritium retention in ITER's first wall and divertor plasma-facing components, is in PFC-Tritium-Transport: [`tutorials/hisp_paper_example`](https://github.com/iterorganization/PFC-Tritium-Transport/tree/main/tutorials/hisp_paper_example). It defines the bins and scenarios with PFC-TT's classes and runs one bin with HISP.

## Running Tests

The tests only need the conda environment (they use small stand-ins for PFC-TT's classes):
```bash
cd /path/to/hisp
python -m pytest tests/ -v
```
The tests of HISP with PFC-TT's own classes (fluxes and heat loads against PlasmaDataHandling, a model built from a real Bin) are in PFC-Tritium-Transport's `tests/`.

## Development History

The first prototype (2024) was a single framework that combined simulation setup and solver execution, using MHIMS as the hydrogen isotope transport solver.

In early 2025, MHIMS was replaced by FESTIM for improved computational efficiency, and the codebase was split into two repositories — PFC-TT and HISP. During this stage, HISP still retained a significant role in handling physics definitions and simulation inputs alongside solver-related functionalities.

A subsequent major refactor further clarified the separation of responsibilities: all physics definitions and input handling were moved into PFC-TT, where they were also extended and further developed. At the same time, HISP evolved towards a role focused on solver execution and orchestration, with improved flexibility and integration with FESTIM. These developments led to the present versions of both codes.