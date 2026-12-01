# HISP

Hydrogen Inventory Simulations for PFCs (HISP) is a series of code that uses FESTIM to simulate deuterium and tritium inventories in a fusion tokamak first wall and divertor PFCs.

**This fork** reworks HISP to serve as the FESTIM orchestrator for [PFC-Tritium-Transport](https://github.com/iterorganization/PFC-Tritium-Transport) (PFC-TT): it receives bin objects, material properties, scenarios, and plasma data from PFC-TT and builds the corresponding FESTIM simulations. PFC-TT owns all physics definitions, inputs, and user control.

That said, once the core PFC-TT classes are importable (by having a local clone and its conda environment), HISP can also be used independently of PFC-TT's workflow. The [`example/`](example/) folder demonstrates this: bins and scenarios are defined directly in Python and passed to HISP to build and solve a simulation.

For more advanced use cases — including flexible input handling, detailed physics control, or large parameter studies — users are encouraged to work directly with https://github.com/iterorganization/PFC-Tritium-Transport, which provides a more complete and streamlined way to set up and run simulations.

## What HISP Does

For each bin it builds a FESTIM simulation (a plain `festim.HydrogenTransportProblem`): it translates the bin geometry (thickness, optional Cu layer) into the 1D domain, assigns the material diffusivities (per isotope, optionally from h-transport-materials) and traps, builds the boundary conditions (Robin recombination, Dirichlet, or the analytical surface concentration) and implantation sources, and runs it with adaptive time stepping that hits every pulse edge. The per-bin outputs (inventories, surface fluxes, concentration profiles) are returned to PFC-TT, which writes them to JSON.

Everything that changes in time (particle fluxes, heat flux, temperature, analytical surface concentration) is built once from the PFC-TT scenario as a UFL expression of time (`hisp/time_functions.py`, `hisp/temperature.py`). FESTIM then only updates the time during the run. The same functions return numbers when called with numbers, which PFC-TT uses to record the surface temperature.

Custom temperature models (`temperature_models.py` in a PFC-TT input folder) are therefore called with UFL arguments: write them with arithmetic, `ufl` functions and `hisp.interp` (`numpy.interp` for numbers and UFL expressions), not numpy functions.

## Dependencies

- [FESTIM](https://github.com/festim-dev/festim) 2.2 (with FEniCS-DOLFINx 0.10) — finite element solver for hydrogen transport
- [h-transport-materials](https://github.com/RemDelaporteMathurin/h-transport-materials) >= 0.18.3
- [PFC-Tritium-Transport](https://github.com/iterorganization/PFC-Tritium-Transport) — provides bins, materials, scenarios and plasma data. HISP does not import it: it works with any objects with the same attributes.

## How to Install

Follow the installation instructions of [PFC-Tritium-Transport](https://github.com/iterorganization/PFC-Tritium-Transport). In summary:

```bash
git clone --branch main https://github.com/iterorganization/PFC-Tritium-Transport.git
conda env create -f PFC-Tritium-Transport/PFC-TT.yml
conda activate PFC-TT
pip install --no-deps git+https://github.com/AdriaLlealS/hisp.git@main
```

`environment.yml` in this repository is the same environment (named `hisp`). To develop HISP, install your clone in editable mode: `pip install --no-deps -e .`

## Examples

The `example/` folder contains a working example based on the HISP paper ([Dunnell et al., 2026](https://arxiv.org/abs/2604.04751)), demonstrating a full simulation of deuterium and tritium retention in iter's first wall and divertor plasma-facing components.

This example includes the results for a single bin under a specific scenario, along with a simple plotting script to visualise the outputs and the corresponding generated plot.

See [`example/README.md`](example/README.md) for a full description of the example and instructions on how to run it (it needs `PFC_TT_PATH`, see below).

## Running Tests

The tests use PFC-TT classes. With the conda environment active and `PFC_TT_PATH` pointing to your PFC-Tritium-Transport clone:
```bash
conda env config vars set PFC_TT_PATH="/path/to/your/PFC-Tritium-Transport"   # once
cd /path/to/hisp
python -m pytest tests/ -v
```

## Development History

The first prototype (2024) was a single framework that combined simulation setup and solver execution, using MHIMS as the hydrogen isotope transport solver.

In early 2025, MHIMS was replaced by FESTIM for improved computational efficiency, and the codebase was split into two repositories — PFC-TT and HISP. During this stage, HISP still retained a significant role in handling physics definitions and simulation inputs alongside solver-related functionalities.

A subsequent major refactor further clarified the separation of responsibilities: all physics definitions and input handling were moved into PFC-TT, where they were also extended and further developed. At the same time, HISP evolved towards a role focused on solver execution and orchestration, with improved flexibility and integration with FESTIM. These developments led to the present versions of both codes.