"""
Shared test fixtures for the HISP test suite.

HISP works with any objects that have the attributes of PFC-TT's Bin, Material,
Pulse, Scenario and PlasmaDataHandling. The tests use the small fakes below, so
they do not need PFC-Tritium-Transport. The tests of HISP against PFC-TT's own
classes live in PFC-Tritium-Transport (tests/test_hisp_interface.py).
"""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pytest


# ===========================================================================
# Fake dataclasses mimicking PFC-TT interfaces
# ===========================================================================

@dataclass
class FakeTrap:
    """Mimics Material trap parameters from PFC-TT."""
    Trap_density: float = 1e-3  # atomic fraction
    k_0: float = 8.96e-17
    E_k: float = 0.2
    p_0: float = 1e13
    E_p: float = 0.87


@dataclass
class FakeMaterial:
    """Mimics the Material class from PFC-TT."""
    name: str = "W"
    D0: float = 4.1e-7  # m^2/s
    E_D: float = 0.39   # eV
    Mat_density: float = 6.3e28  # atoms/m^3
    traps: List[FakeTrap] = field(default_factory=lambda: [FakeTrap()])
    K_R: float = 7.94e-17
    E_R: float = -2.0
    k_d0: float = 0.0
    E_kd: float = 0.0

    @property
    def N_traps(self) -> int:
        return len(self.traps)


@dataclass
class FakeBinConfig:
    """Mimics BinConfiguration from PFC-TT."""
    bc_plasma_facing_surface: str = "Dirichlet - 0 concentration + Implantation"
    bc_rear_surface: str = "Dirichlet - 0 concentration"
    atol: float = 1e10
    rtol: float = 1e-10


@dataclass
class FakeBin:
    """Mimics the Bin class from PFC-TT."""
    bin_number: int = 1
    sim_id: int = 0
    flux_id: int = 0
    thickness: float = 6e-3  # 6 mm
    copper_thickness: float = 1e-3  # 1 mm
    material: FakeMaterial = field(default_factory=FakeMaterial)
    bin_configuration: FakeBinConfig = field(default_factory=FakeBinConfig)
    implantation_params: dict = field(default_factory=lambda: {
        'ion': {'implantation_range': 3e-9, 'width': 1e-9, 'reflection_coefficient': 0.0},
        'atom': {'implantation_range': 3e-9, 'width': 1e-9, 'reflection_coefficient': 0.0},
    })


@dataclass
class FakePulse:
    """Mimics PFC-TT's Pulse (classic, steps or timing definition)."""
    pulse_type: str = "FP"
    nb_pulses: int = 1
    ramp_up: float = 400.0
    steady_state: float = 600.0
    ramp_down: float = 400.0
    waiting: float = 3600.0
    tritium_fraction: float = 0.5
    hydrogen_fraction: float = 0.0
    pulse_def: str = "classic"
    transition: List[float] = field(default_factory=list)
    steady_STATE: List[float] = field(default_factory=list)
    fraction: List[float] = field(default_factory=list)
    timing_flux: List[float] = field(default_factory=list)
    fraction_flux: List[float] = field(default_factory=list)
    timing_heat: List[float] = field(default_factory=list)
    fraction_heat: List[float] = field(default_factory=list)
    gdc_ramp_up: Optional[float] = None
    gdc_steady_state: Optional[float] = None
    gdc_ramp_down: Optional[float] = None

    @property
    def total_duration(self) -> float:
        if self.pulse_def == "steps":
            return sum(self.transition) + sum(self.steady_STATE) + self.waiting
        if self.pulse_def == "timing":
            return max(
                self.timing_flux[-1] - self.timing_flux[0], self.timing_heat[-1] - self.timing_heat[0]
            ) + self.waiting
        return self.ramp_up + self.steady_state + self.ramp_down + self.waiting

    @property
    def duration_no_waiting(self) -> float:
        return self.total_duration - self.waiting


class FakeScenario:
    """Mimics PFC-TT's Scenario: rows of pulses, each repeated nb_pulses times."""

    def __init__(self, pulses, baking_temp=None):
        self.pulses = pulses
        self.baking_temp = baking_temp

    def get_maximum_time(self):
        return sum(p.nb_pulses * p.total_duration for p in self.pulses)

    def _row(self, t):
        start = 0.0
        for i, p in enumerate(self.pulses):
            if t < start + p.nb_pulses * p.total_duration:
                return i, start
            start += p.nb_pulses * p.total_duration
        return len(self.pulses) - 1, start - self.pulses[-1].nb_pulses * self.pulses[-1].total_duration

    def get_pulse(self, t):
        return self.pulses[self._row(t)[0]]

    def get_time_start_current_pulse(self, t):
        return self._row(t)[1]


class FakePlasmaData:
    """Mimics PFC-TT's PlasmaDataHandling: an amplitude per pulse type times the pulse shape.

    Args:
        ion, atom, heat: {pulse_type: amplitude} (missing types give 0)
    """

    def __init__(self, ion=None, atom=None, heat=None):
        self.ion, self.atom, self.heat = ion or {}, atom or {}, heat or {}

    def get_particle_flux(self, pulse, bin, t_rel, ion=True):
        from hisp.time_functions import pulse_shape

        amplitude = (self.ion if ion else self.atom).get(pulse.pulse_type, 0.0)
        return amplitude * float(pulse_shape(pulse, "flux")(float(t_rel)))

    def get_heat(self, pulse, bin, t_rel):
        from hisp.time_functions import pulse_shape

        return self.heat.get(pulse.pulse_type, 0.0) * float(pulse_shape(pulse, "heat")(float(t_rel)))


# ===========================================================================
# Shared fixtures
# ===========================================================================

@pytest.fixture
def fake_material():
    """A single-trap tungsten material."""
    return FakeMaterial()


@pytest.fixture
def fake_material_2traps():
    """A two-trap tungsten material."""
    return FakeMaterial(
        traps=[
            FakeTrap(Trap_density=1e-3, E_p=0.87),
            FakeTrap(Trap_density=5e-4, E_p=1.50),
        ]
    )


@pytest.fixture
def fake_bin_config():
    return FakeBinConfig()


@pytest.fixture
def fake_bin():
    """Default FakeBin with tungsten material."""
    return FakeBin()


@pytest.fixture
def fake_bin_B():
    """FakeBin variant for boron (thin layer)."""
    return FakeBin(
        bin_number=2,
        thickness=2e-6,  # 2 µm typical boron layer
        copper_thickness=None,
        material=FakeMaterial(
            name="B",
            D0=1e-10,
            E_D=0.5,
            Mat_density=1.3e29,
            traps=[FakeTrap(Trap_density=2e-3, E_p=1.0)],
            K_R=1e-16,
            E_R=-1.5,
        ),
    )


@pytest.fixture
def T_fn():
    """Simple constant temperature function T(x, t) = 500 K."""
    def _T(x, t):
        return 500.0 + 0.0 * x[0]
    return _T


@pytest.fixture
def flux_fn():
    """Constant particle flux function: 1e20 m^-2 s^-1."""
    def _flux(t):
        return 1e20
    return _flux


@pytest.fixture
def zero_flux_fn():
    """Zero flux function."""
    def _flux(t):
        return 0.0
    return _flux
