"""Isolated S4o finite-source incident transport settings."""

from dataclasses import dataclass

from .parameterized_transport_config import ParameterizedTransportCase


@dataclass(frozen=True)
class SourceIncidentCase(ParameterizedTransportCase):
    source_power_W: float = 1.0
    source_radius_m: float = 5000.0
    source_grid_width_m: float = 40000.0
    source_grid_size: int = 256
    matching_up_height_km: float = 200.0
    incident_neighbor_m: float = 30.0
    incident_planes: int = 61
    incident_max_step_km: float = 0.25
    source_fit_halfwidth_m: tuple[float, float] = (750.0, 750.0)
