"""Isolated ground-to-matching-plane settings for the S4n controlled case."""

from dataclasses import dataclass

from .parameterized_incident_config import ParameterizedIncidentCase


@dataclass(frozen=True)
class GroundSourceCase:
    # The S4k background and magnetic field are defined for this controlled link.
    incident: ParameterizedIncidentCase = ParameterizedIncidentCase()
    source_power_W: float = 1.0
    gaussian_radius_m: float = 5000.0  # field amplitude is exp(-r**2 / w0**2)
    grid_width_m: float = 40000.0
    grid_size: int = 256
    matching_planes_km: tuple[float, float] = (195.0, 200.0)
    modal_half_width_m: float = 10000.0
    modal_samples: int = 17
