"""Isolated S4k settings; no changes to the production AH defaults."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ParameterizedIncidentCase:
    earth_radius_km: float = 6371.0
    frequency_mhz: float = 10.0
    fof2_mhz: float = 9.5
    hmf2_km: float = 300.0
    ymf2_km: float = 30.0
    tx_lat_deg: float = 0.0
    tx_lon_deg: float = 0.0
    elevation_deg: float = 85.0
    bearing_deg: float = 0.0
    plane_x_height_km: float = 230.0
    magnetic_field_t: float = 45e-6
    dip_deg: float = 45.0
    medium_time_s: float = 0.0
    periods_m: tuple[float, float] = (500.0, 600.0)
    thickness_m: float = 60.0
    seed: int = 42
    max_path_km: float = 500.0
    max_step_km: float = 0.5
