"""Frozen S4l local receiver case; production AH defaults are unaffected."""
from dataclasses import dataclass
from .parameterized_incident_config import ParameterizedIncidentCase


@dataclass(frozen=True)
class ParameterizedReceiverCase(ParameterizedIncidentCase):
    extension_m: float = 300.0
    reference_area_m2: float = 300000.0
    aperture_halfwidth_m: tuple[float, float] = (200.0, 240.0)
    perturbation_halfwidth_m: tuple[float, float] = (200.0, 240.0)
    template_samples: int = 161
    # (label, periods in metres, retained N, material sampling M, window slices, extension slices)
    # Preliminary 2/4-layer probes are kept in output; official comparisons
    # use four window layers, with eight as the separate normal reference.
    levels: tuple = (
        ("small_n9_m21_w4_e4", (500., 600.), 9, 21, 4, 4),
        ("small_n9_m25_w4_e4", (500., 600.), 9, 25, 4, 4),
        ("small_n11_m25_w4_e4", (500., 600.), 11, 25, 4, 4),
        ("small_n9_m21_w8_e4", (500., 600.), 9, 21, 8, 4),
        ("small_n9_m21_w4_e2", (500., 600.), 9, 21, 4, 2),
        ("large_n13_m27_w4_e4", (1000., 1200.), 13, 27, 4, 4),
        ("large_n13_m35_w4_e4", (1000., 1200.), 13, 35, 4, 4),
        ("large_n15_m35_w4_e4", (1000., 1200.), 15, 35, 4, 4),
        ("large_n13_m35_w8_e4", (1000., 1200.), 13, 35, 8, 4),
        ("large_n13_m35_w4_e2", (1000., 1200.), 13, 35, 4, 2),
        ("large_n17_m35_w4_e4", (1000., 1200.), 17, 35, 4, 4),
        ("large_n17_m43_w4_e4", (1000., 1200.), 17, 43, 4, 4),
    )
