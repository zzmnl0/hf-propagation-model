"""Isolated S4m settings; do not alter the frozen S4l configuration."""
from dataclasses import dataclass
from .parameterized_receiver_config import ParameterizedReceiverCase


@dataclass(frozen=True)
class ParameterizedTransportCase(ParameterizedReceiverCase):
    neighbor_m: float = 30.
    plane_samples: int = 11
    bundle_max_step_km: float = .03
    workers: int = 2
    transport_level: tuple = ("small_n9_m25_w4_e4", (500., 600.), 9, 25, 4, 4)
