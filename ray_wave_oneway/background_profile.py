"""One frozen provider profile shared by planar AH and Maxwell propagation."""

from __future__ import annotations

import numpy as np

from models.ne_provider_geocentric import GeocentricNeProvider3D
from utils import geocentric_to_ecef


class PlaneNeProfile(GeocentricNeProvider3D):
    """Sample a provider at fixed geocentric latitude/longitude along one plane normal."""

    name = "frozen_plane_ne_profile"

    def __init__(self, provider, *, reference_ecef_km, normal_ecef,
                 source_lat_deg, source_lon_deg, reference_height_km,
                 min_offset_km, max_offset_km, frozen_time_s=37.):
        if not all(hasattr(provider, name) for name in (
                "earth_radius_km", "get_Ne_geocentric", "domain_margin_geocentric", "get_metadata")):
            raise TypeError("source provider must supply the geocentric Ne contract")
        origin = np.asarray(reference_ecef_km, dtype=float)
        normal = np.asarray(normal_ecef, dtype=float)
        if (origin.shape != (3,) or normal.shape != (3,)
                or not np.all(np.isfinite(origin)) or not np.all(np.isfinite(normal))):
            raise ValueError("reference position and plane normal must be finite three-vectors")
        normal_length = float(np.linalg.norm(normal))
        if normal_length == 0:
            raise ValueError("plane normal must be nonzero")
        self.provider = provider
        self.earth_radius_km = float(provider.earth_radius_km)
        self.reference_ecef_km = origin.copy()
        self.normal_ecef = normal / normal_length
        self.source_lat_deg = float(source_lat_deg)
        self.source_lon_deg = float(source_lon_deg)
        self.reference_height_km = float(reference_height_km)
        self.min_offset_km = float(min_offset_km)
        self.max_offset_km = float(max_offset_km)
        self.frozen_time_s = float(frozen_time_s)
        if (not np.all(np.isfinite((self.earth_radius_km, self.source_lat_deg,
                                    self.source_lon_deg, self.reference_height_km,
                                    self.min_offset_km, self.max_offset_km, self.frozen_time_s)))
                or self.earth_radius_km <= 0 or not -90 <= self.source_lat_deg <= 90
                or self.min_offset_km >= self.max_offset_km
                or not self.min_offset_km <= 0 <= self.max_offset_km):
            raise ValueError("invalid frozen profile location, time, or offset domain")

    def _offset(self, position, earth_radius_km):
        point = np.asarray(position, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError("ECEF position must be a finite three-vector")
        if float(earth_radius_km) != self.earth_radius_km:
            raise ValueError("ECEF query Earth radius differs from the source provider")
        return float(np.dot(point - self.reference_ecef_km, self.normal_ecef))

    def ne_at_offset(self, offset_km, t=None):
        offset = float(offset_km)
        if not np.isfinite(offset) or not self.min_offset_km <= offset <= self.max_offset_km:
            raise ValueError("offset is outside the frozen profile domain")
        if t is not None and (not np.isfinite(t) or float(t) != self.frozen_time_s):
            raise ValueError("query time differs from the frozen profile time")
        density = float(self.provider.get_Ne_geocentric(
            self.source_lat_deg, self.source_lon_deg, self.reference_height_km + offset,
            t=self.frozen_time_s))
        if not np.isfinite(density) or density < 0:
            raise ValueError("source provider returned an invalid electron density")
        return density

    def get_Ne_ecef(self, position, earth_radius_km, t=0.0):
        return self.ne_at_offset(self._offset(position, earth_radius_km), t=t)

    def get_Ne_geocentric(self, lat_deg, lon_deg, height_km, t=0.0):
        position = geocentric_to_ecef(lat_deg, lon_deg, height_km, self.earth_radius_km)
        return self.get_Ne_ecef(position, self.earth_radius_km, t=t)

    def domain_margin_ecef(self, position, earth_radius_km):
        offset = self._offset(position, earth_radius_km)
        source_margin = float(self.provider.domain_margin_geocentric(
            self.source_lat_deg, self.source_lon_deg, self.reference_height_km + offset))
        if np.isnan(source_margin):
            raise ValueError("source provider returned an invalid domain margin")
        return float(min(offset - self.min_offset_km, self.max_offset_km - offset, source_margin))

    def get_metadata(self):
        return {**super().get_metadata(), "earth_radius_km": self.earth_radius_km,
                "source_provider": self.provider.get_metadata(),
                "source_lat_deg": self.source_lat_deg, "source_lon_deg": self.source_lon_deg,
                "reference_ecef_km": self.reference_ecef_km.tolist(),
                "normal_ecef": self.normal_ecef.tolist(),
                "reference_height_km": self.reference_height_km,
                "min_offset_km": self.min_offset_km, "max_offset_km": self.max_offset_km,
                "frozen_time_s": self.frozen_time_s}
