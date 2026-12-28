"""Regional IRI2020/FNDA snapshot on WGS84 ellipsoid heights."""

from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from utils import (WGS84_A_KM, WGS84_E2, ecef_to_geodetic, enu_basis_wgs84,
                   geocentric_to_ecef)
from .ne_provider_geocentric import GeocentricNeProvider3D, _hash_value, _scalar_text


def _quintic(height, low, high):
    u = (height - low) / (high - low)
    return u**3 * (10 + u * (-15 + 6 * u)), 30 * u**2 * (1 - u)**2 / (high - low)


class CompositeWGS84NeProvider3D(GeocentricNeProvider3D):
    name = "iri2020_fnda_composite"
    # Only snap coordinate roundoff at closed physical faces.
    _roundoff = np.array([1e-11, 1e-11, 1e-8])

    def __init__(self, path, earth_radius_km: float, *, blend_top_km: float = 160):
        self.earth_radius_km = float(earth_radius_km)
        self.blend_top_km = float(blend_top_km)
        if not np.isfinite(self.earth_radius_km) or self.earth_radius_km <= 0:
            raise ValueError("earth_radius_km must be finite and positive")
        if self.blend_top_km not in (160, 180):
            raise ValueError("blend_top_km must be 160 or 180")
        payload = Path(path).read_bytes()
        with np.load(BytesIO(payload), allow_pickle=False) as data:
            if _scalar_text(data["schema"], "schema") != "iri2020_fnda_wgs84_v1":
                raise ValueError("unsupported composite Ne bundle schema")
            lat, lon, iri_h, fnda_h = [np.asarray(data[key], dtype=float) for key in (
                "latitude_deg", "longitude_deg", "iri_height_km", "fnda_height_km")]
            iri_ne = np.asarray(data["iri_Ne_m3"], dtype=float)
            fnda_log_ne = np.asarray(data["fnda_log10_ne"], dtype=float)
            epoch_utc = _scalar_text(data["epoch_utc"], "epoch_utc")
            source_hashes = json.loads(_scalar_text(data["sha256_json"], "sha256_json"))
            self.vacuum_top_km = float(data["vacuum_top_km"].item())

        for axis in (lat, lon, iri_h, fnda_h):
            if (axis.ndim != 1 or axis.size < 4 or not np.all(np.isfinite(axis))
                    or np.any(np.diff(axis) <= 0)):
                raise ValueError("composite Ne axes must be finite and strictly increasing")
        if not (-90 < lat[0] < lat[-1] < 90 and -180 < lon[0] < lon[-1] < 180):
            raise ValueError("composite Ne requires a regional, non-polar longitude/latitude box")
        if not (0 < iri_h[0] < self.vacuum_top_km < 120 and iri_h[-1] > 180
                and fnda_h[0] == 120 and fnda_h[-1] == 500):
            raise ValueError("invalid IRI/vacuum/FNDA vertical support")
        if (iri_ne.shape != (lat.size, lon.size, iri_h.size)
                or fnda_log_ne.shape != (lat.size, lon.size, fnda_h.size)
                or not np.all(np.isfinite(iri_ne) & (iri_ne > 0))
                or not np.all(np.isfinite(fnda_log_ne) & (fnda_log_ne > -300)
                              & (fnda_log_ne < 300))):
            raise ValueError("composite Ne requires complete, positive source grids")
        if (not epoch_utc.endswith("Z") or "T" not in epoch_utc
                or datetime.fromisoformat(epoch_utc[:-1]).tzinfo is not None):
            raise ValueError("composite Ne epoch must be an ISO UTC datetime ending in Z")
        self.epoch_utc = epoch_utc
        if (not isinstance(source_hashes, dict)
                or set(source_hashes) != {"iri_grid", "fnda_frame", "fnda_manifest"}
                or any(not isinstance(value, str) or len(value) != 64
                       or any(c not in "0123456789abcdef" for c in value)
                       for value in source_hashes.values())):
            raise ValueError("composite Ne source identities must be SHA-256 digests")

        self._bounds = np.array([[lat[0], lat[-1]], [lon[0], lon[-1]], [0, 500]])
        self._bounds.setflags(write=False)
        self.vacuum_bottom_km = float(iri_h[0])
        options = dict(method="cubic", bounds_error=True,
                       solver_args={"rtol": 1e-12, "atol": 0.0})
        self._iri = RegularGridInterpolator((lat, lon, iri_h), np.log10(iri_ne), **options)
        self._fnda = RegularGridInterpolator((lat, lon, fnda_h), fnda_log_ne, **options)
        self._metadata = {
            "name": self.name, "dimensions": "3d", "units": "m^-3",
            "coordinate_system": "wgs84_geodetic",
            "axis_order": "geodetic_latitude,longitude,ellipsoid_height",
            "fnda_datum": "WGS84 working convention from source LOS coordinates",
            "epoch_utc": self.epoch_utc, "earth_radius_km": self.earth_radius_km,
            "latitude_bounds_deg": lat[[0, -1]].tolist(),
            "longitude_bounds_deg": lon[[0, -1]].tolist(),
            "height_bounds_km": [0, 500],
            "source_height_bounds_km": {
                "iri2020": iri_h[[0, -1]].tolist(), "fnda": [120, 500]},
            "vacuum_blend_km": [self.vacuum_bottom_km, self.vacuum_top_km],
            "blend_km": [120, self.blend_top_km],
            "interpolation": "tensor_cubic_log10_ne_quintic_linear_ne_blend",
            "source_hashes": source_hashes, "bundle_sha256": sha256(payload).hexdigest(),
        }
        self._metadata["provider_hash"] = _hash_value(self._metadata)

    def get_metadata(self) -> dict:
        # Do not let callers change nested provenance values on a loaded snapshot.
        return json.loads(json.dumps(self._metadata))

    @staticmethod
    def _source(spline, points, gradient):
        density = 10.0 ** spline(points)
        if not gradient:
            return density, None
        partials = np.column_stack([spline(points, nu=order) for order in (
            (1, 0, 0), (0, 1, 0), (0, 0, 1))])
        return density, np.log(10.0) * density[:, None] * partials

    def sample_geodetic(self, coordinates, *, gradient: bool = False):
        """Sample [..., lat deg, east lon deg, h km], optionally with those partials."""
        points = np.asarray(coordinates, dtype=float)
        if points.ndim == 0 or points.shape[-1] != 3 or not np.all(np.isfinite(points)):
            raise ValueError("geodetic query must contain finite latitude, longitude and height")
        low, high = self._bounds.T
        if np.any((points < low - self._roundoff) | (points > high + self._roundoff)):
            raise ValueError("Ne query is outside the WGS84 composite support")
        p = np.clip(points.reshape(-1, 3), low, high)
        h = p[:, 2]
        density = np.zeros(len(p))
        partials = np.zeros_like(p) if gradient else None

        lower = (h > self.vacuum_bottom_km) & (h <= 120)
        upper = h >= self.blend_top_km
        overlap = (h > 120) & ~upper
        if np.any(lower):
            value, deriv = self._source(self._iri, p[lower], gradient)
            transition = h[lower] < self.vacuum_top_km
            weight, slope = _quintic(h[lower][transition], self.vacuum_bottom_km,
                                     self.vacuum_top_km)
            if gradient:
                deriv[transition] *= weight[:, None]
                deriv[transition, 2] += slope * value[transition]
                partials[lower] = deriv
            value[transition] *= weight
            density[lower] = value
        if np.any(upper):
            value, deriv = self._source(self._fnda, p[upper], gradient)
            density[upper] = value
            if gradient:
                partials[upper] = deriv
        if np.any(overlap):
            iri, d_iri = self._source(self._iri, p[overlap], gradient)
            fnda, d_fnda = self._source(self._fnda, p[overlap], gradient)
            weight, slope = _quintic(h[overlap], 120, self.blend_top_km)
            density[overlap] = (1 - weight) * iri + weight * fnda
            if gradient:
                partials[overlap] = ((1 - weight[:, None]) * d_iri
                                     + weight[:, None] * d_fnda)
                partials[overlap, 2] += (fnda - iri) * slope
        result = density.reshape(points.shape[:-1])
        return (result, partials.reshape(points.shape)) if gradient else result

    def _geodetic_ecef(self, ecef_km, earth_radius_km):
        if float(earth_radius_km) != self.earth_radius_km:
            raise ValueError("ECEF query Earth radius differs from Provider radius")
        point = np.asarray(ecef_km, dtype=float)
        if point.shape != (3,):
            raise ValueError("ecef_km must be a length-3 vector")
        return ecef_to_geodetic(point)

    def get_Ne_ecef(self, ecef_km, earth_radius_km: float, t: float = 0) -> float:
        return float(self.sample_geodetic(self._geodetic_ecef(ecef_km, earth_radius_km)))

    def get_Ne_geocentric(self, lat_deg, lon_deg, height_km, t: float = 0) -> float:
        point = geocentric_to_ecef(lat_deg, lon_deg, height_km, self.earth_radius_km)
        return self.get_Ne_ecef(point, self.earth_radius_km, t=t)

    @staticmethod
    def _km_per_degree(latitude, height):
        phi = np.radians(latitude)
        factor = 1 - WGS84_E2 * np.sin(phi)**2
        prime_vertical = WGS84_A_KM / np.sqrt(factor)
        meridional = prime_vertical * (1 - WGS84_E2) / factor
        return np.radians(1) * np.array([meridional + height,
                                        (prime_vertical + height) * np.cos(phi)])

    def get_grad_Ne_ecef(self, ecef_km, earth_radius_km: float,
                         t: float = 0, step_km: float = 1) -> np.ndarray:
        """Analytic gradient in m^-3 per km, independent of the FD step argument."""
        point = self._geodetic_ecef(ecef_km, earth_radius_km)
        _, partials = self.sample_geodetic(point, gradient=True)
        lat, lon, height = point
        partials[:2] /= self._km_per_degree(lat, height)
        return enu_basis_wgs84(lat, lon) @ partials[[1, 0, 2]]

    def domain_margin_ecef(self, ecef_km, earth_radius_km: float) -> float:
        point = self._geodetic_ecef(ecef_km, earth_radius_km)
        low, high = self._bounds.T
        distance = np.minimum(point - low, high - point)
        distance[np.abs(distance) <= self._roundoff] = 0
        distance[:2] *= self._km_per_degree(point[0], point[2])
        return float(np.min(distance))

    def domain_margin_geocentric(self, lat_deg, lon_deg, height_km) -> float:
        point = geocentric_to_ecef(lat_deg, lon_deg, height_km, self.earth_radius_km)
        return self.domain_margin_ecef(point, self.earth_radius_km)

    def sample_link_plane(self, tx_geocentric, bearing_deg, ground_range_km, height_km,
                          t: float = 0) -> np.ndarray:
        """Sample a geodesic display slice, masking cells outside field support."""
        from pyproj import Geod

        tx = np.asarray(tx_geocentric, dtype=float)
        ranges = np.asarray(ground_range_km, dtype=float)
        heights = np.asarray(height_km, dtype=float)
        if (tx.shape != (3,) or ranges.ndim != 1 or heights.ndim != 1
                or not all(np.all(np.isfinite(v)) for v in (tx, bearing_deg, ranges, heights))):
            raise ValueError("WGS84 station and one-dimensional plot axes must be finite")
        lons, lats, _ = Geod(ellps='WGS84').fwd(np.full_like(ranges, tx[1]),
            np.full_like(ranges, tx[0]), np.full_like(ranges, bearing_deg), 1000 * ranges)
        points = np.empty((ranges.size, heights.size, 3))
        points[:, :, 0] = lats[:, None]
        points[:, :, 1] = lons[:, None]
        points[:, :, 2] = heights[None, :]
        low, high = self._bounds.T
        supported = np.all((points >= low - self._roundoff) & (points <= high + self._roundoff), axis=-1)
        ne = np.full(supported.shape, np.nan)
        ne[supported] = self.sample_geodetic(points[supported])
        return ne
