"""ECEF Appleton-Hartree Hamiltonian core for spherical and WGS84 Earth.

This module deliberately has no local-Cartesian or Earth-flattening entry.
Ground/upper-boundary events and downstream migration belong to C0R-4/C0R-5.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.integrate import DOP853

from config import (AH3D_L2_PROFILE, AH3D_L2_SETTINGS, AH3D_L2_SPATIAL_FD_BASE_KM,
                    ah3d_research_spatial_fd_base_km,
                    AH3D_PLASMA_COEFFICIENT_SI, UPDATE2)
from utils import (
    WGS84_A_KM,
    WGS84_E2,
    WGS84_F,
    ecef_to_geocentric,
    ecef_to_geodetic,
    enu_basis_wgs84,
    geocentric_to_ecef,
    geodetic_to_ecef,
    launch_direction_ecef,
    launch_direction_ecef_wgs84,
)
from .dispersion_ah import (
    C_KM_S,
    AHRoot,
    booker_cutoff_dispersion,
    collisionless_ah_roots,
    collisionless_dispersion_partials,
    dispersion_D,
    select_root,
)
from .ne_provider_geocentric import COORDINATE_SYSTEM, GeocentricNeProvider3D
from .geomagnetic_field_3d import (
    GYRO_MHZ_PER_T,
    ConstantGeomagneticField3D,
)


COORDINATE_MODEL = "geocentric_spherical_ecef"
WGS84_COORDINATE_MODEL = "wgs84_geodetic_ecef"
STATE_SEMANTICS = "r_ecef_km,k_ecef_km^-1,t_group_s"
_COORDINATE_MAPPING_HASH = hashlib.sha256(
    b"C0R-3:geocentric_spherical<->ECEF:R_explicit:v1"
).hexdigest()
_WGS84_AXES_KM = np.array([WGS84_A_KM, WGS84_A_KM, WGS84_A_KM * (1.0 - WGS84_F)])
_GROUND_ROUNDOFF_KM = 1.0e-8
_EVENT_PATH_TOLERANCE_KM = 1.0e-9


class SpatialDerivativeError(RuntimeError):
    """Raised when an ECEF spatial derivative is non-finite or unresolved."""


class _ProviderBoundaryError(ValueError):
    """An integration trial would require a field sample outside its support."""


def _metadata_hash(metadata: dict) -> str:
    return hashlib.sha256(json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), default=str,
    ).encode("utf-8")).hexdigest()


class RefractiveIndexAH3DECEF:
    """Real cold-plasma AH dispersion model queried only in physical ECEF."""

    def __init__(
        self,
        provider: GeocentricNeProvider3D,
        *,
        earth_radius_km: float,
        freq_MHz: float,
        wave_mode: str = "O",
        gyro_MHz: float = 0.0,
        b_ecef_hat=(0.0, 0.0, 1.0),
        geomagnetic_provider=None,
        coordinate_model: str = COORDINATE_MODEL,
        collision_s: float = 0.0,
        near_cutoff_n2: float = 2.0e-2,
        spatial_fd_base_km: float | None = None,
        spatial_fd_scales=(0.5, 1.0, 2.0),
        spatial_fd_stability_rtol: float = 2.0e-2,
        spatial_fd_stability_atol_n2_per_km: float = 2.0e-5,
        integration_profile: str | None = None,
        plasma_coefficient: float | None = None,
        compatibility_mode: str | None = None,
    ):
        if not (hasattr(provider, "get_Ne_ecef")
                and hasattr(provider, "domain_margin_ecef")
                and hasattr(provider, "get_metadata")):
            raise TypeError("provider must implement the physical ECEF Ne contract")
        self.provider = provider
        self.earth_radius_km = float(earth_radius_km)
        self.coordinate_model = str(coordinate_model)
        if self.coordinate_model not in {
                COORDINATE_MODEL, WGS84_COORDINATE_MODEL}:
            raise ValueError("coordinate_model must be spherical ECEF or WGS84 ECEF")
        self.freq_MHz = float(freq_MHz)
        self.wave_mode = str(wave_mode).upper()
        self.gyro_MHz = float(gyro_MHz)
        self.collision_s = float(collision_s)
        self.near_cutoff_n2 = float(near_cutoff_n2)
        if compatibility_mode not in {None, "pharlap_radial_b0"}:
            raise ValueError("unsupported compatibility_mode")
        self.compatibility_mode = compatibility_mode
        compat = UPDATE2["PHARLAP_RADIAL_B0"] if compatibility_mode else {}
        self.plasma_coefficient = float(
            compat.get("plasma_coefficient", AH3D_PLASMA_COEFFICIENT_SI)
            if plasma_coefficient is None else plasma_coefficient)
        if not np.isfinite(self.plasma_coefficient) or self.plasma_coefficient <= 0.0:
            raise ValueError("plasma_coefficient must be finite and positive")
        if spatial_fd_base_km is None:
            spatial_fd_base_km = (compat["spatial_fd_base_km"] if "spatial_fd_base_km" in compat
                                  else ah3d_research_spatial_fd_base_km())
        self.spatial_fd_base_km = float(spatial_fd_base_km)
        self.spatial_fd_scales = tuple(float(value) for value in spatial_fd_scales)
        self.spatial_fd_stability_rtol = float(spatial_fd_stability_rtol)
        self.spatial_fd_stability_atol_n2_per_km = float(
            spatial_fd_stability_atol_n2_per_km)
        self.integration_profile = str(
            UPDATE2.get("AH3D_INTEGRATION_PROFILE", AH3D_L2_PROFILE)
            if integration_profile is None else integration_profile)
        self.omega = 2.0 * np.pi * self.freq_MHz * 1.0e6
        # Use the same exact c as dispersion_D and v_g=-D_k/D_omega.
        self.k0 = self.omega / C_KM_S

        metadata = provider.get_metadata()
        provider_radius = metadata.get("earth_radius_km")
        expected_provider_coordinates = (
            COORDINATE_SYSTEM if self.coordinate_model == COORDINATE_MODEL
            else "wgs84_geodetic")
        if metadata.get("coordinate_system") != expected_provider_coordinates:
            raise ValueError(
                "Provider coordinates do not match the AH3D coordinate model")
        if (self.coordinate_model == COORDINATE_MODEL
                and (provider_radius is None
                     or float(provider_radius) != self.earth_radius_km)):
            raise ValueError("Provider and AH3D Earth radii must match exactly")
        if not np.isfinite(self.freq_MHz) or self.freq_MHz <= 0.0:
            raise ValueError("freq_MHz must be finite and positive")
        if self.wave_mode not in {"O", "X"}:
            raise ValueError("wave_mode must be 'O' or 'X'")
        if not np.isfinite(self.gyro_MHz) or self.gyro_MHz < 0.0:
            raise ValueError("gyro_MHz must be finite and nonnegative")
        if self.collision_s != 0.0:
            raise ValueError(
                "C0R-3 traces the real collisionless dispersion surface; "
                "collisional attenuation is a separate path integral")
        b_hat = np.asarray(b_ecef_hat, dtype=float)
        if b_hat.shape != (3,) or not np.all(np.isfinite(b_hat)):
            raise ValueError("b_ecef_hat must be a finite length-3 ECEF vector")
        b_norm = float(np.linalg.norm(b_hat))
        if b_norm <= 0.0:
            raise ValueError("b_ecef_hat must be nonzero")
        self.b_ecef_hat = b_hat / b_norm
        if geomagnetic_provider is None:
            constant_magnitude_T = self.gyro_MHz / GYRO_MHZ_PER_T
            geomagnetic_provider = ConstantGeomagneticField3D(
                constant_magnitude_T * self.b_ecef_hat)
        if not (hasattr(geomagnetic_provider, "get_B_ecef_T")
                and hasattr(geomagnetic_provider, "get_metadata")):
            raise TypeError(
                "geomagnetic_provider must implement get_B_ecef_T and get_metadata")
        self.geomagnetic_provider = geomagnetic_provider
        if compatibility_mode:
            if (self.coordinate_model != COORDINATE_MODEL or self.earth_radius_km != 6371.0
                    or metadata.get("interpolation") != "radial_hermite"):
                raise ValueError("radial compatibility requires a radial Hermite Provider on the 6371 km sphere")
            if (self.gyro_MHz != 0.0 or self.collision_s != 0.0
                    or not isinstance(geomagnetic_provider, ConstantGeomagneticField3D)
                    or np.any(geomagnetic_provider.b_ecef_T != 0.0)):
                raise ValueError("radial compatibility requires zero constant magnetic field and collisions")
        self.geomagnetic_metadata = geomagnetic_provider.get_metadata()
        self.geomagnetic_provider_hash = str(
            self.geomagnetic_metadata.get(
                "field_hash", _metadata_hash(self.geomagnetic_metadata)))
        if (not np.isfinite(self.spatial_fd_base_km)
                or self.spatial_fd_base_km <= 0.0):
            raise ValueError("spatial_fd_base_km must be finite and positive")
        if (len(self.spatial_fd_scales) < 3
                or any(not np.isfinite(v) or v <= 0.0
                       for v in self.spatial_fd_scales)):
            raise ValueError("spatial_fd_scales requires at least three positive scales")
        if (tuple(sorted(self.spatial_fd_scales)) != self.spatial_fd_scales
                or any(b <= a for a, b in zip(
                    self.spatial_fd_scales, self.spatial_fd_scales[1:]))):
            raise ValueError("spatial_fd_scales must be strictly increasing")
        if (not np.isfinite(self.spatial_fd_stability_rtol)
                or self.spatial_fd_stability_rtol <= 0.0):
            raise ValueError("spatial_fd_stability_rtol must be positive")
        if (not np.isfinite(self.spatial_fd_stability_atol_n2_per_km)
                or self.spatial_fd_stability_atol_n2_per_km <= 0.0):
            raise ValueError("spatial_fd_stability_atol_n2_per_km must be positive")

        self.ground_numerical_pad_km = 0.0
        vacuum_top = getattr(provider, "ground_vacuum_top_km", None)
        if vacuum_top is not None:
            if (self.coordinate_model != WGS84_COORDINATE_MODEL
                    or not np.isfinite(vacuum_top) or vacuum_top <= 0.0
                    or not callable(getattr(provider, "domain_margin_upper_lateral_ecef", None))):
                raise ValueError("numerical ground support requires verified WGS84 vacuum and side/top bounds")
            # One L2 geometric step plus its largest centered spatial offset.
            self.ground_numerical_pad_km = (AH3D_L2_SETTINGS["ds_max_km"]
                                            + 2.0 * AH3D_L2_SPATIAL_FD_BASE_KM)
        self.ground_numerical_query_count = 0
        self.ground_numerical_min_height_km = 0.0

        self.provider_metadata = metadata
        self._wgs84_height_bounds = (metadata.get("height_bounds_km")
                                     if self.coordinate_model == WGS84_COORDINATE_MODEL else None)
        self.provider_hash = str(metadata.get(
            "provider_hash", metadata.get("grid_hash", _metadata_hash(metadata))))
        self.fd_evaluation_count = 0
        self.fd_rejection_count = 0
        self.fd_relative_spread_max = 0.0
        self.fd_absolute_spread_max = 0.0
        self.fd_stability_ratio_max = 0.0
        self.fd_nominal_stability_ratio_max = 0.0
        self.fd_richardson_count = 0
        self.fd_selected_platform_counts = {}
        self.dispersion_omega_min = np.inf
        self.dispersion_omega_max = -np.inf
        self.booker_omega_min = np.inf
        self.booker_omega_max = -np.inf
        self.booker_cutoff_evaluations = 0

    def _Ne(self, ecef_km, t: float = 0.0) -> float:
        point = np.asarray(ecef_km, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError("ECEF position must be a finite length-3 vector")
        value = float(self.provider.get_Ne_ecef(
            point, self.earth_radius_km, t=float(t)))
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("Provider returned non-finite or negative Ne")
        return value

    def _numerical_Ne(self, ecef_km, t: float) -> float:
        if self.ground_numerical_pad_km:
            point = np.asarray(ecef_km, dtype=float)
            if point.shape == (3,) and np.all(np.isfinite(point)):
                scaled = point / _WGS84_AXES_KM
                if np.dot(scaled, scaled) < 1.0:
                    lat, lon, h = ecef_to_geodetic(point)
                    if h < -(self.ground_numerical_pad_km + _GROUND_ROUNDOFF_KM):
                        raise ValueError("query below bounded AH3D numerical ground support")
                    if self._provider_exit_margin(point) < 0.0:
                        raise ValueError("numerical ground query outside the Provider lateral domain")
                    if self._Ne(geodetic_to_ecef(lat, lon, 0.0), t=t) != 0.0:
                        raise ValueError("numerical ground support requires zero surface Ne")
                    if h < -_GROUND_ROUNDOFF_KM:
                        self.ground_numerical_query_count += 1
                        self.ground_numerical_min_height_km = min(self.ground_numerical_min_height_km, h)
                    return 0.0
        return self._Ne(ecef_km, t=t)

    def _magnetic_field(self, ecef_km, t: float = 0.0):
        field = np.asarray(
            self.geomagnetic_provider.get_B_ecef_T(ecef_km, t=t), dtype=float)
        if field.shape != (3,) or not np.all(np.isfinite(field)):
            raise ValueError("Geomagnetic Provider returned an invalid ECEF field")
        magnitude = float(np.linalg.norm(field))
        if magnitude <= 1.0e-18:
            return 0.0, self.b_ecef_hat
        return GYRO_MHZ_PER_T * magnitude, field / magnitude

    def coordinates_from_ecef(self, ecef_km) -> np.ndarray:
        if self.coordinate_model == WGS84_COORDINATE_MODEL:
            return ecef_to_geodetic(ecef_km)
        return ecef_to_geocentric(ecef_km, self.earth_radius_km)

    def position_to_ecef(self, lat_deg, lon_deg, height_km) -> np.ndarray:
        if self.coordinate_model == WGS84_COORDINATE_MODEL:
            return geodetic_to_ecef(lat_deg, lon_deg, height_km)
        return geocentric_to_ecef(
            lat_deg, lon_deg, height_km, self.earth_radius_km)

    def launch_direction(self, lat_deg, lon_deg, elevation_deg,
                         bearing_deg) -> np.ndarray:
        if self.coordinate_model == WGS84_COORDINATE_MODEL:
            return launch_direction_ecef_wgs84(
                lat_deg, lon_deg, elevation_deg, bearing_deg)
        return launch_direction_ecef(
            lat_deg, lon_deg, elevation_deg, bearing_deg,
            self.earth_radius_km)

    def physical_height_km(self, ecef_km) -> float:
        return float(self.coordinates_from_ecef(ecef_km)[2])

    def provider_domain_margin(self, ecef_km) -> float:
        return float(self.provider.domain_margin_ecef(
            ecef_km, self.earth_radius_km))

    def _provider_exit_margin(self, ecef_km) -> float:
        if self.ground_numerical_pad_km:
            return float(self.provider.domain_margin_upper_lateral_ecef(
                ecef_km, self.earth_radius_km))
        return self.provider_domain_margin(ecef_km)

    def roots(self, ecef_km, k_ecef, *, omega=None, t: float = 0.0):
        frequency = self.omega if omega is None else omega
        density, gyro_MHz, b_hat = self._medium(ecef_km, t)
        return collisionless_ah_roots(
            frequency, density, k_ecef, b_hat, gyro_MHz, self.plasma_coefficient)

    def _query_margin(self, point):
        margin = self._provider_exit_margin(point)
        if margin == 0.0 and self._wgs84_height_bounds is not None:
            # A provider may report zero throughout its roundoff band.
            # Resolve trial geometry more tightly before querying either field.
            bottom, top = self._wgs84_height_bounds
            height = self.physical_height_km(point)
            if height > top + 1.0e-10 or (
                    not self.ground_numerical_pad_km and height < bottom - 1.0e-10):
                return min(height - bottom, top - height)
        return margin

    def _medium(self, point, t):
        if self._wgs84_height_bounds is not None and self._query_margin(point) < 0.0:
            raise _ProviderBoundaryError("ECEF field query outside WGS84 Provider support")
        density = self._numerical_Ne(point, t=t)
        gyro_MHz, b_hat = self._magnetic_field(point, t=t)
        return density, gyro_MHz, b_hat

    def _booker_cutoff_p(self, state, t):
        k = state[3:6]
        q2 = float(k @ k) / self.k0**2
        if self.wave_mode != "O" or q2 > 0.25:
            return None
        density, gyro, _ = self._medium(state[:3], t)
        f_hz = self.omega/(2*np.pi)
        x = self.plasma_coefficient*density / (f_hz*f_hz)
        y = gyro*1e6/f_hz
        if not 0 < y < 1:
            return None
        p = 1-x
        gap = min(x/(1-y)-1, 1-x/(1+y))
        # The two transverse eigenvalues stay separated from zero even after
        # perturbing the dielectric matrix by the wave-normal term (norm q²).
        return p if max(abs(p), q2) <= 0.25*gap else None

    def _booker_dispersion(self, state, omega, t):
        density, gyro, b_hat = self._medium(state[:3], t)
        return booker_cutoff_dispersion(
            omega, state[3:6], density, b_hat, gyro, self.plasma_coefficient)

    def _momentum_frequency_partials(self, state, t, *, booker=False):
        density, gyro_MHz, b_hat = self._medium(state[:3], t)
        if booker:
            _, dk, dw = booker_cutoff_dispersion(
                self.omega, state[3:6], density, b_hat, gyro_MHz, self.plasma_coefficient)
        else:
            dk, dw = collisionless_dispersion_partials(
                state[3:6], self.omega, density, b_hat, gyro_MHz,
                self.plasma_coefficient, self.wave_mode)
        if not np.all(np.isfinite(dk)) or not np.isfinite(dw) or abs(dw) < 1.0e-20:
            raise ValueError("non-finite or singular AH dispersion derivative")
        if booker:
            self.booker_omega_min = min(dw, self.booker_omega_min)
            self.booker_omega_max = max(dw, self.booker_omega_max)
        else:
            self.dispersion_omega_min = min(dw, self.dispersion_omega_min)
            self.dispersion_omega_max = max(dw, self.dispersion_omega_max)
        return dk, dw

    def root(self, ecef_km, k_ecef, *, omega=None, t: float = 0.0) -> AHRoot:
        return select_root(
            self.roots(ecef_km, k_ecef, omega=omega, t=t),
            self.wave_mode, near_cutoff_n2=self.near_cutoff_n2,
        )

    def n2_raw(self, ecef_km, k_ecef, *, omega=None, t: float = 0.0) -> float:
        root = self.root(ecef_km, k_ecef, omega=omega, t=t)
        if not np.isfinite(root.n2.real) or abs(root.n2.imag) > 1.0e-10:
            raise ValueError("AH root is not a finite real propagation root")
        return float(root.n2.real)

    def metadata(self) -> dict:
        return {
            "plasma_coefficient": self.plasma_coefficient,
            "compatibility_mode": self.compatibility_mode,
            "compatibility_scope": "continuous_radial_B0_collisionless" if self.compatibility_mode else None,
            "coordinate_model": self.coordinate_model,
            "state_semantics": STATE_SEMANTICS,
            "earth_model": (
                "WGS84" if self.coordinate_model == WGS84_COORDINATE_MODEL
                else "sphere"),
            "earth_radius_km": self.earth_radius_km,
            "frequency_MHz": self.freq_MHz,
            "branch_id": self.wave_mode,
            "gyrofrequency_MHz": self.gyro_MHz,
            "b_field_coordinates": self.geomagnetic_metadata.get(
                "coordinate_system", "ecef"),
            "b_ecef_hat": self.b_ecef_hat.tolist(),
            "geomagnetic_provider": self.geomagnetic_metadata,
            "geomagnetic_provider_hash": self.geomagnetic_provider_hash,
            "collision_frequency_s^-1": self.collision_s,
            "hamiltonian": "D=|k_ecef|^2-(omega/c)^2*n_AH^2",
            "spatial_derivative": "multiscale_ECEF_centered_or_second_order_inward_with_smooth_refinement",
            "spatial_fd_base_km": self.spatial_fd_base_km,
            "spatial_fd_scales": list(self.spatial_fd_scales),
            "spatial_fd_stability_rtol": self.spatial_fd_stability_rtol,
            "spatial_fd_stability_atol_n2_per_km": (
                self.spatial_fd_stability_atol_n2_per_km),
            "provider_hash": self.provider_hash,
            "coordinate_mapping_hash": (
                _metadata_hash({
                    "coordinate_model": self.coordinate_model,
                    "mapping": "analytic_ECEF",
                }) if self.coordinate_model == WGS84_COORDINATE_MODEL
                else _COORDINATE_MAPPING_HASH),
        }


def hamiltonian_ah3d_ecef(state, model: RefractiveIndexAH3DECEF,
                          *, omega=None, t: float = 0.0, _booker_chart=False) -> float:
    """Return D=|k|^2-(omega/c)^2*n_AH^2 in one ECEF basis."""
    value = np.asarray(state, dtype=float)
    if value.ndim != 1 or value.size not in (6, 7) or not np.all(np.isfinite(value)):
        raise ValueError("state must be a finite ECEF vector of length 6 or 7")
    angular_frequency = model.omega if omega is None else omega
    if _booker_chart:
        return model._booker_dispersion(value, angular_frequency, t)[0]
    n2 = model.n2_raw(value[:3], value[3:6], omega=angular_frequency, t=t)
    result = dispersion_D(value[3:6], angular_frequency, n2)
    if not np.isfinite(result.real) or abs(result.imag) > 1.0e-10:
        raise ValueError("Hamiltonian is not finite and real")
    return float(result.real)


def hamiltonian_residual_ah3d_ecef(state, model, *, t: float = 0.0, _booker_chart=False) -> float:
    return abs(hamiltonian_ah3d_ecef(state, model, t=t, _booker_chart=_booker_chart)) / max(
        model.k0 * model.k0, 1.0e-30)


def _angular_dispersion_in_cutoff_chart(state, model, t):
    k = state[3:6]
    norm = float(np.linalg.norm(k))
    density, _, b_hat = model._medium(state[:3], t)
    f_hz = model.omega/(2*np.pi)
    p = 1 - model.plasma_coefficient*density / (f_hz*f_hz)
    eps = np.finfo(float).eps
    if ((norm <= 1.0e-30 and abs(p) <= 32*eps)
            or (p == 0 and np.linalg.norm(np.cross(k, b_hat)) <= 8*eps*norm)):
        # At the longitudinal cutoff only the dielectric-matrix shell has a
        # unique local value. A vanishing multiplier cannot certify angular D.
        return None
    return hamiltonian_ah3d_ecef(state, model, t=t)


def _inward_ecef_stencil_basis(model, point, step):
    coordinates = model.coordinates_from_ecef(point)
    lat, lon, height = coordinates
    phi = np.radians(lat)
    curvature_factor = 1.0 - WGS84_E2 * np.sin(phi)**2
    prime_vertical = WGS84_A_KM / np.sqrt(curvature_factor)
    meridional = prime_vertical * (1.0 - WGS84_E2) / curvature_factor
    scales = ((meridional + height)*np.pi/180,
              (prime_vertical + height)*np.cos(phi)*np.pi/180, 1.0)
    basis = enu_basis_wgs84(lat, lon).T[[1, 0, 2]]
    signs = np.zeros(3)
    for axis, key in enumerate(("latitude_bounds_deg", "longitude_bounds_deg", "height_bounds_km")):
        bounds = model.provider_metadata.get(key)
        if bounds is None or (axis == 2 and model.ground_numerical_pad_km
                              and height - bounds[0] < bounds[1] - height):
            continue
        lower, upper = bounds
        low_distance = (coordinates[axis] - lower)*scales[axis]
        high_distance = (upper - coordinates[axis])*scales[axis]
        if min(low_distance, high_distance) <= 2*step:
            signs[axis] = 1 if low_distance < high_distance else -1
    if not np.any(signs):
        raise ValueError("no declared WGS84 inward face for the spatial stencil")
    inward = signs @ basis
    directions = np.where(signs == 0, 1, signs)[:, None]*basis + 0.5*inward
    return directions / np.linalg.norm(directions, axis=1)[:, None]


def spatial_gradient_ah3d_ecef(state, model: RefractiveIndexAH3DECEF,
                               *, t: float = 0.0, _booker_chart=False):
    """Resolve D_r on a multiscale platform using only in-domain samples."""
    value = np.asarray(state, dtype=float)
    center = None
    used_one_sided = False
    steps = tuple(model.spatial_fd_base_km * scale for scale in model.spatial_fd_scales)
    edge = (model._wgs84_height_bounds is not None
            and model._query_margin(value[:3]) <= 2*steps[-1])
    directions = np.eye(3)
    tilted = False

    def hamiltonian(sample):
        return hamiltonian_ah3d_ecef(sample, model, t=t, _booker_chart=_booker_chart)

    def estimate(step):
        nonlocal center, used_one_sided
        gradient = np.empty(3, dtype=float)
        for axis, direction in enumerate(directions):
            plus = value.copy()
            minus = value.copy()
            offset = step*direction
            plus[:3] += offset
            minus[:3] -= offset
            if edge:
                plus_ok = model._query_margin(plus[:3]) >= 0.0
                minus_ok = model._query_margin(minus[:3]) >= 0.0
                if not (plus_ok and minus_ok):
                    used_one_sided = True
                    sign = 1 if plus_ok else -1
                    near = plus if plus_ok else minus
                    far = near.copy()
                    far[:3] += sign * offset
                    if not (plus_ok or minus_ok) or model._query_margin(far[:3]) < 0.0:
                        raise ValueError("no in-domain second-order ECEF spatial stencil")
                    if center is None:
                        center = hamiltonian(value)
                    f_near = hamiltonian(near)
                    f_far = hamiltonian(far)
                    gradient[axis] = sign * (4*(f_near-center) - (f_far-center)) / (2*step)
                    continue
            gradient[axis] = (hamiltonian(plus) - hamiltonian(minus)) / (2*step)
        return np.linalg.solve(directions, gradient) if tilted else gradient

    def spread_metrics(values):
        middle = np.median(values, axis=0)
        spread = float(np.max(np.linalg.norm(values - middle, axis=1)))
        length = float(np.linalg.norm(middle))
        limit = (model.spatial_fd_stability_rtol * length
                 + model.k0**2 * model.spatial_fd_stability_atol_n2_per_km)
        return middle, spread, spread / max(length, model.k0**2 * 1.0e-12), limit

    def quadratic_truncation(coarse, middle, fine):
        large = coarse - middle
        small = middle - fine
        return np.linalg.norm(large - 4*small) <= 0.05*np.linalg.norm(large)

    try:
        if edge:
            origin = value[:3]
            for direction in directions:
                offset = steps[-1]*direction
                plus = model._query_margin(origin + offset) >= 0.0
                minus = model._query_margin(origin - offset) >= 0.0
                if not ((plus and minus)
                        or (plus and model._query_margin(origin + 2*offset) >= 0.0)
                        or (minus and model._query_margin(origin - 2*offset) >= 0.0)):
                    # Straight probes tangent to a curved face can both leave
                    # the field. Tilt the basis into every nearby active face.
                    directions = _inward_ecef_stencil_basis(model, origin, steps[-1])
                    tilted = True
                    break
        estimates = np.asarray([estimate(step) for step in steps])
    except (ValueError, FloatingPointError) as exc:
        model.fd_rejection_count += 1
        raise SpatialDerivativeError(
            f"ECEF spatial difference crossed an invalid Provider/dispersion domain: {exc}"
        ) from exc
    model.fd_evaluation_count += 1
    if not np.all(np.isfinite(estimates)):
        model.fd_rejection_count += 1
        raise SpatialDerivativeError("non-finite ECEF spatial derivative")
    platforms = [spread_metrics(estimates[start:start + 3])
                 for start in range(len(estimates) - 2)]
    selected_start, result = min(enumerate(platforms), key=lambda item: item[1][2])
    reference, selected_spread, relative_spread, stability_limit = result
    selected_steps = steps[selected_start:selected_start + 3]
    nominal_ratio = selected_spread / stability_limit
    model.fd_nominal_stability_ratio_max = max(model.fd_nominal_stability_ratio_max, nominal_ratio)
    refinement = None
    if (nominal_ratio > 1.0 and not used_one_sided
            and selected_steps[0]*2 == selected_steps[1] == selected_steps[2]*0.5):
        fine, middle, coarse = estimates[selected_start:selected_start + 3]
        if quadratic_truncation(coarse, middle, fine):
            half_step = selected_steps[0]*0.5
            try:
                finer = estimate(half_step)
            except (ValueError, FloatingPointError):
                finer = None
            if (finer is not None and np.all(np.isfinite(finer)) and not used_one_sided
                    and quadratic_truncation(middle, fine, finer)):
                levels = np.array([finer, fine, middle, coarse])
                corrected = (4*levels[:-1] - levels[1:]) / 3
                result = spread_metrics(corrected)
                if result[1] <= result[3]:
                    reference, selected_spread, relative_spread, stability_limit = result
                    selected_steps = (half_step, *selected_steps)
                    model.fd_richardson_count += 1
                    refinement = {"extra_step_km": half_step, "extra_estimate": finer,
                                  "corrected_estimates": corrected}
    if selected_spread > stability_limit and not used_one_sided and steps[1] == 2*steps[0]:
        # A C1 grid knot can break Richardson scaling before the local derivative is resolved.
        finer_steps = (0.25*steps[0], 0.5*steps[0])
        try:
            finer = np.asarray([estimate(step) for step in finer_steps])
        except (ValueError, FloatingPointError):
            finer = None
        if finer is not None and np.all(np.isfinite(finer)) and not used_one_sided:
            steps = (*finer_steps, *steps)
            estimates = np.vstack((finer, estimates))
            platforms = [spread_metrics(estimates[index:index + 3]) for index in (0, 1)]
            index, result = min(enumerate(platforms), key=lambda item: item[1][1]/item[1][3])
            if result[1] <= result[3]:
                reference, selected_spread, relative_spread, stability_limit = result
                selected_steps = steps[index:index + 3]

    model.fd_relative_spread_max = max(
        model.fd_relative_spread_max, float(relative_spread))
    model.fd_absolute_spread_max = max(
        model.fd_absolute_spread_max, selected_spread)
    stability_ratio = selected_spread / stability_limit
    model.fd_stability_ratio_max = max(
        model.fd_stability_ratio_max, float(stability_ratio))
    model.fd_selected_platform_counts[selected_steps] = (
        model.fd_selected_platform_counts.get(selected_steps, 0) + 1)
    if stability_ratio > 1.0:
        model.fd_rejection_count += 1
        raise SpatialDerivativeError(
            "no stable multiscale ECEF spatial-difference platform: "
            f"relative_spread={relative_spread:.6g}, "
            f"absolute_spread={selected_spread:.6g}, "
            f"combined_limit={stability_limit:.6g}")
    return reference, {
        "steps_km": list(steps),
        "selected_steps_km": list(selected_steps),
        "relative_spread": relative_spread,
        "absolute_spread": selected_spread,
        "stability_ratio": stability_ratio,
        "nominal_stability_ratio": nominal_ratio,
        "richardson_refined": refinement is not None,
        "refinement": refinement,
        "estimates": estimates,
    }


def dispersion_gradients_ah3d_ecef(state, model: RefractiveIndexAH3DECEF,
                                    *, t: float = 0.0):
    value = np.asarray(state, dtype=float)
    grad_r, diagnostics = spatial_gradient_ah3d_ecef(value, model, t=t)
    grad_k, grad_omega = model._momentum_frequency_partials(value, t)
    return grad_r, grad_k, grad_omega, diagnostics


def group_velocity_ah3d_ecef(state, model: RefractiveIndexAH3DECEF,
                              *, t: float = 0.0, _booker_chart=False) -> np.ndarray:
    grad_k, grad_omega = model._momentum_frequency_partials(
        np.asarray(state, dtype=float), t, booker=_booker_chart)
    velocity = -grad_k / grad_omega
    if not np.all(np.isfinite(velocity)):
        raise ValueError("non-finite group velocity")
    return velocity


def ah3d_ecef_rhs(path_km: float, state, model: RefractiveIndexAH3DECEF,
                   *, medium_time_s: float = 0.0) -> np.ndarray:
    """Hamilton equations normalized to ECEF physical geometric arclength."""
    del path_km
    root = model.root(state[:3], state[3:6], t=medium_time_s)
    if root.status not in {"ok", "near_cutoff"}:
        raise ValueError(f"non-propagating AH branch: {root.status}")
    return _ray_derivatives(state, model, medium_time_s, group_parameter=False)


def _ray_derivatives(state, model, medium_time_s, *, group_parameter, booker=False):
    # Check the trial centre before any offset sample, including dense-output stages.
    grad_k, grad_omega = model._momentum_frequency_partials(state, medium_time_s, booker=booker)
    grad_r, _ = spatial_gradient_ah3d_ecef(state[:7], model, t=medium_time_s, _booker_chart=booker)
    velocity = -grad_k / grad_omega
    momentum_rate = grad_r / grad_omega
    speed = float(np.linalg.norm(velocity))
    if group_parameter:
        return np.r_[velocity / C_KM_S, momentum_rate / C_KM_S,
                     1.0 / C_KM_S, speed / C_KM_S]
    if not np.isfinite(speed) or speed <= 0.0:
        raise ValueError("non-positive AH group speed")
    return np.r_[velocity / speed, momentum_rate / speed, 1.0 / speed]


def project_dispersion_ah3d_ecef(state, model: RefractiveIndexAH3DECEF,
                                  *, t: float = 0.0, tolerance: float = 1.0e-10,
                                  max_iterations: int = 6, _booker_chart=False):
    """Apply the minimum k-space correction along D_k to restore D=0."""
    projected = np.asarray(state, dtype=float).copy()
    correction_total = 0.0
    for _ in range(int(max_iterations)):
        if _booker_chart and model._booker_cutoff_p(projected, t) is None:
            break
        residual = hamiltonian_ah3d_ecef(projected, model, t=t, _booker_chart=_booker_chart)
        gradient_booker = _booker_chart
        if abs(residual) / max(model.k0**2, 1.0e-30) <= tolerance:
            angular = _angular_dispersion_in_cutoff_chart(projected, model, t) if _booker_chart else None
            if angular is None or abs(angular) <= 1.0e-10*model.k0**2:
                return projected, correction_total, True
            residual = angular
            gradient_booker = False
        grad_k, _ = model._momentum_frequency_partials(projected, t, booker=gradient_booker)
        norm2 = float(np.dot(grad_k, grad_k))
        if not np.isfinite(norm2) or norm2 <= 1.0e-24:
            break
        correction = -residual * grad_k / norm2
        projected[3:6] += correction
        correction_total += float(np.linalg.norm(correction))
    return projected, correction_total, False


def _integration_profile(name: str) -> dict:
    profiles = UPDATE2.get("AH3D_INTEGRATION", {})
    if name not in profiles:
        raise ValueError(f"unknown AH3D integration profile: {name}")
    settings = dict(profiles[name])
    if ("atol_k" in settings) == ("atol_p" in settings):
        raise ValueError("integration profile must specify exactly one of atol_k and atol_p")
    for key in ("rtol", "atol_r_km", "ds_min_km", "ds_max_km",
                "atol_k" if "atol_k" in settings else "atol_p"):
        try:
            value = float(settings[key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid integration profile setting: {key}") from exc
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"integration profile {key} must be finite and positive")
        settings[key] = value
    if settings["ds_min_km"] > settings["ds_max_km"]:
        raise ValueError("integration profile ds_min_km exceeds ds_max_km")
    return settings


def launch_state_ah3d_ecef(
    model: RefractiveIndexAH3DECEF,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    tx_height_km: float,
    elevation_deg: float,
    bearing_deg: float,
    medium_time_s: float = 0.0,
) -> np.ndarray:
    position = model.position_to_ecef(
        tx_lat_deg, tx_lon_deg, tx_height_km)
    if model.ground_numerical_pad_km and float(tx_height_km) < 0.0:
        raise ValueError("TX physical height is below the WGS84 ground")
    direction = model.launch_direction(
        tx_lat_deg, tx_lon_deg, elevation_deg, bearing_deg)
    root = model.root(position, direction, t=medium_time_s)
    if root.status not in {"ok", "near_cutoff"} or root.n2.real <= 0.0:
        raise ValueError(f"invalid launch dispersion: {root.status}")
    state = np.r_[position, model.k0 * np.sqrt(root.n2.real) * direction, 0.0]
    if model.compatibility_mode:
        residual = abs(np.dot(state[3:6], state[3:6]) / model.k0**2
                       - model.n2_raw(position, state[3:6], t=medium_time_s))
        if not np.isfinite(residual) or residual > 1.0e-10:
            raise ValueError("initial normalized dispersion residual exceeds 1e-10")
    return state


def _physical_height_km(state, model: RefractiveIndexAH3DECEF) -> float:
    return model.physical_height_km(np.asarray(state)[:3])


def _radial_group_velocity(state, model, medium_time_s: float, *, booker=False) -> float:
    return float(np.dot(group_velocity_ah3d_ecef(state, model, t=medium_time_s, _booker_chart=booker),
                        _vertical_direction(state, model)))


def _vertical_direction(state, model):
    position = np.asarray(state)[:3]
    if model.coordinate_model == WGS84_COORDINATE_MODEL:
        lat, lon, _ = ecef_to_geodetic(position)
        return enu_basis_wgs84(float(lat), float(lon))[:, 2]
    return position / np.linalg.norm(position)


def _locate_dense_event(dense, lo: float, hi: float, event_value,
                        *, tolerance_km: float = _EVENT_PATH_TOLERANCE_KM,
                        inside_endpoint: bool = False, geometric_path_index=None):
    flo = float(event_value(dense(lo)))
    fhi = float(event_value(dense(hi)))
    if not (np.isfinite(flo) or np.isinf(flo)) or not np.isfinite(fhi):
        raise ValueError("event bracket is non-finite")
    if flo < 0.0 or fhi > 0.0:
        raise ValueError("event bracket does not cross from inside/above to outside/below")
    while hi - lo > tolerance_km:
        mid = 0.5 * (lo + hi)
        fmid = float(event_value(dense(mid)))
        if not (np.isfinite(fmid) or np.isinf(fmid)):
            raise ValueError("event function became non-finite")
        if fmid >= 0.0:
            lo = mid
        else:
            hi = mid
    path = lo if inside_endpoint else 0.5 * (lo + hi)
    width = (hi - lo if geometric_path_index is None else
             abs(dense(hi)[geometric_path_index] - dense(lo)[geometric_path_index]))
    return path, np.asarray(dense(path), dtype=float), width


def _finish_bounded_event(state, path, length, model, height_stop, left_ground, time):
    """Close a rejected in-domain step with a sub-tolerance one-sided segment."""
    cap = min(_EVENT_PATH_TOLERANCE_KM, length - path)
    if cap <= 0 or model._query_margin(state[:3]) > 2*cap:
        return None
    booker = model._booker_cutoff_p(state, time) is not None
    velocity = group_velocity_ah3d_ecef(state, model, t=time, _booker_chart=booker)
    speed = float(np.linalg.norm(velocity))
    if speed <= 1.0e-4*C_KM_S:
        return None   # At a vanishing group speed the boundary may be a turn.
    vertical_fraction = float(np.dot(velocity / speed, _vertical_direction(state, model)))
    rate = _ray_derivatives(state, model, time, group_parameter=False, booker=booker)

    def final_segment(offset):
        return state + offset * rate

    candidates = []
    margins = [("grid_exit", lambda y: model._query_margin(y[:3]))]
    if vertical_fraction > 1.0e-4:
        margins.insert(0, ("upper_boundary", lambda y: height_stop - _physical_height_km(y, model)))
    if left_ground and vertical_fraction < -1.0e-4:
        margins.insert(0, ("ground", lambda y: _physical_height_km(y, model)))
    for event, margin in margins:
        if margin(state) >= 0.0 and margin(final_segment(cap)) < 0.0:
            offset, end, bracket = _locate_dense_event(
                final_segment, 0.0, cap, margin, tolerance_km=cap / 32,
                inside_endpoint=True)
            candidates.append((event, (path + offset, end, bracket)))
    if not candidates:
        return None
    terminal = min(candidates, key=lambda item: item[1][0])
    offset = terminal[1][0] - path
    middle = final_segment(offset / 2)
    middle_rate = _ray_derivatives(middle, model, time, group_parameter=False,
                                   booker=model._booker_cutoff_p(middle, time) is not None)
    drift_error = float(offset * np.linalg.norm(middle_rate[:3] - rate[:3]))
    if (drift_error > cap / 32
            or (terminal[0] == "upper_boundary"
                and middle_rate[:3] @ _vertical_direction(state, model) <= 1.0e-4)):
        return None
    return terminal, drift_error


def integrate_fixed_path_ah3d_ecef(
    model: RefractiveIndexAH3DECEF,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    tx_height_km: float,
    elevation_deg: float,
    bearing_deg: float,
    path_length_km: float,
    medium_time_s: float = 0.0,
    profile: str | None = None,
    h_stop_km: float | None = None,
    stop_on_physical_events: bool = False,
    apply_dispersion_projection: bool = True,
) -> dict:
    """Integrate physical arclength, optionally stopping on C0R-4 events."""
    length = float(path_length_km)
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError("path_length_km must be finite and positive")
    profile_name = str(model.integration_profile if profile is None else profile)
    settings = _integration_profile(profile_name)
    booker_residual_max = 0.0
    angular_residual_max = 0.0
    axial_chart_samples = 0
    def uses_booker(state):
        return model._booker_cutoff_p(state, medium_time_s) is not None

    def residual_at(state):
        nonlocal booker_residual_max, angular_residual_max, axial_chart_samples
        booker = uses_booker(state)
        residual = hamiltonian_residual_ah3d_ecef(state, model, t=medium_time_s, _booker_chart=booker)
        if not booker:
            angular_residual_max = max(angular_residual_max, residual)
            return residual
        booker_residual_max = max(booker_residual_max, residual)
        angular = _angular_dispersion_in_cutoff_chart(state, model, medium_time_s)
        if angular is None:
            axial_chart_samples += 1
            return residual
        angular = abs(angular) / model.k0**2
        angular_residual_max = max(angular_residual_max, angular)
        return max(residual, angular)

    def project_at(state, *, turning=False):
        booker = uses_booker(state)
        stationary_cutoff = (booker and turning
                             and state[3:6] @ state[3:6] <= 1.0e-10*model.k0**2
                             and np.linalg.norm(group_velocity_ah3d_ecef(
                                 state, model, t=medium_time_s, _booker_chart=True)) <= 1.0e-8*C_KM_S)
        return project_dispersion_ah3d_ecef(
            state, model, t=medium_time_s,
            tolerance=1.0e-14 if booker and not stationary_cutoff else 1.0e-10,
            _booker_chart=booker)

    def radial_at(state):
        return _radial_group_velocity(state, model, medium_time_s, booker=uses_booker(state))

    initial = launch_state_ah3d_ecef(
        model, tx_lat_deg=tx_lat_deg, tx_lon_deg=tx_lon_deg,
        tx_height_km=tx_height_km, elevation_deg=elevation_deg,
        bearing_deg=bearing_deg, medium_time_s=medium_time_s)
    departure_tolerance_km = 1.0e-6
    if stop_on_physical_events:
        if h_stop_km is None or not np.isfinite(float(h_stop_km)):
            raise ValueError("h_stop_km must be finite for physical-event tracing")
        h_stop_km = float(h_stop_km)
        if h_stop_km <= float(tx_height_km):
            raise ValueError("h_stop_km must exceed TX physical height")
        if model.provider_domain_margin(initial[:3]) < 0.0:
            raise ValueError("TX is outside the Provider domain")
        initial_radial_velocity = radial_at(initial)
        if (float(tx_height_km) <= departure_tolerance_km
                and (initial_radial_velocity <= 0.0 or (
                    model.ground_numerical_pad_km and float(elevation_deg) <= 0.0))):
            raise ValueError("surface launch must initially depart outward")
    atol_k = (float(settings["atol_k"]) if "atol_k" in settings
              else float(model.k0 * settings["atol_p"]))
    if not np.isfinite(atol_k) or atol_k <= 0.0:
        raise ValueError("resolved wavevector tolerance must be finite and positive")
    atol = np.array(
        [settings["atol_r_km"]] * 3 + [atol_k] * 3 + [1.0e-12])

    initial_velocity = group_velocity_ah3d_ecef(
        initial, model, t=medium_time_s, _booker_chart=uses_booker(initial))
    group_parameter = np.linalg.norm(initial_velocity) < 0.10*C_KM_S
    maximum_step = float(settings["ds_max_km"])
    first_step = min(float(settings["ds_min_km"]), length)
    solver = None
    retired_evaluations = 0
    group_parameter_entries = int(group_parameter)
    boundary_trial_rejections = 0
    states = [initial.copy()]
    paths = [0.0]
    residual_max = residual_at(initial)
    projection_max = 0.0
    accepted = 0
    termination = ("max_path" if stop_on_physical_events
                   else "fixed_geometric_path_completed")
    failure = None
    event_records = []
    event_error_max = 0.0
    turning_count = 0
    apex_state = None
    apex_path = None
    left_ground = float(tx_height_km) > departure_tolerance_km
    previous_height = _physical_height_km(initial, model)
    previous_margin = model._provider_exit_margin(initial[:3])
    previous_radial_velocity = radial_at(initial)

    def rhs(_, state):
        booker = uses_booker(state)
        model.booker_cutoff_evaluations += int(booker)
        return _ray_derivatives(state, model, medium_time_s,
                                group_parameter=group_parameter, booker=booker)

    def start_solver(state, path, step, step_limit):
        nonlocal retired_evaluations
        if solver is not None:
            retired_evaluations += solver.nfev
        parameter = C_KM_S * state[6] if group_parameter else path
        bound = np.inf if group_parameter else length
        sample = np.r_[state[:7], path] if group_parameter else state[:7].copy()
        absolute = np.r_[atol, settings["atol_r_km"]] if group_parameter else atol
        return DOP853(rhs, parameter, sample, bound,
                      rtol=float(settings["rtol"]), atol=absolute,
                      first_step=min(step, bound - parameter), max_step=step_limit)

    def record_terminal(terminal, localization, linear_drift_estimate_km=None):
        nonlocal event_error_max, projection_max, residual_max, termination, failure
        event_name, (path, state, error) = terminal
        if apply_dispersion_projection:
            state, correction, ok = project_at(state)
            projection_max = max(projection_max, correction)
            if not ok:
                termination = "constraint_failed"
                failure = f"D=0 projection failed at {event_name} event"
                return
        residual = residual_at(state)
        velocity = group_velocity_ah3d_ecef(state, model, t=medium_time_s, _booker_chart=uses_booker(state))
        radial = float(velocity @ _vertical_direction(state, model))
        if ((event_name == "upper_boundary" and radial <= 0.0)
                or (event_name == "ground" and radial >= 0.0)):
            raise ValueError(f"group velocity does not cross the {event_name} event outward")
        event_error_max = max(event_error_max, float(error))
        residual_max = max(residual_max, residual)
        event_records.append({
            "event": event_name,
            "geom_path_km": float(path),
            "localization_bracket_km": float(error),
            "localization_method": localization,
            "localization_step_limit_km": (_EVENT_PATH_TOLERANCE_KM
                                           if localization == "bounded_internal_limit" else None),
            "linear_drift_estimate_km": linear_drift_estimate_km,
            "physical_height_km": _physical_height_km(state, model),
            "radial_group_velocity_km_s": radial,
            "group_velocity_ecef_km_s": velocity.tolist(),
            "group_path_km": float(C_KM_S * state[6]),
            "hamiltonian_residual": residual,
            "direction": {"ground": "descending", "upper_boundary": "outward",
                          "grid_exit": "provider_domain_exit", "max_path": "path_limit",
                          "fixed_geometric_path_completed": "path_limit"}[event_name],
        })
        if path > paths[-1]:
            states.append(state.copy())
            paths.append(float(path))
        else:
            states[-1] = state.copy()
        termination = event_name

    try:
        solver = start_solver(initial, 0.0, first_step, maximum_step)
        while solver.status == "running":
            parameter_previous = float(solver.t)
            path_previous = paths[-1]
            try:
                solver.step()
                dense = solver.dense_output() if solver.status != "failed" else None
            except _ProviderBoundaryError:
                if not stop_on_physical_events:
                    raise
                boundary_trial_rejections += 1
                finish = _finish_bounded_event(
                    states[-1], paths[-1], length, model, h_stop_km, left_ground, medium_time_s)
                if finish is not None:
                    terminal, drift = finish
                    record_terminal(terminal, "bounded_internal_limit", drift)
                    break
                trial = solver.t - parameter_previous
                if trial <= 0:
                    trial = min(solver.max_step, solver.h_abs)
                retry_step = 0.5 * trial
                if retry_step < max(2.0e-12, 10.0*np.spacing(parameter_previous)):
                    raise ValueError("field boundary could not be reached with a resolved direction")
                solver = start_solver(states[-1], paths[-1], retry_step, retry_step)
                continue
            if solver.status == "failed" or not np.all(np.isfinite(solver.y)):
                termination = "integration_failed"
                failure = "DOP853 failed or returned a non-finite state"
                break
            if apply_dispersion_projection:
                projected, correction, ok = project_at(solver.y[:7])
                projection_max = max(projection_max, correction)
                if not ok:
                    termination = "constraint_failed"
                    failure = "D=0 projection did not converge"
                    break
                if correction > 0.0:
                    solver.y[:7] = projected
                    solver.f = rhs(solver.t, solver.y)
            current = solver.y[:7].copy()
            current_path = float(solver.y[7] if group_parameter else solver.t)
            booker_p = model._booker_cutoff_p(current, medium_time_s)
            if booker_p is not None:
                if (booker_p < -1.0e-12 or (booker_p < 0
                        and current[3:6] @ current[3:6] > 1.0e-10*model.k0**2
                        and _angular_dispersion_in_cutoff_chart(current, model, medium_time_s) is not None)):
                    raise ValueError("Booker O cutoff step was accepted on the evanescent side")
            else:
                root = model.root(current[:3], current[3:6], t=medium_time_s)
                zero_turn = (group_parameter and root.status == "evanescent"
                             and abs(root.n2.real) <= 1.0e-10
                             and np.dot(current[3:6], current[3:6]) <= 1.0e-10 * model.k0**2)
                if root.status not in {"ok", "near_cutoff"} and not zero_turn:
                    raise ValueError(f"non-propagating accepted AH branch: {root.status}")
            accepted += 1
            residual_max = max(
                residual_max,
                residual_at(current),
            )
            if not stop_on_physical_events and not group_parameter:
                if (model.ground_numerical_pad_km and
                        _physical_height_km(solver.y, model) < -_GROUND_ROUNDOFF_KM):
                    raise ValueError("fixed-path integration crossed the physical ground")
                states.append(current)
                paths.append(current_path)
                if solver.f[6] * C_KM_S > 10.0 and solver.status == "running":
                    group_parameter = True
                    group_parameter_entries += 1
                    solver = start_solver(current, current_path, first_step, maximum_step)
                continue

            def locate(event_value, *, inside_endpoint=False):
                parameter, state, error = _locate_dense_event(
                    dense, parameter_previous, float(solver.t), event_value,
                    inside_endpoint=inside_endpoint,
                    geometric_path_index=7 if group_parameter else None)
                return float(state[7] if group_parameter else parameter), state[:7], error

            current_height = _physical_height_km(current, model)
            current_margin = model._provider_exit_margin(current[:3])
            current_radial_velocity = radial_at(current)
            terminal_candidates = []
            if group_parameter and current_path >= length:
                terminal_candidates.append((
                    "max_path" if stop_on_physical_events else "fixed_geometric_path_completed",
                    locate(lambda state: length - state[7]),
                ))

            if (stop_on_physical_events and left_ground and previous_height > 0.0
                    and current_height <= 0.0
                    and current_radial_velocity < 0.0):
                terminal_candidates.append((
                    "ground",
                    locate(lambda state: _physical_height_km(state, model),
                           inside_endpoint=bool(model.ground_numerical_pad_km
                                                or model._wgs84_height_bounds is not None)),
                ))
            if (stop_on_physical_events and previous_height <= h_stop_km <= current_height
                    and current_radial_velocity > 0):
                terminal_candidates.append((
                    "upper_boundary",
                    locate(lambda state: h_stop_km - _physical_height_km(state, model),
                           inside_endpoint=model._wgs84_height_bounds is not None),
                ))
            if (stop_on_physical_events and np.isfinite(previous_margin) and previous_margin >= 0.0
                    and current_margin < 0.0):
                terminal_candidates.append((
                    "grid_exit",
                    locate(lambda state: model._provider_exit_margin(state[:3]),
                           inside_endpoint=model._wgs84_height_bounds is not None),
                ))

            turning_candidate = None
            if (stop_on_physical_events and previous_radial_velocity > 0.0
                    and current_radial_velocity <= 0.0):
                turning_candidate = locate(
                    lambda state: radial_at(state[:7]))

            terminal = (min(terminal_candidates, key=lambda item: item[1][0])
                        if terminal_candidates else None)
            terminal_path = float("inf") if terminal is None else terminal[1][0]
            if turning_candidate is not None and turning_candidate[0] < terminal_path:
                turn_path, turn_state, turn_error = turning_candidate
                if apply_dispersion_projection:
                    turn_state, _, turn_ok = project_at(turn_state, turning=True)
                    if not turn_ok:
                        termination = "constraint_failed"
                        failure = "D=0 projection failed at turning event"
                        break
                turning_count += 1
                residual_max = max(residual_max, residual_at(turn_state))
                apex_state = turn_state.copy()
                apex_path = float(turn_path)
                event_error_max = max(event_error_max, float(turn_error))
                event_records.append({
                    "event": "turning_apex",
                    "geom_path_km": float(turn_path),
                    "localization_bracket_km": float(turn_error),
                    "direction": "radial_group_velocity_positive_to_negative",
                })
                states.append(turn_state.copy())
                paths.append(float(turn_path))

            if terminal is not None:
                record_terminal(terminal, "dense_step")
                break

            if model.ground_numerical_pad_km and current_height < -_GROUND_ROUNDOFF_KM:
                raise ValueError("underground accepted step without a bracketed ground event")
            if current_path <= path_previous:
                raise ValueError("no resolved geometric advance in the group-path step")
            if current_path > paths[-1]:
                states.append(current)
                paths.append(current_path)
            left_ground = left_ground or current_height > departure_tolerance_km
            previous_height = current_height
            previous_margin = current_margin
            previous_radial_velocity = current_radial_velocity
            reduced_speed = (float(solver.f[7]) if group_parameter
                             else 1.0 / (float(solver.f[6]) * C_KM_S))
            want_group = reduced_speed < (0.15 if group_parameter else 0.10)
            if want_group != group_parameter and solver.status == "running":
                group_parameter = want_group
                group_parameter_entries += int(want_group)
                solver = start_solver(current, current_path, first_step, maximum_step)
            else:
                solver.max_step = maximum_step
    except (ValueError, SpatialDerivativeError) as exc:
        if solver is None and not stop_on_physical_events:
            raise
        termination = "physics_domain_rejected"
        failure = f"DOP853 initialization: {exc}" if solver is None else str(exc)

    trajectory = np.asarray(states)
    coordinates = np.asarray([
        model.coordinates_from_ecef(row[:3]) for row in trajectory
    ])
    completed_path = float(paths[-1])
    group_path = float(C_KM_S * trajectory[-1, 6])
    positions = trajectory[:, :3]
    tangents = np.empty_like(positions)
    if len(positions) == 1:
        tangents[0] = model.launch_direction(
            tx_lat_deg, tx_lon_deg, elevation_deg, bearing_deg)
    else:
        tangents[0] = positions[1] - positions[0]
        tangents[-1] = positions[-1] - positions[-2]
        if len(positions) > 2:
            tangents[1:-1] = positions[2:] - positions[:-2]
        tangent_norms = np.linalg.norm(tangents, axis=1)
        tangents /= np.maximum(tangent_norms[:, None], 1.0e-30)
    metadata = model.metadata()
    landing = (coordinates[-1] if termination == "ground" else None)
    apex_coordinates = (
        None if apex_state is None
        else model.coordinates_from_ecef(apex_state[:3]))
    launch_gyro_MHz, launch_b_hat = model._magnetic_field(
        trajectory[0, :3], t=medium_time_s)
    magnetic_fields = []
    for point in trajectory[:, :3]:
        try:
            magnetic_fields.append(
                model.geomagnetic_provider.get_B_ecef_T(
                    point, t=medium_time_s))
        except ValueError:
            magnetic_fields.append(np.full(3, np.nan))
    magnetic_fields = np.asarray(magnetic_fields, dtype=float)
    coordinate_label = (
        "geodetic" if model.coordinate_model == WGS84_COORDINATE_MODEL
        else "geocentric")
    return {
        "trajectory_ecef_km": trajectory[:, :3],
        "plasma_coefficient": model.plasma_coefficient,
        "compatibility_mode": model.compatibility_mode,
        "compatibility_scope": metadata["compatibility_scope"],
        "trajectory_group_tangent_ecef": tangents,
        "trajectory_group_tangent_ecef_semantics": "normalized_position_chord_estimate",
        "trajectory_group_path_km": C_KM_S * trajectory[:, 6],
        "trajectory_group_time_s": trajectory[:, 6].copy(),
        "trajectory_group_path_semantics": "c_times_integrated_group_time_state",
        "wavevector_ecef_km^-1": trajectory[:, 3:6],
        "trajectory_B_ecef_T": magnetic_fields,
        "trajectory_gyrofrequency_MHz": (
            GYRO_MHZ_PER_T * np.linalg.norm(magnetic_fields, axis=1)),
        "trajectory_lat_lon_height": coordinates,
        "trajectory_geocentric_lat_lon_height": (
            coordinates if coordinate_label == "geocentric" else None),
        "trajectory_geodetic_lat_lon_height": (
            coordinates if coordinate_label == "geodetic" else None),
        "trajectory_physical_height_km": coordinates[:, 2],
        "trajectory_geom_path_km": np.asarray(paths),
        "geom_path_km": completed_path,
        "group_path_km": group_path,
        "tau_ms": float(1000.0 * trajectory[-1, 6]),
        "termination_status": termination,
        "event_history": event_records,
        "event_localization_error_max_km": float(event_error_max),
        "turning_point_count": turning_count,
        "landing_geocentric_lat_lon_height": (
            None if landing is None or coordinate_label != "geocentric"
            else landing.tolist()),
        "landing_geodetic_lat_lon_height": (
            None if landing is None or coordinate_label != "geodetic"
            else landing.tolist()),
        "landing_lat_lon_height": (
            None if landing is None else landing.tolist()),
        "landing_lat_deg": None if landing is None else float(landing[0]),
        "landing_lon_deg": None if landing is None else float(landing[1]),
        "landing_height_km": None if landing is None else float(landing[2]),
        "apex_ecef_km": None if apex_state is None else apex_state[:3].tolist(),
        "apex_wavevector_ecef_km^-1": (
            None if apex_state is None else apex_state[3:6].tolist()),
        "apex_geocentric_lat_lon_height": (
            None if apex_coordinates is None or coordinate_label != "geocentric"
            else apex_coordinates.tolist()),
        "apex_geodetic_lat_lon_height": (
            None if apex_coordinates is None or coordinate_label != "geodetic"
            else apex_coordinates.tolist()),
        "apex_lat_lon_height": (
            None if apex_coordinates is None else apex_coordinates.tolist()),
        "apex_height_km": (
            None if apex_coordinates is None else float(apex_coordinates[2])),
        "apex_geom_path_km": apex_path,
        "apex_radial_group_velocity_km_s": (
            None if apex_state is None else radial_at(apex_state)),
        "failure_reason": failure,
        "branch_id": model.wave_mode,
        "wave_mode": model.wave_mode,
        "frequency_MHz": model.freq_MHz,
        "gyrofrequency_MHz": float(launch_gyro_MHz),
        "b_ecef_hat": launch_b_hat.tolist(),
        "geomagnetic_field_semantics": "launch_value_only_local_field_used_along_path",
        "geomagnetic_provider_hash": model.geomagnetic_provider_hash,
        "tx_lat_lon_height": [
            float(tx_lat_deg), float(tx_lon_deg), float(tx_height_km)],
        "tx_geocentric_lat_lon_height": (
            [float(tx_lat_deg), float(tx_lon_deg), float(tx_height_km)]
            if coordinate_label == "geocentric" else None),
        "tx_geodetic_lat_lon_height": (
            [float(tx_lat_deg), float(tx_lon_deg), float(tx_height_km)]
            if coordinate_label == "geodetic" else None),
        "elevation_tx_deg": float(elevation_deg),
        "bearing_tx_deg": float(bearing_deg) % 360.0,
        "coordinate_model": model.coordinate_model,
        "state_semantics": STATE_SEMANTICS,
        "earth_model": (
            "WGS84" if model.coordinate_model == WGS84_COORDINATE_MODEL
            else "sphere"),
        "earth_radius_km": model.earth_radius_km,
        "integrator": "DOP853",
        "integration_profile": profile_name,
        "integration_settings": {
            "rtol": settings["rtol"],
            "atol_r_km": settings["atol_r_km"],
            "atol_p": settings.get("atol_p"),
            "atol_k": atol_k,
            "ds_min_km": settings["ds_min_km"],
            "ds_max_km": settings["ds_max_km"],
            "group_state_atol": 1.0e-12,
        },
        "integration_scope": (
            ("wgs84_physical_events" if
             model.coordinate_model == WGS84_COORDINATE_MODEL
             else "spherical_physical_events_C0R4") if stop_on_physical_events
            else "fixed_physical_path_core_no_events_C0R3"),
        "accepted_steps": accepted,
        "nfev": retired_evaluations + (0 if solver is None else int(solver.nfev)),
        "group_path_parameter_entries": group_parameter_entries,
        "booker_cutoff_evaluations": model.booker_cutoff_evaluations,
        "boundary_trial_rejections": boundary_trial_rejections,
        "hamiltonian_residual_max": float(residual_max),
        "angular_hamiltonian_residual_max": float(angular_residual_max),
        "booker_hamiltonian_residual_max": float(booker_residual_max),
        "booker_angular_residual_unavailable_samples": axial_chart_samples,
        "dispersion_projection_correction_max": float(projection_max),
        "dispersion_projection_enabled": bool(apply_dispersion_projection),
        "group_velocity_definition": "v_g=-D_k/D_omega",
        "group_path_definition": "c*t_group",
        "provider_hash": model.provider_hash,
        "coordinate_mapping_hash": metadata["coordinate_mapping_hash"],
        "ground_numerical_pad_km": model.ground_numerical_pad_km,
        "ground_numerical_query_count": model.ground_numerical_query_count,
        "ground_numerical_min_height_km": model.ground_numerical_min_height_km,
        "spatial_fd_evaluation_count": model.fd_evaluation_count,
        "spatial_fd_base_km": model.spatial_fd_base_km,
        "spatial_fd_scales": list(model.spatial_fd_scales),
        "spatial_fd_rejection_count": model.fd_rejection_count,
        "spatial_fd_relative_spread_max": float(model.fd_relative_spread_max),
        "spatial_fd_absolute_spread_max": float(model.fd_absolute_spread_max),
        "spatial_fd_stability_ratio_max": float(model.fd_stability_ratio_max),
        "spatial_fd_nominal_stability_ratio_max": float(model.fd_nominal_stability_ratio_max),
        "spatial_fd_richardson_count": model.fd_richardson_count,
        "dispersion_D_omega_range": ([model.dispersion_omega_min, model.dispersion_omega_max]
                                     if np.isfinite(model.dispersion_omega_min) else None),
        "booker_dispersion_D_omega_range": ([model.booker_omega_min, model.booker_omega_max]
                                            if np.isfinite(model.booker_omega_min) else None),
        "spatial_fd_selected_platform_counts": {
            ",".join(f"{step:.12g}" for step in steps): int(count)
            for steps, count in model.fd_selected_platform_counts.items()
        },
        "theory_reference": (
            "Haselgrove (1955); Haselgrove and Haselgrove (1960); "
            "Jones and Stephenson (1975); Budden (1985)"),
    }


def trace_ray_ah3d_ecef(
    model: RefractiveIndexAH3DECEF,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    tx_height_km: float,
    elevation_deg: float,
    bearing_deg: float,
    h_stop_km: float,
    max_path_km: float,
    medium_time_s: float = 0.0,
    profile: str | None = None,
    apply_dispersion_projection: bool = True,
) -> dict:
    """Trace until ground, upper boundary, Provider grid exit, or max path."""
    return integrate_fixed_path_ah3d_ecef(
        model,
        tx_lat_deg=tx_lat_deg,
        tx_lon_deg=tx_lon_deg,
        tx_height_km=tx_height_km,
        elevation_deg=elevation_deg,
        bearing_deg=bearing_deg,
        path_length_km=max_path_km,
        medium_time_s=medium_time_s,
        profile=profile,
        h_stop_km=h_stop_km,
        stop_on_physical_events=True,
        apply_dispersion_projection=apply_dispersion_projection,
    )


__all__ = [
    "COORDINATE_MODEL",
    "STATE_SEMANTICS",
    "SpatialDerivativeError",
    "RefractiveIndexAH3DECEF",
    "hamiltonian_ah3d_ecef",
    "hamiltonian_residual_ah3d_ecef",
    "spatial_gradient_ah3d_ecef",
    "dispersion_gradients_ah3d_ecef",
    "group_velocity_ah3d_ecef",
    "ah3d_ecef_rhs",
    "project_dispersion_ah3d_ecef",
    "launch_state_ah3d_ecef",
    "integrate_fixed_path_ah3d_ecef",
    "trace_ray_ah3d_ecef",
]
