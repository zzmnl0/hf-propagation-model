"""Trace ECEF Appleton–Hartree rays on a sampled WGS84 medium.

Positions and arc length use km. The public wavevector uses rad/km.
Inside DOP853 the state instead uses the normalized wavevector k/k0.
Action is the accumulated integral of k·dr for positive spatial phase.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import json
import os
from pathlib import Path
from shutil import which
import subprocess
from sys import platform

import numpy as np
from pyproj import Geod
from scipy.integrate import DOP853
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq, minimize_scalar, root

from config import AH3D_L2_SETTINGS, AH3D_PLASMA_COEFFICIENT_SI
from models.dispersion_ah import C_KM_S
from models.geomagnetic_field_3d import GYRO_MHZ_PER_T
from utils import enu_basis_wgs84, geodetic_to_ecef


OUTPUT = Path(__file__).resolve().parents[2] / "output2/ray_wave_oneway/mhz10_v1"
ENVIRONMENT = OUTPUT / "env/grid.npz"
STEP_KM = 0.0625
HEIGHT_STOP_KM = 500.0
PLANET = Geod(ellps="WGS84")


class _Medium(ct.Structure):
    _fields_ = [
        ("lat", ct.c_void_p), ("lon", ct.c_void_p), ("height", ct.c_void_p),
        ("data", ct.c_void_p), ("nlat", ct.c_int), ("nlon", ct.c_int), ("nh", ct.c_int),
        ("plasma_coefficient", ct.c_double), ("gyro_mhz_per_t", ct.c_double),
        ("bubble_center", ct.c_double * 3), ("bubble_axis", ct.c_double * 3),
        ("bubble_amplitude", ct.c_double), ("sigma_parallel_km", ct.c_double),
        ("sigma_perpendicular_km", ct.c_double),
    ]


def _load_binary(source, *dependencies):
    directory = OUTPUT / "rays/native"
    directory.mkdir(exist_ok=True, parents=True)
    suffix = ".dll" if platform == "win32" else ".so"
    stamp = "_".join(str(p.stat().st_mtime_ns) for p in (source, *dependencies))
    link = directory / f"{source.stem}_{stamp}{suffix}"
    if not link.exists():
        compiler = which("g++")
        if compiler is None:
            raise RuntimeError("g++ is needed to build the AH3D ray kernel")
        tmp = link.with_stem(f"{link.stem}.{os.getpid()}")
        args = [compiler, "-std=c++17", "-O3", "-shared", str(source), "-o", str(tmp)]
        args += (["-static-libgcc", "-static-libstdc++"] if platform == "win32" else ["-fPIC"])
        subprocess.run(args, check=True, cwd=directory)
        try:
            tmp.replace(link)
        except PermissionError:
            if not link.exists():
                raise
            tmp.unlink()
    return ct.CDLL(str(link))


@lru_cache(maxsize=1)
def _kernel():
    library = _load_binary(Path(__file__).with_name("ray_kernel.cpp"))
    medium = ct.POINTER(_Medium)
    f64, i32, ptr = ct.c_double, ct.c_int, ct.c_void_p
    library.ray_rhs.argtypes = [medium, f64, i32, i32, ptr, ptr]
    library.ray_diagnostics.argtypes = [medium, f64, i32, i32, ptr, i32, ptr]
    library.ray_medium.argtypes = library.ray_geodetic.argtypes = [medium, ptr, i32, ptr]
    library.ray_rhs.restype = library.ray_diagnostics.restype = library.ray_medium.restype = i32
    library.ray_geodetic.restype = None
    return library


def _unit(direction):
    direction = np.asarray(direction, dtype=float)
    if direction.shape != (3,) or np.linalg.norm(direction) <= 0 or not np.isfinite(direction).all():
        raise ValueError("direction must be a nonzero finite ECEF vector")
    return direction / np.linalg.norm(direction)


def _channel(frequency_MHz, mode):
    if not np.isfinite(frequency_MHz) or frequency_MHz <= 0.0:
        raise ValueError("frequency_MHz must be positive and finite")
    if mode not in {"O", "X"}:
        raise ValueError("mode must be 'O' or 'X'")
    return 2.0 * np.pi * frequency_MHz * 1.0e6 / C_KM_S, int(mode == "X")


def _array(points, size):
    array = np.ascontiguousarray(points, dtype=float)
    if array.ndim == 0 or array.shape[-1] != size or not np.isfinite(array).all():
        raise ValueError(f"expected finite real coordinates with last dimension {size}")
    return array


class _RayDomainError(ValueError):
    """A ray meets a dispersion singularity or unsupported medium region."""


class RayEngine:
    """Interpolate Ne, collision frequency and IGRF together and trace either wave mode.

    Plane stopping events are (ECEF position, ECEF normal, crossing sign).
    Plane runs continue through ground by default, within the stored medium
    extent, since a finite RX plane can intersect the reference ellipsoid.
    """

    def __init__(self, environment_path=ENVIRONMENT, *, bubble=None,
                 plasma_coefficient=AH3D_PLASMA_COEFFICIENT_SI):
        self.environment_path = Path(environment_path)
        with np.load(self.environment_path, allow_pickle=False) as saved:
            self.axes = tuple(_array(saved[name], saved[name].size)
                              for name in ("lat_deg", "lon_deg", "height_km"))
            if any(a.ndim != 1 or len(a) < 2 or not np.all(np.diff(a) > 0.0) for a in self.axes):
                raise ValueError("medium axes must be strictly increasing")
            shape = tuple(len(a) for a in self.axes)
            self._data = np.zeros(shape + (7,), dtype=float)
            components = {"nu_en_s", "nu_ei_s", "coulomb_log"}
            self.resolved_collisions = components.issubset(saved.files)
            scalar_fields = [(0, "ne_m3"), (1, "nu_s")]
            if self.resolved_collisions:
                scalar_fields = [(0, "ne_m3"), (1, "nu_en_s"), (5, "nu_ei_s"), (6, "coulomb_log")]
            for index, name in scalar_fields:
                value = np.asarray(saved[name], dtype=float)
                if value.shape != shape or not np.isfinite(value).all() or np.any(value < 0.0):
                    raise ValueError(f"{name} must be a nonnegative finite grid")
                if index == 6:
                    self._data[..., index] = value
                else:
                    np.log1p(value, out=self._data[..., index])
            field = saved["b_ecef_T"]
            if field.shape != shape + (3,) or not np.isfinite(field).all():
                raise ValueError("b_ecef_T must store three ECEF components")
            self._data[..., 2:5] = field
        if not np.isfinite(plasma_coefficient) or plasma_coefficient <= 0.0:
            raise ValueError("plasma coefficient must be positive and finite")
        self.plasma_coefficient = float(plasma_coefficient)
        self._native = _kernel()
        self.bubble = None
        self._medium = _Medium(
            *(a.ctypes.data for a in self.axes), self._data.ctypes.data, *shape,
            self.plasma_coefficient, GYRO_MHZ_PER_T,
            (ct.c_double * 3)(), (ct.c_double * 3)(), 0.0, 1.0, 1.0,
        )
        if bubble is not None:
            self.set_bubble(**bubble)

    def set_bubble(self, *, center_ecef_km, axis_ecef=None, amplitude=0.05,
                   sigma_parallel_km=150.0, sigma_perpendicular_km=50.0):
        center = _array(center_ecef_km, 3)
        if center.ndim != 1 or not 0.0 <= amplitude < 1.0:
            raise ValueError("invalid bubble center or depletion amplitude")
        scales = [sigma_parallel_km, sigma_perpendicular_km]
        if not np.isfinite(scales).all() or min(scales) <= 0.0:
            raise ValueError("bubble scales must be positive and finite")
        _, _, b = self.sample(center)
        axis = _unit(b if axis_ecef is None else axis_ecef)
        self.bubble = dict(center_ecef_km=center.tolist(), axis_ecef=axis.tolist(),
                           amplitude=float(amplitude), sigma_parallel_km=float(sigma_parallel_km),
                           sigma_perpendicular_km=float(sigma_perpendicular_km))
        self._medium.bubble_center[:] = center
        self._medium.bubble_axis[:] = axis
        self._medium.bubble_amplitude = amplitude
        self._medium.sigma_parallel_km = sigma_parallel_km
        self._medium.sigma_perpendicular_km = sigma_perpendicular_km
        return self.bubble.copy()

    def place_bubble(self, ray, height_km=230.0, **options):
        """Place the bubble on the first ascending intersection with a given height."""
        r = np.asarray(ray["trajectory_ecef_km"])
        heights = self.geodetic(r)[..., 2]
        crossings = np.flatnonzero((heights[:-1] < height_km) & (heights[1:] >= height_km))
        if not crossings.size:
            raise ValueError("reference ray does not reach the requested bubble height")
        i = crossings[0]
        ds = ray["path_km"][i:i+2]
        group = ray["group_velocity_ecef_km_s"][i:i+2]
        spline = CubicHermiteSpline(ds, r[i:i+2], group/np.linalg.norm(group, axis=-1, keepdims=True))
        hit = brentq(lambda d: self.geodetic(spline(d))[2]-height_km, *ds, xtol=1.e-12)
        return self.set_bubble(center_ecef_km=spline(hit), **options)

    def _lla_margin(self, points):
        r = _array(points, 3)
        lla = np.empty(r.shape[:-1] + (4,))
        self._native.ray_geodetic(ct.byref(self._medium), r.ctypes.data, r.size//3, lla.ctypes.data)
        return lla

    def geodetic(self, ecef_km):
        """Return latitude [deg N], longitude [deg E], ellipsoidal height [km]."""
        return self._lla_margin(ecef_km)[..., :3]

    def sample_components(self, ecef_km):
        """Return (Ne, nu_en, nu_ei, ln Lambda, B_ECEF) at one or many locations."""
        r = _array(ecef_km, 3)
        result = np.empty(r.shape[:-1] + (7,))
        bad = self._native.ray_medium(ct.byref(self._medium), r.ctypes.data, r.size//3, result.ctypes.data)
        if bad:
            raise ValueError(f"medium sample at {self.geodetic(r.reshape(-1, 3)[bad-1])} is outside its grid")
        return result[..., 0], result[..., 1], result[..., 5], result[..., 6], result[..., 2:5]

    def sample(self, ecef_km, *, electron_density_m3=None):
        """Return (Ne [m^-3], nu [s^-1], B_ECEF [T]) with optional local density override.

        Specifying the density of a local irregularity updates electron-ion collision
        rates consistently with the local Ne and its Coulomb logarithm.
        """
        ne, nu_en, nu_ei, coulomb_log, b = self.sample_components(ecef_km)
        if electron_density_m3 is not None:
            ne_updated = np.broadcast_to(np.asarray(electron_density_m3, dtype=float), np.shape(ne))
            if (not np.isfinite(ne_updated).all() or np.any(ne_updated < 0.0)
                    or np.any((ne <= 0.0) & (ne_updated > 0.0))):
                raise ValueError("density override requires nonnegative values at valid reference densities")
            mask = (ne > 0.0) & (ne_updated > 0.0) & (coulomb_log > 0.0)
            fraction = np.divide(ne_updated, ne, out=np.ones(np.shape(ne)), where=mask)
            screened = np.log1p(np.expm1(2.0*coulomb_log)/fraction)
            factor = np.divide(fraction*screened, 2.0*coulomb_log, out=np.ones(np.shape(ne)), where=mask)
            nu_ei = np.where(ne_updated > 0.0, nu_ei*factor, 0.0)
            ne = ne_updated
        return ne, nu_en+nu_ei, b

    def dispersion(self, frequency_MHz, ecef_km, wavevector_rad_km, mode="O", *,
                   real_collision=False):
        """Return (group velocity [km/s], dimensionless shell residual, n²)."""
        k0, branch = _channel(frequency_MHz, mode)
        r, k = np.broadcast_arrays(_array(ecef_km, 3), _array(wavevector_rad_km, 3))
        states = np.ascontiguousarray(np.concatenate([r, k/k0], axis=-1))
        out = self._diagnostics(states, frequency_MHz, branch, int(real_collision))
        return out[..., :3], out[..., 3], out[..., 4]

    def _diagnostics(self, states, frequency_MHz, branch, collisional):
        result = np.empty(states.shape[:-1] + (6,))
        bad = self._native.ray_diagnostics(ct.byref(self._medium), frequency_MHz, branch,
                                            collisional, states.ctypes.data, states.size//6, result.ctypes.data)
        if bad:
            r = states.reshape(-1, 6)[bad-1, :3]
            raise _RayDomainError(f"unsupported magnetoionic state at {self.geodetic(r)}")
        return result

    def wavevector(self, frequency_MHz, ecef_km, wave_normal_ecef, mode="O", *, real_collision=False):
        """Return the shell wavevector for a given wave-normal direction."""
        k0, _ = _channel(frequency_MHz, mode)
        normal = _unit(wave_normal_ecef)
        _, _, n2 = self.dispersion(frequency_MHz, ecef_km, k0*normal, mode,
                                   real_collision=real_collision)
        if n2 <= 0.0:
            raise _RayDomainError(f"{mode} launch direction is evanescent")
        return k0*np.sqrt(n2)*normal

    def wavevector_for_group_direction(self, frequency_MHz, ecef_km, energy_direction_ecef,
                                       mode="O", *, real_collision=False):
        """Find the wavevector on the shell with the specified outgoing energy direction."""
        direction = _unit(energy_direction_ecef)
        u = _unit(np.cross(direction, np.eye(3)[int(np.argmin(np.abs(direction)))]))
        basis = np.vstack([u, np.cross(direction, u)])

        def mismatch(offset):
            k = self.wavevector(frequency_MHz, ecef_km, direction + offset@basis, mode,
                                real_collision=real_collision)
            vg, _, _ = self.dispersion(frequency_MHz, ecef_km, k, mode, real_collision=real_collision)
            return basis@_unit(vg)

        fitted = root(mismatch, np.zeros(2), tol=1.e-10)
        if not np.isfinite(fitted.x).all() or np.linalg.norm(mismatch(fitted.x)) > 1.e-9:
            raise _RayDomainError("requested energy direction has no resolved wave normal")
        return self.wavevector(frequency_MHz, ecef_km, direction + fitted.x@basis, mode,
                               real_collision=real_collision)

    def normal_wavevector(self, frequency_MHz, ecef_km, tangent_rad_km, basis,
                          mode="O", *, crossing_sign=1, real_collision=False):
        """Reconstruct k at a planar port from (k_u,k_v) and the outward group direction."""
        k0, _ = _channel(frequency_MHz, mode)
        b = _array(basis, 3)
        tangent = np.asarray(tangent_rad_km, dtype=float)
        if b.shape != (3, 3) or not np.allclose(b@b.T, np.eye(3), atol=1.e-12):
            raise ValueError("basis must give orthonormal rows [u,v,s]")
        if tangent.shape != (2,) or not np.isfinite(tangent).all() or crossing_sign not in {-1, 1}:
            raise ValueError("invalid transverse momentum or crossing sign")
        s = b[2] * crossing_sign
        kt = tangent @ b[:2]
        if np.linalg.norm(kt)/k0 < 1.e-10:
            return self.wavevector(frequency_MHz, ecef_km, s, mode,
                                   real_collision=real_collision)

        def residual(normalized):
            _, d, _ = self.dispersion(frequency_MHz, ecef_km, kt+normalized*k0*s, mode,
                                      real_collision=real_collision)
            return d

        limit = 2.0
        low = 0.0
        if residual(low) > 0.0:
            # In an anisotropic plasma a propagating grazing branch can have k_s < 0.
            low = float(minimize_scalar(residual, bounds=(-limit, limit), method="bounded",
                                        options={"xatol": 1.e-12}).x)
        if residual(low) >= 0.0 or residual(limit) <= 0.0:
            raise _RayDomainError(f"no propagating {mode} normal root for the port momentum")
        k = kt + s*k0*brentq(residual, low, limit, xtol=2.e-14)
        vg, _, _ = self.dispersion(frequency_MHz, ecef_km, k, mode, real_collision=real_collision)
        if vg@s <= 0.0:
            raise _RayDomainError("normal root does not carry energy through the requested port")
        return k

    def trace_launch(self, frequency_MHz, elevation_deg, azimuth_deg=0.0, *,
                     tx_lat_deg=0.0, tx_lon_deg=0.0, tx_height_km=0.0, mode="O", **options):
        enu = enu_basis_wgs84(tx_lat_deg, tx_lon_deg)
        elev, az = np.deg2rad([elevation_deg, azimuth_deg])
        kh = enu @ np.array([np.cos(elev)*np.sin(az), np.cos(elev)*np.cos(az), np.sin(elev)])
        r = geodetic_to_ecef(tx_lat_deg, tx_lon_deg, tx_height_km)
        return self.trace(frequency_MHz, r, kh, mode=mode, **options)

    def trace(self, frequency_MHz, start_ecef_km, wave_normal_ecef, mode="O", *,
              plane=None, ground=None, max_step_km=STEP_KM, max_path_km=5000.0,
              height_stop_km=HEIGHT_STOP_KM, real_collision=False, terminal_only=False,
              rtol=AH3D_L2_SETTINGS["rtol"], integrator="scipy"):
        """Trace from the prescribed WGS84 position to ground, port, top, or a medium boundary."""
        k0, branch = _channel(frequency_MHz, mode)
        r = _array(start_ecef_km, 3)
        if r.ndim != 1:
            raise ValueError("start_ecef_km must be a length-3 vector")
        if not (np.isfinite([max_step_km, max_path_km, rtol, height_stop_km]).all()
                and 0.0 < max_step_km <= 1.0 and max_path_km > 0.0 and rtol > 0.0):
            raise ValueError("integration tolerances and limits must be positive; max_step_km <= 1")
        if ground is None:
            ground = plane is None
        if plane is not None:
            o, n, sign = plane
            o, n = _array(o, 3), _unit(n)
            if o.ndim != 1 or sign not in {-1, 1}:
                raise ValueError("plane must give a point, normal and crossing sign ±1")
            toward = sign*n
        else:
            o, toward = np.zeros(3), np.zeros(3)
        reference = ct.byref(self._medium)
        collisional = int(real_collision)
        kernel = self._native.ray_rhs

        def rhs(_, s):
            derivative = np.empty(9, dtype=float)
            if kernel(reference, frequency_MHz, branch, collisional, s.ctypes.data,
                      derivative.ctypes.data):
                raise _RayDomainError("ray left the supported magnetoionic region")
            return derivative

        geography = self._native.ray_geodetic
        geo_out = np.empty(4)

        def events(s):
            geography(reference, s.ctypes.data, 1, geo_out.ctypes.data)
            return (s[:3]-o)@toward if plane is not None else -1.0, (
                -geo_out[2] if ground else -1.0), geo_out[2]-height_stop_km, -geo_out[3]

        k = self.wavevector(frequency_MHz, r, wave_normal_ecef, mode,
                            real_collision=real_collision)
        state = np.r_[r, k/k0, 0.0, 0.0, 0.0]
        previous = events(state)
        initial_height = peak_height = float(geo_out[2])
        if max(previous[2:]) > 1.e-7:
            raise ValueError("ray must start within the medium and below the top boundary")
        atol = np.array([AH3D_L2_SETTINGS["atol_r_km"]]*3+[AH3D_L2_SETTINGS["atol_p"]]*3
                         +[1.e-12, 1.e-8, 1.e-9])
        if integrator == "native":
            from .ray_native import integrate
            path, states, status, peak_height, detail = integrate(
                self._medium, frequency_MHz, branch, collisional, ground, plane is not None,
                o, toward, terminal_only, max_step_km, max_path_km, height_stop_km, rtol, atol, state)
            return self._collect_trace(
                path, states, status, peak_height, detail, k0, frequency_MHz, branch, mode, collisional,
                max_step_km, integrator,
            )
        if integrator != "scipy":
            raise ValueError("integrator must be scipy or native")
        solver = DOP853(rhs, 0.0, state, max_path_km, rtol=rtol, atol=atol,
                        max_step=max_step_km, first_step=min(max_step_km, 0.002, max_path_km))
        path, states = [0.0], [state]
        status = "max_path"
        detail = None
        if ground and abs(initial_height) <= 1.e-9 and events(state+0.001*solver.f)[1] > 0.0:
            status = "ground"
        while solver.status == "running":
            if status == "ground":
                break
            try:
                solver.step()
                if solver.status == "failed":
                    status = "solver_failed"
                    break
                current = events(solver.y)
                peak_height = max(peak_height, geo_out[2])
                steps = [i for i in range(4) if previous[i] < 0.0 <= current[i]]
                if steps:
                    dense = solver.dense_output()
                    knots = [(brentq(lambda ds: events(dense(ds))[i], solver.t_old, solver.t, xtol=1.e-12), i)
                             for i in steps]
                    ds, i = min(knots)
                    if ds > path[-1]:
                        path.append(ds)
                        states.append(dense(ds))
                    status = ("plane", "ground", "top_exit", "domain_exit")[i]
                    break
            except _RayDomainError as error:
                status, detail = "dispersion_exit", str(error)
                break
            if terminal_only and len(path) > 1:
                path[-1], states[-1] = solver.t, solver.y.copy()
            else:
                path.append(solver.t)
                states.append(solver.y.copy())
            previous = current
        return self._collect_trace(
            np.asarray(path), np.vstack(states), status, peak_height, detail, k0, frequency_MHz, branch,
            mode, collisional, max_step_km, integrator,
        )

    def _collect_trace(self, path, state, status, peak_height, detail, k0, frequency_MHz, branch,
                       mode, collisional, max_step_km, integrator):
        geo = self.geodetic(state[:, :3])
        diagnostics = self._diagnostics(np.ascontiguousarray(state[:, :6]), frequency_MHz, branch, collisional)
        return dict(
            frequency_MHz=float(frequency_MHz), branch_id=mode, wave_mode=mode, earth_model="WGS84",
            plasma_coefficient=self.plasma_coefficient, real_collision=bool(collisional),
            trajectory_ecef_km=state[:, :3], geodetic_deg_km=geo,
            wavevector_ecef_rad_km=state[:, 3:6]*k0,
            group_velocity_ecef_km_s=diagnostics[:, :3], path_km=path,
            group_time_s=state[:, 6], action_rad=state[:, 7], absorption_dB=state[:, 8],
            n2=diagnostics[:, 4], max_shell_residual=float(np.max(np.abs(diagnostics[:, 3]))),
            sampled_turning_height_km=max(float(np.max(geo[:, 2])), float(peak_height)),
            ray_termination_detail=detail, termination=status, max_step_km=float(max_step_km),
            integrator=integrator,
        )

    def bundle(self, frequency_MHz, start_ecef_km, wave_normal_ecef, basis_in, basis_out, plane,
               mode="O", *, dq_km=0.03, dp_rad_km=0.02, retain_neighbors=False, **options):
        """Compute a centered-difference paraxial map in canonical plane (u,v,k_u,k_v).

        Optional neighbors are ordered as (u−,u+,v−,v+,ku−,ku+,kv−,kv+).
        """
        r = _array(start_ecef_km, 3)
        frame_in, frame_out = _array(basis_in, 3), _array(basis_out, 3)
        if frame_in.shape != (3, 3) or frame_out.shape != (3, 3):
            raise ValueError("frames must store three basis vectors as rows")
        if not np.allclose(frame_in@frame_in.T, np.eye(3), atol=1.e-12) or not np.allclose(
                frame_out@frame_out.T, np.eye(3), atol=1.e-12):
            raise ValueError("bundle transverse coordinates must be orthonormal")
        if abs(frame_out[2]@_unit(plane[1])) < 1.0-1.e-10:
            raise ValueError("output basis transverse coordinates must span the port plane")
        if not (np.isfinite([dq_km, dp_rad_km]).all() and dq_km > 0.0 and dp_rad_km > 0.0):
            raise ValueError("bundle offset scales must be positive")
        center = self.trace(frequency_MHz, r, wave_normal_ecef, mode, plane=plane, **options)
        if center["termination"] != "plane":
            raise _RayDomainError(f"central reference does not reach output plane ({center['termination']})")
        mode_options = {"real_collision": options.get("real_collision", False)}
        p0 = frame_in[:2] @ center["wavevector_ecef_rad_km"][0]
        sign = 1 if frame_in[2] @ center["group_velocity_ecef_km_s"][0] >= 0.0 else -1
        origin = center["trajectory_ecef_km"][-1]
        offsets = np.diag([dq_km, dq_km, dp_rad_km, dp_rad_km])
        matrix = np.empty((4, 4))
        track_options = dict(options, terminal_only=not retain_neighbors)
        neighbors = []
        for i, offset in enumerate(offsets):
            outputs = []
            for d in (-offset, offset):
                rs = r + d[:2]@frame_in[:2]
                k = self.normal_wavevector(frequency_MHz, rs, p0+d[2:], frame_in, mode,
                                           crossing_sign=sign, **mode_options)
                ray = self.trace(frequency_MHz, rs, k, mode, plane=plane, **track_options)
                if ray["termination"] != "plane":
                    raise _RayDomainError(f"paraxial neighbor misses the port ({ray['termination']})")
                if retain_neighbors:
                    neighbors.append(ray)
                outputs.append(np.r_[frame_out[:2]@(ray["trajectory_ecef_km"][-1]-origin),
                                     frame_out[:2]@ray["wavevector_ecef_rad_km"][-1]])
            matrix[:, i] = (outputs[1]-outputs[0])/(2.0*offset[i])
        if retain_neighbors:
            center["beam_neighbors"] = tuple(neighbors)
            center["beam_initial_offsets"] = np.vstack([d for row in offsets for d in (-row, row)])
        return center, matrix


def summary(ray):
    geo = ray["geodetic_deg_km"]
    termination = str(ray["termination"])
    arrived = termination in {"plane", "ground"}
    arc = PLANET.inv(geo[0, 1], geo[0, 0], geo[-1, 1], geo[-1, 0])[2]*1.e-3
    frame = enu_basis_wgs84(float(geo[-1, 0]), float(geo[-1, 1]))
    e, n, u = -_unit(ray["group_velocity_ecef_km_s"][-1])@frame
    return dict(
        termination=termination, reached_end=arrived, surface_km=float(arc),
        geometric_km=float(ray["path_km"][-1]),
        turning_height_km=float(ray.get("sampled_turning_height_km", np.max(geo[:, 2]))),
        end_ecef_km=ray["trajectory_ecef_km"][-1].tolist(), end_lat_deg=float(geo[-1, 0]),
        end_lon_deg=float(geo[-1, 1]), end_height_km=float(geo[-1, 2]),
        arrival_el_deg=float(np.degrees(np.arctan2(u, np.hypot(e, n)))) if arrived else None,
        arrival_az_deg=float(np.degrees(np.arctan2(e, n)) % 360.0) if arrived else None,
        group_time_ms=float(1.e3*ray["group_time_s"][-1]),
        phase_action_rad=float(ray["action_rad"][-1]),
        collisional_absorption_dB=float(ray["absorption_dB"][-1]),
        max_shell_residual=float(ray["max_shell_residual"]), max_step_km=float(ray["max_step_km"]),
    )


def _scan():
    import argparse

    parser = argparse.ArgumentParser(description="Trace the integer-elevation background candidates")
    parser.add_argument("--environment", type=Path, default=ENVIRONMENT)
    parser.add_argument("--frequency", type=float, default=10.0)
    parser.add_argument("--angles", type=float, nargs="+", default=[20.0, 25.0, 15.0])
    parser.add_argument("--max-step-km", type=float, default=0.25)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT/"rays")
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    engine = RayEngine(args.environment)
    records = []
    for angle in args.angles:
        ray = engine.trace_launch(args.frequency, angle, max_step_km=args.max_step_km)
        result = dict(elevation_deg=angle, azimuth_deg=0.0, **summary(ray))
        records.append(result)
        print(json.dumps(result), flush=True)
        np.savez_compressed(args.output_dir/f"trial_{angle:g}deg_{args.max_step_km:g}km.npz", **{
            name: value for name, value in ray.items() if value is not None
        })
    (args.output_dir/f"scan_{args.max_step_km:g}km.json").write_text(
        json.dumps(records, indent=2)+"\n", encoding="utf-8"
    )


if __name__ == "__main__":
    _scan()
