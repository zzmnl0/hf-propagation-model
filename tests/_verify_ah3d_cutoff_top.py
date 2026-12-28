"""Independent Booker and analytic-ray checks for AH3D cutoff/top events."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as cfg
from models import ray_tracer_ah_3d_ecef as ah
from models.dispersion_ah import C_KM_S, appleton_hartree_roots
from models.geomagnetic_field_3d import GYRO_MHZ_PER_T
from utils import ecef_to_geodetic


# Registered before running the candidate. Distances are km; vectors use L2 units.
LIMIT = dict(root=2e-11, booker=1e-8, stencil=2e-8, dispersion=1e-10,
             r_absolute=2e-8, r_relative=2e-5, kw_absolute=3e-6, kw_relative=3e-6,
             position=2e-5, height=2e-6, geom=5e-5, group=5e-4, tangential=2e-7,
             event=1e-8, vacuum=1e-6, boundary=1e-7, direction=1e-8,
             polarization_overlap=.95)
FREQ = 9.0
COEF = cfg.AH3D_PLASMA_COEFFICIENT_SI
NE_UNIT = (FREQ * 1e6) ** 2 / COEF
STEP = 0.015625
REPLAY = ROOT / "output2/ch5_layer9_20261130/rays/AH_cutoff_local_replay.json"
A_EARTH = 6378.137
F_EARTH = 1 / 298.257223563
E2_EARTH = F_EARTH * (2 - F_EARTH)
mp.mp.dps = 65


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dielectric_booker(x, y, c2, z=0):
    """The wave-matrix determinant after removal of the longitudinal factor."""
    u = 1 - mp.j * z if z else mp.mpf(1)
    r = 1 - x / (u - y)
    l = 1 - x / (u + y)
    p = 1 - x / u
    s = (r + l) / 2
    a = s * (1 - c2) + p * c2
    b = r * l * (1 - c2) + p * s * (1 + c2)
    return a, b, p * r * l


def booker_mode(x, y, c2, mode, z=0):
    a, b, c = dielectric_booker(x, y, c2, z)
    discriminant = mp.sqrt(b*b - 4*a*c)
    if mode == "O":
        return (b + discriminant) / (2*a) if abs(b + discriminant) > abs(b - discriminant) else 2*c / (b - discriminant)
    return (b - discriminant) / (2*a) if abs(b - discriminant) > abs(b + discriminant) else 2*c / (b + discriminant)


def polarization(x, y, c2, n2):
    r = 1. - x / (1.-y)
    l = 1. - x / (1.+y)
    s, d = (r+l)/2, (r-l)/2
    epsilon = np.array([[s, -1j*d, 0.], [1j*d, s, 0.], [0., 0., 1.-x]])
    k = np.sqrt([1.-c2, 0., c2])
    matrix = epsilon - n2*(np.eye(3)-np.outer(k,k))
    return np.linalg.svd(matrix)[2][-1].conj()


class AnalyticField:
    """WGS84 test provider with independent accounting for invalid Ne and B calls."""

    def __init__(self, density_ratio, magnetic_ratio=lambda point: (0., 0., 0.),
                 *, latitude=(-89., 89.), longitude=(-179., 179.), vacuum_pad=False):
        self.density_ratio = density_ratio
        self.magnetic_ratio = magnetic_ratio
        self.latitude = latitude
        self.longitude = longitude
        self.earth_radius_km = 6371.
        if vacuum_pad:
            self.ground_vacuum_top_km = 1.
        self.invalid_evaluations = {"ne": [], "b": []}

    def get_metadata(self):
        return dict(coordinate_system="wgs84_geodetic", earth_radius_km=6371.,
                    latitude_bounds_deg=list(self.latitude), longitude_bounds_deg=list(self.longitude),
                    height_bounds_km=[0., 500.])

    def _margin(self, point, *, omit_ground):
        latitude, longitude, height = ecef_to_geodetic(point)
        values = [500. - height, 111. * (latitude - self.latitude[0]), 111. * (self.latitude[1] - latitude),
                  100. * (longitude - self.longitude[0]), 100. * (self.longitude[1] - longitude)]
        if not omit_ground:
            values.append(height)
        return min(values)

    def domain_margin_ecef(self, point, radius):
        margin = self._margin(point, omit_ground=False)
        return 0. if abs(margin) <= 1e-9 else margin

    def domain_margin_upper_lateral_ecef(self, point, radius):
        margin = self._margin(point, omit_ground=True)
        return 0. if abs(margin) <= 1e-9 else margin

    def _check(self, point, component):
        omit_ground = component == "b" and hasattr(self, "ground_vacuum_top_km")
        margin = self._margin(point, omit_ground=omit_ground)
        if margin < -1e-9:
            self.invalid_evaluations[component].append([float(margin), np.asarray(point).tolist()])
            raise ValueError("analytic fixture queried beyond hard support")

    def get_Ne_ecef(self, point, radius, t=0.):
        self._check(point, "ne")
        return NE_UNIT * self.density_ratio(np.asarray(point))

    def get_B_ecef_T(self, point, t=0.):
        self._check(point, "b")
        return FREQ / GYRO_MHZ_PER_T * np.asarray(self.magnetic_ratio(np.asarray(point)))


def model(field, *, mode="O", step=STEP):
    return ah.RefractiveIndexAH3DECEF(
        field, earth_radius_km=6371., freq_MHz=FREQ, wave_mode=mode,
        geomagnetic_provider=field, coordinate_model=ah.WGS84_COORDINATE_MODEL,
        integration_profile="L2", spatial_fd_base_km=step, plasma_coefficient=COEF)


class ReferenceStencilField:
    """Dispatch the stored sample coordinates to their recorded cold-plasma invariants."""

    def __init__(self, samples):
        self.samples = {tuple(row["position_ecef_km"]): row for row in samples}

    def get_metadata(self):
        return dict(coordinate_system="wgs84_geodetic", earth_radius_km=6371.)

    def domain_margin_ecef(self, point, radius):
        return np.inf

    def get_Ne_ecef(self, point, radius, t=0.):
        return NE_UNIT * self.samples[tuple(point)]["x"]

    def get_B_ecef_T(self, point, t=0.):
        sample = self.samples[tuple(point)]
        return FREQ / GYRO_MHZ_PER_T * np.sqrt([sample["yl2"], sample["yt2"], 0.])


def stored_stencil(case):
    reference = []
    invariants = []
    samples = case["replay"]["spatial_stencil"]
    system = model(ReferenceStencilField(samples))
    k = np.array([1., 0., 0.])
    residual_max = 0.
    branch_error_max = 0.
    for row in samples:
        x = mp.mpf(row["x"])
        yt2, yl2 = mp.mpf(row["yt2"]), mp.mpf(row["yl2"])
        y = mp.sqrt(yt2 + yl2)
        c2 = yl2 / (yt2 + yl2)
        target = booker_mode(x, y, c2, "O")
        a, b, c = dielectric_booker(x, y, c2)
        candidate = system.n2_raw(np.asarray(row["position_ecef_km"]), k)
        v = mp.mpf(candidate)
        residual = abs(a*v*v - b*v + c) / max(abs(a*v*v), abs(b*v), abs(c), mp.mpf("1e-20"))
        residual_max = max(residual_max, float(residual))
        branch_error_max = max(branch_error_max, float(abs(v - target)))
        reference.append(float(target))
        invariants.append((x, y, c2, target))
    anchor_x, anchor_y, anchor_c2, _ = min(invariants, key=lambda v: v[0])
    anchor_steps = [anchor_c2*i/32 for i in range(33)]
    tracker = [(anchor_x, anchor_y, v, booker_mode(anchor_x, anchor_y, v, "O")) for v in anchor_steps]
    tracker += sorted(invariants, key=lambda v: v[0])
    pol = np.asarray([polarization(*[float(v) for v in row]) for row in tracker])
    minimum_overlap = float(np.min(np.abs(np.sum(pol[:-1].conj()*pol[1:], axis=1))))
    minimum_gap = min(float(abs(n2-booker_mode(x, y, c2, "X"))) for x,y,c2,n2 in invariants)
    state = np.r_[samples[0]["position_ecef_km"], k]
    target_gradients = []
    for offset in range(1, len(samples), 6):
        target_gradients.append((np.array(reference[offset:offset+5:2])
                                 - np.array(reference[offset+1:offset+6:2]))
                                / (2 * samples[offset]["radius_km"]))
    value, diag = ah.spatial_gradient_ah3d_ecef(state, system)
    error = float(np.linalg.norm(value / system.k0**2 - np.median(target_gradients, axis=0)))
    return (dict(root_error_n2=branch_error_max, booker_polynomial_residual=residual_max,
                 gradient_error_normalized_per_km=error, stability_ratio=diag["stability_ratio"],
                 polarization_minimum_overlap=minimum_overlap, minimum_Booker_root_gap_n2=minimum_gap,
                 before_ratio=case["replay"]["original"]["stability_ratio"], samples=len(samples)),
            dict(root=branch_error_max <= LIMIT["root"], booker=residual_max <= LIMIT["booker"],
                 transverse_O_anchor=abs(pol[0,2]) >= 1-1e-12,
                 polarized_connected_sheet=minimum_overlap >= LIMIT["polarization_overlap"] and minimum_gap > LIMIT["root"],
                 gradient=error <= LIMIT["stencil"], unchanged_stability_gate=diag["stability_ratio"] <= 1.))


def root_limits():
    position = xyz(0., 0., 250.)
    x_values = (0.7, 0.9999999, 1., 1.0000001)
    y = mp.mpf("0.13")
    errors = {"transverse": [], "oblique": [], "near_parallel": [], "B0": [], "R_L": [], "collision": []}
    excluded_axial = {}
    for name, theta in (("transverse", np.pi/2), ("oblique", np.pi/3), ("near_parallel", .002)):
        k = np.array([np.sin(theta), 0., np.cos(theta)])
        u, v = mp.mpf(k[0]), mp.mpf(k[2])
        c2 = v*v / (u*u+v*v)
        for x in x_values:
            medium = AnalyticField(lambda point: x, lambda point: (0., 0., float(y)))
            system = model(medium)
            delivered_x = COEF * (NE_UNIT*x) / (system.omega/(2*np.pi))**2
            roots = system.roots(position, k)
            for mode in ("O", "X"):
                error = abs(roots[mode] - complex(booker_mode(mp.mpf(delivered_x), y, c2, mode)))
                errors[name].append(float(error))

    for x in x_values:
        system = model(AnalyticField(lambda point: x))
        zero = system.roots(position, np.zeros(3))
        for mode in ("O", "X"):
            errors["B0"].append(float(abs(zero[mode] - (1.-x))))
        parallel = model(AnalyticField(lambda point: x, lambda point: (0., 0., float(y))))
        if x < 1.:
            roots = parallel.roots(position, np.array([0., 0., 1.]))
            for mode, sign in (("O", 1.), ("X", -1.)):
                errors["R_L"].append(float(abs(roots[mode] - (1.-x/(1.+sign*float(y))))))
        else:
            # The R/L transverse waves exist separately. The production O/X continuation
            # excludes the exactly axial crossing rather than changing the circular label.
            try:
                status = parallel.root(position, [0., 0., 1.]).status
            except ValueError as exc:
                status = str(exc)
            excluded_axial[str(x)] = status

    # Collision handling is the shared standalone attenuation entry, separate from real ECEF rays.
    x, z = mp.mpf("0.67"), mp.mpf("0.0009")
    triad = (np.sqrt(.75), 0., .5)
    omega = 2 * np.pi * FREQ * 1e6
    collisional = appleton_hartree_roots(omega, float(x)*NE_UNIT, triad, (0., 0., 1.),
                                        FREQ*float(y), omega*float(z), plasma_coefficient=COEF)
    for mode in ("O", "X"):
        errors["collision"].append(float(abs(collisional[mode] - complex(booker_mode(x, y, mp.mpf(".25"), mode, z)))))
    largest = {name: max(vals) if all(np.isfinite(vals)) else None for name, vals in errors.items()}
    checks = {name: value is not None and value <= LIMIT["root"] for name, value in largest.items()}
    checks["exact_axial_X_ge_1_explicit_unresolved"] = len(excluded_axial) == 2 and all(
        "axial" in status.lower() and "unresolved" in status.lower() for status in excluded_axial.values())
    return dict(max_root_error_n2=largest, exactly_axial_X_ge_1=excluded_axial), checks


def derivatives(mode, step, *, location):
    center = {"interior": xyz(31., 121., 280.), "top": xyz(31., 121., 499.995),
              "tangent_edge": xyz(0., 0., 499.99999999)}[location]
    x0 = .99994 if location == "interior" else .73
    dx = np.array([.0001, -.0004, .0008])
    y0 = np.array([.06, -.02, .119])
    dy = np.array([[1e-5, 4e-4, -2e-4], [6e-4, -2e-4, 1e-5], [1e-4, 2e-5, -3e-4]])
    medium = AnalyticField(lambda point: x0 + dx @ (point-center),
                           lambda point: y0 + dy @ (point-center))
    system = model(medium, mode=mode, step=step)
    qdir = np.array([.7, .45, .31])
    qdir /= np.linalg.norm(qdir)
    n2 = float(booker_mode(mp.mpf(x0), mp.mpf(np.linalg.norm(y0)),
                           mp.mpf((qdir @ y0)**2 / (y0 @ y0)), mode))
    q = np.sqrt(n2) * qdir
    state = np.r_[center, system.k0*q, 0.]

    def reference(*args):
        r, qmp, w = args[:3], args[3:6], args[6]
        x = (mp.mpf(x0) + mp.fdot(dx, r))/w**2
        yvec = [(mp.mpf(v) + mp.fdot(row, r))/w for v, row in zip(y0, dy)]
        y2, q2 = mp.fdot(yvec, yvec), mp.fdot(qmp, qmp)
        c2 = mp.fdot(qmp, yvec)**2 / (q2 * y2)
        return q2 - w*w*booker_mode(x, mp.sqrt(y2), c2, mode)

    ref = np.array([float(mp.diff(reference, tuple(np.r_[0., 0., 0., q, 1.]),
                                  tuple(int(i == j) for j in range(7)))) for i in range(7)])
    dr, dk, dw, diag = ah.dispersion_gradients_ah3d_ecef(state, system)
    vg = ah.group_velocity_ah3d_ecef(state, system)
    projected, _, project_ok = ah.project_dispersion_ah3d_ecef(np.r_[center, 1.0001*state[3:6], 0.], system)
    normalized = np.r_[dr/system.k0**2, dk/system.k0, dw*system.omega/system.k0**2]
    dr_err, dk_err = [float(np.linalg.norm((normalized-ref)[a:b])) for a,b in ((0,3),(3,6))]
    dw_err = abs(float(normalized[6]-ref[6]))
    vg_ref = -C_KM_S * ref[3:6] / ref[6]
    vg_rel = float(np.linalg.norm(vg-vg_ref) / np.linalg.norm(vg_ref))
    projection_error = ah.hamiltonian_residual_ah3d_ecef(projected, system) if project_ok else None
    pol = np.r_[projected[:3], projected[3:6]/system.k0, 1.]
    projected_reference = float(abs(reference(*[mp.mpf(u) for u in np.r_[pol[:3]-center, pol[3:]]]))) if project_ok else None
    return (dict(dr_error=dr_err, dk_error=dk_err, dw_error=dw_err, dw_normalized=float(normalized[6]),
                 group_velocity_relative_error=vg_rel, projection_residual=projection_error,
                 independent_projection_residual=projected_reference, stability_ratio=diag["stability_ratio"],
                 invalid_field_calls=medium.invalid_evaluations),
            dict(dr=dr_err <= LIMIT["r_absolute"] + LIMIT["r_relative"]*np.linalg.norm(ref[:3]),
                 dk=dk_err <= LIMIT["kw_absolute"] + LIMIT["kw_relative"]*np.linalg.norm(ref[3:6]),
                 dw=dw_err <= LIMIT["kw_absolute"] + LIMIT["kw_relative"]*abs(ref[6]),
                 vg=vg_rel <= 3e-5, projection=bool(project_ok) and max(projection_error, projected_reference) <= LIMIT["dispersion"],
                 domain=not any(medium.invalid_evaluations.values()), stable=diag["stability_ratio"] <= 1.))


def richardson_controls():
    center = xyz(31., 121., 250.)
    state = np.r_[center, 100., 0., 0., 0.]
    slope = 1e-4

    def run(field_shape):
        medium = AnalyticField(lambda point: .4 + slope*(point[0]-center[0]) + field_shape(point[0]-center[0]))
        system = model(medium)
        try:
            gradient, diag = ah.spatial_gradient_ah3d_ecef(state, system)
        except ah.SpatialDerivativeError as error:
            return dict(algebraically_unresolved=str(error), nominal_ratio=system.fd_nominal_stability_ratio_max)
        return dict(error=float(np.linalg.norm(gradient/system.k0**2-[slope, 0., 0.])),
                    nominal_ratio=diag["nominal_stability_ratio"], ratio=diag["stability_ratio"],
                    richardson_refined=diag["richardson_refined"])

    cubic = run(lambda u: .1*u**3)
    c1_seam = run(lambda u: .02*u*abs(u))
    return (dict(smooth_cubic=cubic, C1_seam=c1_seam),
            dict(cubic_triggered_nominal_gate=cubic["nominal_ratio"] > 1.,
                 cubic_recovered=bool(cubic.get("richardson_refined")) and cubic["ratio"] <= 1. and cubic["error"] <= 1e-11,
                 nonsmooth_seam_rejected=("no stable multiscale" in c1_seam.get("algebraically_unresolved", "")
                                          and c1_seam["nominal_ratio"] > 1.)))


def xyz(lat, lon, height):
    phi, lam = np.radians([lat, lon])
    n = A_EARTH / np.sqrt(1. - E2_EARTH*np.sin(phi)**2)
    return np.array([(n+height)*np.cos(phi)*np.cos(lam), (n+height)*np.cos(phi)*np.sin(lam),
                     (n*(1.-E2_EARTH)+height)*np.sin(phi)])


def independent_geodetic(point):
    x, y, z = point
    r = np.hypot(x, y)

    def equation(phi):
        n = A_EARTH / np.sqrt(1.-E2_EARTH*np.sin(phi)**2)
        return r*np.tan(phi)-E2_EARTH*n*np.sin(phi)-z

    phi = brentq(equation, -np.pi/2+1e-8, np.pi/2-1e-8, xtol=5e-16)
    n = A_EARTH/np.sqrt(1.-E2_EARTH*np.sin(phi)**2)
    return np.degrees(phi), np.degrees(np.arctan2(y, x)), r/np.cos(phi)-n


def tangent(lat, lon, elev, az):
    phi, lam, el, azm = np.radians([lat, lon, elev, az])
    up = np.array([np.cos(phi)*np.cos(lam), np.cos(phi)*np.sin(lam), np.sin(phi)])
    east = np.array([-np.sin(lam), np.cos(lam), 0.])
    north = np.cross(up, east)
    return up*np.sin(el) + np.cos(el)*(north*np.cos(azm)+east*np.sin(azm))


def run_ray(system, *launch, length, tx_height=0.):
    lat, lon, elev, az = launch
    return ah.trace_ray_ah3d_ecef(system, tx_lat_deg=lat, tx_lon_deg=lon, tx_height_km=tx_height,
                                 elevation_deg=elev, bearing_deg=az, h_stop_km=500.,
                                 max_path_km=length, profile="L2")


def trace_metrics(ray, medium):
    return dict(status=ray["termination_status"], failure=ray["failure_reason"],
                apex_height_km=ray["apex_height_km"], last_ecef_km=ray["trajectory_ecef_km"][-1].tolist(),
                geom_path_km=ray["geom_path_km"], group_path_km=ray["group_path_km"],
                tau_ms=ray["tau_ms"], constraint=ray["hamiltonian_residual_max"],
                event_interval_km=ray["event_localization_error_max_km"],
                event_types=[v["event"] for v in ray["event_history"]],
                invalid_field_calls=medium.invalid_evaluations, saved_nodes=len(ray["trajectory_ecef_km"]))


def shared_checks(ray, medium):
    return dict(l2=ray["integration_profile"] == "L2" and ray["integration_settings"]["rtol"] == 1e-10,
                physical_ne_b_domain=not any(medium.invalid_evaluations.values()),
                shell=ray["hamiltonian_residual_max"] <= LIMIT["dispersion"],
                event_interval=ray["event_localization_error_max_km"] <= LIMIT["event"],
                geom_and_group_monotonic=np.all(np.diff(ray["trajectory_geom_path_km"]) >= 0)
                and np.all(np.diff(ray["trajectory_group_time_s"]) >= 0))


def b0_shell(ray, system, x_values):
    q = ray["wavevector_ecef_km^-1"] / system.k0
    return float(np.max(np.abs(np.sum(q*q, axis=1)-1.+x_values)))


def vertical(step, height, tx_height=0.):
    medium = AnalyticField(lambda point: max(0., ecef_to_geodetic(point)[2])/height)
    system = model(medium, step=step)
    excursion = height-tx_height
    group = 4*height*np.sqrt(1.-tx_height/height)
    ray = run_ray(system, 0., 0., 90., 0., length=(2.*excursion if tx_height else 2.2*height), tx_height=tx_height)
    obs = trace_metrics(ray, medium)
    obs.update(reference_apex_km=height, reference_geom_km=2*excursion, reference_group_km=group,
               position_error_km=float(np.linalg.norm(ray["trajectory_ecef_km"][-1]-xyz(0., 0., tx_height))),
               geom_error_km=abs(ray["geom_path_km"]-2*excursion), group_error_km=abs(ray["group_path_km"]-group),
               tau_error_ms=abs(ray["tau_ms"]-group/C_KM_S*1000.),
               apex_error_km=None if ray["apex_height_km"] is None else abs(ray["apex_height_km"]-height),
               independent_shell=b0_shell(ray, system, np.maximum(0, ray["trajectory_ecef_km"][:,0]-A_EARTH)/height))
    checks = shared_checks(ray, medium)
    checks.update(natural_turn_and_descent=ray["termination_status"] == ("max_path" if tx_height else "ground")
                  and ray["wavevector_ecef_km^-1"][-1,0] < 0., one_turn=ray["turning_point_count"] == 1,
                  apex=obs["apex_error_km"] is not None and obs["apex_error_km"] <= LIMIT["height"],
                  independent_shell=obs["independent_shell"] <= LIMIT["dispersion"],
                  position=obs["position_error_km"] <= LIMIT["position"],
                  geom=obs["geom_error_km"] <= LIMIT["geom"], group=obs["group_error_km"] <= LIMIT["group"])
    return obs, checks


def inclined(step):
    # Density is linear in an ECEF coordinate. The exact orbit is a parabola,
    # including the independent intersection with the actual equatorial ground circle.
    height, x_start, elevation = 36., .23, 63.
    medium = AnalyticField(lambda point: max(0., x_start+(point[0]-A_EARTH)/height))
    system = model(medium, step=step)
    ray = run_ray(system, 0., 0., elevation, 90., length=150.)
    initial_qx, qy = np.sqrt(1.-x_start) * np.array([np.sin(np.radians(elevation)), np.cos(np.radians(elevation))])

    def position(group_path):
        return np.array([A_EARTH+initial_qx*group_path-group_path**2/(4*height), qy*group_path, 0.])

    group = brentq(lambda v: np.linalg.norm(position(v))-A_EARTH, 1., 8*height, xtol=1e-10)
    geom, _ = quad(lambda v: np.hypot(initial_qx-v/(2*height), qy), 0., group, epsabs=1e-11)
    apex_group = brentq(lambda v: position(v) @ np.array([initial_qx-v/(2*height), qy, 0.]), 0., group)
    apex = np.linalg.norm(position(apex_group))-A_EARTH
    q = ray["wavevector_ecef_km^-1"]/system.k0
    obs = trace_metrics(ray, medium)
    obs.update(reference_geom_km=geom, reference_group_km=group, reference_apex_km=apex,
               geom_error_km=abs(ray["geom_path_km"]-geom), group_error_km=abs(ray["group_path_km"]-group),
               tangential_q_error=float(np.max(np.abs(q[:, 1]-qy))),
               position_error_km=float(np.linalg.norm(ray["trajectory_ecef_km"][-1]-position(group))),
               apex_error_km=None if ray["apex_height_km"] is None else abs(ray["apex_height_km"]-apex),
               independent_shell=b0_shell(ray, system, x_start+(ray["trajectory_ecef_km"][:,0]-A_EARTH)/height),
               apex_radial_group_velocity_km_s=ray["apex_radial_group_velocity_km_s"])
    checks = shared_checks(ray, medium)
    checks.update(ground=ray["termination_status"] == "ground", one_turn=ray["turning_point_count"] == 1,
                  q_tangential=obs["tangential_q_error"] <= LIMIT["tangential"],
                  normal_speed_switch=(ray["apex_radial_group_velocity_km_s"] is not None
                                       and abs(ray["apex_radial_group_velocity_km_s"]) <= 1e-3),
                  independent_shell=obs["independent_shell"] <= LIMIT["dispersion"],
                  apex=obs["apex_error_km"] is not None and obs["apex_error_km"] <= LIMIT["height"],
                  position=obs["position_error_km"] <= LIMIT["position"],
                  geom=obs["geom_error_km"] <= LIMIT["geom"], group=obs["group_error_km"] <= LIMIT["group"])
    return obs, checks


def vacuum(step, label):
    lat, lon = 31., 121.
    elevation = 90. if label in {"vertical_top", "equatorial_top"} else 36.
    azimuth = 66.
    lateral = label in {"side_first", "latitude_side", "mixed_near_corner"}
    eastern_edge = 121.005
    tx_height = 498.8
    latitude = (-89., 89.)
    longitude = (80., 155.)
    if label == "equatorial_top":
        lat, lon = 0., 0.
        longitude = (-10., 10.)
    elif label == "grazing_top":
        tx_height, elevation = 499.99999, .001
    elif label == "side_first":
        longitude = (120., eastern_edge)
    elif label in {"latitude_side", "mixed_near_corner"}:
        lat, lon, elevation, azimuth = 45.005, 0., 35., 180.
        tx_height = 100. if label == "latitude_side" else 499.575
        longitude, latitude = (-10., 10.), (45., 50.)
    medium = AnalyticField(lambda point: 0., latitude=latitude, longitude=longitude, vacuum_pad=True)
    system = model(medium, step=step)
    ray = run_ray(system, lat, lon, elevation, azimuth, length=5., tx_height=tx_height)
    start = xyz(lat, lon, tx_height)
    direction = tangent(lat, lon, elevation, azimuth)
    coordinate_axis, boundary = ((0, latitude[0]) if label in {"latitude_side", "mixed_near_corner"}
                                 else (1, eastern_edge) if lateral else (2, 500.))
    distance = brentq(lambda value: independent_geodetic(start+value*direction)[coordinate_axis]-boundary,
                      1e-9, 5., xtol=1e-11)
    last = ray["trajectory_ecef_km"][-1]
    end_coord = independent_geodetic(last)
    velocity = ah.group_velocity_ah3d_ecef(np.r_[last, ray["wavevector_ecef_km^-1"][-1], 0.], system)
    radial = float(velocity @ tangent(*end_coord[:2], 90., 0.))
    group_vel_error = float(np.linalg.norm(velocity/C_KM_S-direction))
    coordinate_error = abs(end_coord[coordinate_axis]-boundary) * (111. if lateral else 1.)
    obs = trace_metrics(ray, medium)
    obs.update(reference_distance_km=distance, boundary_error_km=coordinate_error,
               geom_error_km=abs(ray["geom_path_km"]-distance), group_error_km=abs(ray["group_path_km"]-distance),
               position_error_km=float(np.linalg.norm(last-start-distance*direction)),
               direction_error=group_vel_error, radial_velocity_km_s=radial,
               final_event=ray["event_history"][-1] if ray["event_history"] else None)
    checks = shared_checks(ray, medium)
    checks.update(correct_boundary=ray["termination_status"] == ("grid_exit" if lateral else "upper_boundary"),
                  boundary=coordinate_error <= LIMIT["boundary"], radial_outward=radial > 0.,
                  direction=group_vel_error <= LIMIT["direction"], geometry=obs["position_error_km"] <= LIMIT["vacuum"],
                  geom=obs["geom_error_km"] <= LIMIT["vacuum"], group=obs["group_error_km"] <= LIMIT["vacuum"])
    if label == "mixed_near_corner":
        top_distance = brentq(lambda value: independent_geodetic(start+value*direction)[2]-500., 0., 5., xtol=1e-11)
        obs["reference_top_after_side_km"] = top_distance-distance
        checks["first_of_distinct_boundaries"] = 0. < top_distance-distance < .05
    return obs, checks


def collect(fn, *args, **kwargs):
    started = time.monotonic()
    try:
        metrics, checks = fn(*args, **kwargs)
        checks = {name: bool(value) for name, value in checks.items()}
        return dict(metrics=metrics, checks=checks, elapsed_s=time.monotonic()-started, status="PASS" if all(checks.values()) else "FAIL")
    except (ValueError, RuntimeError, FloatingPointError, ArithmeticError) as err:
        return dict(status="FAIL", error=f"{type(err).__name__}: {err}", elapsed_s=time.monotonic()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("static", "rays", "all"), nargs="?", default="all")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    tracked = (Path(__file__), REPLAY, ROOT/"models/ray_tracer_ah_3d_ecef.py", ROOT/"models/dispersion_ah.py")
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in tracked}
    results = {}

    def check(name, fn, *values, **kwargs):
        results[name] = collect(fn, *values, **kwargs)
        failed = [k for k,v in results[name].get("checks", {}).items() if not v]
        print(name, results[name]["status"], f'{results[name]["elapsed_s"]:.3f}s', failed or results[name].get("error", ""), flush=True)

    if args.scope != "rays":
        frozen = json.loads(REPLAY.read_text(encoding="utf-8"))
        for case in frozen["cases"]:
            check("stencil_"+case["case"]+"_"+case["field"], stored_stencil, case)
        check("root_limits", root_limits)
        check("richardson_controls", richardson_controls)
        for step in (STEP, STEP/2):
            for branch in ("O", "X"):
                for location in ("interior", "top", "tangent_edge"):
                    check(f"derivatives_{branch}_{step}_{location}", derivatives, branch, step, location=location)
    if args.scope != "static":
        for name, fn, extra in (("vertical", vertical, (24.,)), ("near_top_turn", vertical, (499.98, 498.8)),
                                ("near_top_tangent_turn", vertical, (500.-2e-8, 498.8)), ("inclined", inclined, ()),
                                ("vacuum_vertical_top", vacuum, ("vertical_top",)),
                                ("vacuum_equatorial_top", vacuum, ("equatorial_top",)),
                                ("vacuum_oblique_top", vacuum, ("oblique_top",)), ("vacuum_grazing_top", vacuum, ("grazing_top",)),
                                ("vacuum_side_first", vacuum, ("side_first",)),
                                ("vacuum_latitude_side", vacuum, ("latitude_side",)),
                                ("vacuum_mixed_near_corner", vacuum, ("mixed_near_corner",))):
            first, half = name+"_nominal", name+"_half"
            check(first, fn, STEP, *extra)
            check(half, fn, STEP/2, *extra)
            if all(results[key]["status"] == "PASS" for key in (first, half)):
                a, b = (results[key]["metrics"] for key in (first, half))
                delta = {k: abs(a[k]-b[k]) for k in ("geom_path_km", "group_path_km")}
                delta["position_km"] = float(np.linalg.norm(np.array(a["last_ecef_km"])-b["last_ecef_km"]))
                keys = ("vacuum",)*3 if name.startswith("vacuum_") else ("geom", "group", "position")
                convergence = {key: error <= 2*LIMIT[budget] for (key, error), budget in zip(delta.items(), keys)}
                results[name+"_fd_halving"] = dict(metrics=delta, checks=convergence,
                                                     status="PASS" if all(convergence.values()) else "FAIL")
    report = dict(scope=args.scope, precision=dict(profile="L2", spatial_fd_km=[STEP, STEP/2], mp_digits=mp.mp.dps),
                  thresholds=LIMIT, sha256=hashes,
                  sources_unchanged=all(digest(p) == hashes[str(p.relative_to(ROOT))] for p in tracked), cases=results)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    failures = sum(row["status"] != "PASS" for row in results.values())
    print(f"AH3D cutoff/top {args.scope}: {failures}/{len(results)} failure(s)")
    return int(bool(failures) or not report["sources_unchanged"])


if __name__ == "__main__":
    raise SystemExit(main())
