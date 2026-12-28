"""S4x full-ground AH/PH comparison and low-layer approximation control.

Run from code/ as ``python -B -m ray_wave_oneway.full_path_validation ah``;
subsequent stages ``ph``, ``approx`` and ``analyze`` are independently
restartable. No legacy model configuration is modified on disk.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from types import MethodType

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicSpline
from scipy.io import loadmat, savemat
from scipy.optimize import brentq

from models.geomagnetic_field_3d import GYRO_MHZ_PER_T
from models.ray_tracer_ah_3d_ecef import (
    group_velocity_ah3d_ecef, launch_state_ah3d_ecef,
    project_dispersion_ah3d_ecef, trace_ray_ah3d_ecef,
)
from . import pharlap_validation as pv
from .ah_adapter import trace_to_plane
from .ecef_tid_ground import _models
from .ecef_tid05_corrected import _batch_ne


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output2/ray_wave_oneway/full_path_validation_20261109"
S4W = ROOT / "output2/ray_wave_oneway/pharlap_validation_20261109"
NAMES = ("smooth", "tid01", "tid05")
AMPLITUDES = (0., .01, .05)
PH_C = 80.6163849431291
PH_G = 27992.492071667


def _model(amp):
    case, smooth, tid, params = _models(amp)
    model = smooth if amp == 0 else tid
    model.plasma_coefficient = PH_C
    original_field = model._magnetic_field

    def matched_field(self, point, t=0.0):
        gyro, direction = original_field(point, t=t)
        return gyro * (PH_G / GYRO_MHZ_PER_T), direction

    model._magnetic_field = MethodType(matched_field, model)
    return case, model, params


def _save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")


def stage_ah():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, amp in zip(NAMES, AMPLITUDES):
        started = time.perf_counter()
        case, model, _ = _model(amp)
        ray = trace_ray_ah3d_ecef(model, tx_lat_deg=case.tx_lat_deg,
            tx_lon_deg=case.tx_lon_deg, tx_height_km=0., elevation_deg=70.,
            bearing_deg=0., h_stop_km=300., max_path_km=1000.,
            medium_time_s=0., profile="L2")
        if ray["termination_status"] != "ground":
            raise RuntimeError(f"{name}: full AH terminated as {ray['termination_status']}")
        pos = np.asarray(ray["trajectory_ecef_km"])
        wave = np.asarray(ray["wavevector_ecef_km^-1"])
        s = np.asarray(ray["trajectory_geom_path_km"])
        t = np.asarray(ray["trajectory_group_time_s"])
        assert len(s) == len(pos) == len(wave) == len(t) and np.all(np.diff(s) > 0)
        np.savez_compressed(OUT / f"ah_full_{name}.npz", s_km=s, pos_km=pos,
                            k_rad_km=wave, group_time_s=t)
        rec = {"case": name, "termination": ray["termination_status"],
               "point_count": len(s), "elapsed_s": time.perf_counter()-started,
               "apex_height_km": ray["apex_height_km"],
               "ground_height_km": float(np.linalg.norm(pos[-1])-6371.),
               "group_time_s": float(t[-1]),
               "launch_position_ecef_km": pos[0].tolist(),
               "launch_k_rad_km": wave[0].tolist(),
               "dispersion_residual_max": ray["hamiltonian_residual_max"]}
        _save_json(OUT / f"ah_full_{name}.json", rec)
        print("S4X_AH_FULL", json.dumps(rec), flush=True)


def build_ph_input():
    cases, _ = pv.load_accepted()
    lat, lon, height = np.linspace(-.5, 2.5, 121), np.linspace(-.2, .2, 17), np.linspace(0., 300., 401)
    lat3, lon3, h3 = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), height, indexing="ij")
    radius = 6371. + h3
    points = np.stack((radius*np.cos(lat3)*np.cos(lon3),
                       radius*np.cos(lat3)*np.sin(lon3), radius*np.sin(lat3)), axis=-1)
    fields = []
    for data in cases:
        case = data["case"]
        ne = _batch_ne(case, data["model"].provider, points)
        assert np.all(np.isfinite(ne)) and np.min(ne) >= 0
        fields.append(ne / 1e6)
    b_lat, b_lon, b_h = np.linspace(-.5, 2.5, 7), np.linspace(-.2, .2, 5), np.linspace(0., 300., 11)
    bshape = (len(b_lat), len(b_lon), len(b_h))
    b = np.asarray(cases[0]["model"].geomagnetic_provider.get_B_ecef_T(np.array([6371.,0.,0.]), t=0), float)
    gp = np.array([lat[0],lat[1]-lat[0],len(lat),lon[0],lon[1]-lon[0],len(lon),height[0],height[1]-height[0],len(height)], float)
    bp = np.array([b_lat[0],b_lat[1]-b_lat[0],len(b_lat),b_lon[0],b_lon[1]-b_lon[0],len(b_lon),b_h[0],b_h[1]-b_h[0],len(b_h)], float)
    full = [np.load(OUT/f"ah_full_{n}.npz", allow_pickle=False) for n in NAMES]
    k0 = 2*np.pi*8e6/c*1000.
    data = dict(ne_cm3=np.stack(fields, axis=-1), collision_Hz=np.zeros(fields[0].shape),
        iono_grid_parms=gp, geomag_grid_parms=bp,
        Bx_T=np.full(bshape,b[0]), By_T=np.full(bshape,b[1]), Bz_T=np.full(bshape,b[2]),
        initial_position_km=np.array([d["pos_km"][0] for d in full]),
        initial_p=np.array([d["k_rad_km"][0]/k0 for d in full]), tol=np.array([1e-8,.01,1.]))
    savemat(OUT/"pharlap_input.mat", data, do_compression=True)
    print("S4X_PH_INPUT", data["ne_cm3"].shape, flush=True)


def stage_ph():
    build_ph_input()
    pv.OUT = OUT
    pv.run_matlab()


def stage_approx():
    cases, reference = pv.load_accepted()
    entrance = reference["arrays"]["start_ecef_km"]
    in_normal = reference["arrays"]["input_basis"][:,0]
    target = reference["arrays"]["target_ecef_km"]
    normal = reference["arrays"]["output_normal"]
    for data in cases:
        name, amp = data["name"], data["amp"]
        started = time.perf_counter()
        case, model, _ = _model(amp)
        launch = launch_state_ah3d_ecef(model, tx_lat_deg=case.tx_lat_deg,
            tx_lon_deg=case.tx_lon_deg, tx_height_km=0., elevation_deg=70.,
            bearing_deg=0., medium_time_s=0.)
        k = launch[3:6]
        u = k / np.linalg.norm(k)
        distance = float((entrance - launch[:3])@in_normal / (u@in_normal))
        start = launch[:3] + distance*u
        state, correction, ok = project_dispersion_ah3d_ecef(np.r_[start,k,0.],model,t=0.)
        if not ok:
            raise RuntimeError(f"{name}: no on-shell vacuum entrance projection")
        ray = trace_to_plane(model, start, state[3:6], target, normal,
                             max_path_km=600., direction=1, medium_time_s=0., max_step_km=.5)
        if ray["termination_status"] != "receiver_plane_crossed":
            raise RuntimeError(f"{name}: approximate segment did not reach exit")
        np.savez_compressed(OUT/f"ah_approx_{name}.npz", s_km=ray["path_km"],
                            pos_km=ray["trajectory_ecef_km"], k_rad_km=ray["wavevector_ecef_rad_km"],
                            group_time_s=ray["group_time_s"], action_rad=ray["action_rad"],
                            low_tx_km=distance, launch_k_rad_km=k, tx_ecef_km=launch[:3])
        _save_json(OUT/f"ah_approx_{name}.json", {"case":name,"elapsed_s":time.perf_counter()-started,
            "entrance_ecef_km":start.tolist(),"low_tx_km":distance,
            "projection_correction":float(correction),
            "dispersion_residual_max":float(ray["max_normalized_dispersion_residual"])})
        print("S4X_AH_APPROX", name, "elapsed_s", time.perf_counter()-started, flush=True)


def _splines(ray):
    return (CubicSpline(ray["s_km"],ray["pos_km"],axis=0),
            CubicSpline(ray["s_km"],ray["k_rad_km"],axis=0),
            CubicSpline(ray["s_km"],ray["group_time_s"]))


def _plane_state(ray, point, normal, which="last"):
    s, xyz = ray["s_km"], ray["pos_km"]
    signed = (xyz-point)@normal
    index = np.flatnonzero(signed[:-1]*signed[1:] <= 0.)
    p, k, t = _splines(ray)
    apex_index = int(np.argmax(np.linalg.norm(xyz,axis=1)))
    if which == "last":
        # A tangent plane can also be crossed on ascent.  Never confuse it
        # with the descending RX intersection.
        index = index[index >= apex_index]
    if len(index):
        j = int(index[0] if which == "first" else index[-1])
        root = brentq(lambda q: float((p(q)-point)@normal), s[j], s[j+1], xtol=1e-12)
    elif which == "last":
        # At a spherical surface exactly tangent to the plane, roundoff in
        # the ground event may leave the final point nanometres short of it.
        # Permit only a tiny continuation; never substitute an ascent cross.
        slope = float(p(s[-1],1)@normal)
        step = -float((p(s[-1])-point)@normal)/slope
        if not np.isfinite(step) or abs(step) > 1e-5:
            raise RuntimeError("descending plane crossing not covered by full ray")
        root = float(s[-1]+step)
    else:
        raise RuntimeError("ray does not cross requested plane")
    return {"s_km":float(root), "pos_km":p(root), "k_rad_km":k(root), "time_s":float(t(root))}


def _action(ray, end=None, order=6):
    s = ray["s_km"]
    end = s[-1] if end is None else float(end)
    knots = np.r_[s[s < end], end]
    knots = np.unique(knots)
    p, k, _ = _splines(ray)
    x, w = np.polynomial.legendre.leggauss(order)
    mid = .5*(knots[1:]+knots[:-1])
    half = .5*(knots[1:]-knots[:-1])
    sample = mid[:,None] + half[:,None]*x[None,:]
    integrand = np.sum(k(sample)*p(sample,1),axis=-1)
    return float(np.sum(half[:,None]*w[None,:]*integrand))


def _straight_plane(point, direction, center, normal):
    u = direction/np.linalg.norm(direction)
    distance = float((center-point)@normal/(u@normal))
    if distance <= 0:
        raise ValueError("plane must lie forward")
    return point+distance*u, distance


def _straight_ground(point, direction, radius=6371.):
    u = direction/np.linalg.norm(direction)
    q = float(point@u)
    disc = q*q - float(point@point-radius*radius)
    if disc < 0: raise ValueError("straight ray misses spherical Earth")
    distance = -q-np.sqrt(disc)
    if distance <= 0: raise ValueError("ground must lie forward")
    return point+distance*u, float(distance)


def _unit(v):
    return np.asarray(v)/np.linalg.norm(v)


def _angle_difference(a, b):
    a = _unit(a); b = _unit(b)
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)), a@b)))


def _plain_state(state):
    return {"s_km":state["s_km"],"position_ecef_km":state["pos_km"].tolist(),
            "k_ecef_rad_km":state["k_rad_km"].tolist(),"group_time_s":state["time_s"]}


def _full_to_simple(full, simple, model, rx, rx_normal, k0):
    cross = _plane_state(full,rx,rx_normal,"last")
    end, k = simple["pos_km"][-1], simple["k_rad_km"][-1]
    group = group_velocity_ah3d_ecef(np.r_[end,k,0.],model,t=0.)
    phase_plane, phase_len = _straight_plane(end,k,rx,rx_normal)
    group_plane, group_len = _straight_plane(end,group,rx,rx_normal)
    phase_ground, phase_ground_len = _straight_ground(end,k)
    group_ground, _ = _straight_ground(end,group)
    low_tx = float(simple["low_tx_km"])
    simple_time = float(simple["group_time_s"][-1] + (low_tx+phase_len)*1000./c)
    # Use the same trajectory-spline quadrature for both sides.  Mixing a
    # spline-derived full-ray action with the approximate segment's directly
    # integrated action introduces a visible, purely numerical offset.
    simple_spline_action = _action(simple)
    simple_phase = float(simple_spline_action + k0*(low_tx+phase_len))
    full_phase = _action(full,cross["s_km"])
    # Compare both eikonals at the full ray's crossing, separated only by the
    # small difference between their intersections, using a local phase plane.
    simple_phase_at_full = simple_phase + float(k0*_unit(k)@(cross["pos_km"]-phase_plane))
    full_az, full_el = pv.arrival(cross["pos_km"],cross["k_rad_km"])
    simp_az, simp_el = pv.arrival(phase_plane,k)
    full_ground = full["pos_km"][-1]
    full_rx_group = group_velocity_ah3d_ecef(np.r_[cross["pos_km"],cross["k_rad_km"],cross["time_s"]],model,t=0.)
    full_ground_group = group_velocity_ah3d_ecef(np.r_[full_ground,full["k_rad_km"][-1],full["group_time_s"][-1]],model,t=0.)
    full_group_az,full_group_el=pv.arrival(cross["pos_km"],full_rx_group)
    return {
        "rx_plane_position_difference_m":float(np.linalg.norm(cross["pos_km"]-phase_plane)*1000.),
        "ground_sphere_position_difference_m":float(np.linalg.norm(full_ground-phase_ground)*1000.),
        "rx_plane_group_delay_difference_ps":(cross["time_s"]-simple_time)*1e12,
        "rx_plane_eikonal_difference_rad":full_phase-simple_phase_at_full,
        "simple_spline_minus_ode_action_rad":float(simple_spline_action-simple["action_rad"][-1]),
        "phase_comparison_note":"Geometric eikonal at the full ray's RX-plane intersection; simplified ray is locally continued by its phase gradient to that nearby point. Excludes polarization, turning-point and finite-beam phase.",
        "arrival_phase_az_difference_deg":float((full_az-simp_az+180.)%360.-180.),
        "arrival_phase_el_difference_deg":full_el-simp_el,
        "rx_plane_phase_vs_group_extension_m":float(np.linalg.norm(phase_plane-group_plane)*1000.),
        "ground_phase_vs_group_extension_m":float(np.linalg.norm(phase_ground-group_ground)*1000.),
        "exit_phase_vs_group_direction_deg":_angle_difference(k,group),
        "full_rx_phase_vs_group_direction_deg":_angle_difference(cross["k_rad_km"],full_rx_group),
        "full_ground_phase_vs_group_direction_deg":_angle_difference(full["k_rad_km"][-1],full_ground_group),
        "full_rx_group_minus_phase_az_deg":float((full_group_az-full_az+180.)%360.-180.),
        "full_rx_group_minus_phase_el_deg":full_group_el-full_el,
        "full_rx_plane_height_m":float((np.linalg.norm(cross["pos_km"])-6371.)*1000.),
        "simple_rx_plane_height_m":float((np.linalg.norm(phase_plane)-6371.)*1000.),
        "full_rx_plane_ecef_km":cross["pos_km"].tolist(),
        "simple_rx_plane_ecef_km":phase_plane.tolist(),
        "simple_group_rx_plane_ecef_km":group_plane.tolist(),
        "full_ground_ecef_km":full_ground.tolist(),
        "simple_phase_ground_ecef_km":phase_ground.tolist(),
        "simple_group_ground_ecef_km":group_ground.tolist(),
        "full_rx_plane_group_time_s":cross["time_s"],
        "simple_rx_plane_group_time_s":simple_time,
        "full_rx_eikonal_rad":full_phase,
        "simple_rx_eikonal_at_full_rad":simple_phase_at_full,
        "simplified_low_tx_km":low_tx, "simplified_low_rx_km":phase_len,
        "simplified_low_rx_to_sphere_km":phase_ground_len,
    }


def _old_s4_simple(name):
    """S4 geometry retraced in S4w with PH-matched constants."""
    with np.load(S4W/"controls/ah_reference.npz",allow_pickle=False) as d:
        prefix = f"{name}_ah_reference_"
        s, xyz = d[prefix+"path_km"].copy(),d[prefix+"ecef_km"].copy()
        k,t=d[prefix+"k_rad_km"].copy(),d[prefix+"time_s"].copy()
    simple = dict(s_km=s,pos_km=xyz,k_rad_km=k,group_time_s=t,
                  action_rad=np.array([0.,_action(dict(s_km=s,pos_km=xyz,k_rad_km=k,group_time_s=t))]),
                  low_tx_km=float(np.linalg.norm(xyz[0]-np.array([6371.,0.,0.]))))
    return simple


def _actual_s4_simple(data):
    """Unmodified S4 beam center with its original physical constants."""
    return {"s_km":np.asarray(data["beam"]["planes_m"],float)/1000.,
            "pos_km":np.asarray(data["path"],float),
            "k_rad_km":np.asarray(data["samples"][:,3:6],float)*1000.,
            "group_time_s":np.asarray(data["samples"][:,6],float),
            "action_rad":np.asarray(data["samples"][:,7],float),
            "low_tx_km":float(np.linalg.norm(data["path"][0]-np.array([6371.,0.,0.])))}


def stage_analyze():
    cases, reference = pv.load_accepted()
    input_center = reference["arrays"]["start_ecef_km"]
    input_normal = reference["arrays"]["input_basis"][:,0]
    target, out_normal = reference["arrays"]["target_ecef_km"], reference["arrays"]["output_normal"]
    rx, rx_normal = reference["rx"]["center_ecef_km"],reference["rx"]["basis_ecef"][:,0]
    out_arrays = {}
    records = {}
    k0 = 2*np.pi*8e6/c*1000.
    for data in cases:
        name = data["name"]
        case, model, params = _model(data["amp"])
        with np.load(OUT/f"ah_full_{name}.npz",allow_pickle=False) as f:
            full = {k: f[k].copy() for k in f.files}
        with np.load(OUT/f"ah_approx_{name}.npz",allow_pickle=False) as f:
            simple = {k:f[k].copy() for k in f.files}
        simple_cmp = _full_to_simple(full,simple,model,rx,rx_normal,k0)
        matched_s4 = _old_s4_simple(name)
        matched_s4_cmp = _full_to_simple(full,matched_s4,model,rx,rx_normal,k0)
        old_simple = _actual_s4_simple(data)
        _,original_smooth,original_tid,_ = _models(data["amp"])
        original_model = original_smooth if data["amp"] == 0 else original_tid
        old_cmp = _full_to_simple(full,old_simple,original_model,rx,rx_normal,k0)
        full_in = _plane_state(full,input_center,input_normal,"first")
        full_out = _plane_state(full,target,out_normal,"last")
        ah_exit_old = old_simple["pos_km"][-1]
        input_match = {"full":_plain_state(full_in),
            "original_s4_position_ecef_km":old_simple["pos_km"][0].tolist(),
            "original_s4_k_ecef_rad_km":old_simple["k_rad_km"][0].tolist(),
            "s4w_matched_position_ecef_km":matched_s4["pos_km"][0].tolist(),
            "s4w_matched_k_ecef_rad_km":matched_s4["k_rad_km"][0].tolist(),
            "original_s4_group_time_s":float(old_simple["low_tx_km"]*1000./c),
            "full_minus_original_position_m":float(np.linalg.norm(full_in["pos_km"]-old_simple["pos_km"][0])*1000.),
            "full_minus_original_k_rad_km":(full_in["k_rad_km"]-old_simple["k_rad_km"][0]).tolist(),
            "full_minus_original_group_time_ps":float((full_in["time_s"]-old_simple["low_tx_km"]*1000./c)*1e12)}
        output_match = {"full":_plain_state(full_out),
            "original_s4_position_ecef_km":ah_exit_old.tolist(),
            "original_s4_k_ecef_rad_km":old_simple["k_rad_km"][-1].tolist(),
            "s4w_matched_position_ecef_km":matched_s4["pos_km"][-1].tolist(),
            "s4w_matched_k_ecef_rad_km":matched_s4["k_rad_km"][-1].tolist(),
            "original_s4_group_time_s":float(old_simple["low_tx_km"]*1000./c+old_simple["group_time_s"][-1]),
            "full_minus_original_position_m":float(np.linalg.norm(full_out["pos_km"]-ah_exit_old)*1000.),
            "full_minus_original_k_rad_km":(full_out["k_rad_km"]-old_simple["k_rad_km"][-1]).tolist(),
            "full_minus_original_group_time_ps":float((full_out["time_s"]-old_simple["low_tx_km"]*1000./c-old_simple["group_time_s"][-1])*1e12)}
        ph = pv.read_ph(OUT/f"ph_{name}_native.mat")
        if ph["label"] != 1:
            raise RuntimeError(f"{name}: PH did not reach ground; label={ph['label']}")
        np.testing.assert_allclose(full["pos_km"][0],ph["pos"][0],atol=1e-8,rtol=0)
        np.testing.assert_allclose(full["k_rad_km"][0]/k0,ph["p"][0],atol=1e-12,rtol=0)
        ph_s=ph["geometric_km"]-ph["geometric_km"][0]
        assert np.all(np.diff(ph_s)>0)
        ph_ray={"s_km":ph_s,"pos_km":ph["pos"],"k_rad_km":ph["p"]*k0,
                "group_time_s":ph["group_s"]}
        ph_rx=_plane_state(ph_ray,rx,rx_normal,"last")
        ah_rx=_plane_state(full,rx,rx_normal,"last")
        common = np.linspace(0.,min(full["s_km"][-1],ph_s[-1]),1501)
        full_aligned=CubicSpline(full["s_km"],full["pos_km"],axis=0)(common)
        ph_aligned=pv.interp_vec(ph_s,ph["pos"],common)
        errors=np.linalg.norm((full_aligned-ph_aligned)*1000.,axis=1)
        ph_az,ph_el = pv.arrival(ph["pos"][-1],ph["p"][-1])
        ah_az,ah_el = pv.arrival(full["pos_km"][-1],full["k_rad_km"][-1])
        phdata=ph["path_data"]
        raw_ne=np.asarray(phdata["electron_density"],float).reshape(-1)*1e6
        n=min(len(raw_ne),len(ph["pos"]))
        analytic=_batch_ne(case,model.provider,ph["pos"][:n])
        mask=analytic>=1e6
        rel=np.abs(raw_ne[:n]-analytic)/np.maximum(analytic,1.)
        full_vs_ph={"path_rms_m":float(np.sqrt(np.mean(errors**2))),"path_max_m":float(errors.max()),
            "rx_plane_position_difference_m":float(np.linalg.norm(ah_rx["pos_km"]-ph_rx["pos_km"])*1000.),
            "rx_plane_group_delay_difference_us":float((ah_rx["time_s"]-ph_rx["time_s"])*1e6),
            "ground_position_difference_m":float(np.linalg.norm(full["pos_km"][-1]-ph["pos"][-1])*1000.),
            "group_delay_difference_us":float((full["group_time_s"][-1]-ph["group_s"][-1])*1e6),
            "arrival_phase_az_difference_deg":float((ah_az-ph_az+180.)%360.-180.),
            "arrival_phase_el_difference_deg":ah_el-ph_el,
            "ph_ne_relative_rms":float(np.sqrt(np.mean(rel[mask]**2))),
            "ph_ne_relative_max":float(rel[mask].max()),"ph_ne_sample_threshold_m3":1e6}
        full_metadata=json.loads((OUT/f"ah_full_{name}.json").read_text(encoding="utf-8"))
        records[name]={"full_ah":{**full_metadata,"ground_ecef_km":full["pos_km"][-1].tolist(),
                         "ground_arrival_az_deg":ah_az,"ground_arrival_el_deg":ah_el},
                       "full_ph":{"ray_label":ph["label"],"point_count":len(ph["pos"]),
                           "ground_ecef_km":ph["pos"][-1].tolist(),"ground_height_m":float((np.linalg.norm(ph["pos"][-1])-6371.)*1000.),
                           "group_time_s":float(ph["group_s"][-1]),"ground_arrival_az_deg":ph_az,"ground_arrival_el_deg":ph_el,
                           "rx_plane":_plain_state(ph_rx)},
                       "full_ah_vs_ph":full_vs_ph,
                       "full_ah_vs_simplified_same_constants":simple_cmp,
                       "full_ah_vs_original_s4":old_cmp,
                       "full_ah_vs_s4w_matched_s4":matched_s4_cmp,
                       "s4_provenance":"original S4 beam center uses original AH constants; S4w reference retraces the same entrance with PH-matched constants. Source launch direction differs slightly from the exact 70 degree comparison launch.",
                       "matching_planes":{"input":input_match,"output":output_match},
                       "tid_parameters":params}
        out_arrays.update({f"{name}_full_ah_ecef_km":full["pos_km"],f"{name}_full_ah_s_km":full["s_km"],
            f"{name}_full_ah_k_rad_km":full["k_rad_km"],f"{name}_full_ah_group_time_s":full["group_time_s"],
            f"{name}_full_ph_ecef_km":ph["pos"],f"{name}_full_ph_s_km":ph_s,
            f"{name}_full_ph_p":ph["p"],f"{name}_full_ph_group_time_s":ph["group_s"],
            f"{name}_common_s_km":common,f"{name}_full_ah_aligned_ecef_km":full_aligned,
            f"{name}_full_ph_aligned_ecef_km":ph_aligned,f"{name}_error_norm_m":errors,
            f"{name}_ah_rx_plane_ecef_km":np.asarray(simple_cmp["full_rx_plane_ecef_km"]),
            f"{name}_ph_rx_plane_ecef_km":ph_rx["pos_km"],
            f"{name}_simple_rx_plane_ecef_km":np.asarray(simple_cmp["simple_rx_plane_ecef_km"]),
            f"{name}_ah_ground_ecef_km":full["pos_km"][-1],f"{name}_ph_ground_ecef_km":ph["pos"][-1],
            f"{name}_simple_ground_ecef_km":np.asarray(simple_cmp["simple_phase_ground_ecef_km"])})
        print("S4X_ANALYZE",name,"AH-PH RMS",full_vs_ph["path_rms_m"],
              "low-layer plane m",simple_cmp["rx_plane_position_difference_m"],flush=True)
    from .ecef_ground_source_link import controlled_model, _low_layer_bound
    baseline_case, baseline_model = controlled_model()
    basis = reference["arrays"]["input_basis"]
    bound = _low_layer_bound(baseline_model,input_center,basis[:,0],np.array([6371.,0.,0.]),
                             np.array([1.,0.,0.]),basis[:,1:],5000.,0.)
    historic = json.loads((ROOT/"output2/ray_wave_oneway/s4/s4r_ground_link/source_summary.json").read_text(encoding="utf-8"))
    original_bound=np.asarray(historic["phase_bound_O_X_rad_at_center_and_two_radii"])
    np.testing.assert_allclose(bound,original_bound,rtol=1e-12,atol=1e-14)
    summary={"task":"AH3D-ONEWAY-HYBRID-20261105","stage":"S4x",
        "medium":{"earth_radius_km":6371.,"frequency_mhz":8.,"mode":"O",
                  "collision_hz":0.,"time_s":0.,"launch_lat_deg":0.,"launch_lon_deg":0.,
                  "launch_phase_elevation_deg":70.,"launch_phase_bearing_deg":0.,
                  "plasma_coefficient_si":PH_C,"gyro_mhz_per_t":PH_G,
                  "ph_iono_grid_height_km":[0.,.75,401],"ph_tolerance":[1e-8,.01,1.],
                  "ph_density":"same analytic background sampled on 121x17x401 PH nodes; between nodes PH interpolates",
                  "speed_of_light_m_s":c},
        "alignment":"AH and PH integrated geometric path from common ground launch; AH cubic and PH linear interpolation; compare until shorter path",
        "low_layer_s4r_bound":{"center_O_X_rad":bound[0].tolist(),
            "five_positions_O_X_rad":bound.tolist(),"max_rad":float(bound.max()),
            "original_max_abs_difference_rad":float(np.max(np.abs(bound-original_bound))),
            "scope":"Existing S4r smooth-background center and four finite-source aperture offsets; sampled straight-ray diagnostic, not a general bound."},
        "cases":records,"numerical_control":{"status":"PENDING"}}
    np.savez_compressed(OUT/"results.npz",**out_arrays)
    _save_json(OUT/"summary.json",summary)
    if (OUT / "direct_phase_comparisons.json").exists():
        print("S4X_NOTE analyze resets direct-phase fields; run attach-control then direct-phase-extended to restore them", flush=True)


def stage_control():
    from config import UPDATE2
    started=time.perf_counter()
    profile = dict(UPDATE2["AH3D_INTEGRATION"]["L2"])
    profile["ds_max_km"] = .25
    profiles = UPDATE2["AH3D_INTEGRATION"]
    key = "s4x_step_control"
    present, previous = key in profiles, profiles.get(key)
    profiles[key] = profile
    try:
        case,model,_=_model(.05)
        ray=trace_ray_ah3d_ecef(model,tx_lat_deg=case.tx_lat_deg,tx_lon_deg=case.tx_lon_deg,
            tx_height_km=0.,elevation_deg=70.,bearing_deg=0.,h_stop_km=300.,max_path_km=1000.,
            medium_time_s=0.,profile=key)
    finally:
        if present: profiles[key] = previous
        else: profiles.pop(key, None)
        assert (profiles.get(key) is previous) if present else (key not in profiles)
    if ray["termination_status"]!="ground":
        raise RuntimeError(f"AH step control: {ray['termination_status']}")
    np.savez_compressed(OUT/"ah_full_tid05_step025.npz",
        s_km=ray["trajectory_geom_path_km"],pos_km=ray["trajectory_ecef_km"],
        k_rad_km=ray["wavevector_ecef_km^-1"],group_time_s=ray["trajectory_group_time_s"])
    _save_json(OUT/"ah_full_tid05_step025.json",{"elapsed_s":time.perf_counter()-started,
        "max_step_km":.25,"point_count":len(ray["trajectory_geom_path_km"]),
        "termination":ray["termination_status"],"dispersion_residual_max":ray["hamiltonian_residual_max"],
        "shared_profile_restored":True})
    print("S4X_AH_CONTROL",time.perf_counter()-started,flush=True)


def attach_control():
    with np.load(OUT/"ah_full_tid05.npz",allow_pickle=False) as f:
        baseline={k:f[k].copy() for k in f.files}
    with np.load(OUT/"ah_full_tid05_step025.npz",allow_pickle=False) as f:
        refined={k:f[k].copy() for k in f.files}
    _,reference=pv.load_accepted()
    center=reference["rx"]["center_ecef_km"]
    normal=reference["rx"]["basis_ecef"][:,0]
    base=_plane_state(baseline,center,normal)
    fine=_plane_state(refined,center,normal)
    base_action=_action(baseline,base["s_km"])
    fine_action=_action(refined,fine["s_km"])
    # Transport the 0.25 km reference eikonal locally to the 0.5 km crossing.
    fine_at_base=fine_action+float(fine["k_rad_km"]@(base["pos_km"]-fine["pos_km"]))
    data={"status":"COMPLETED","case":"tid05",
        "baseline_max_step_km":.5,"refined_max_step_km":.25,
        "rx_plane_position_difference_m":float(np.linalg.norm(base["pos_km"]-fine["pos_km"])*1000.),
        "ground_position_difference_m":float(np.linalg.norm(baseline["pos_km"][-1]-refined["pos_km"][-1])*1000.),
        "rx_plane_group_delay_difference_ps":float((base["time_s"]-fine["time_s"])*1e12),
        "rx_plane_eikonal_difference_rad":base_action-fine_at_base,
        "quadrature_6_vs_10_difference_rad":float(_action(baseline,base["s_km"],6)-_action(baseline,base["s_km"],10)),
        "note":"One grid step comparison, not a strict bound; local phase continuation to the baseline crossing. Both rays share launch, physical medium, and matched PH constants."}
    direct_file=OUT/"direct_smooth_phase_control.json"
    if direct_file.exists():
        data["direct_smooth_phase_control"]=json.loads(direct_file.read_text(encoding="utf-8"))
    direct_step_file=OUT/"direct_smooth_step_control.json"
    if direct_step_file.exists():
        data["direct_smooth_step_control"]=json.loads(direct_step_file.read_text(encoding="utf-8"))
    _save_json(OUT/"numerical_control.json",data)
    p=OUT/"summary.json"
    if p.exists():
        summary=json.loads(p.read_text(encoding="utf-8")); summary["numerical_control"]=data; _save_json(p,summary)
    print("S4X_CONTROL_RESULT",json.dumps(data),flush=True)


def stage_direct_smooth_phase():
    started=time.perf_counter()
    case,model,_=_model(0.)
    launch=launch_state_ah3d_ecef(model,tx_lat_deg=case.tx_lat_deg,tx_lon_deg=case.tx_lon_deg,
        tx_height_km=0.,elevation_deg=70.,bearing_deg=0.,medium_time_s=0.)
    _,reference=pv.load_accepted()
    rx=reference["rx"]["center_ecef_km"]
    normal=reference["rx"]["basis_ecef"][:,0]
    ray=trace_to_plane(model,launch[:3],launch[3:6],rx,normal,max_path_km=1000.,
                       direction=1,medium_time_s=0.,max_step_km=.5)
    if ray["termination_status"]!="receiver_plane_crossed":
        raise RuntimeError("full direct-action smooth ray did not cross RX plane")
    np.savez_compressed(OUT/"ah_direct_smooth_to_rx.npz",s_km=ray["path_km"],
        pos_km=ray["trajectory_ecef_km"],k_rad_km=ray["wavevector_ecef_rad_km"],
        group_time_s=ray["group_time_s"],action_rad=ray["action_rad"])
    simple=np.load(OUT/"ah_approx_smooth.npz",allow_pickle=False)
    full=np.load(OUT/"ah_full_smooth.npz",allow_pickle=False)
    full_cross=_plane_state(full,rx,normal,"last")
    end,k=simple["pos_km"][-1],simple["k_rad_km"][-1]
    simple_rx,distance=_straight_plane(end,k,rx,normal)
    k0=2*np.pi*8e6/c*1000.
    simple_action=float(simple["action_rad"][-1]+k0*(float(simple["low_tx_km"])+distance)
                        +k0*_unit(k)@(ray["endpoint_ecef_km"]-simple_rx))
    full_action=float(ray["action_rad"][-1])
    saved_action=_action(full,full_cross["s_km"])+float(full_cross["k_rad_km"]@(ray["endpoint_ecef_km"]-full_cross["pos_km"]))
    data={"case":"smooth","method":"both full and simplified AH actions integrated as ODE states",
        "direct_full_minus_simplified_eikonal_rad":full_action-simple_action,
        "saved_full_spline_minus_direct_eikonal_rad":saved_action-full_action,
        "simplified_spline_minus_direct_eikonal_rad":_action(simple)-float(simple["action_rad"][-1]),
        "full_direct_vs_saved_rx_position_m":float(np.linalg.norm(ray["endpoint_ecef_km"]-full_cross["pos_km"])*1000.),
        "full_direct_vs_saved_rx_group_delay_ps":float((ray["group_time_s"][-1]-full_cross["time_s"])*1e12),
        "elapsed_s":time.perf_counter()-started,
        "note":"The full direct ray is traced to the same RX plane, allowing a sub-centimeter continuation beyond the sphere only for near-tangent event roundoff; no ground interaction is modeled."}
    _save_json(OUT/"direct_smooth_phase_control.json",data)
    print("S4X_DIRECT_PHASE",json.dumps(data),flush=True)


def _direct_arrays(ray):
    """Standardize the direct-ODE data saved by ``trace_to_plane``."""
    return dict(s_km=ray["path_km"], pos_km=ray["trajectory_ecef_km"],
                k_rad_km=ray["wavevector_ecef_rad_km"],
                group_time_s=ray["group_time_s"], action_rad=ray["action_rad"])


def _direct_phase_at_common(full, simple, common, rx, normal, max_step_km):
    """Compare ODE actions at one RX-plane point, in radians and kilometres.

    The full action is integrated from the transmitter. The approximate action
    adds the two vacuum segments to the ODE-integrated irregularity-region
    action. Both crossing phases are locally continued to ``common`` using
    their respective wave vectors; this is a ray eikonal, not a finite-beam
    electromagnetic field.
    """
    simple_rx, distance = _straight_plane(simple["pos_km"][-1],
                                           simple["k_rad_km"][-1], rx, normal)
    k0 = 2 * np.pi * 8e6 / c * 1000.  # rad/km
    full_rx = full["pos_km"][-1]
    full_at_common = float(full["action_rad"][-1]
                           + full["k_rad_km"][-1] @ (common - full_rx))
    simple_at_common = float(simple["action_rad"][-1]
                             + k0 * (float(simple["low_tx_km"]) + distance)
                             + k0 * _unit(simple["k_rad_km"][-1]) @ (common - simple_rx))
    return {
        "method": "full and simplified AH actions integrated as ODE states; local wavevector continuation to one RX-plane position",
        "max_step_km": max_step_km,
        "rx_plane_eikonal_direct_difference_rad": full_at_common - simple_at_common,
        "comparison_position_ecef_km": common.tolist(),
        "full_rx_crossing_ecef_km": full_rx.tolist(),
        "simplified_rx_crossing_ecef_km": simple_rx.tolist(),
        "full_crossing_to_comparison_m": float(np.linalg.norm(common-full_rx)*1000.),
        "simplified_crossing_to_comparison_m": float(np.linalg.norm(common-simple_rx)*1000.),
        "rx_plane_point_ecef_km": rx.tolist(),
        "rx_plane_unit_normal_ecef": _unit(normal).tolist(),
        "full_initial_position_ecef_km": full["pos_km"][0].tolist(),
        "full_initial_k_rad_km": full["k_rad_km"][0].tolist(),
        "simplified_launch_position_ecef_km": simple["tx_ecef_km"].tolist(),
        "simplified_launch_k_rad_km": simple["launch_k_rad_km"].tolist(),
        "simplified_entry_position_ecef_km": simple["pos_km"][0].tolist(),
        "simplified_entry_k_rad_km": simple["k_rad_km"][0].tolist(),
        "simplified_tx_vacuum_length_km": float(simple["low_tx_km"]),
        "simplified_exit_vacuum_length_km": float(distance),
        "full_action_at_comparison_rad": full_at_common,
        "simplified_action_at_comparison_rad": simple_at_common,
    }


def stage_direct_phase_extended(*, force_retrace=False, reuse_smooth_baseline=False):
    """Add direct-ODE phase comparisons and a paired smooth step control."""
    _, reference = pv.load_accepted()
    rx = reference["rx"]["center_ecef_km"]
    normal = reference["rx"]["basis_ecef"][:, 0]
    target = reference["arrays"]["target_ecef_km"]
    output_normal = reference["arrays"]["output_normal"]

    def load(path):
        with np.load(path, allow_pickle=False) as f:
            return {key: f[key].copy() for key in f.files}

    def trace_full(name, amp, step, path, allow_cache=True):
        if allow_cache and path.exists():
            return load(path)
        case, model, _ = _model(amp)
        launch = launch_state_ah3d_ecef(model, tx_lat_deg=case.tx_lat_deg,
                    tx_lon_deg=case.tx_lon_deg, tx_height_km=0.,
                    elevation_deg=70., bearing_deg=0., medium_time_s=0.)
        ray = trace_to_plane(model, launch[:3], launch[3:6], rx, normal,
                    max_path_km=1000., direction=1, medium_time_s=0.,
                    max_step_km=step)
        if ray["termination_status"] != "receiver_plane_crossed":
            raise RuntimeError(f"{name} {step} km: full direct ray missed RX plane")
        arrays = _direct_arrays(ray)
        np.savez_compressed(path, **arrays)
        return arrays

    started = time.perf_counter()
    comparisons = {}
    for name, amp in zip(NAMES, AMPLITUDES):
        full_path = OUT / f"ah_direct_{name}_to_rx.npz"
        # The smooth baseline was just regenerated by direct-phase in `all`.
        full = trace_full(name, amp, .5, full_path,
                          allow_cache=(not force_retrace or (name == "smooth" and reuse_smooth_baseline)))
        simple = load(OUT / f"ah_approx_{name}.npz")
        if (np.linalg.norm(full["pos_km"][0] - simple["tx_ecef_km"]) > 1e-9
                or np.linalg.norm(full["k_rad_km"][0] - simple["launch_k_rad_km"]) > 1e-9):
            raise RuntimeError(f"{name}: full and simplified initial states differ")
        comparisons[name] = _direct_phase_at_common(full, simple, full["pos_km"][-1],
                                                     rx, normal, .5)
        comparisons[name]["full_ode_file"] = full_path.name
        comparisons[name]["simplified_ode_file"] = f"ah_approx_{name}.npz"
        print("S4X_DIRECT_CASE", name,
              comparisons[name]["rx_plane_eikonal_direct_difference_rad"], flush=True)

    smooth = load(OUT / "ah_approx_smooth.npz")
    base = load(OUT / "ah_direct_smooth_to_rx.npz")
    fine_full_path = OUT / "ah_direct_smooth_to_rx_step025.npz"
    fine_full = trace_full("smooth", 0., .25, fine_full_path,
                           allow_cache=not force_retrace)
    fine_simple_path = OUT / "ah_approx_smooth_step025.npz"
    if fine_simple_path.exists() and not force_retrace:
        fine_simple = load(fine_simple_path)
    else:
        _, model, _ = _model(0.)
        ray = trace_to_plane(model, smooth["pos_km"][0], smooth["k_rad_km"][0],
                    target, output_normal, max_path_km=600., direction=1,
                    medium_time_s=0., max_step_km=.25)
        if ray["termination_status"] != "receiver_plane_crossed":
            raise RuntimeError("smooth 0.25 km: simplified direct ray missed exit plane")
        fine_simple = _direct_arrays(ray)
        for key in ("low_tx_km", "launch_k_rad_km", "tx_ecef_km"):
            fine_simple[key] = smooth[key]
        np.savez_compressed(fine_simple_path, **fine_simple)
    common = base["pos_km"][-1]
    coarse_record = _direct_phase_at_common(base, smooth, common, rx, normal, .5)
    fine_record = _direct_phase_at_common(fine_full, fine_simple, common, rx, normal, .25)
    control = {
        "status": "COMPLETED", "case": "smooth",
        "method": "paired full and simplified direct ODE actions, evaluated at the same RX-plane position",
        "baseline_max_step_km": .5, "refined_max_step_km": .25,
        "baseline": coarse_record, "refined": fine_record,
        "refined_minus_baseline_direct_difference_rad": (
            fine_record["rx_plane_eikonal_direct_difference_rad"]
            - coarse_record["rx_plane_eikonal_direct_difference_rad"]),
        "refined_minus_baseline_full_action_at_common_rad": (
            fine_record["full_action_at_comparison_rad"]
            - coarse_record["full_action_at_comparison_rad"]),
        "refined_minus_baseline_simplified_action_at_common_rad": (
            fine_record["simplified_action_at_comparison_rad"]
            - coarse_record["simplified_action_at_comparison_rad"]),
        "full_refined_ode_file": fine_full_path.name,
        "simplified_refined_ode_file": fine_simple_path.name,
        "note": "One step-size comparison is a sensitivity check, not a proven error bound.",
    }
    _save_json(OUT / "direct_phase_comparisons.json", comparisons)
    _save_json(OUT / "direct_smooth_step_control.json", control)
    summary_path = OUT / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["phase_method_notes"] = {
        "rx_plane_eikonal_difference_rad": "Legacy trajectory-spline quadrature control, retained for compatibility; not the direct ODE comparison.",
        "direct_phase.rx_plane_eikonal_direct_difference_rad": "Full and simplified ODE-integrated actions compared at a common RX-plane position; primary direct-phase numerical comparison.",
        "scope": "Geometrical eikonal only; excludes polarization, turning-point phase and finite-beam electromagnetic field.",
    }
    for name in NAMES:
        summary["cases"][name]["full_ah_vs_simplified_same_constants"]["direct_phase"] = comparisons[name]
    summary["numerical_control"]["direct_smooth_step_control"] = control
    _save_json(summary_path, summary)
    print("S4X_DIRECT_STEP_CONTROL", control["refined_minus_baseline_direct_difference_rad"],
          "elapsed_s", time.perf_counter() - started, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("ah","ph","approx","control","direct-phase","direct-phase-extended","attach-control","analyze","all"))
    parser.add_argument("--force-direct", action="store_true",
                        help="retrace extended direct-phase paths instead of reusing cached trajectories")
    args = parser.parse_args()
    if args.stage in ("ah","all"): stage_ah()
    if args.stage in ("ph","all"): stage_ph()
    if args.stage in ("approx","all"): stage_approx()
    if args.stage in ("control","all"): stage_control()
    if args.stage in ("direct-phase","all"): stage_direct_smooth_phase()
    if args.stage in ("analyze","all"): stage_analyze()
    if args.stage in ("attach-control","all"): attach_control()
    if args.stage in ("direct-phase-extended","all"):
        stage_direct_phase_extended(force_retrace=(args.stage == "all" or args.force_direct),
                                    reuse_smooth_baseline=(args.stage == "all"))


if __name__ == "__main__":
    main()
