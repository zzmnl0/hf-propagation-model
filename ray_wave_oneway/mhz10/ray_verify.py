"""Recheck the signed 10 MHz pair without changing its fixed receiver."""
from pathlib import Path
import json

import numpy as np
from scipy.optimize import brentq
from scipy.interpolate import CubicHermiteSpline

from utils import enu_basis_wgs84
from .ray_case import _difference
from .ray_engine import ENVIRONMENT, OUTPUT, RayEngine, summary


RAYS = OUTPUT/"rays"
QA = RAYS/"qa"
ANGLE = 25.0
FREQUENCY = 10.0
MAX_STEP = 0.03125


def _save(name, report):
    (QA/name).write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


def _frame(group_velocity):
    s = group_velocity/np.linalg.norm(group_velocity)
    other = np.eye(3)[np.argmin(np.abs(s))]
    u = other-(other@s)*s
    u /= np.linalg.norm(u)
    return np.vstack((u, np.cross(s, u), s))


def _run_edges(engine, ray, meta):
    points = ray["trajectory_ecef_km"]
    s = ray["path_km"]
    group = ray["group_velocity_ecef_km_s"]
    k = ray["wavevector_ecef_rad_km"]
    height = ray["geodetic_deg_km"][:, 2]
    i = np.flatnonzero((height[:-1] < 230.) & (height[1:] >= 230.))[0]
    v = group[i:i+2]/np.linalg.norm(group[i:i+2], axis=-1, keepdims=True)
    interp = CubicHermiteSpline(s[i:i+2], points[i:i+2], v)
    ds = brentq(lambda x: engine.geodetic(interp(x))[2]-230.0, *s[i:i+2], xtol=1.e-11)
    frame_in = _frame(interp(ds, 1))
    r = interp(ds)
    wave_normal = np.array([np.interp(ds, s, k[:, axis]) for axis in range(3)])
    start = np.array(meta["rx_ecef_km"])
    enu = enu_basis_wgs84(*meta["rx_geodetic_deg_km"][:2])
    # Upward normal to the reference WGS84 ground tangent at the frozen RX.
    frame_out = enu.T
    plane = start, frame_out[-1], -1
    report = {}
    omega = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
    m = []
    for i, spacing in enumerate([1., 0.5]):
        center, matrix = engine.bundle(FREQUENCY, r, wave_normal, frame_in, frame_out, plane,
                                       dq_km=0.03*spacing, dp_rad_km=0.02*spacing,
                                       real_collision=True, max_step_km=MAX_STEP,
                                       terminal_only=True)
        key = ("normal", "halved_offsets")[i]
        report[key] = dict(
            position_offset_m=30.0*spacing,
            momentum_offset_rad_km=0.02*spacing,
            matrix=matrix.tolist(),
            determinant=float(np.linalg.det(matrix)),
            symplectic_defect_frobenius=float(np.linalg.norm(matrix.T@omega@matrix-omega)),
            ray_path=summary(center),
        )
        m.append(matrix)
    report["matrix_perturbation_frobenius_relative"] = float(np.linalg.norm(m[1]-m[0])/np.linalg.norm(m[1]))
    report["initial_plane_height_km"] = 230.0
    report["concern"] = "This endpoint diagnostic uses the ground tangent at RX and a plane at 230 km."
    _save("beam_map.json", report)
    return report


def _sweep(engine, primary, offset_MHz):
    minus = engine.trace_launch(FREQUENCY-offset_MHz, ANGLE, real_collision=True, max_step_km=MAX_STEP)
    plus = engine.trace_launch(FREQUENCY+offset_MHz, ANGLE, real_collision=True, max_step_km=MAX_STEP)
    assert minus["termination"] == plus["termination"] == primary["termination"] == "ground"
    end_delta = plus["trajectory_ecef_km"][-1]-minus["trajectory_ecef_km"][-1]
    ds = plus["action_rad"][-1]-minus["action_rad"][-1]
    boundary = primary["wavevector_ecef_rad_km"][-1]@end_delta
    deriv_s = (ds-boundary)/(4.0*np.pi*offset_MHz*1.e6)
    return dict(
        frequency_offset_kHz=offset_MHz*1000.0,
        endpoint_separation_m=float(1000.0*np.linalg.norm(end_delta)),
        action_difference_rad=float(ds),
        boundary_correction_rad=float(boundary),
        derivative_time_ms=float(1000.0*deriv_s),
        error_ns=float(1.e9*(deriv_s-primary["group_time_s"][-1])),
    )


def main():
    QA.mkdir(exist_ok=True, parents=True)
    case = json.loads((RAYS/"case.json").read_text(encoding="utf-8"))
    base = RayEngine(ENVIRONMENT)
    bubble = RayEngine(ENVIRONMENT, bubble=case["bubble"])
    candidates = {}
    for angle in [20., 25., 15.]:
        ray = base.trace_launch(FREQUENCY, angle, real_collision=True, max_step_km=MAX_STEP)
        candidates[f"{angle:g}"] = summary(ray)
        print(angle, candidates[f"{angle:g}"]["surface_km"], flush=True)
    _save("candidates.json", candidates)
    refinements = {}
    comparisons = {}
    for label, engine in [("case1", base), ("bubble_only", bubble)]:
        with np.load(RAYS/f"{label}.npz", allow_pickle=False) as data:
            primary = dict(data)
        finer = engine.trace_launch(FREQUENCY, ANGLE, real_collision=True, max_step_km=MAX_STEP/2)
        assert finer["termination"] == primary["termination"] == "ground"
        refinements[label] = dict(
            frozen=summary(primary),
            half_step=summary(finer),
            difference=_difference(finer, primary),
        )
        print(label, refinements[label]["difference"], flush=True)
        _save("convergence.json", refinements)
        for context, name in [("coarse", "grid_coarse.npz"), ("extended", "grid_extended.npz")]:
            model = RayEngine(ENVIRONMENT.with_name(name), bubble=engine.bubble)
            independent_input = model.trace_launch(FREQUENCY, ANGLE, real_collision=True,
                                                    max_step_km=MAX_STEP)
            assert independent_input["termination"] == "ground"
            comparisons[f"{label}_{context}"] = dict(
                result=summary(independent_input),
                difference=_difference(independent_input, primary),
            )
        _save("grid_comparison.json", comparisons)
        if label == "case1":
            sweep = [_sweep(engine, finer, 0.001), _sweep(engine, finer, 0.0005)]
            _save("group_time_from_action.json", sweep)
        else:
            _run_edges(engine, finer, case)


if __name__ == "__main__":
    main()
