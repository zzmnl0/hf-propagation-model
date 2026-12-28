"""Compare direct ECEF spectrum to S4n and test a real tilted plane."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.constants import c, epsilon_0, mu_0

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ray_wave_oneway.ground_source import OUT as S4N_OUT, VectorVacuumSource
from ray_wave_oneway.ground_source_config import GroundSourceCase
from ray_wave_oneway.ground_source_oblique import evaluate_at_ecef
from ray_wave_oneway.parameterized_incident import OUT as S4K_OUT

OUT = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s4/s4o"


def relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-30))


def metric(results, name, value, limit):
    value = float(value)
    results[name] = {"value": value, "limit": limit,
                     "pass": bool(np.isfinite(value) and value <= limit)}


def main():
    case = GroundSourceCase()
    source = VectorVacuumSource(case)
    with np.load(S4N_OUT / "plane_200km.npz", allow_pickle=False) as saved:
        horizontal = {key: saved[key].copy() for key in saved.files}
    with np.load(S4K_OUT / "observables.npz", allow_pickle=False) as saved:
        target_basis = saved["o_basis_suv_ecef"].copy()
    basis = source.basis_ecef
    origin = source.origin_ecef_km
    center = origin + 200.*basis[:, 0] + horizontal["center_shift_u_m"]/1000.*basis[:, 1]
    ii = np.array([96, 128, 160])
    indices = np.array([(i, j) for i in ii for j in ii])
    offsets = horizontal["offset_m"][indices]
    points = center + offsets[:, 0, None]*basis[:, 1]/1000. + offsets[:, 1, None]*basis[:, 2]/1000.
    same = evaluate_at_ecef(source, points, basis[:, 1:])
    e = horizontal["electric_ecef_V_m"][indices[:, 0], indices[:, 1]]
    h = horizontal["magnetic_ecef_A_m"][indices[:, 0], indices[:, 1]]
    grad = horizontal["kt_rad_m"][indices[:, 0], indices[:, 1]]
    hess = horizontal["phase_hessian_rad_m2"][indices[:, 0], indices[:, 1]]
    tests = {}
    metric(tests, "horizontal_complex_e_relative", relative(same["electric_ecef_V_m"], e), 1e-9)
    metric(tests, "horizontal_complex_h_relative", relative(same["magnetic_ecef_A_m"], h), 1e-9)
    metric(tests, "horizontal_phase_gradient_max_rad_m",
           np.max(np.abs(same["phase_gradient_transverse_rad_m"]-grad)), 1e-10)
    metric(tests, "horizontal_phase_hessian_max_rad_m2",
           np.max(np.abs(same["phase_hessian_transverse_rad_m2"]-hess)), 1e-12)
    ev_expected = e @ basis[:, 2]
    metric(tests, "horizontal_ev_relative", relative(same["ev_V_m"], ev_expected), 1e-9)

    # A real parallel-to-window surface: every point has its own up coordinate.
    axis = target_basis[:, 1:]
    uv = np.array([(u, v) for u in (-1000., 0., 1000.) for v in (-1000., 0., 1000.)])
    tilted_points = center + uv @ axis.T / 1000.
    tilted = evaluate_at_ecef(source, tilted_points, axis)
    omega = 2*np.pi*case.incident.frequency_mhz*1e6
    metric(tests, "tilted_faraday_relative",
           relative(tilted["curl_e_V_m2"], 1j*omega*mu_0*tilted["magnetic_ecef_A_m"]), 1e-10)
    metric(tests, "tilted_ampere_relative",
           relative(tilted["curl_h_A_m2"], -1j*omega*epsilon_0*tilted["electric_ecef_V_m"]), 1e-10)
    metric(tests, "tilted_div_e_relative",
           np.linalg.norm(tilted["div_e_V_m2"])/(source.k0*np.linalg.norm(tilted["electric_ecef_V_m"])), 1e-10)
    metric(tests, "tilted_div_h_relative",
           np.linalg.norm(tilted["div_h_A_m2"])/(source.k0*np.linalg.norm(tilted["magnetic_ecef_A_m"])), 1e-10)
    reconstructed_phase = np.exp(1j*(tilted["reference_phase_rad"]+tilted["ev_envelope_phase_rad"]))
    metric(tests, "tilted_phase_reference_relative",
           relative(np.abs(tilted["ev_V_m"])*reconstructed_phase, tilted["ev_V_m"]), 1e-10)

    # Independent finite differences in physical target-plane coordinates.
    h_m = 10.
    shifts = np.array([(1, 0), (-1, 0), (0, 1), (0, -1),
                       (1, 1), (1, -1), (-1, 1), (-1, -1)], float)
    test_indices = (0, 4, 8)
    expanded = np.concatenate([tilted_points[i] + h_m*shifts @ axis.T/1000.
                               for i in test_indices], axis=0)
    shifted = evaluate_at_ecef(source, expanded, axis)["ev_V_m"].reshape(len(test_indices), 8)
    fd_gradient = np.empty((len(test_indices), 2))
    fd_hessian = np.empty((len(test_indices), 2, 2))
    for j, index in enumerate(test_indices):
        ep, em, vp, vm, pp, pm, mp, mm = shifted[j]
        e0 = tilted["ev_V_m"][index]
        fd_gradient[j] = (np.angle(ep/em)/(2*h_m), np.angle(vp/vm)/(2*h_m))
        fd_hessian[j, 0, 0] = np.angle(ep*em/e0**2)/h_m**2
        fd_hessian[j, 1, 1] = np.angle(vp*vm/e0**2)/h_m**2
        fd_hessian[j, 0, 1] = fd_hessian[j, 1, 0] = np.angle(pp*mm/(pm*mp))/(4*h_m**2)
    metric(tests, "tilted_phase_gradient_fd_max_rad_m",
           np.max(np.abs(fd_gradient-tilted["phase_gradient_transverse_rad_m"][list(test_indices)])), 1e-8)
    metric(tests, "tilted_phase_hessian_fd_max_rad_m2",
           np.max(np.abs(fd_hessian-tilted["phase_hessian_transverse_rad_m2"][list(test_indices)])), 1e-10)
    metric(tests, "tilted_plane_membership_max_m",
           np.max(np.abs(1000.*(tilted_points-center) @ target_basis[:, 0])), 1e-7)
    failed = [name for name, entry in tests.items() if not entry["pass"]]
    result = {"format": "s4o_direct_ecef_source_v1", "status": "PASS" if not failed else "FAIL",
              "source": "Complete S4n vector spectrum, no truncation; ideal 1 W ground-plane upward flux.",
              "phase_scalar": "Physical electric projection on fixed S4n source-v axis, exp(i*k.r-i*omega*t).",
              "source_to_window_normal_angle_deg": float(np.degrees(np.arccos(
                  np.clip(basis[:, 0] @ target_basis[:, 0], -1., 1.)))),
              "tilted_center_ecef_km": center.tolist(), "target_basis_suv_ecef": target_basis.tolist(),
              "tests": tests, "failed": failed, "passed_count": len(tests)-len(failed),
              "test_count": len(tests)}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "tilted_source_samples.npz", offsets_uv_m=uv, **tilted)
    (OUT / "direct_source_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("S4o direct ECEF source:", result["status"], result["passed_count"], "/", result["test_count"])
    for name in failed:
        print("FAIL", name, tests[name])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
