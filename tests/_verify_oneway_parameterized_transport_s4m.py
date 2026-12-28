"""Replay S4m E/H and sample full-aperture AH geometry independently."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from ray_wave_oneway.ah_adapter import trace_to_plane
from ray_wave_oneway.local_wave import MediumSnapshot, modal_ports
from ray_wave_oneway.parameterized_incident import _model, _providers
from ray_wave_oneway.parameterized_receiver import OUT as S4L_OUT, _incident
from ray_wave_oneway.parameterized_transport import OUT
from ray_wave_oneway.parameterized_transport_config import ParameterizedTransportCase
from ray_wave_oneway.ray_bundle_transport import select_mode


def response(data, field, template):
    u, v = data["reference_template_u_m"], data["reference_template_v_m"]
    wu, wv = np.ones(len(u)), np.ones(len(v))
    wu[[0, -1]] = .5
    wv[[0, -1]] = .5
    weights = wu[:, None]*wv[None, :]*(u[1]-u[0])*(v[1]-v[0])
    et, ht = data[f"reference_template_{template}_E"], data[f"reference_template_{template}_H"]
    E, H = field[..., :3], field[..., 3:]
    return np.sum(weights*(np.cross(np.conj(et), H)+np.cross(E, np.conj(ht)))[..., 0]/4.)


def edge_controls(case, branch, basis, start, carrier, indices):
    background, _, *_ = _providers(case)
    model = _model(case, background, branch)
    target = start + basis[:, 0]*case.extension_m/1000.
    periods = np.asarray(case.transport_level[1])
    result = []
    for index_pair in ((0, 0), (1, 0)):
        i = int(np.flatnonzero(np.all(indices == index_pair, axis=1))[0])
        tangent = carrier + 2*np.pi*np.asarray(index_pair)/periods
        with np.load(OUT/f"{branch.lower()}_full_beams"/f"{i:03d}_{branch}.npz") as saved:
            center = saved["samples"][0, -1].copy()
            qc = saved["uv_m"][0, -1].copy()
            jac = saved["jacobian"][-1].copy()
            hessian = saved["hessian_rad_m2"][-1].copy()
        kt = basis[:, 1:].T @ center[3:6]
        for initial in (np.array([case.aperture_halfwidth_m[0], 0.]),
                        np.array([0., case.aperture_halfwidth_m[1]])):
            point = start + basis[:, 1:] @ initial/1000.
            local = MediumSnapshot.from_ah_model(model, point, case.medium_time_s)
            mode = select_mode(modal_ports(local, basis, *tangent), branch)
            ray = trace_to_plane(model, point, mode.k_ecef_rad_km, target, basis[:, 0],
                                 max_path_km=3*case.extension_m/1000+.1, direction=1,
                                 medium_time_s=case.medium_time_s,
                                 max_step_km=case.bundle_max_step_km)
            if ray["termination_status"] != "receiver_plane_crossed":
                raise RuntimeError("edge ray did not reach receiver plane")
            uv = 1000.*basis[:, 1:].T @ (ray["endpoint_ecef_km"]-target)
            delta = uv-qc
            actual = ray["action_rad"][-1] + tangent @ initial
            reconstructed = center[7]+kt @ delta+.5*delta @ hessian @ delta
            result.append({"bin": list(index_pair), "branch": branch,
                           "source_uv_m": initial.tolist(),
                           "affine_position_error_m": float(np.linalg.norm(uv-(qc+jac @ initial))),
                           "eikonal_phase_error_rad": float(actual-reconstructed),
                           "endpoint_mismatch_approx": float(abs(np.exp(1j*(actual-reconstructed))-1)),
                           "shell_residual": float(ray["max_normalized_dispersion_residual"])})
    return result


def check(branch, long=False):
    global OUT, S4L_OUT
    if long:
        from ray_wave_oneway.parameterized_transport_long import LONG_OUT, LONG_REFERENCE, _configure, long_case
        _configure((branch,))
        OUT, S4L_OUT = LONG_OUT, LONG_REFERENCE
        case = long_case()
    else:
        case = ParameterizedTransportCase()
    main = json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    if branch not in main["branches"]:
        main = json.loads((OUT/f"summary_{branch.lower()}.json").read_text(encoding="utf-8"))
    summary = main["branches"][branch]
    assert summary["transport_diagnostics"]["nine_ray_count"] == 2*summary["selected_bins"]
    background, _, *_ = _providers(case)
    model = _model(case, background, branch)
    ray, basis, _, carrier, _ = _incident(case, model, branch)
    start = ray["endpoint_ecef_km"]+basis[:, 0]*case.thickness_m/1000.
    with np.load(OUT/f"{branch.lower()}_blocks.npz") as b, np.load(
            S4L_OUT/f"{branch.lower()}_{case.transport_level[0]}.npz") as ref:
        m = len(b["source"])//2
        for key in ("bg", "total"):
            x, y = b[f"x_{key}"], b[f"y_{key}"]
            A, B = b[f"A_{key}"], b["B"]
            expected_x = A[m:, :m] @ b["source"][:m] + A[m:, m:] @ y
            assert np.linalg.norm(x-expected_x) < 1e-9
            assert np.linalg.norm(y-B[:m, :m] @ x) < 1e-9
            assert np.linalg.norm(B[m:, :m] @ x-ref[f"output_{key}"][m:]) < 1e-9
        indices = ref["indices"].copy()
    edge = edge_controls(case, branch, basis, start, carrier, indices)
    (OUT/f"{branch.lower()}_edge_controls.json").write_text(json.dumps(edge, indent=2), encoding="utf-8")
    differences, replay = {}, 0.
    with np.load(OUT/f"{branch.lower()}_full_fields.npz") as data:
        for variant in ("exact", "auto", "five", "noexit", "nomatch", "linear"):
            assert np.max(abs(data[f"{variant}_delta"]-(data[f"{variant}_total"]
                                                           -data[f"{variant}_bg"]))) < 1e-12
            for key in ("bg", "total", "delta"):
                for template in ("central", "side"):
                    actual = response(data, data[f"{variant}_{key}"], template)
                    recorded = complex(*summary["H"][f"{variant}_{key}"][template])
                    replay = max(replay, abs(actual-recorded))
                    if variant == "exact" and key != "bg":
                        reference = response(data, data[f"reference_field_{key}"], template)
                        absolute = abs(actual-reference)
                        relative = absolute/max(abs(reference), 1e-30)
                        low = key == "delta" and abs(reference)**2 < 1e-8
                        differences[f"{template}_{key}"] = {
                            "absolute": float(absolute), "relative": float(relative),
                            "pass": bool(absolute <= 5e-6 if low else relative <= .05)}
    print("branch", branch, "replay_error", replay)
    print("edge_controls", json.dumps(edge))
    print("receiver_comparisons", json.dumps(differences))
    assert replay < 1e-10
    assert all(item["pass"] for item in differences.values()), differences
    print("S4m parameterized transport", branch, "PASS")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in ("O", "X") or (len(sys.argv) == 3 and sys.argv[2] != "long"):
        raise SystemExit("Use _verify_oneway_parameterized_transport_s4m.py O|X [long]")
    check(sys.argv[1], long=len(sys.argv) == 3)
