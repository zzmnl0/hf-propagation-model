"""Real-background bundle-spacing/step/plane-sampling convergence probe."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from ray_wave_oneway.parameterized_incident import _model, _providers
from ray_wave_oneway.parameterized_receiver import OUT as S4L_OUT, _incident
from ray_wave_oneway.parameterized_transport import OUT, _features, _match_samples, _project, _restore
from ray_wave_oneway.parameterized_transport_config import ParameterizedTransportCase
from ray_wave_oneway.ray_bundle_refine import refine_polarization
from ray_wave_oneway.ray_bundle_transport import trace_bundle


def check(branch, index, label, tag):
    global OUT, S4L_OUT
    if tag == "long":
        from ray_wave_oneway.parameterized_transport_long import LONG_OUT, LONG_REFERENCE, _configure, long_case
        _configure((branch,))
        OUT, S4L_OUT = LONG_OUT, LONG_REFERENCE
        case = long_case()
        tag = "full"
    else:
        case = ParameterizedTransportCase()
    background, total, *_ = _providers(case)
    model = _model(case, background, branch)
    mode_model = _model(case, background, label)
    ray, basis, _, carrier, _ = _incident(case, model, branch)
    origin = ray["endpoint_ecef_km"]
    blocks, win_exit, last, _ = _restore(case, branch, model, background, total, origin, basis, carrier)
    start = origin+basis[:, 0]*case.thickness_m/1000.
    target = start+basis[:, 0]*case.extension_m/1000.
    tangent = win_exit["tangent_k_rad_m"][index]
    path = OUT/f"{branch.lower()}_{tag}_beams"/f"{index:03d}_{label}.npz"
    with np.load(path) as saved:
        coarse = {k: saved[k].copy() for k in saved.files}
    path = OUT/f"{branch.lower()}_{tag}_beams_9r"/f"{index:03d}_{label}.npz"
    with np.load(path) as saved:
        coarse_pol = saved["neighbor_polarization_phase_rad"].copy()
    fine = trace_bundle(mode_model, start, basis, tangent, label, case.extension_m,
                        medium_time_s=case.medium_time_s, neighbor_m=case.neighbor_m/2,
                        plane_samples=2*case.plane_samples-1, max_step_km=case.bundle_max_step_km/2)
    fine9 = refine_polarization(mode_model, start, basis, tangent, label, fine,
                                medium_time_s=case.medium_time_s, neighbor_m=case.neighbor_m/2,
                                max_step_km=case.bundle_max_step_km/2)
    with np.load(S4L_OUT/f"{branch.lower()}_{case.transport_level[0]}.npz") as saved:
        ref = {k: saved[k].copy() for k in saved.files if k.startswith("template_")}
    u, v = ref["template_u_m"], ref["template_v_m"]
    uu, vv = np.meshgrid(u, v, indexing="ij")
    q = np.column_stack((uu.ravel(), vv.ravel()))
    area = np.prod(case.transport_level[1])
    def response(bundle, pol, h):
        inc, end, _, _ = _match_samples(case, model, start, target, basis,
            win_exit["slabs"][index].right_ports, last["right_medium"], tangent,
            label, bundle, blocks, index)
        delta = q-bundle["uv_m"][0, -1]
        q0 = delta @ np.linalg.inv(bundle["jacobian"][-1]).T
        kt = basis[:, 1:].T @ bundle["samples"][0, -1, 3:6]
        hess = bundle["hessian_rad_m2"][-1]
        p = pol[:, -1]
        pg = np.array([p[1]-p[2], p[3]-p[4]])/(2.*h)
        phase = (bundle["samples"][0, -1, 7] + delta @ kt
                 + .5*np.einsum("ni,ij,nj->n", delta, hess, delta) + p[0]+q0 @ pg)
        wave = np.exp(1j*phase)/np.sqrt(area*bundle["determinant"][-1])
        coeff = _features(q0, case.aperture_halfwidth_m) @ inc
        electric_magnetic = _features(delta, case.aperture_halfwidth_m) @ end
        H = {}
        for i, key in enumerate(("bg", "total")):
            field = wave[:, None]*coeff[:, i, None]*electric_magnetic
            local = np.column_stack((field[:, :3] @ basis, field[:, 3:] @ basis))
            H[key] = _project(local.reshape(len(u), len(v), 6), ref)
        H["delta"] = {k: H["total"][k]-H["bg"][k] for k in H["bg"]}
        return H, pg
    hc, gc = response(coarse, coarse_pol, case.neighbor_m)
    hf, gf = response(fine, fine9["neighbor_polarization_phase_rad"], case.neighbor_m/2)
    changes = {key: {t: float(abs(hf[key][t]-hc[key][t])) for t in ("central", "side")}
               for key in ("bg", "total", "delta")}
    result = {"branch": branch, "index": index, "mode": label,
              "coarse": {"neighbor_m": case.neighbor_m, "max_step_km": case.bundle_max_step_km,
                         "plane_samples": case.plane_samples},
              "fine": {"neighbor_m": case.neighbor_m/2, "max_step_km": case.bundle_max_step_km/2,
                       "plane_samples": 2*case.plane_samples-1},
              "jacobian_max_change": float(np.max(abs(fine["jacobian"][-1]-coarse["jacobian"][-1]))),
              "hessian_max_change_rad_m2": float(np.max(abs(fine["hessian_rad_m2"][-1]-coarse["hessian_rad_m2"][-1]))),
              "central_action_change_rad": float(fine["samples"][0, -1, 7]-coarse["samples"][0, -1, 7]),
              "polarization_gradient_change_rad_m": (gf-gc).tolist(), "individual_bin_H_change": changes}
    out = OUT/f"{branch.lower()}_{tag}_{index:03d}_{label}_convergence.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] not in ("O", "X") or sys.argv[3] not in ("O", "X"):
        raise SystemExit("Use script BRANCH INDEX MODE probe|full|long")
    check(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4])
