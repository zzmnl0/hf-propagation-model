"""Compare five- and nine-ray polarization phase for one real spectral bin."""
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


def check(branch, index, label, tag):
    case = ParameterizedTransportCase()
    background, total, *_ = _providers(case)
    model = _model(case, background, branch)
    ray, basis, _, carrier, _ = _incident(case, model, branch)
    origin = ray["endpoint_ecef_km"]
    blocks, win_exit, last, _ = _restore(case, branch, model, background, total,
                                         origin, basis, carrier)
    start = origin+basis[:, 0]*case.thickness_m/1000.
    target = start+basis[:, 0]*case.extension_m/1000.
    tangent = win_exit["tangent_k_rad_m"][index]
    path = OUT/f"{branch.lower()}_{tag}_beams"/f"{index:03d}_{label}.npz"
    with np.load(path) as saved:
        bundle = {key: saved[key].copy() for key in saved.files}
    mode_model = _model(case, background, label)
    refined = refine_polarization(mode_model, start, basis, tangent, label, bundle,
                                  medium_time_s=case.medium_time_s, neighbor_m=case.neighbor_m,
                                  max_step_km=case.bundle_max_step_km)
    dest = OUT/f"{branch.lower()}_{tag}_beams_9r"
    dest.mkdir(parents=True, exist_ok=True)
    source_metadata = path.parent/"case.json"
    if source_metadata.exists() and not (dest/"case.json").exists():
        (dest/"case.json").write_text(source_metadata.read_text(encoding="utf-8"), encoding="utf-8")
    np.savez_compressed(dest/f"{index:03d}_{label}.npz", **refined)
    inc, matched, _, _ = _match_samples(case, model, start, target, basis,
                                        win_exit["slabs"][index].right_ports,
                                        last["right_medium"], tangent, label,
                                        bundle, blocks, index)
    with np.load(S4L_OUT/f"{branch.lower()}_{case.transport_level[0]}.npz") as ref:
        reference = {k: ref[k].copy() for k in ref.files if k.startswith("template_")}
    u, v = reference["template_u_m"], reference["template_v_m"]
    uu, vv = np.meshgrid(u, v, indexing="ij")
    q = np.column_stack((uu.ravel(), vv.ravel()))
    delta = q-bundle["uv_m"][0, -1]
    q0 = delta @ np.linalg.inv(bundle["jacobian"][-1]).T
    kt = basis[:, 1:].T @ bundle["samples"][0, -1, 3:6]
    hessian = bundle["hessian_rad_m2"][-1]
    geometric = (bundle["samples"][0, -1, 7] + delta @ kt
                 + .5*np.einsum("ni,ij,nj->n", delta, hessian, delta))
    coeff = _features(q0, case.aperture_halfwidth_m) @ inc
    field = _features(delta, case.aperture_halfwidth_m) @ matched
    pol5 = bundle["neighbor_polarization_phase_rad"][:, -1]
    pol9 = refined["neighbor_polarization_phase_rad"][:, -1]
    def pol_at(pol):
        gradient = np.array([pol[1]-pol[2], pol[3]-pol[4]])/(2.*case.neighbor_m)
        return pol[0]+q0 @ gradient
    area = float(np.prod(case.transport_level[1]))
    wave = (np.exp(1j*(geometric+pol_at(pol9)))-np.exp(1j*(geometric+pol_at(pol5))))
    wave /= np.sqrt(area*bundle["determinant"][-1])
    H = {}
    for k, key in enumerate(("bg", "total")):
        contribution = wave[:, None]*coeff[:, k, None]*field
        local = np.column_stack((contribution[:, :3] @ basis, contribution[:, 3:] @ basis))
        H[key] = _project(local.reshape(len(u), len(v), 6), reference)
    H["delta"] = {k: H["total"][k]-H["bg"][k] for k in H["bg"]}
    record = {"branch": branch, "index": index, "bin": win_exit["indices"][index].tolist(),
              "mode": label, "source": tag,
              "five_phase_rad": pol5.tolist(), "nine_phase_rad": pol9.tolist(),
              "phase_gradient_difference_rad_m": ((np.array([pol9[1]-pol9[2], pol9[3]-pol9[4]])
                  -np.array([pol5[1]-pol5[2], pol5[3]-pol5[4]]))/(2*case.neighbor_m)).tolist(),
              "max_aperture_phase_change_rad": float(np.max(abs(pol_at(pol9)-pol_at(pol5)))),
              "fit_residual": float(refined["gradient_fit_max_relative_residual"]),
              "fit_condition": float(refined["gradient_fit_max_condition"]),
              "individual_bin_H_change": {k: {n: [float(z.real), float(z.imag)] for n, z in values.items()}
                                          for k, values in H.items()}}
    out = dest/f"{index:03d}_{label}_comparison.json"
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] not in ("O", "X") or sys.argv[3] not in ("O", "X"):
        raise SystemExit("Use script BRANCH INDEX MODE probe|full")
    check(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4])
