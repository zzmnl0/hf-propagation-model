"""Collect grid, absorber and cross-solver evidence for the Gaussian benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .check_wave_yee import complex_pairs


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def from_pairs(pairs):
    v = np.array(pairs)
    return v[..., 0] + 1j * v[..., 1]


def relative(value, reference):
    return float(np.linalg.norm(value - reference) / np.linalg.norm(reference))


def refine(coarse, fine, h_coarse, h_fine):
    ratio = (h_coarse / h_fine) ** 4
    return fine + (fine - coarse) / (ratio - 1.0)


def probe(case):
    return np.column_stack((from_pairs(case["probe_delta_E_V_m"]),
                            from_pairs(case["probe_eta0_delta_H_V_m"])))


def error_fields(a, b):
    return {"combined_relative_L2": relative(a, b),
            "E_relative_L2": relative(a[:, :3], b[:, :3]),
            "eta0H_relative_L2": relative(a[:, 3:], b[:, 3:]),
            "joint_relative_L2_per_probe": (np.linalg.norm(a - b, axis=1)
                                            / np.linalg.norm(b, axis=1)).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    order = ["h5", "h3", "h2p4", "h2", "h3_pml55"]
    yee = {name: read(directory / (name + ".json")) for name in order}
    settings = ("frequency_Hz", "Ne_m3", "delta_Ne_peak_m3", "collision_s", "B_uvs_T",
                "Gaussian_one_over_e_scales_uvs_m", "eta0_Ohm", "time_convention",
                "plasma_coefficient", "probe_coords_uvs_m", "box_halfwidth_uvs_m",
                "epsilon_background", "incident_ks_rad_m", "incident_E0_V_m")
    for name in order:
        for key in settings:
            if yee[name][key] != yee["h2"][key]:
                raise ValueError(f"Yee run {name} changed a physical setting: {key}")
    coarse, mid, fine, pml = [probe(yee[name]) for name in order[1:]]
    extrap0 = refine(coarse, mid, 3.0, 2.4)
    extrap1 = refine(mid, fine, 2.4, 2.0)
    convergence = {k: error_fields(*p) for k, p in {
        "h3_to_h2p4": (coarse, mid), "h2p4_to_h2": (mid, fine), "h2_to_richardson": (fine, extrap1),
        "two_richardson_pairs": (extrap0, extrap1), "change_PML_h3": (pml, coarse)}.items()}
    metrics = {}
    for name in order:
        case = yee[name]
        budget = case["budget"]
        power = budget["scattered_net_flux_W"]
        metrics[name] = {"step_m": case["step_m"], "PML_m": case["pml_nominal_thickness_m"],
                         "shape_uvs": case["shape_uvs"], "iterations": case["krylov_iterations"],
                         "PDE_residual": case["relative_residual"], "elapsed_s": case["elapsed_seconds"],
                         "scatter_balance_relative": budget["scattered_residual_W"] / power,
                         "total_increment_balance_relative": budget["total_increment_residual_W"] / power,
                         "budget": budget}
    budget = {k: float(refine(yee["h2p4"]["budget"][k], value, 2.4, 2.0))
              for k, value in yee["h2"]["budget"].items()}
    faces = []
    for mid_face, fine_face in zip(yee["h2p4"]["faces"], yee["h2"]["faces"]):
        assert mid_face["face"] == fine_face["face"]
        values = {k: float(refine(mid_face[k], v, 2.4, 2.0))
                  for k, v in fine_face.items() if k != "face"}
        faces.append({"face": fine_face["face"], **values})
    cross = {}
    for path in sorted(directory.glob("volume*.json")):
        volume = from_pairs(read(path)["probes"])
        if volume.shape != extrap1.shape:
            raise ValueError(f"{path.name} shape {volume.shape}, expected {extrap1.shape}")
        cross[path.name] = {"against_finest_Yee": error_fields(volume, fine),
                            "against_extrapolated_Yee": error_fields(volume, extrap1)}
    result = {
        "case": {k: yee["h2"][k] for k in settings},
        "method": "3D fourth-order staggered-grid Maxwell finite differences with stretched-coordinate PML",
        "probe_components": ["E_u", "E_v", "E_s", "eta0H_u", "eta0H_v", "eta0H_s"],
        "points_richardson_h2p4_h2": complex_pairs(extrap1),
        "convergence": convergence,
        "Yee_runs": metrics, "budget_extrapolated": budget, "faces_extrapolated": faces,
        "volume_crosscheck": cross}
    (directory / "comparison.json").write_text(json.dumps(result, indent=2) + "\n",
                                               encoding="utf-8")
    print(f"Yee extrapolation pair difference: {convergence['two_richardson_pairs']['combined_relative_L2']:.4g}")
    print(f"Yee PML relative difference: {convergence['change_PML_h3']['combined_relative_L2']:.4g}")
    for name, error in cross.items():
        print(f"{name}: {error['against_extrapolated_Yee']['combined_relative_L2']:.4g}")


if __name__ == "__main__":
    main()
