"""Independent scalar Maxwell layers and fixed-receiver identities."""
from dataclasses import replace
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.vector_pe_3d import ETA0_OHM  # noqa: E402
from ray_wave_oneway.ecef_ground_scatter_screen import _context, _operators, _ports  # noqa: E402
from ray_wave_oneway.ecef_ground_source_link import OUT, load_ground_rays  # noqa: E402
from ray_wave_oneway.local_wave import MediumSnapshot, modal_ports, solve_slab  # noqa: E402
from ray_wave_oneway.nonlinear_background import _redheffer  # noqa: E402


def main():
    arrays, _ = load_ground_rays()
    with np.load(OUT/"background_fine.npz") as f:
        beam = {name: f[name] for name in f.files}
    with np.load(OUT/"scatter_fields.npz") as f:
        saved = {name: f[name] for name in f.files}
    result = json.loads((OUT/"scatter_summary.json").read_text(encoding="utf-8"))
    context = _context(beam, arrays)
    q, tangents = saved["coordinates_m"], saved["tangents_rad_m"]
    basis, model, case = context["basis"], context["model"], context["case"]
    ds = result["window_thickness_m"]/result["fine_grid"][1]
    s = -result["window_thickness_m"]/2.+(np.arange(result["fine_grid"][1])+.5)*ds
    scale = np.array([1., 1., ETA0_OHM, ETA0_OHM])
    mismatches = []
    for a, b in ((50, 50), (44, 56), (58, 47)):
        uv = q[a, b]
        position = context["center"]+basis[:, 1:]@uv/1000.
        outer = MediumSnapshot.from_ah_model(model, position, case.medium_time_s)
        ku, kv = tangents[a, b]
        local_operator = _operators(np.array(outer.Ne_m3), np.array(ku), np.array(kv),
                                    context["tensor"], outer.omega)
        ours_f, ours_b = _ports(local_operator, context["references"])
        ports = modal_ports(outer, basis, ku, kv)
        scalar_f, scalar_b = (np.column_stack([scale*m.state for m in group])
                              for group in (ports.forward, ports.backward))
        phase_f = np.array([np.vdot(scalar_f[:, j], ours_f[:, j])/
                            np.vdot(scalar_f[:, j], scalar_f[:, j]) for j in range(2)])
        phase_b = np.array([np.vdot(scalar_b[:, j], ours_b[:, j])/
                            np.vdot(scalar_b[:, j], scalar_b[:, j]) for j in range(2)])
        total = background = None
        for offset in s:
            point = position+basis[:, 0]*offset/1000.
            layer = MediumSnapshot.from_ah_model(model, point, case.medium_time_s)
            fraction = result["body_fraction_peak"]*saved["body"][a, b]*np.exp(
                -(offset/result["body_sigma_s_m"])**2)
            perturbed = replace(layer, Ne_m3=layer.Ne_m3*(1.+fraction))
            sample = solve_slab(outer, perturbed, outer, layer, basis, ku, kv, ds)
            total = sample.S if total is None else _redheffer(total, sample.S)
            background = sample.S0 if background is None else _redheffer(background, sample.S0)
        incoming = np.r_[phase_f, phase_b]
        outgoing = np.r_[phase_b, phase_f]
        aligned_total = total*incoming[None, :]/outgoing[:, None]
        aligned_bg = background*incoming[None, :]/outgoing[:, None]
        mismatch = np.linalg.norm((aligned_total-aligned_bg)-(saved["S"][a, b]-saved["S0"][a, b]))
        mismatch /= max(np.linalg.norm(aligned_total-aligned_bg), 1.e-30)
        mismatches.append(mismatch)
    unitary = float(np.max(np.linalg.norm(
        saved["S"].conj().transpose(0, 1, 3, 2)@saved["S"]-np.eye(4), axis=(2, 3))))
    field_error = float(np.linalg.norm(saved["incident"]-saved["input_O_actual_source21"])
                        /np.linalg.norm(saved["incident"]))
    dh = complex(*result["DeltaH"])
    hb, ht = complex(*result["H_bg"]), complex(*result["H_total"])
    residual = saved["window_O_difference_center_port"]
    spacing = q[1, 0, 0]-q[0, 0, 0]
    residual_power = float(np.sum(abs(residual)**2)*spacing**2)
    full_delta_norm = float(np.linalg.svd(saved["S"]-saved["S0"], compute_uv=False)[..., 0].max())
    numerical_delta = (result["complex_delta_grid_layer_refinement_relative"]
                       +result["source_grid_DeltaH_relative"]
                       +result["split_step_vs_screen_delta_relative"])
    combined_delta = (result["modeled_total_DeltaH_omission_bound_relative"]+numerical_delta
                      +result["low_layer_phase_to_DeltaH_tx_relative_estimate"]
                      +result["low_layer_phase_to_DeltaH_rx_relative_estimate"])
    print(f"scalar Maxwell delta-S relative mismatch {max(mismatches):.6g}")
    print(f"window S unitarity max {unitary:.6g}")
    print(f"21 to 31 actual source window field relative {field_error:.6g}")
    print(f"H identity absolute {abs(ht-hb-dh):.6g}")
    print(f"window fixed-port O-input E/H difference norm {residual_power:.6g} W-equivalent")
    print(f"combined DeltaH model-plus-numerical estimate {combined_delta:.6g}")
    assert max(mismatches) < 1.e-5
    assert unitary < 1.e-8
    assert field_error < .01
    assert result["source_grid_DeltaH_relative"] < .05
    assert result["complex_delta_grid_layer_refinement_relative"] < .05
    assert result["split_step_vs_screen_delta_relative"] < .05
    assert result["background_window_reprojection_relative"] < .05
    assert result["total_window_reprojection_relative"] < .05
    assert result["zero_delta_H_abs"] < 1.e-12
    assert result["source_4W_phase_scale_background_relative"] < 1.e-10
    assert result["source_4W_phase_scale_delta_relative"] < 1.e-10
    assert abs(ht-hb-dh) < 1.e-12
    assert np.isclose(residual_power, result["window_O_projection_difference_center_port_norm_W"], rtol=1.e-10)
    assert result["source_spectral_non_O_positive_power_W"] < 1.e-10
    assert result["spectral_vs_pointwise_DeltaH_relative"] < .01
    assert np.isclose(full_delta_norm, result["sampled_full_DeltaS_operator_norm"], rtol=1.e-10)
    assert result["sampled_window_tangent_inscribed_sin_theta"] > result["window_scan_cone_sin_theta"]
    assert result["source_cone_mapped_to_window_O_ray_sin_theta"] < result["window_scan_cone_sin_theta"]
    assert np.isclose(combined_delta, result["combined_DeltaH_model_numerical_phase_relative_estimate"])
    assert combined_delta < .05
    print("PASS: actual source scattering controls")


if __name__ == "__main__":
    main()
