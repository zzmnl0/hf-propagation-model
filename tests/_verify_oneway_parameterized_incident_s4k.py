"""Replay S4k arrays and physical checks without rerunning the ray/wave solve."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from scipy.constants import c, mu_0

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.vector_pe_3d import cold_plasma_dielectric_tensor
from ray_wave_oneway.parameterized_incident import OUT, _model, _providers
from ray_wave_oneway.parameterized_incident_config import ParameterizedIncidentCase


def metric(value, limit):
    value = float(value)
    return {"value": value, "limit": limit, "pass": bool(np.isfinite(value) and value <= limit)}


def rel(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-30))


def common(size, shared):
    h, n = size//2, size*size
    q = range(-(shared//2), shared//2+1)
    return np.array([2*n*side+2*((i+h)*size+(j+h))+p for side in range(2)
                     for i in q for j in q for p in (0, 1)])


def source(size, branch):
    return 2*(size*size//2) + (0 if branch == "O" else 1)


def compare(a, b, n, m, branch):
    shared = min(n, m)
    left, right = a[common(n, shared), source(n, branch)], b[common(m, shared), source(m, branch)]
    lp, rp = np.vdot(left, left).real, np.vdot(right, right).real
    mask = np.ones(len(left), dtype=bool)
    for side in range(2):
        start = 2*shared*shared*side + 2*(shared*shared//2)
        mask[start:start+2] = False
    a_side, b_side = left[mask], right[mask]
    ap, bp = np.vdot(a_side, a_side).real, np.vdot(b_side, b_side).real
    full = []
    for matrix, size in ((a, n), (b, m)):
        value = matrix[:, source(size, branch)]
        keep = np.ones(len(value), dtype=bool)
        for side in range(2):
            start = 2*size*size*side+2*(size*size//2)
            keep[start:start+2] = False
        full.append(float(np.vdot(value[keep], value[keep]).real))
    finest = b[:, source(m, branch)]
    embedded = np.zeros_like(finest)
    embedded[common(m, shared)] = a[common(n, shared), source(n, branch)]
    tail_mask = np.ones(len(finest), dtype=bool)
    tail_mask[common(m, shared)] = False
    tail = float(np.vdot(finest[tail_mask], finest[tail_mask]).real)
    return (rel(left, right), float(abs(lp-rp)/max(rp, 1e-30)), rel(a_side, b_side),
            float(abs(ap-bp)/max(bp, 1e-30)), abs(full[0]-full[1])/max(full[1], 1e-30),
            rel(embedded, finest), tail/max(full[1], 1e-30))


def main():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    official = json.loads((OUT / "validation.json").read_text(encoding="utf-8"))
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    case_dict = dict(manifest["case"])
    case_dict["periods_m"] = tuple(case_dict["periods_m"])
    case = ParameterizedIncidentCase(**case_dict)
    bg, total, zero, column, _, _ = _providers(case)
    data = np.load(OUT / "observables.npz", allow_pickle=False)
    checks = {}
    area = float(np.prod(case.periods_m))
    for branch in ("O", "X"):
        p = branch.lower()
        position = data[f"{p}_ray_trajectory_ecef_km"][-1]
        ray_k = data[f"{p}_ray_wavevector_ecef_rad_km"][-1]
        basis = data[f"{p}_basis_suv_ecef"]
        carrier = data[f"{p}_carrier_kuv_rad_m"]
        checks[p+"_frame"] = metric(max(np.linalg.norm(basis.T@basis-np.eye(3)), abs(np.linalg.det(basis)-1)), 1e-10)
        checks[p+"_plane"] = metric(abs(position[0]-(case.earth_radius_km+case.plane_x_height_km)), 1e-7)
        checks[p+"_carrier"] = metric(np.linalg.norm(carrier-basis[:, 1:].T@ray_k/1000.), 1e-12)
        velocity = data[f"{p}_group_velocity_ecef"]
        checks[p+"_group_normal"] = metric(np.linalg.norm(basis[:, 0]-velocity/np.linalg.norm(velocity)), 1e-12)
        ne = float(data[f"{p}_port_ne_m3"])
        field = data[f"{p}_port_B_ecef_T"]
        model = _model(case, bg, branch)
        epsilon = cold_plasma_dielectric_tensor(2*np.pi*case.frequency_mhz*1e6, ne, field, 0.,
                                                plasma_coefficient=model.plasma_coefficient)
        k0 = 2*np.pi*case.frequency_mhz*1e6/c
        labels = data[f"{p}_port_labels"]
        eigen_errors, h_errors, flux_errors, dispersion_errors = [], [], [], []
        for i, label in enumerate(labels):
            kval = data[f"{p}_port_k_ecef_rad_km"][i]
            electric = data[f"{p}_port_E_ecef"][i]
            magnetic = data[f"{p}_port_H_ecef"][i]
            wave = kval/1000.
            matrix = np.outer(wave, wave)-np.dot(wave, wave)*np.eye(3)+k0*k0*epsilon
            _, _, vh = np.linalg.svd(matrix)
            e0 = vh[-1].conj()
            eigen_errors.append(max(0., 1.-abs(np.vdot(e0, electric))/(np.linalg.norm(e0)*np.linalg.norm(electric))))
            h_errors.append(rel(magnetic, np.cross(wave, electric)/(2*np.pi*case.frequency_mhz*1e6*mu_0)))
            ephys = data[f"{p}_port_physical_E_ecef"][i]
            hphys = data[f"{p}_port_physical_H_ecef"][i]
            flux = .5*area*np.real(np.dot(np.cross(ephys, hphys.conj()), basis[:, 0]))
            flux_errors.append(abs(flux-1.))
            model_label = _model(case, bg, str(label))
            n2 = model_label.n2_raw(position, kval, t=case.medium_time_s)
            dispersion_errors.append(abs(np.dot(kval, kval)/model_label.k0**2-n2))
        index = list(labels).index(branch)
        checks[p+"_incident_k"] = metric(rel(data[f"{p}_port_k_ecef_rad_km"][index], ray_k), 1e-8)
        checks[p+"_polarization"] = metric(max(eigen_errors+h_errors), 1e-8)
        checks[p+"_port_dispersion"] = metric(max(dispersion_errors), 1e-8)
        checks[p+"_cell_integrated_flux"] = metric(max(flux_errors), 1e-8)
        matrix_errors, unitary, density_errors = [], [], []
        for size, layers in ((3, 1), (3, 2), (3, 4), (5, 4), (7, 4)):
            key = f"{p}_grid{size}_layers{layers}"
            sb, st, ds = [data[f"{key}_S_{name}"] for name in ("bg", "total", "delta")]
            matrix_errors.append(rel(ds, st-sb))
            unitary.extend([np.linalg.norm(s.conj().T@s-np.eye(len(s)), 2) for s in (sb, st)])
            points = data[f"{key}_positions_ecef_km"]
            for sample_index in ((0, 0, 0), (layers-1, size-1, size-1)):
                point = points[sample_index]
                for name, provider in (("bg", bg), ("total", total)):
                    actual = data[f"{key}_ne_{name}_m3"][sample_index]
                    expect = provider.get_Ne_ecef(point, case.earth_radius_km, t=case.medium_time_s)
                    density_errors.append(abs(actual-expect)/max(abs(expect), 1e-30))
        checks[p+"_matrix_delta"] = metric(max(matrix_errors), 1e-12)
        checks[p+"_unitarity"] = metric(max(unitary), 1e-8)
        checks[p+"_provider_samples"] = metric(max(density_errors), 1e-12)
        checks[p+"_zero"] = metric(rel(data[f"{p}_zero_S"], data[f"{p}_grid3_layers1_S_bg"]), 1e-12)
        output_errors = []
        inp = data[f"{p}_grid7_incident"]
        output_errors.append(abs(np.vdot(inp, inp).real-1.))
        for name in ("bg", "total", "delta"):
            output_errors.append(rel(data[f"{p}_grid7_layers4_out_{name}"], data[f"{p}_grid7_layers4_S_{name}"]@inp))
        checks[p+"_incident_and_output"] = metric(max(output_errors), 1e-12)
        bg_out = data[f"{p}_grid7_layers4_out_bg"]
        total_out = data[f"{p}_grid7_layers4_out_total"]
        delta_out = data[f"{p}_grid7_layers4_out_delta"]
        pb, pt, pd = (float(np.vdot(v, v).real) for v in (bg_out, total_out, delta_out))
        interference = float(2*np.real(np.vdot(bg_out, delta_out)))
        power = summary["branches"][branch]["coherent_power_balance"]
        checks[p+"_coherent_power_identity"] = metric(max(abs(pt-pb-pd-interference),
            abs(pb-power["background_power"]), abs(pt-power["total_power"]),
            abs(pd-power["delta_field_power"]), abs(interference-power["interference_power"])), 1e-10)
        matrix = lambda size, layers: data[f"{p}_grid{size}_layers{layers}_S_delta"]
        grid = compare(matrix(5, 4), matrix(7, 4), 5, 7, branch)
        layer12 = compare(matrix(3, 1), matrix(3, 2), 3, 3, branch)
        layer24 = compare(matrix(3, 2), matrix(3, 4), 3, 3, branch)
        checks[p+"_grid_complex"] = metric(grid[0], .05)
        checks[p+"_grid_delta_power"] = metric(grid[1], .05)
        checks[p+"_grid_sideband_power"] = metric(grid[3], .05)
        checks[p+"_sideband_diagnostic_recorded"] = metric(
            abs(grid[2]-official["diagnostics"][p+"_5_to_7_sideband_complex"]["value"]), 1e-12)
        checks[p+"_full_sideband_diagnostic_recorded"] = metric(
            abs(grid[4]-official["diagnostics"][p+"_5_to_7_full_sideband_power"]["value"]), 1e-12)
        checks[p+"_full_complex_diagnostic_recorded"] = metric(
            abs(grid[5]-official["diagnostics"][p+"_5_to_7_full_complex"]["value"]), 1e-12)
        checks[p+"_tail_fraction_recorded"] = metric(
            abs(grid[6]-summary["branches"][branch]["grid_5_to_7"]["fine_tail_fraction_of_sideband_power"]), 1e-12)
        full_mask = np.ones(len(delta_out), dtype=bool)
        for side in range(2):
            start = 98*side+2*24
            full_mask[start:start+2] = False
        full_power = float(np.vdot(delta_out[full_mask], delta_out[full_mask]).real)
        checks[p+"_noncentral_power_recorded"] = metric(
            abs(full_power-summary["branches"][branch]["noncentral_delta_power_per_incident_W"]), 1e-12)
        checks[p+"_layers_complex"] = metric(max(layer12[0], layer24[0]), .05)
        checks[p+"_layers_delta_power"] = metric(max(layer12[1], layer24[1]), .05)
        recorded = summary["branches"][branch]["face_background"]
        u, v = basis[:, 1], basis[:, 2]
        lu, lv = case.periods_m
        get = lambda q: bg.get_Ne_ecef(q, case.earth_radius_km, t=case.medium_time_s)
        center = get(position)
        samples = [get(position+(i*lu*u+j*lv*v)/5000.) for i in range(5) for j in range(5)]
        max_deviation = max(abs(x-center) for x in samples)/max(abs(center), 1e-30)
        jumps, irregularity_jumps = [], []
        for axis in (0, 1):
            values, irregularity_values = [], []
            for q in np.linspace(0., 1., 5):
                offset = q*(lv*v if axis == 0 else lu*u)
                delta = lu*u if axis == 0 else lv*v
                qa, qb = position+(offset+delta)/1000., position+offset/1000.
                ba, bb = get(qa), get(qb)
                values.append(abs(ba-bb)/max(abs(center), 1e-30))
                ta = total.get_Ne_ecef(qa, case.earth_radius_km, t=case.medium_time_s)
                tb = total.get_Ne_ecef(qb, case.earth_radius_km, t=case.medium_time_s)
                irregularity_values.append(abs((ta-ba)-(tb-bb))/max(abs(center), 1e-30))
            jumps.append(max(values))
            irregularity_jumps.append(max(irregularity_values))
        checks[p+"_face_background_diagnostics"] = metric(max(
            abs(max_deviation-recorded["relative_max_from_origin"]),
            abs(jumps[0]-recorded["relative_opposite_edge_jump_u"]),
            abs(jumps[1]-recorded["relative_opposite_edge_jump_v"]),
            abs(irregularity_jumps[0]-recorded["perturbation_edge_jump_u_per_origin_background"]),
            abs(irregularity_jumps[1]-recorded["perturbation_edge_jump_v_per_origin_background"])), 1e-12)
    moved = np.linalg.norm(data["o_ray_trajectory_ecef_km"][-1]-data["o_reference_column_ray_trajectory_ecef_km"][-1])
    changed = np.linalg.norm(data["o_grid3_layers1_S_bg"]-data["o_column_S"])
    local_changed = np.linalg.norm(data["o_grid3_layers1_S_bg"]-data["o_local_column_S"])
    lat, lon = data["o_local_column_lat_lon_deg"]
    points = data["o_grid3_layers1_positions_ecef_km"][0]
    control_errors = []
    for i, j in ((0, 0), (2, 2)):
        height = np.linalg.norm(points[i, j])-case.earth_radius_km
        expected = bg.get_Ne_geocentric(float(lat), float(lon), float(height), t=case.medium_time_s)
        control_errors.append(abs(data["o_local_column_ne_m3"][i, j]-expected)/max(abs(expected), 1e-30))
    checks["background_gradient_changes_ray"] = metric(0. if moved >= 1e-8 else 1., 0.)
    checks["background_vs_tx_column_changes_response"] = metric(0. if changed >= 1e-8 else 1., 0.)
    checks["local_horizontal_gradient_changes_response"] = metric(0. if local_changed >= 1e-8 else 1., 0.)
    checks["local_column_samples"] = metric(max(control_errors), 1e-12)
    checks["formal_status"] = metric(0. if official["status"] == "PASS" else 1., 0.)
    status = "PASS" if all(v["pass"] for v in checks.values()) else "FAIL"
    result = {"status": status, "metrics": checks, "formal_status": official["status"]}
    (OUT / "replay_validation.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for name, value in checks.items():
        print(f"{'PASS' if value['pass'] else 'FAIL'} {name}: {value['value']:.8g} <= {value['limit']:.8g}")
    print(f"S4k replay {status}: {sum(v['pass'] for v in checks.values())}/{len(checks)} checks")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
