"""Recompute fixed-aperture observables from saved physical fields."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.constants import c, mu_0

from ray_wave_oneway.parameterized_receiver import OUT, INPUT, _bump, _comparison, COMPARISON_PAIRS
from ray_wave_oneway.parameterized_incident import _model, _providers
from ray_wave_oneway.parameterized_receiver_config import ParameterizedReceiverCase
from ray_wave_oneway.local_wave import MediumSnapshot
from models.ray_tracer_ah_3d_ecef import group_velocity_ah3d_ecef
from utils import enu_basis


def check():
    summary = json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT/"manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == summary["format"] and manifest["case"] == summary["case"]
    assert all((OUT/path).is_file() for files in manifest["level_files"].values() for path in files)
    case = ParameterizedReceiverCase()
    background, total, *_ = _providers(case)
    assert np.all(_bump(np.array([-200., 200.]), 200.) == 0)
    assert np.all(_bump(np.array([-30., 30.]), 30.) == 0)
    max_field, max_H, max_identity, max_ne, max_power, max_replay = 0., 0., 0., 0., 0., 0.
    max_template = 0.
    for branch in ("O", "X"):
        with np.load(INPUT) as src:
            origin = src[f"{branch.lower()}_ray_trajectory_ecef_km"][-1]
        for name, rec in summary["branches"][branch]["levels"].items():
            with np.load(OUT/f"{branch.lower()}_{name}.npz") as data:
                u, v = data["template_u_m"], data["template_v_m"]
                wu, wv = np.ones(len(u)), np.ones(len(v))
                wu[[0, -1]] = .5; wv[[0, -1]] = .5
                weights = wu[:, None]*wv[None, :]*(u[1]-u[0])*(v[1]-v[0])
                for label in ("bg", "total"):
                    max_replay = max(max_replay, float(np.max(abs(data[f"S_{label}"]@data["source"]-data[f"output_{label}"]))))
                max_replay = max(max_replay, float(np.max(abs(data["output_total"]-data["output_bg"]-data["output_delta"]))))
                for component in ("E", "H"):
                    diff = data[f"receiver_{component}_total"]-data[f"receiver_{component}_bg"]
                    max_field = max(max_field, float(np.max(abs(diff-data[f"receiver_{component}_delta"]))))
                for which in ("central", "side"):
                    et, ht = data[f"template_{which}_E"], data[f"template_{which}_H"]
                    template_power = np.sum(weights * .5*np.real(np.cross(et, np.conj(ht))[..., 0]))
                    max_template = max(max_template, abs(template_power-1.))
                    max_template = max(max_template, abs(np.sum(abs(data[f"template_coeff_{which}"])**2)-rec["coverage"][which]))
                    for label in ("bg", "total", "delta"):
                        ef, hf = data[f"receiver_E_{label}"], data[f"receiver_H_{label}"]
                        density = (np.cross(np.conj(et), hf)+np.cross(ef, np.conj(ht)))[..., 0]/4
                        direct = np.sum(density*weights)
                        recorded = complex(*rec["H"][label][which])
                        max_H = max(max_H, float(abs(direct-recorded)))
                    hbg = complex(*rec["H"]["bg"][which])
                    hd = complex(*rec["H"]["delta"][which])
                    htval = complex(*rec["H"]["total"][which])
                    max_identity = max(max_identity, abs(abs(htval)**2-abs(hbg)**2-abs(hd)**2-2*np.real(np.conj(hbg)*hd)))
                ce, ch = data["template_central_E"], data["template_central_H"]
                se, sh = data["template_side_E"], data["template_side_H"]
                orthogonal = np.sum(weights*(np.cross(np.conj(ce), sh)+np.cross(se, np.conj(ch)))[..., 0]/4)
                max_template = max(max_template, abs(orthogonal))
                points, ne, delta = data["positions_ecef_km"], data["ne_bg_m3"], data["ne_delta_m3"]
                basis = data["basis_suv_ecef"]
                # Independently query Ne at an interior point of each material slice.
                for i in range(len(points)):
                    j, k = ne.shape[1]//2, ne.shape[2]//2
                    p = points[i,j,k]
                    expected_bg = background.get_Ne_ecef(p, case.earth_radius_km, t=case.medium_time_s)
                    local = 1000*basis.T @ (p-origin)
                    env = (_bump(np.array([local[1]]), case.perturbation_halfwidth_m[0])[0]
                           *_bump(np.array([local[2]]), case.perturbation_halfwidth_m[1])[0]
                           *_bump(np.array([local[0]-case.thickness_m/2]), case.thickness_m/2)[0])
                    expected_delta = (total.get_Ne_ecef(p, case.earth_radius_km, t=case.medium_time_s)-expected_bg)*env
                    max_ne = max(max_ne, abs(expected_bg-ne[i,j,k])/expected_bg,
                                 abs(expected_delta-delta[i,j,k])/expected_bg)
                area = float(np.prod(rec["periods_m"]))
                max_power = max(max_power, abs(rec["input_power_W"]/area-1/case.reference_area_m2),
                                rec["power_closure_relative"])
                assert np.count_nonzero(data["source"]) == 1
                assert np.allclose(rec["input_power_W"], area/case.reference_area_m2, rtol=0, atol=1e-12)
                assert np.any(abs(data["ne_delta_m3"]) > 0)
        geometry = np.load(OUT/f"{branch.lower()}_ah_geometry.npz")
        basis_suv = np.asarray(summary["branches"][branch]["ray_basis_suv_ecef"])
        for event in summary["branches"][branch]["ah_exit_events"]:
            assert abs(event["plane_error_m"]) < 1e-3
            uv = np.asarray(event["uv_m"])
            excess = np.maximum(abs(uv)-case.aperture_halfwidth_m, 0.)
            assert event["within_rectangular_aperture"] == bool(np.all(excess == 0))
            assert abs(event["aperture_excess_m"]-np.linalg.norm(excess)) < 1e-10
            assert event["normal_group_direction_cosine"] > 0
            key = event["key"]
            position = geometry[f"ah_{key}_trajectory_ecef_km"][-1]
            wave = geometry[f"ah_{key}_wavevector_ecef_rad_km"][-1]
            tau = geometry[f"ah_{key}_group_time_s"][-1]
            assert np.linalg.norm(position-event["endpoint_ecef_km"]) < 1e-10
            assert np.linalg.norm(wave-event["endpoint_k_ecef_rad_km"]) < 1e-10
            assert abs(tau-event["group_delay_s"]) < 1e-12
            assert abs(geometry[f"ah_{key}_action_rad"][-1]-event["action_rad"]) < 1e-12
            model = _model(case, background, event["branch"])
            start = geometry[f"ah_{event['key']}_trajectory_ecef_km"][0]
            kstart = geometry[f"ah_{event['key']}_exit_wavevector_ecef_rad_km"]/1000
            electric = geometry[f"ah_{event['key']}_exit_electric_ecef"]
            magnetic = geometry[f"ah_{event['key']}_exit_magnetic_ecef"]
            omega = 2*np.pi*case.frequency_mhz*1e6
            epsilon = MediumSnapshot.from_ah_model(model, start, case.medium_time_s).epsilon()
            wave_operator = np.outer(kstart, kstart)-np.dot(kstart, kstart)*np.eye(3)+(omega/c)**2*epsilon
            eig_error = np.linalg.norm(wave_operator @ electric)/((omega/c)**2*np.linalg.norm(electric))
            mag_error = np.linalg.norm(np.cross(kstart, electric)/(omega*mu_0)-magnetic)/np.linalg.norm(magnetic)
            outgoing = .5*np.real(np.dot(np.cross(electric, np.conj(magnetic)), basis_suv[:, 0]))
            assert eig_error < 1e-8 and mag_error < 1e-8 and abs(outgoing-1) < 1e-8
            n2 = model.n2_raw(position, wave, t=case.medium_time_s)
            assert abs(np.dot(wave, wave)/model.k0**2-n2) < 1e-8
            velocity = group_velocity_ah3d_ecef(np.r_[position, wave, tau], model, t=case.medium_time_s)
            lat, lon, _ = model.coordinates_from_ecef(position)
            basis_enu = enu_basis(lat, lon, case.earth_radius_km)
            for vector, key in ((wave, "k_direction_enu"), (velocity, "group_direction_enu")):
                east, north, up = basis_enu.T @ vector
                azimuth = np.degrees(np.arctan2(east, north)) % 360
                elevation = np.degrees(np.arctan2(up, np.hypot(east, north)))
                assert abs(azimuth-event[key]["azimuth_deg_clockwise_from_north"]) < 1e-9
                assert abs(elevation-event[key]["elevation_deg_above_horizon"]) < 1e-9
        geometry.close()
        records = summary["branches"][branch]["levels"]
        for label, (coarse, fine) in COMPARISON_PAIRS.items():
            recomputed = _comparison(records[coarse], records[fine])
            saved = summary["branches"][branch]["comparisons"][label]
            for key, value in recomputed.items():
                assert value["pass"], f"{branch} {label} {key}: {value}"
                assert saved[key]["pass"] == value["pass"]
                assert abs(saved[key]["absolute"]-value["absolute"]) < 1e-14
        assert all(summary["branches"][branch]["controls"].values())
    print("max_field_linearity", max_field)
    print("max_direct_aperture_H_error", max_H)
    print("max_power_identity_error", max_identity)
    print("max_Ne_provider_relative_error", max_ne)
    print("max_power_and_density_error", max_power)
    print("max_matrix_replay_error", max_replay)
    print("max_template_norm_or_orthogonality_error", max_template)
    assert max_field < 1e-10 and max_H < 1e-10 and max_identity < 1e-10
    assert max_ne < 1e-10 and max_power < 1e-8 and max_replay < 1e-10 and max_template < 1e-10
    return True


if __name__ == "__main__":
    check()
