"""Artifact and isolated-profile checks for the S4x ground-to-ground study."""
from pathlib import Path
import sys
import json
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.constants import c
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import UPDATE2
from ray_wave_oneway import full_path_validation as run


def check_profile_restoration():
    profiles = UPDATE2["AH3D_INTEGRATION"]
    key = "s4x_step_control"
    original_present, original = key in profiles, profiles.get(key)
    case = SimpleNamespace(tx_lat_deg=0., tx_lon_deg=0.)
    fake = {"termination_status":"ground", "trajectory_geom_path_km":np.array([0.,1.]),
            "trajectory_ecef_km":np.array([[6371.,0.,0.],[6371.,1.,0.]]),
            "wavevector_ecef_km^-1":np.ones((2,3)),"trajectory_group_time_s":np.array([0.,1.]),
            "hamiltonian_residual_max":0.}
    with tempfile.TemporaryDirectory(dir=run.OUT) as directory:
        with patch.object(run,"OUT",Path(directory)), patch.object(run,"_model",return_value=(case,object(),{})):
            with patch.object(run,"trace_ray_ah3d_ecef",return_value=fake):
                run.stage_control()
            assert (profiles.get(key) is original) if original_present else (key not in profiles)
            with patch.object(run,"trace_ray_ah3d_ecef",side_effect=RuntimeError("control failure")):
                try: run.stage_control()
                except RuntimeError as error: assert str(error)=="control failure"
                else: raise AssertionError("expected control failure")
            assert (profiles.get(key) is original) if original_present else (key not in profiles)
    print("PASS profile restoration on success and failure")


def direct_difference(full, simple, common, rx, normal, k0):
    """Independently reconstruct the reported direct-ODE phase difference."""
    direction = simple["k_rad_km"][-1] / np.linalg.norm(simple["k_rad_km"][-1])
    length = (rx-simple["pos_km"][-1]) @ normal / (direction @ normal)
    crossing = simple["pos_km"][-1] + length*direction
    full_phase = full["action_rad"][-1] + full["k_rad_km"][-1] @ (common-full["pos_km"][-1])
    simple_phase = (simple["action_rad"][-1] + k0*(float(simple["low_tx_km"])+length)
                    + k0*direction @ (common-crossing))
    return float(full_phase-simple_phase)


def main():
    path=run.OUT
    summary=json.loads((path/"summary.json").read_text(encoding="utf-8"))
    arrays=np.load(path/"results.npz",allow_pickle=False)
    inputs=loadmat(path/"pharlap_input.mat",simplify_cells=True)
    assert summary["medium"]["earth_radius_km"]==6371.
    assert summary["medium"]["frequency_mhz"]==8.
    assert summary["medium"]["ph_iono_grid_height_km"]==[0.,.75,401]
    assert inputs["ne_cm3"].shape==(121,17,401,3)
    assert np.all(inputs["collision_Hz"]==0)
    assert summary["numerical_control"]["status"]=="COMPLETED"
    _,reference=run.pv.load_accepted()
    rx=reference["rx"]["center_ecef_km"]
    normal=reference["rx"]["basis_ecef"][:,0]
    k0=2*np.pi*8e6/c*1000.
    for index,(name,amp) in enumerate(zip(run.NAMES,run.AMPLITUDES)):
        record=summary["cases"][name]
        full=np.load(path/f"ah_full_{name}.npz",allow_pickle=False)
        simple=np.load(path/f"ah_approx_{name}.npz",allow_pickle=False)
        ph=run.pv.read_ph(path/f"ph_{name}_native.mat")
        np.testing.assert_allclose(full["pos_km"][0],inputs["initial_position_km"][index],rtol=0,atol=1e-10)
        np.testing.assert_allclose(full["k_rad_km"][0]/k0,inputs["initial_p"][index],rtol=0,atol=1e-14)
        np.testing.assert_allclose(ph["pos"][0],full["pos_km"][0],rtol=0,atol=1e-9)
        assert record["full_ah"]["termination"]=="ground" and ph["label"]==1
        assert abs(np.linalg.norm(full["pos_km"][-1])-6371.)<1e-6
        assert abs(np.linalg.norm(ph["pos"][-1])-6371.)<1e-6
        errs=arrays[f"{name}_error_norm_m"]
        from_points=np.linalg.norm(arrays[f"{name}_full_ah_aligned_ecef_km"]
                                   -arrays[f"{name}_full_ph_aligned_ecef_km"],axis=1)*1000.
        np.testing.assert_allclose(errs,from_points,rtol=1e-11,atol=1e-9)
        np.testing.assert_allclose(record["full_ah_vs_ph"]["path_rms_m"],np.sqrt(np.mean(errs**2)),rtol=1e-12)
        np.testing.assert_allclose(record["full_ah_vs_ph"]["ground_position_difference_m"],
            np.linalg.norm(full["pos_km"][-1]-ph["pos"][-1])*1000.,rtol=1e-10)
        cmp=run._full_to_simple(full,simple,run._model(amp)[1],rx,normal,k0)
        for key in ("rx_plane_position_difference_m","ground_sphere_position_difference_m",
                    "rx_plane_group_delay_difference_ps","rx_plane_eikonal_difference_rad",
                    "rx_plane_phase_vs_group_extension_m"):
            np.testing.assert_allclose(cmp[key],record["full_ah_vs_simplified_same_constants"][key],
                                       rtol=1e-10,atol=1e-9)
        assert abs((np.asarray(cmp["full_rx_plane_ecef_km"])-rx)@normal)<1e-8
        assert abs((np.asarray(cmp["simple_rx_plane_ecef_km"])-rx)@normal)<1e-8
        direct = record["full_ah_vs_simplified_same_constants"]["direct_phase"]
        full_direct = np.load(path/direct["full_ode_file"],allow_pickle=False)
        common = np.asarray(direct["comparison_position_ecef_km"])
        np.testing.assert_allclose(full_direct["pos_km"][0],simple["tx_ecef_km"],rtol=0,atol=1e-9)
        np.testing.assert_allclose(full_direct["k_rad_km"][0],simple["launch_k_rad_km"],rtol=0,atol=1e-9)
        assert abs((common-rx)@normal)<1e-8
        np.testing.assert_allclose(direct["rx_plane_eikonal_direct_difference_rad"],
            direct_difference(full_direct,simple,common,rx,normal,k0),rtol=0,atol=1e-10)
        print("PASS",name,"common launch, ground events, RX plane and reported metrics")
    control=summary["numerical_control"]["direct_smooth_step_control"]
    base_full=np.load(path/"ah_direct_smooth_to_rx.npz",allow_pickle=False)
    base_simple=np.load(path/"ah_approx_smooth.npz",allow_pickle=False)
    fine_full=np.load(path/control["full_refined_ode_file"],allow_pickle=False)
    fine_simple=np.load(path/control["simplified_refined_ode_file"],allow_pickle=False)
    common=np.asarray(control["baseline"]["comparison_position_ecef_km"])
    np.testing.assert_allclose(control["refined"]["comparison_position_ecef_km"],common,rtol=0,atol=0)
    np.testing.assert_allclose(fine_full["pos_km"][0],base_full["pos_km"][0],rtol=0,atol=1e-12)
    np.testing.assert_allclose(fine_full["k_rad_km"][0],base_full["k_rad_km"][0],rtol=0,atol=1e-12)
    np.testing.assert_allclose(fine_simple["pos_km"][0],base_simple["pos_km"][0],rtol=0,atol=1e-12)
    np.testing.assert_allclose(fine_simple["k_rad_km"][0],base_simple["k_rad_km"][0],rtol=0,atol=1e-12)
    base_phase=direct_difference(base_full,base_simple,common,rx,normal,k0)
    fine_phase=direct_difference(fine_full,fine_simple,common,rx,normal,k0)
    np.testing.assert_allclose(control["baseline"]["rx_plane_eikonal_direct_difference_rad"],base_phase,rtol=0,atol=1e-10)
    np.testing.assert_allclose(control["refined"]["rx_plane_eikonal_direct_difference_rad"],fine_phase,rtol=0,atol=1e-10)
    np.testing.assert_allclose(control["refined_minus_baseline_direct_difference_rad"],fine_phase-base_phase,rtol=0,atol=1e-10)
    print("PASS direct ODE phase comparisons and paired smooth step control")
    check_profile_restoration()
    print("PASS S4X artifact and isolation checks")


if __name__=="__main__": main()
