"""Power in the finite source's individual plane-wave O/X modes at 190 km."""
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.vector_pe_3d import ETA0_OHM, cold_plasma_dielectric_tensor, dielectric_tensor_local  # noqa: E402
from ray_wave_oneway.ecef_ground_scatter_screen import _operators, _ports  # noqa: E402
from ray_wave_oneway.ecef_ground_source_link import OUT, controlled_model, load_ground_rays  # noqa: E402
from ray_wave_oneway.ecef_selected_mode import selected_forward_mode  # noqa: E402
from ray_wave_oneway.ground_source import VectorVacuumSource  # noqa: E402
from ray_wave_oneway.ground_source_config import GroundSourceCase  # noqa: E402
from ray_wave_oneway.local_wave import MediumSnapshot, modal_ports  # noqa: E402


def main():
    case, model = controlled_model()
    arrays, _ = load_ground_rays()
    basis = arrays["input_basis"]
    source = VectorVacuumSource(GroundSourceCase(incident=case),
        polarization=arrays["source_polarization"],
        initial_complex_hessian_rad_m2=arrays["source_Z_ground"],
        initial_linear_rad_m=arrays["source_linear"],
        spectral_polarization=arrays["source_spectral_polarization"])
    snapshot = MediumSnapshot.from_ah_model(model, arrays["start_ecef_km"], case.medium_time_s)
    eps = dielectric_tensor_local(cold_plasma_dielectric_tensor(
        snapshot.omega, 1.e10, snapshot.B_ecef_T, snapshot.collision_s,
        plasma_coefficient=snapshot.plasma_coefficient), basis)
    tensor = (eps-np.eye(3))/1.e10
    k_local = np.stack((source.ks, source.ku, source.kv), axis=-1)
    k_ecef = k_local@source.basis_ecef.T
    tangent = k_ecef@basis[:, 1:]
    operator = _operators(np.full(source.ks.shape, snapshot.Ne_m3), tangent[..., 0],
                          tangent[..., 1], tensor, snapshot.omega)
    selected = [selected_forward_mode(snapshot, basis, arrays["source_tangent_rad_m"], label)[0]
                for label in ("O", "X")]
    backward = modal_ports(snapshot, basis, *arrays["source_tangent_rad_m"]).backward
    scale = np.array([1., 1., ETA0_OHM, ETA0_OHM])
    references = []
    for group in (selected, backward):
        state = np.column_stack([scale*port.state for port in group])
        references.append(state/np.linalg.norm(state, axis=0))
    forward, back = _ports(operator, references)
    electric = source.e_spectrum@source.basis_ecef.T@basis
    magnetic = source.h_spectrum@source.basis_ecef.T@basis
    state = np.concatenate((electric[..., 1:], ETA0_OHM*magnetic[..., 1:]), axis=-1)
    coefficients = np.linalg.solve(np.concatenate((forward, back), axis=-1), state[..., None])[..., 0]
    direction = k_ecef/source.k0
    jacobian = ((direction@source.basis_ecef[:, 0])/(direction@basis[:, 0]))
    weights = source.spacing_m**2/source.case.grid_size**2*jacobian
    power = np.sum(abs(coefficients)**2*weights[..., None], axis=(0, 1))
    net = float(power[0]+power[1]-power[2]-power[3])
    result = {"scope": "frozen Ne/B at low-density matching plane, individual plane-wave ports",
              "spectral_O_power_W": float(power[0]), "spectral_X_power_W": float(power[1]),
              "spectral_backward_power_W": float(power[2]+power[3]), "spectral_net_W": net,
              "source_spectral_power_W": source.spectral_power_W,
              "X_rx_delta_bound_using_operator_norm_2": float(2.*np.sqrt(power[1])),
              "note": "does not bound O-to-X conversion in the later nonuniform AH background"}
    (OUT/"source_spectral_modes.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))
    assert abs(net-source.spectral_power_W) < 1.e-8
    assert power[1] < 1.e-12 and power[2]+power[3] < 1.e-12
    print("PASS: spectral source modes")


if __name__ == "__main__":
    main()
