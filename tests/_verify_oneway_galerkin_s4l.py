"""Independent controls for the projected full-Maxwell operator."""
import sys
from pathlib import Path
from dataclasses import replace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.sparse import csc_matrix, eye, kron

from ray_wave_oneway.galerkin import midpoint_grid, projected_operator, solve_galerkin_slab
from ray_wave_oneway.local_wave import MediumSnapshot, solve_slab
from ray_wave_oneway.parameterized_incident import _model, _providers, _frame
from ray_wave_oneway.parameterized_incident_config import ParameterizedIncidentCase
from ray_wave_oneway.parameterized_receiver_config import ParameterizedReceiverCase
from ray_wave_oneway.parameterized_receiver import _incident, _run_level
from ray_wave_oneway.periodic import _operator, _periodic_k_matrix, solve_periodic_slab
from ray_wave_oneway.propagation import prepare_windows


def setup_window(size, thickness=20.):
    case = ParameterizedIncidentCase()
    bg = _providers(case)[0]
    model = _model(case, bg, "O")
    with np.load(Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s4/parameterized_incident/observables.npz") as data:
        pos = data["o_ray_trajectory_ecef_km"][-1]
        k = data["o_ray_wavevector_ecef_rad_km"][-1]
        ray = {"endpoint_ecef_km": pos, "endpoint_k_ecef_rad_km": k,
               "group_time_s": data["o_ray_group_time_s"]}
    basis, _, carrier = _frame(model, ray, case.medium_time_s)
    # Exercise a nonzero Bloch phase even if the ray carrier happens to be small.
    carrier = carrier + np.array([.001, -.0007])
    center = pos + basis[:, 0] * thickness / 2000
    layer = MediumSnapshot.from_ah_model(model, center, case.medium_time_s)
    ii = np.arange(-(size//2), size//2+1)
    indices = np.array([(i, j) for i in ii for j in ii])
    window = prepare_windows(model, layer, pos, basis, thickness, case.periods_m,
                             indices, case.medium_time_s, carrier_kuv_rad_m=carrier,
                             allow_ne_gradient=True)
    return layer, window


def check():
    layer, window = setup_window(3)
    rng = np.random.default_rng(4)
    err = []
    for m in (3, 5):
        ne = layer.Ne_m3 * (1 + .01*rng.normal(size=(m, m)))
        u, v = midpoint_grid(window["periods_m"], m)
        uu, vv = np.meshgrid(u, v, indexing="ij")
        k = window["tangent_k_rad_m"]
        q = np.exp(1j*(uu.ravel()[:, None]*k[:, 0] + vv.ravel()[:, None]*k[:, 1]))/m
        q4 = np.kron(np.eye(4), q)
        carrier = window["carrier_kuv_rad_m"]
        ku = kron(csc_matrix(_periodic_k_matrix(m, window["periods_m"][0], carrier[0])), eye(m, format="csc"), format="csc")
        kv = kron(eye(m, format="csc"), csc_matrix(_periodic_k_matrix(m, window["periods_m"][1], carrier[1])), format="csc")
        _, a, _, _ = _operator(ne, layer, window["basis"], ku, kv)
        actual = projected_operator(window, layer, ne)
        reference = q4.conj().T @ a @ q4
        err.append(float(np.linalg.norm(actual-reference)/np.linalg.norm(reference)))
    print("projected_operator_relative_errors:", err)
    # At M=N both solvers represent the same nodal density and port phases.
    m = 3
    ne = layer.Ne_m3 * (1 + .005*rng.normal(size=(m, m)))
    # old implementation's origin is its first node; rephase S to midpoint origin
    new = solve_galerkin_slab(window, layer, ne)
    old = solve_periodic_slab(window, layer, ne).S
    origin = np.array([((.5/m)-.5)*p for p in window["periods_m"]])
    mode_phase = np.exp(1j * (window["tangent_k_rad_m"] @ origin))
    phase = np.tile(np.repeat(mode_phase, 2), 2)
    old_midpoint = phase.conj()[:, None]*old*phase[None, :]
    serr = float(np.linalg.norm(new-old_midpoint)/np.linalg.norm(new))
    print("equal_grid_scattering_relative_error:", serr)
    uniform = dict(window)
    uniform["slabs"] = [solve_slab(layer, layer, layer, layer, window["basis"], ku, kv, 20.)
                        for ku, kv in window["tangent_k_rad_m"]]
    uniform["left_medium"] = uniform["right_medium"] = layer
    s = solve_galerkin_slab(uniform, layer, np.full((5, 5), layer.Ne_m3))
    count = len(uniform["slabs"])
    expected = np.zeros_like(s)
    for i, slab in enumerate(uniform["slabs"]):
        for j, port in enumerate(slab.left_ports.forward):
            expected[2*count+2*i+j, 2*i+j] = np.exp(1j*port.k_suv_rad_m[0]*20.)
        for j, port in enumerate(slab.right_ports.backward):
            expected[2*i+j, 2*count+2*i+j] = np.exp(-1j*port.k_suv_rad_m[0]*20.)
    analytic_error = float(np.linalg.norm(s-expected)/np.linalg.norm(expected))
    print("uniform_analytic_nonzero_carrier_error:", analytic_error)
    try:
        aliased = dict(window, indices=np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)]))
        projected_operator(aliased, layer, np.full((3, 3), layer.Ne_m3))
        raise AssertionError("undersampled material grid must be rejected")
    except ValueError:
        pass
    assert max(err) < 1e-11 and serr < 1e-10 and analytic_error < 1e-10
    case = ParameterizedReceiverCase()
    bg = _providers(case)[0]
    model = _model(case, bg, "O")
    try:
        _incident(replace(case, elevation_deg=84.), model, "O")
        raise AssertionError("mismatched cached source geometry must be rejected")
    except ValueError:
        pass
    ray, basis, _, carrier, _ = _incident(case, model, "O")
    result, arrays, _ = _run_level(case, model, bg, bg, "O", ray, basis, carrier,
                                  ("zero", (500., 600.), 3, 5, 2, 1))
    zero = float(np.max(abs(arrays["output_delta"])))
    print("zero_perturbation_max_output", zero)
    assert zero < 1e-12 and result["power_closure_relative"] < 1e-8
    return True


if __name__ == "__main__":
    check()
