"""Independent uniform-medium and local Maxwell gauge controls for S4m."""
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from _verify_oneway_ah_adapter import make_model, X_START
from ray_wave_oneway.local_wave import MediumSnapshot, modal_ports
from ray_wave_oneway.parameterized_incident import _model_for_branch
from ray_wave_oneway.ray_bundle_transport import (
    field_vector, maxwell_derivative, polarization_connection, trace_bundle,
)
from ray_wave_oneway.ray_bundle_refine import quadratic_derivatives, refine_polarization


def check():
    try:
        trace_bundle(SimpleNamespace(collision_s=1.), np.zeros(3), np.eye(3),
                     np.zeros(2), "O", 100.)
    except ValueError as error:
        assert "lossless" in str(error)
    else:
        raise AssertionError("lossy medium must not be accepted by S4m WKB transport")
    try:
        refine_polarization(SimpleNamespace(collision_s=1.), np.zeros(3), np.eye(3),
                            np.zeros(2), "O", {})
    except ValueError as error:
        assert "lossless" in str(error)
    else:
        raise AssertionError("lossy medium must not be accepted by S4m polarization refinement")
    basis = np.eye(3)
    start = np.array([X_START, 0., 0.])
    model = make_model(0., np.full(3, 45e-6/np.sqrt(3)))
    tangent = np.array([.025, -.010])
    snapshot = MediumSnapshot.from_ah_model(model, start, 0.)
    ports = modal_ports(snapshot, basis, *tangent)
    errs = {}
    for port in ports.forward:
        psi = field_vector(port)
        velocity = np.array([np.vdot(psi, maxwell_derivative(np.eye(3)[j]) @ psi)
                             for j in range(3)])
        poynting = .5*np.real(np.cross(psi[:3], np.conj(psi[3:])))
        errs[f"{port.label}_poynting"] = np.max(np.abs(velocity + 4*poynting))
        for axis in np.eye(3):
            C = maxwell_derivative(axis)
            assert np.max(abs(C-C.conj().T)) < 1e-14
        raymodel = _model_for_branch(model, port.label)
        bundle = trace_bundle(raymodel, start, basis, tangent, port.label, 120.,
                              neighbor_m=12., plane_samples=9, max_step_km=.03)
        q = np.array([7.2, -5.4])
        qcenter = bundle["uv_m"][0, -1]
        kfinal = basis[:, 1:].T @ bundle["samples"][0, -1, 3:6]
        delta = q-qcenter
        phase = (bundle["samples"][0, -1, 7] + kfinal @ delta
                 + .5*delta @ bundle["hessian_rad_m2"][-1] @ delta
                 + bundle["polarization_phase_rad"][-1])
        calculated = bundle["fields_ecef"][0, -1]*np.exp(1j*phase)/np.sqrt(bundle["determinant"][-1])
        exact = psi*np.exp(1j*(port.k_suv_rad_m[0]*120.+tangent @ q))
        errs[f"{port.label}_uniform_field"] = np.linalg.norm(calculated-exact)/np.linalg.norm(exact)
        errs[f"{port.label}_jacobian"] = np.max(abs(bundle["jacobian"][-1]-np.eye(2)))
        errs[f"{port.label}_neighbor_phase"] = np.max(abs(bundle["eikonal_neighbor_error_rad"]))
        assert errs[f"{port.label}_uniform_field"] < 2e-6
        assert errs[f"{port.label}_jacobian"] < 2e-6

    # A genuinely space-dependent chi(s,u,v), including nonzero transverse
    # flow.  This tests the convective term as well as both endpoint gauges.
    psi0 = field_vector(ports.forward[0])
    s = np.linspace(0., 120., 1001)
    flux = .5*np.real(np.cross(psi0[:3], np.conj(psi0[3:])))
    flow = flux[1:]/flux[0]
    uv = s[:, None]*flow
    h = .01
    duv = np.array([[h, 0.], [-h, 0.], [0., h], [0., -h]])
    neighbors = uv[:, None, :] + duv[None, :, :]
    def chi(ss, pp):
        return .003*ss + .004*pp[..., 0] - .002*pp[..., 1] + 2e-6*ss*pp[..., 0]
    center = np.exp(1j*chi(s, uv))[:, None]*psi0
    side = np.exp(1j*chi(s[:, None], neighbors))[..., None]*psi0
    connection, _, _, _ = polarization_connection(center, side, neighbors, uv, s, basis)
    phase = np.trapezoid(connection, s)
    transformed = np.exp(-1j*chi(s[0], uv[0]))*np.exp(1j*phase)*center[-1]
    errs["space_gauge_field"] = np.linalg.norm(transformed-psi0)/np.linalg.norm(psi0)
    assert errs["space_gauge_field"] < 2e-7, errs
    # Nonzero uu, uv and vv field curvature: neighboring transverse gradients
    # must differ from the center and be recovered without an O(h) bias.
    xy = np.array([[0., 0.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.],
                   [1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])*2.
    rng = np.random.default_rng(13)
    coeff = rng.normal(size=(6, 6))+1j*rng.normal(size=(6, 6))
    x, y = xy[:, 0], xy[:, 1]
    design = np.column_stack((np.ones(9), x, y, .5*x*x, x*y, .5*y*y))
    grad, residual, condition = quadratic_derivatives(xy, design @ coeff, np.zeros(2), 2.)
    expected_u = coeff[1] + x[:5, None]*coeff[3] + y[:5, None]*coeff[4]
    expected_v = coeff[2] + x[:5, None]*coeff[4] + y[:5, None]*coeff[5]
    errs["quadratic_field_gradient"] = max(np.max(abs(grad[:, 0]-expected_u)),
                                            np.max(abs(grad[:, 1]-expected_v)))
    assert residual < 1e-13 and condition < 20 and errs["quadratic_field_gradient"] < 1e-12
    assert max(errs[k] for k in errs if k.endswith("poynting")) < 1e-12
    for name, value in errs.items():
        print(name, float(value))
    print("S4m ray bundle controls: PASS")


if __name__ == "__main__":
    check()
