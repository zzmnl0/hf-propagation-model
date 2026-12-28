"""Natural AH Gaussian versus independent finite-source layered full wave.

The uniform bottom layer lets one angular spectrum describe the same tilted
group-normal source and the horizontal Maxwell matching plane exactly.
This controlled reference tests a turn and a deliberately focused ray map.
"""
import json
from pathlib import Path
import sys
import time
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.constants import c
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _verify_oneway_ah_adapter import (COEFFICIENT, FREQ_HZ, N2_START, RADIUS,
                                       X_START, FlatProvider, make_model)  # noqa: E402
from models.ray_tracer_ah_3d_ecef import RefractiveIndexAH3DECEF, group_velocity_ah3d_ecef  # noqa: E402
from models.vector_pe_3d import ETA0_OHM  # noqa: E402
from ray_wave_oneway.ah_adapter import trace_to_plane  # noqa: E402
from ray_wave_oneway.airy_reference import airy_reflection_coefficient  # noqa: E402
from ray_wave_oneway.config import ONEWAY_AH_FD_SETTINGS  # noqa: E402
from ray_wave_oneway.ecef_natural_gaussian import (_MovingPlaneSamples, sample_natural_gaussian,
                                                   trace_natural_rays)  # noqa: E402
from ray_wave_oneway.ecef_selected_mode import selected_forward_mode  # noqa: E402
from ray_wave_oneway.layered_reflection import layered_reflection_operator  # noqa: E402
from ray_wave_oneway.local_wave import MediumSnapshot, modal_ports  # noqa: E402
from ray_wave_oneway.ray_bundle_transport import align_phase, field_vector  # noqa: E402

SLOPE, PLATEAU_KM, TRANSITION_KM, FIELD_T = .02, 2., 2., 45.e-6
NE0 = (1.-N2_START)*FREQ_HZ**2/COEFFICIENT
GRADIENT = SLOPE*FREQ_HZ**2/COEFFICIENT
PLANE_BASIS = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
OUT = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4r_fullwave_turn"


def ramp_distance(offset_km):
    """C3 blend from a constant layer to a linear density ramp."""
    value = float(offset_km)-PLATEAU_KM
    if value <= 0.:
        return 0.
    if value >= TRANSITION_KM:
        return value-.5*TRANSITION_KM
    x = value/TRANSITION_KM
    return TRANSITION_KM*(x**6-3.*x**5+2.5*x**4)


class PlateauProvider(FlatProvider):
    def get_Ne_ecef(self, ecef_km, earth_radius_km, t=0.):
        del earth_radius_km, t
        return NE0+GRADIENT*ramp_distance(float(ecef_km[0])-X_START)


class PlateauProfile:
    max_offset_km = 40.
    def ne_at_offset(self, offset_km):
        return NE0+GRADIENT*ramp_distance(offset_km)


def scaled(vector):
    return np.r_[vector[:3], ETA0_OHM*vector[3:]]


def matched_airy_reference(k0, ku):
    """Airy ramp matched through a scalar TE transition and plateau."""
    height_km = PLATEAU_KM+TRANSITION_KM
    n2_match = N2_START-SLOPE*ramp_distance(height_km)
    q = np.sqrt(k0*k0*n2_match-ku*ku)
    reflected = airy_reflection_coefficient(k0*1000., n2_match, SLOPE, ku*1000.)
    initial = np.array([1.+reflected, 1j*q*(1.-reflected)], complex)
    def rhs(x_m, state):
        n2 = N2_START-SLOPE*ramp_distance(x_m/1000.)
        return np.array([state[1], -(k0*k0*n2-ku*ku)*state[0]])
    result = solve_ivp(rhs, (height_km*1000., 0.), initial, method="DOP853",
                       rtol=1.e-10, atol=1.e-11, max_step=20.)
    if not result.success:
        raise RuntimeError("independent TE/Airy match failed")
    electric, derivative = result.y[:, -1]
    q0 = np.sqrt(k0*k0*N2_START-ku*ku)
    return (electric-derivative/(1j*q0))/(electric+derivative/(1j*q0))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    field = np.array([0., -FIELD_T, 0.])
    base = make_model(SLOPE, field)
    model = RefractiveIndexAH3DECEF(PlateauProvider(SLOPE), earth_radius_km=RADIUS,
                                    freq_MHz=FREQ_HZ/1e6, wave_mode="O",
                                    geomagnetic_provider=base.geomagnetic_provider,
                                    plasma_coefficient=COEFFICIENT,
                                    integration_profile="L2", **ONEWAY_AH_FD_SETTINGS)
    start = np.array([X_START, 0., 0.])
    snapshot = MediumSnapshot.from_ah_model(model, start, 0.)
    k0 = 2.*np.pi*FREQ_HZ/c
    ku0 = k0*np.sqrt(.4)
    port = modal_ports(snapshot, PLANE_BASIS, ku0, 0.).forward[0]
    k_initial = port.k_ecef_rad_km
    velocity = group_velocity_ah3d_ecef(np.r_[start, k_initial, 0.], model)
    n0 = velocity/np.linalg.norm(velocity)
    u0 = PLANE_BASIS[:, 2]-n0*np.dot(n0, PLANE_BASIS[:, 2])
    u0 /= np.linalg.norm(u0)
    basis = np.column_stack((n0, u0, np.cross(n0, u0)))
    tangent = basis[:, 1:].T@k_initial/1000.
    print("full-wave turn: tracing central AH return", flush=True)
    central = trace_to_plane(model, start, k_initial, start, [-1., 0., 0.],
                             max_path_km=200., direction=1, max_step_km=.5)
    if central["termination_status"] != "receiver_plane_crossed":
        raise RuntimeError("controlled turn did not return to the matching plane")
    target = central["trajectory_ecef_km"][-1]
    k_out = central["wavevector_ecef_rad_km"][-1]
    velocity_out = group_velocity_ah3d_ecef(np.r_[target, k_out, 0.], model)
    normal_out = velocity_out/np.linalg.norm(velocity_out)

    profile = PlateauProfile()
    center_ref = layered_reflection_operator(FREQ_HZ, ku0, 0., None, None, FIELD_T, COEFFICIENT,
                                             ne_profile=profile, start_height_km=0., step_m=10.)
    p = center_ref["ports"]
    r_e = center_ref["R"][0, 0]*p.backward[0].electric_suv[2]/p.forward[0].electric_suv[2]
    airy = matched_airy_reference(k0, ku0)
    airy_error = float(abs(r_e-airy))
    print(f"full-wave turn: center Airy complex error {airy_error:.6g}", flush=True)
    if airy_error > 5.e-4:
        raise AssertionError("full-wave center does not agree with independent Airy solution")

    neighbor, dp, waist = 30., 1.e-5, 500.
    print("full-wave turn: tracing natural canonical rays", flush=True)
    rays = trace_natural_rays(model, start, basis, tangent, target, normal_out, "O",
                              neighbor_m=neighbor, momentum_step_rad_m=dp, max_path_km=200.)
    raw = {}
    for i, ray in enumerate(rays):
        for name in ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad"):
            raw[f"ray_{i}_{name}"] = ray[name]
        raw[f"ray_{i}_shell_residual"] = ray["max_normalized_dispersion_residual"]
    np.savez_compressed(OUT/"ray_history.npz", **raw, start_ecef_km=start, target_ecef_km=target,
                        input_basis_suv_ecef=basis, output_normal_ecef=normal_out)
    apex_i = int(np.argmax(rays[0]["trajectory_ecef_km"][:, 0]))
    apex_s = float(rays[0]["path_km"][apex_i]*1000.)
    sampler = _MovingPlaneSamples(rays, start, basis, normal_out, neighbor, dp, 2j*np.eye(2)/waist**2)
    row = sampler.get(apex_s)
    hessian = np.zeros((2, 2))
    hessian[1, 1] = -row[4][1, 1]/row[5][1, 1]
    print(f"full-wave turn: source focusing Hessian {hessian[1, 1]:.6g}", flush=True)
    beam = sample_natural_gaussian(model, rays, start, basis, normal_out, "O", waist_m=waist,
                                   neighbor_m=neighbor, momentum_step_rad_m=dp,
                                   initial_hessian_rad_m2=hessian, max_phase_step=.03, max_spacing_m=150.)
    real_map = beam["A"]+beam["B"]@hessian
    real_determinant = np.linalg.det(real_map)
    changes = int(np.count_nonzero(real_determinant[:-1]*real_determinant[1:] < 0.))
    np.savez_compressed(OUT/"natural_beam.npz", **beam, source_hessian_rad_m2=hessian,
                        real_ray_determinant=real_determinant, start_ecef_km=start)
    output_position = start+beam["samples_relative_m"][0, -1, :3]/1000.
    displacement_m = (output_position-start)*1000.
    source_mode = beam["fields_ecef"][0, 0]
    output_mode = beam["fields_ecef"][0, -1]
    source_amplitude = beam["amplitude_sqrtW_m"][0]
    predicted = beam["amplitude_sqrtW_m"][-1]*np.exp(1j*beam["samples_relative_m"][0, -1, 7])

    def angular_spectrum(order):
        nodes, weights = hermgauss(order)
        source_factor = 1.-.5j*np.diag(hessian)*waist**2
        reciprocal = 1./source_factor
        real_part = reciprocal.real
        result = np.zeros(6, complex)
        cross = np.zeros(6, complex)
        projection_errors = []
        for i, xi in enumerate(nodes):
            for j, xj in enumerate(nodes):
                x = np.array([xi, xj])
                delta = 2.*x/(waist*np.sqrt(real_part))
                incoming, _ = selected_forward_mode(snapshot, basis, tangent+delta, "O")
                field_in = field_vector(incoming)
                field_in *= align_phase(source_mode, field_in)
                kt = PLANE_BASIS[:, 1:].T@incoming.k_ecef_rad_km/1000.
                reflection = layered_reflection_operator(FREQ_HZ, *kt, None, None, FIELD_T, COEFFICIENT,
                                                         ne_profile=profile, start_height_km=0., step_m=10.)
                forward = reflection["ports"].forward[0]
                fz = np.r_[PLANE_BASIS@forward.electric_suv, PLANE_BASIS@forward.magnetic_suv]
                alpha = np.vdot(scaled(fz), scaled(field_in))/np.vdot(scaled(fz), scaled(fz))
                projection_errors.append(np.linalg.norm(scaled(field_in-alpha*fz))/np.linalg.norm(scaled(field_in)))
                weight = (weights[i]*weights[j]/np.pi * np.prod(1./np.sqrt(source_factor*real_part))
                          * np.exp(-1j*np.sum(reciprocal.imag/real_part*x*x)))
                for mode_index, backward in enumerate(reflection["ports"].backward):
                    outfield = np.r_[PLANE_BASIS@backward.electric_suv, PLANE_BASIS@backward.magnetic_suv]
                    k_global = PLANE_BASIS@backward.k_suv_rad_m
                    value = weight*alpha*reflection["R"][mode_index, 0]*np.exp(1j*k_global@displacement_m)*outfield
                    result += value
                    if mode_index == 1:
                        cross += value
        return source_amplitude*result, source_amplitude*cross, float(max(projection_errors))

    references = {}
    for order in (3, 5, 7):
        print(f"full-wave turn: angular-spectrum order {order}", flush=True)
        reference, cross, projection_error = angular_spectrum(order)
        scalar = np.vdot(scaled(output_mode), scaled(reference))/np.vdot(scaled(output_mode), scaled(output_mode))
        references[order] = (reference, cross, scalar, projection_error)
        if order >= 5:
            previous = references[3 if order == 5 else 5][2]
            if abs(scalar-previous)/abs(scalar) < .01:
                break
    order = max(references)
    reference, cross, actual, projection_error = references[order]
    prior = references[3 if order == 5 else 5][2]
    summary = {"scope": "controlled finite 1 W Gaussian, planar linear-Ne turn and fixed output point",
               "source_waist_m": waist, "source_hessian_rad_m2": hessian.tolist(),
               "source_ecef_km": start.tolist(), "output_ecef_km": output_position.tolist(),
               "apex_s_m": apex_s, "real_ray_caustic_sign_changes": changes,
               "center_airy_complex_error": airy_error, "spectral_order": order,
               "spectral_refinement_relative": float(abs(actual-prior)/abs(actual)),
               "source_port_projection_error_max": projection_error,
               "natural_complex": [float(predicted.real), float(predicted.imag)],
               "fullwave_complex": [float(actual.real), float(actual.imag)],
               "complex_relative_error": float(abs(predicted-actual)/abs(actual)),
               "full_field_relative_error": float(np.linalg.norm(scaled(predicted*output_mode-reference))/np.linalg.norm(scaled(reference))),
               "cross_mode_field_fraction": float(np.linalg.norm(scaled(cross))/np.linalg.norm(scaled(reference))),
               "power_min_W": float(np.min(beam["beam_power_W"])), "power_max_W": float(np.max(beam["beam_power_W"])),
               "max_symplectic_residual": float(np.max(beam["symplectic_residual"])),
               "runtime_s": time.perf_counter()-started}
    np.savez_compressed(OUT/"fullwave_reference.npz", reference_eh_ecef=reference, cross_eh_ecef=cross,
                        natural_eh_ecef=predicted*output_mode, output_mode_eh_ecef=output_mode)
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
