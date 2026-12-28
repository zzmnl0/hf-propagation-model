"""Frozen planar Chapman profile and nonlinear O/X reflection checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.constants import c
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.geomagnetic_field_3d import ConstantGeomagneticField3D, GYRO_MHZ_PER_T
from models.ne_provider_geocentric import ChapmanGeocentricNeProvider3D, GeocentricNeProvider3D
from models.ray_tracer_ah_3d_ecef import RefractiveIndexAH3DECEF
from models.vector_pe_3d import ETA0_OHM, berreman_matrix_uniform, cold_plasma_dielectric_tensor
from ray_wave_oneway.background_profile import PlaneNeProfile
from ray_wave_oneway.config import ONEWAY_AH_FD_SETTINGS
from ray_wave_oneway.layered_reflection import layered_reflection_operator
from ray_wave_oneway.local_wave import MediumSnapshot


OUT = (Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4" /
       "nonlinear_background" / "profile_reference_metrics.json")
RADIUS = 6371.
FREQUENCY = 10e6
COEFFICIENT = 80.61638587963631
FIELD = 45e-6
TIME_S = 37.
HEIGHT = 250 + 2 * c / FREQUENCY / 1000
ORIGIN = np.array([RADIUS + HEIGHT, 0., 0.])


class LinearProvider(GeocentricNeProvider3D):
    earth_radius_km = RADIUS

    def __init__(self, ne0, gradient):
        self.ne0 = ne0
        self.gradient = gradient

    def get_Ne_geocentric(self, lat_deg, lon_deg, height_km, t=0.0):
        del lat_deg, lon_deg, t
        return self.ne0 + self.gradient * (height_km - HEIGHT)

    def get_metadata(self):
        return {**super().get_metadata(), "earth_radius_km": self.earth_radius_km}


def plane(provider, max_offset):
    return PlaneNeProfile(provider, reference_ecef_km=ORIGIN, normal_ecef=[1., 0., 0.],
                          source_lat_deg=0., source_lon_deg=0., reference_height_km=HEIGHT,
                          min_offset_km=-2., max_offset_km=max_offset, frozen_time_s=TIME_S)


def main():
    metrics = {}

    def check(name, error, tolerance):
        error = float(error)
        metrics[name] = {"error": error, "tolerance": float(tolerance),
                         "pass": bool(np.isfinite(error) and error <= tolerance)}

    source = ChapmanGeocentricNeProvider3D(RADIUS, foF2_MHz=9.5, hmF2_km=300., ymF2_km=30.)
    profile = plane(source, 300. - HEIGHT)
    field_vector = np.array([0., 0., FIELD])
    model = RefractiveIndexAH3DECEF(
        profile, earth_radius_km=RADIUS, freq_MHz=FREQUENCY / 1e6, wave_mode="O",
        geomagnetic_provider=ConstantGeomagneticField3D(field_vector),
        plasma_coefficient=COEFFICIENT, integration_profile="L2", **ONEWAY_AH_FD_SETTINGS,
    )
    for offset in (-1., 0., 15., 26.):
        position = ORIGIN + np.array([offset, 100., -70.])
        density = profile.ne_at_offset(offset)
        source_density = source.get_Ne_geocentric(0., 0., HEIGHT + offset, t=TIME_S)
        ah_density = model.provider.get_Ne_ecef(position, RADIUS, t=TIME_S)
        snapshot = MediumSnapshot.from_ah_model(model, position, TIME_S)
        check(f"profile_provider_{offset:g}", abs(density - source_density) / density, 1e-12)
        check(f"profile_ah_snapshot_{offset:g}", abs(snapshot.Ne_m3 - density) / density, 1e-12)
        tensor = cold_plasma_dielectric_tensor(2 * np.pi * FREQUENCY, density, field_vector,
                                              plasma_coefficient=COEFFICIENT)
        check(f"profile_tensor_{offset:g}", np.linalg.norm(snapshot.epsilon() - tensor), 1e-12)
    metadata = profile.get_metadata()
    assert metadata["source_provider"]["name"] == source.name
    assert metadata["frozen_time_s"] == TIME_S
    assert metadata["reference_height_km"] == HEIGHT
    assert metadata["reference_ecef_km"] == ORIGIN.tolist()
    assert metadata["min_offset_km"] == -2.
    assert metadata["max_offset_km"] == 300. - HEIGHT
    metrics["profile_metadata"] = {"pass": True}
    try:
        profile.ne_at_offset(0., t=0.)
    except ValueError as exc:
        assert "frozen profile time" in str(exc)
    else:
        raise AssertionError("a different snapshot time was accepted")
    metrics["frozen_time_rejection"] = {"pass": True}
    assert profile.domain_margin_ecef(ORIGIN + [-2.1, 0., 0.], RADIUS) < 0
    try:
        profile.ne_at_offset(profile.max_offset_km + .1)
    except ValueError:
        pass
    else:
        raise AssertionError("offset outside profile domain was accepted")
    metrics["profile_domain_rejection"] = {"pass": True}

    k0 = 2 * np.pi * FREQUENCY / c
    ku = k0 * np.sqrt(.4)
    kv = 2 * np.pi / 600
    args = (FREQUENCY, ku, kv, None, None, FIELD, COEFFICIENT)
    local = layered_reflection_operator(*args, ne_profile=profile)
    fine = layered_reflection_operator(*args, ne_profile=profile, step_m=2.5)
    short = layered_reflection_operator(*args, ne_profile=profile, evanescent_buffer_km=.5)
    full = layered_reflection_operator(*args, ne_profile=profile, start_height_km=0.)
    full_fine = layered_reflection_operator(*args, ne_profile=profile, start_height_km=0., step_m=2.5)
    check("nonlinear_local_step", np.linalg.norm(local["R"] - fine["R"]), 1e-5)
    check("nonlinear_local_buffer", np.linalg.norm(local["R"] - short["R"]), 1e-5)
    check("nonlinear_local_unitarity", local["unitarity_residual"], 1e-8)
    check("nonlinear_full_step", np.linalg.norm(full["R"] - full_fine["R"]), 1e-5)
    check("nonlinear_full_unitarity", full["unitarity_residual"], 1e-8)
    assert local["resonance_height_km"] is None

    omega = 2 * np.pi * FREQUENCY
    def determinant(height):
        epsilon = cold_plasma_dielectric_tensor(omega, profile.ne_at_offset(height), field_vector,
                                                plasma_coefficient=COEFFICIENT)
        return float(np.linalg.det(berreman_matrix_uniform(epsilon, omega, ku, kv)).real / k0**4)
    for index, turn in enumerate(local["turn_heights_km"]):
        independent_turn = brentq(determinant, turn - .1, turn + .1, xtol=1e-12)
        check(f"nonlinear_turn_{index}", abs(turn - independent_turn), 1e-9)
    expected_ne = profile.ne_at_offset(local["match_height_km"])
    for branch, port in enumerate(local["ports"].forward):
        from models.dispersion_ah import appleton_hartree_roots
        root = appleton_hartree_roots(omega, expected_ne, port.k_suv_rad_m, [0., 0., 1.],
                                     GYRO_MHZ_PER_T * FIELD, plasma_coefficient=COEFFICIENT)[port.label]
        actual_n2 = float(np.dot(port.k_suv_rad_m, port.k_suv_rad_m) / k0**2)
        check(f"match_port_density_branch_{branch}", abs(actual_n2 - root.real), 1e-10)

    valid_count = 0
    max_unitarity = 0.
    for m in range(-2, 3):
        for n in range(-2, 3):
            trial = layered_reflection_operator(
                FREQUENCY, ku + m * 2 * np.pi / 500, n * 2 * np.pi / 600,
                None, None, FIELD, COEFFICIENT, ne_profile=profile)
            assert 0 <= trial["match_height_km"] < trial["turn_heights_km"][0]
            assert trial["turn_heights_km"][1] + trial["evanescent_buffer_km"] <= profile.max_offset_km
            max_unitarity = max(max_unitarity, trial["unitarity_residual"])
            valid_count += 1
    check("all_5x5_unitarity", max_unitarity, 1e-8)
    metrics["all_5x5_turns_and_domains"] = {"pass": valid_count == 25, "channels": valid_count}

    ne0 = .2 * FREQUENCY**2 / COEFFICIENT
    gradient = .02 * FREQUENCY**2 / COEFFICIENT
    linear_profile = plane(LinearProvider(ne0, gradient), 35.)
    linear_args = (FREQUENCY, ku, kv, ne0, gradient, FIELD, COEFFICIENT)
    for label, start in (("local", None), ("full", 0.)):
        legacy = layered_reflection_operator(*linear_args, start_height_km=start)
        bridge = layered_reflection_operator(FREQUENCY, ku, kv, None, None, FIELD, COEFFICIENT,
                                             ne_profile=linear_profile, start_height_km=start)
        check(f"linear_bridge_R_{label}", np.linalg.norm(legacy["R"] - bridge["R"]), 1e-9)
        source_vector = np.array([1., .3j])
        rx_vector = np.array([.2 - .1j, .7])
        rx_difference = np.vdot(rx_vector, (legacy["R"] - bridge["R"]) @ source_vector)
        check(f"linear_bridge_RX_{label}", abs(rx_difference), 1e-9)

    resonant_source = ChapmanGeocentricNeProvider3D(
        RADIUS, foF2_MHz=11., hmF2_km=300., ymF2_km=30.)
    resonant_profile = plane(resonant_source, 300. - HEIGHT)
    resonant = layered_reflection_operator(*args, ne_profile=resonant_profile)
    assert resonant["resonance_height_km"] is not None
    expected_x = 1 - (GYRO_MHZ_PER_T * 1e6 * FIELD / FREQUENCY)**2
    actual_x = COEFFICIENT * resonant_profile.ne_at_offset(resonant["resonance_height_km"]) / FREQUENCY**2
    check("profile_resonance_position", abs(actual_x - expected_x), 1e-12)
    bad_buffer = resonant["resonance_height_km"] - resonant["turn_heights_km"][1] + .1
    try:
        layered_reflection_operator(*args, ne_profile=resonant_profile, evanescent_buffer_km=bad_buffer)
    except ValueError as exc:
        assert "resonance" in str(exc)
    else:
        raise AssertionError("buffer crossed the plasma resonance")
    metrics["profile_resonance_rejection"] = {"pass": True}

    # Independent ODE evaluates the actual tensor and Berreman generator at every stage.
    scale = np.diag([1., 1., ETA0_OHM, ETA0_OHM])
    scale_inv = np.diag([1., 1., 1 / ETA0_OHM, 1 / ETA0_OHM])
    def actual_operator(height):
        epsilon = cold_plasma_dielectric_tensor(omega, profile.ne_at_offset(height), field_vector,
                                                plasma_coefficient=COEFFICIENT)
        return scale @ berreman_matrix_uniform(epsilon, omega, ku, kv) @ scale_inv
    top = local["turn_heights_km"][1] + local["evanescent_buffer_km"]
    eigenvalues, eigenvectors = np.linalg.eig(1j * actual_operator(top))
    decaying = np.flatnonzero(eigenvalues.real < -k0 * 1e-9)
    assert len(decaying) == 2
    subspace = np.linalg.qr(eigenvectors[:, decaying])[0]
    segment_count = int(np.ceil((top - local["match_height_km"]) * 1000 / 100.))
    boundaries = np.linspace(top, local["match_height_km"], segment_count + 1)
    def rhs(height, state):
        return (1000j * actual_operator(height) @ state.reshape(4, 2)).reshape(-1)
    for start, finish in zip(boundaries[:-1], boundaries[1:]):
        solution = solve_ivp(rhs, (start, finish), subspace.reshape(-1), method="DOP853",
                             rtol=1e-10, atol=1e-12)
        assert solution.success
        subspace = np.linalg.qr(solution.y[:, -1].reshape(4, 2))[0]
    port_matrix = scale @ np.column_stack([port.state for port in
                                           (*local["ports"].forward, *local["ports"].backward)])
    amplitudes = np.linalg.solve(port_matrix, subspace)
    ode_R = np.linalg.solve(amplitudes[:2].T, amplitudes[2:].T).T
    check("nonlinear_nonzero_kv_independent_4x4_ODE", np.linalg.norm(local["R"] - ode_R), 1e-5)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    failures = [name for name, value in metrics.items() if not value["pass"]]
    for name, value in metrics.items():
        print(f"{'PASS' if value['pass'] else 'FAIL'} {name}: {value}")
    print(f"{len(metrics) - len(failures)}/{len(metrics)} checks passed")
    if failures:
        raise AssertionError(f"failed checks: {failures}")


if __name__ == "__main__":
    main()
