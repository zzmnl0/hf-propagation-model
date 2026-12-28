"""Refine the full-wave angular integral using the saved physical source."""
import json
from pathlib import Path
import sys
import time
import numpy as np
from numpy.polynomial.hermite import hermgauss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _probe_oneway_natural_fullwave_turn_s4r import (  # noqa: E402
    COEFFICIENT, FIELD_T, FREQ_HZ, NE0, OUT, PLANE_BASIS, RADIUS, SLOPE,
    PlateauProfile, PlateauProvider, make_model, scaled)
from models.ray_tracer_ah_3d_ecef import RefractiveIndexAH3DECEF  # noqa: E402
from ray_wave_oneway.config import ONEWAY_AH_FD_SETTINGS  # noqa: E402
from ray_wave_oneway.ecef_selected_mode import selected_forward_mode  # noqa: E402
from ray_wave_oneway.layered_reflection import layered_reflection_operator  # noqa: E402
from ray_wave_oneway.local_wave import MediumSnapshot  # noqa: E402
from ray_wave_oneway.ray_bundle_transport import align_phase, field_vector  # noqa: E402


def main():
    beam = np.load(OUT/"natural_beam.npz")
    raw = np.load(OUT/"ray_history.npz")
    summary = json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    start, basis = raw["start_ecef_km"], raw["input_basis_suv_ecef"]
    hessian, waist = beam["source_hessian_rad_m2"], float(summary["source_waist_m"])
    tangent = beam["p_rad_m"][0, 0]
    source_mode, output_mode = beam["fields_ecef"][0, 0], beam["fields_ecef"][0, -1]
    source_amplitude = beam["amplitude_sqrtW_m"][0]
    predicted = beam["amplitude_sqrtW_m"][-1]*np.exp(1j*beam["samples_relative_m"][0, -1, 7])
    displacement_m = beam["samples_relative_m"][0, -1, :3]
    base = make_model(SLOPE, np.array([0., -FIELD_T, 0.]))
    model = RefractiveIndexAH3DECEF(PlateauProvider(SLOPE), earth_radius_km=RADIUS,
                                    freq_MHz=FREQ_HZ/1.e6, wave_mode="O",
                                    geomagnetic_provider=base.geomagnetic_provider,
                                    plasma_coefficient=COEFFICIENT,
                                    integration_profile="L2", **ONEWAY_AH_FD_SETTINGS)
    snapshot, profile = MediumSnapshot.from_ah_model(model, start, 0.), PlateauProfile()
    orders = [int(arg) for arg in sys.argv[1:]] if len(sys.argv) > 1 else [15, 21]
    report = []
    start_time = time.perf_counter()
    for order in orders:
        nodes, weights = hermgauss(order)
        source_factor = 1.-.5j*np.diag(hessian)*waist**2
        reciprocal, real_part = 1./source_factor, (1./source_factor).real
        result, cross = np.zeros(6, complex), np.zeros(6, complex)
        projection_error = 0.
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
                projection_error = max(projection_error, float(np.linalg.norm(scaled(field_in-alpha*fz))/np.linalg.norm(scaled(field_in))))
                weight = (weights[i]*weights[j]/np.pi * np.prod(1./np.sqrt(source_factor*real_part))
                          * np.exp(-1j*np.sum(reciprocal.imag/real_part*x*x)))
                for mode_index, backward in enumerate(reflection["ports"].backward):
                    outfield = np.r_[PLANE_BASIS@backward.electric_suv, PLANE_BASIS@backward.magnetic_suv]
                    k_global = PLANE_BASIS@backward.k_suv_rad_m
                    value = weight*alpha*reflection["R"][mode_index, 0]*np.exp(1j*k_global@displacement_m)*outfield
                    result += value
                    if mode_index == 1:
                        cross += value
            print(f"spectrum {order}: row {i+1}/{order}", flush=True)
        reference, cross = source_amplitude*result, source_amplitude*cross
        actual = np.vdot(scaled(output_mode), scaled(reference))/np.vdot(scaled(output_mode), scaled(output_mode))
        item = {"order": order, "reference_complex": [float(actual.real), float(actual.imag)],
                "natural_complex": [float(predicted.real), float(predicted.imag)],
                "complex_relative_error": float(abs(predicted-actual)/abs(actual)),
                "field_relative_error": float(np.linalg.norm(scaled(predicted*output_mode-reference))/np.linalg.norm(scaled(reference))),
                "cross_mode_field_fraction": float(np.linalg.norm(scaled(cross))/np.linalg.norm(scaled(reference))),
                "source_port_projection_error_max": projection_error,
                "cumulative_s": time.perf_counter()-start_time}
        if report:
            previous = complex(*report[-1]["reference_complex"])
            item["spectral_refinement_relative"] = float(abs(actual-previous)/abs(actual))
        report.append(item)
        np.savez_compressed(OUT/f"fullwave_spectrum_order_{order}.npz", reference_eh_ecef=reference,
                            cross_eh_ecef=cross, natural_eh_ecef=predicted*output_mode)
        (OUT/"refined_spectrum.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(item, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
