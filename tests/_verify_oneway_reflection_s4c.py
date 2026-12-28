"""Replay the saved controlled reflection case without rerunning its solver."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.constants import c

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.airy_reference import airy_reflection_coefficient


OUT = Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4" / "reflection"


def main():
    checks = 0
    measurements = {}

    def close(actual, expected, atol, rtol=0.0):
        nonlocal checks
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
        checks += 1

    def require(condition, detail):
        nonlocal checks
        if not condition:
            raise AssertionError(detail)
        checks += 1

    try:
        data = np.load(OUT / "observables.npz", allow_pickle=False)
        manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        parameters = manifest["parameters"]
        frequencies = data["frequencies_hz"]
        close(frequencies - parameters["frequency_hz"], [-10, -5, 0, 5, 10], 0)
        require(summary["physical_Ne_fixed_across_frequency"], "Ne was not frozen across frequency")
        for i in range(1, 5):
            close(data["frequency_density"][i], data["frequency_density"][0], 0)

        max_phase_error = 0.0
        max_feedback_error = 0.0
        max_power_error = 0.0
        max_air_rx_error = 0.0
        max_leakage = 0.0

        def replay(prefix, index, frequency):
            nonlocal max_phase_error, max_feedback_error, max_power_error, max_air_rx_error, max_leakage
            def get(name):
                value = data[prefix + name]
                return value if index is None else value[index]

            S, S0, R = get("S"), get("S0"), get("R")
            airy_R = get("R_airy")
            indices = get("indices")
            forward, backward, left = get("forward_ids"), get("backward_ids"), get("left_ids")
            drive, rx = get("drive"), get("rx")
            count = len(indices)
            close(drive, get("source_full")[forward], 0)
            close(rx, get("rx_full")[left], 0)
            require(np.isclose(np.max(np.abs(np.abs(R)**2 - 1)), 0, atol=1e-10), "R not unitary")
            outside = np.ones(4 * count, dtype=bool)
            outside[left] = False
            outside[2 * count + forward] = False
            leakage = float(np.linalg.norm(S[np.ix_(outside, 2 * count + backward)], ord=2)**2)
            require(leakage <= 1e-10, "TE leaked into an unrepresented channel")
            max_leakage = max(max_leakage, leakage)

            for which, matrix, r in (("actual", S, R), ("background", S0, R), ("airy", S, airy_R)):
                rr = matrix[np.ix_(2 * count + forward, 2 * count + backward)]
                lr = matrix[np.ix_(np.arange(2 * count), 2 * count + backward)]
                op = np.eye(len(r)) - r[:, None] * rr
                a = np.linalg.solve(op, r * drive)
                b = rr @ a
                out = lr @ a
                H = np.vdot(rx, out[left] * np.exp(1j * get("lower_phase")))
                psrc = float(np.vdot(drive, drive).real + 2 * np.vdot(drive, b).real)
                ptrans = float(np.vdot(out, out).real)
                residual = float(np.linalg.norm(op @ a - r * drive) / max(np.linalg.norm(r * drive), 1e-30))
                close(a, get(which + "_a"), 2e-12)
                close(b, get(which + "_b"), 2e-12)
                close(out, get(which + "_left"), 2e-12)
                close(H, get(which + "_H"), 2e-12)
                close(psrc, get(which + "_source_power"), 2e-12)
                close(ptrans, get(which + "_transmitted_power"), 2e-12)
                require(psrc > 0 and abs(psrc - ptrans) / psrc <= 1e-8, "source power budget")
                max_feedback_error = max(max_feedback_error, residual)
                max_power_error = max(max_power_error, abs(psrc - ptrans) / psrc)
                if which == "actual":
                    H_actual = H
                if which == "airy":
                    max_air_rx_error = max(max_air_rx_error, abs(H_actual - H) / np.linalg.norm(drive))

            single_left = S[np.ix_(np.arange(2 * count), 2 * count + backward)] @ (R * drive)
            single_H = np.vdot(rx, single_left[left] * np.exp(1j * get("lower_phase")))
            close(single_H, get("single_H"), 2e-12)
            ratio = get("upper_forward_e_v") / get("upper_backward_e_v")
            for ray_number in range(len(R)):
                upper_length = int(get("upper_rays_length")[ray_number])
                upper_xyz = get("upper_rays_trajectory_ecef_km")[ray_number, :upper_length]
                upper_k = get("upper_rays_wavevector_ecef_rad_km")[ray_number, :upper_length]
                upper_action = get("upper_rays_action_rad")[ray_number, upper_length - 1]
                origin = data["upper_reference_ecef_km"]
                upper_kt = upper_k[0].copy()
                upper_kt[0] = 0.0
                phase = upper_action - np.dot(upper_kt, upper_xyz[-1] - origin)
                max_phase_error = max(max_phase_error, abs(phase - get("upper_phase")[ray_number]))
                close(phase, get("upper_phase")[ray_number], 2e-10)
                require(upper_k[0, 0] > 0 and upper_k[-1, 0] < 0
                        and np.max(upper_xyz[:, 0]) > origin[0] + 1.0, "missing actual AH turn")
                close(upper_xyz[-1, 0], origin[0], 1e-6)
                close(-1j * np.exp(1j * phase) * ratio[ray_number], R[ray_number], 2e-10)
                frequency_ratio = (parameters["frequency_hz"] / frequency)**2
                airy = airy_reflection_coefficient(
                    2 * np.pi * frequency / c * 1000,
                    1 - (1 - parameters["initial_n2"]) * frequency_ratio,
                    parameters["upper_n2_slope_per_km"] * frequency_ratio,
                    np.linalg.norm(upper_kt)) * ratio[ray_number]
                close(airy, airy_R[ray_number], 2e-11)

                lower_length = int(get("lower_rays_length")[ray_number])
                lower_xyz = get("lower_rays_trajectory_ecef_km")[ray_number, :lower_length]
                lower_k = get("lower_rays_wavevector_ecef_rad_km")[ray_number, :lower_length]
                lower_action = get("lower_rays_action_rad")[ray_number, lower_length - 1]
                lower_kt = lower_k[0].copy()
                lower_kt[0] = 0.0
                lower_phase = lower_action - np.dot(lower_kt, lower_xyz[-1] - data["receiver_reference_ecef_km"])
                close(lower_phase, get("lower_phase")[ray_number], 2e-10)
                close(lower_xyz[-1, 0], data["receiver_reference_ecef_km"][0], 1e-6)
            return H_actual

        H = np.asarray([replay("frequency_", i, frequency) for i, frequency in enumerate(frequencies)])
        H7 = replay("grid7_", None, parameters["frequency_hz"])
        close(H, data["frequency_H_fixed_drive"], 2e-12)
        psrc = data["frequency_actual_source_power"]
        close(np.abs(H)**2 / psrc, data["frequency_received_per_source_power"], 2e-12)
        require(abs(H[2] - H7) / max(abs(H[2]), 1e-8) <= 1e-3, "5-to-7 received field did not converge")
        for u in (-1, 0, 1):
            i5 = int(np.flatnonzero(data["frequency_indices"][2, data["frequency_active"][2], 0] == u)[0])
            i7 = int(np.flatnonzero(data["grid7_indices"][data["grid7_active"], 0] == u)[0])
            close(data["frequency_drive"][2, i5], data["grid7_drive"][i7], 2e-12)
            close(data["frequency_rx"][2, i5], data["grid7_rx"][i7], 2e-12)

        ref = float(data["reference_delay_s"])
        for step, hi, lo in ((10.0, 4, 0), (5.0, 3, 1)):
            phase = np.angle(H[hi] * np.conj(H[lo]) * np.exp(-1j * 4 * np.pi * step * ref))
            recovered = ref + phase / (4 * np.pi * step)
            close(recovered, data[f"group_delay_{int(step)}hz_s"], 2e-14)
        require(abs(float(data["group_delay_10hz_s"]) - float(data["group_delay_5hz_s"])) <= 1e-7,
                "group delay does not converge under frequency-step refinement")
        derephased = H * np.exp(-2j * np.pi * (frequencies - frequencies[0]) * ref)
        delay_power = np.abs(np.fft.fftshift(np.fft.fft(derephased, norm="ortho")) / np.sqrt(len(H)))**2
        close(delay_power, data["frequency_delay_power_fixed_drive"], 2e-12)
        close(np.fft.fftshift(np.fft.fftfreq(len(H), 5.0)) + ref, data["frequency_delay_axis_s"], 2e-15)
        require(summary["delay_result_status"] == "UNRESOLVED_AT_20_HZ_SPAN", "missing bandwidth limitation")
        require(not summary["slow_time_or_doppler_computed"], "uncomputed Doppler was reported")
        require(max_air_rx_error <= 2e-3, "AH vs Airy received field")
        measurements = {"max_upper_phase_replay_error_rad": max_phase_error,
                        "max_feedback_relative_residual": max_feedback_error,
                        "max_power_budget_relative_residual": max_power_error,
                        "max_AH_vs_Airy_rx_error_per_source_amplitude": max_air_rx_error,
                        "max_TE_leakage_power": max_leakage,
                        "grid_5_to_7_relative_rx_error": float(abs(H[2] - H7) / abs(H[2]))}
        status, detail = "PASS", None
    except Exception as exc:
        status, detail = "FAIL", repr(exc)

    (OUT / "replay_validation.json").write_text(json.dumps({"status": status, "detail": detail,
                                                             "checks": checks, "measurements": measurements},
                                                            indent=2), encoding="utf-8")
    print(f"Reflection replay {status}: {checks} checks" + (f"; {detail}" if detail else ""))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
