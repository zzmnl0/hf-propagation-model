"""Compare actual nested frequency and slow-time grids on common P-D axes."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ecef_dynamic_ground import OUT  # noqa: E402


def _read(name):
    with np.load(OUT/name, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def _mapping(coarse, fine):
    indices = np.array([int(np.argmin(abs(fine-x))) for x in coarse])
    if np.max(abs(fine[indices]-coarse)) > 1.e-11:
        raise ValueError("coarse and fine physical axes do not match")
    return indices


def _compare(coarse, fine):
    ii, jj = _mapping(coarse["delay_s"], fine["delay_s"]), _mapping(coarse["doppler_hz"], fine["doppler_hz"])
    result = {}
    for key in ("h_bg", "h_delta", "h_total"):
        reference = fine[key][np.ix_(ii, jj)]
        error = float(np.linalg.norm(coarse[key]-reference))
        amplitude = float(np.linalg.norm(reference))
        outside = fine[key].copy()
        outside[np.ix_(ii, jj)] = 0.
        outside_norm = float(np.linalg.norm(outside))
        full_axis_error = float(np.hypot(error, outside_norm))
        low = amplitude**2 < 1.e-8
        relative = error/amplitude if amplitude else (0. if error == 0 else None)
        result[key] = {"relative": relative, "absolute_source_normalized": error,
                       "fine_outside_coarse_axes_L2_abs": outside_norm,
                       "full_axis_L2_error_abs": full_axis_error,
                       "low_power": low, "pass": bool(error <= 5.e-6 if low else relative <= .05)}
        reportable = abs(reference)**2 >= 1.e-8
        bin_error = abs(coarse[key]-reference)
        max_reportable = (float(np.max(bin_error[reportable]/abs(reference[reportable])))
                          if np.any(reportable) else 0.)
        max_weak = float(np.max(bin_error[~reportable])) if np.any(~reportable) else 0.
        result[key+"_bins"] = {"reportable_count": int(np.sum(reportable)),
                                 "reportable_max_relative": max_reportable,
                                 "weak_max_absolute_source_normalized": max_weak,
                                 "pass": bool(max_reportable <= .05 and max_weak <= 5.e-6)}
    for key in ("P_bg", "P_delta", "P_total"):
        ref = fine[key][np.ix_(ii, jj)]
        p0, p1 = float(np.max(coarse[key])), float(np.max(ref))
        low = p1 < 1.e-8
        relative = abs(p0-p1)/p1 if p1 else (0. if p0 == 0 else None)
        abs_amp = abs(np.sqrt(p0)-np.sqrt(p1))
        result[key+"_peak"] = {"coarse": p0, "reference": p1, "relative": relative,
                                  "amplitude_absolute": float(abs_amp), "low_power": low,
                                  "pass": bool(abs_amp <= 5.e-6 if low else relative <= .05)}
        mask = ref >= 1.e-8
        max_reportable = (float(np.max(abs(coarse[key][mask]-ref[mask])/ref[mask])) if np.any(mask) else 0.)
        max_weak = float(np.max(abs(np.sqrt(coarse[key][~mask])-np.sqrt(ref[~mask])))) if np.any(~mask) else 0.
        result[key+"_bins"] = {"reportable_count": int(np.sum(mask)),
                                "reportable_max_relative": max_reportable,
                                "weak_max_amplitude_absolute": max_weak,
                                "pass": bool(max_reportable <= .05 and max_weak <= 5.e-6)}
    return result


def main():
    checks, peaks, tail, spectral_width = {}, {}, {}, {}
    for fw in ("rectangular", "hann"):
        for tw in ("rectangular", "hann"):
            label = fw+"_"+tw
            coarse = _read(f"joint_16_16_{label}.npz")
            time_fine = _read(f"joint_16_32_{label}.npz")
            fine = _read(f"joint_32_32_{label}.npz")
            checks[label] = {"time_16_to_32": _compare(coarse, time_fine),
                             "frequency_16_to_32": _compare(time_fine, fine)}
            if (OUT/f"joint_64_32_{label}.npz").exists():
                extra_fine = _read(f"joint_64_32_{label}.npz")
                checks[label]["frequency_32_to_64"] = _compare(fine, extra_fine)
            peaks[label] = {}
            for key in ("P_bg", "P_delta", "P_total"):
                idx = np.unravel_index(np.argmax(fine[key]), fine[key].shape)
                peaks[label][key] = {"power": float(fine[key][idx]),
                                      "delay_s": float(fine["delay_s"][idx[0]]),
                                      "doppler_hz": float(fine["doppler_hz"][idx[1]])}
            mask = abs(fine["doppler_hz"]) >= .3
            tail[label] = float(np.sum(fine["P_delta"][:, mask])/
                                max(np.sum(fine["P_delta"]), 1.e-300))
            spectrum = np.sum(fine["P_delta"], axis=0)
            total = float(np.sum(spectrum))
            mean = float(np.sum(fine["doppler_hz"]*spectrum)/max(total, 1.e-300))
            rms = float(np.sqrt(np.sum((fine["doppler_hz"]-mean)**2*spectrum)/max(total, 1.e-300)))
            dc = int(np.argmin(abs(fine["doppler_hz"])))
            spectral_width[label] = {"non_dc_power_fraction": float(1.-spectrum[dc]/max(total, 1.e-300)),
                                     "mean_doppler_hz": mean, "rms_width_hz": rms}
    passed = all(item["pass"] for case in checks.values() for axis in case.values() for item in axis.values())
    formal_pass = all(item["pass"] for label, case in checks.items() if label.startswith("hann_")
                      for axis in case.values() for item in axis.values())
    rectangular_pass = all(item["pass"] for label, case in checks.items() if label.startswith("rectangular_")
                           for axis in case.values() for item in axis.values())
    result = {"checks": checks, "all_pass": passed, "formal_hann_pass": formal_pass,
              "rectangular_diagnostic_pass": rectangular_pass, "reportable_peaks": peaks,
              "delta_energy_fraction_abs_doppler_ge_0p3_hz": tail,
              "delta_spectral_width": spectral_width,
              "scope": "S4t plan v1.1: frequency Hann with both time windows is the formal quantitative scope; frequency rectangular remains diagnostic. Finite 40 s nonperiodic observation, with uncorrected window gain; tail is a sampled indicator, not an alias bound.",
              "frequency_hann_mainlobe_null_to_null_s": 250.e-6,
              "delay_bin_s": 62.5e-6}
    (OUT/"sampling_convergence.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not formal_pass:
        raise ValueError("formal Hann P-D field or reportable peak exceeds the 5%/low-power criterion")
    print(f"PASS: formal Hann sampling; rectangular diagnostic pass={rectangular_pass}")


if __name__ == "__main__":
    main()
