"""Verify the isolated Gaussian background and its branch correction."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ground_gaussian_full_b import OUT


def main():
    summary = json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    with np.load(OUT/"gaussian_background_fields.npz") as f:
        data = {name: f[name].copy() for name in f.files}
    checks = {}

    def check(name, value, tolerance):
        value = float(value)
        passed = bool(np.isfinite(value) and value <= tolerance)
        checks[name] = {"value": value, "tolerance": float(tolerance), "pass": passed}
        print(f"{name}: {value:.6g} <= {tolerance:.6g} {'PASS' if passed else 'FAIL'}")

    measured = summary["checks"]
    check("corrected_domain_60_90", measured["domain_refinement_relative"], .05)
    check("nonperiodic_interface_GH_64_80", measured["direct_hermite_64_to_80_absolute"], 1.e-6)
    check("source_spectrum_tail", measured["source_spectrum_omitted_power_fraction"], 1.e-7)
    check("source_flux", abs(measured["source_flux_W"]-1.), 1.e-7)
    check("periodic_spectral_flux", abs(measured["reflected_flux_W"]-1.), 1.e-7)
    check("spectral_unitarity", measured["max_spectral_unitarity_residual"], 1.e-9)

    source = data["source_coefficients"]
    receiver = data["receiver_coefficients"]
    layer = data["output_coefficients"] - data["direct_coefficients"]
    direct = complex(data["H_direct_nonperiodic"])
    h = complex(data["H_bg"])
    reconstructed = np.vdot(receiver, layer) + direct
    check("branch_sum", abs(reconstructed-h), 1.e-12)
    check("source_coeff_power", abs(np.vdot(source, source).real-1.), 1.e-7)
    phase = np.exp(1j*.73)
    phase_h = np.vdot(receiver, phase*layer) + phase*direct
    scaled_h = np.vdot(receiver, np.sqrt(1000.)*layer) + np.sqrt(1000.)*direct
    check("source_phase", abs(phase_h-phase*h), 1.e-12)
    check("source_power_1000", abs(abs(scaled_h)**2-1000.*abs(h)**2), 1.e-9)

    area = float(data["area_m2"])
    e_rx, h_rx = data["receiver_electric_V_m"], data["receiver_magnetic_A_m"]
    e_layer = data["ionospheric_reflection_electric_V_m"]
    h_layer = data["ionospheric_reflection_magnetic_A_m"]
    overlap = -.25*area*np.mean((np.cross(np.conj(e_rx), h_layer)
                                 + np.cross(e_layer, np.conj(h_rx)))[..., 0]) + direct
    check("physical_EH_branch_overlap", abs(overlap-h)/max(abs(h), 1.e-30), 1.e-10)
    check("power_matches_complex_response", abs(summary["P_rx_background_W"]-abs(h)**2), 1.e-12)
    reconstructed_origin = (data["tx_origin_ecef_km"] + data["basis_suv_ecef"][:, 1:] @
                            data["receiver_offset_uv_m"] / 1000.)
    check("TX_RX_origin_mapping_km", np.linalg.norm(reconstructed_origin - data["rx_origin_ecef_km"]),
          1.e-10)
    # Preserve the failed uncorrected result as a diagnostic; it is not
    # presented as an accepted background.
    check("raw_periodic_failure_recorded", 0. if measured["raw_periodic_domain_relative"] > .05
          and (OUT/"raw_periodic_failure.json").exists() else 1., 0.)
    (OUT/"verification.json").write_text(json.dumps({"checks": checks}, indent=2), encoding="utf-8")
    failures = sum(not item["pass"] for item in checks.values())
    print(f"{failures} fail(s)")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
