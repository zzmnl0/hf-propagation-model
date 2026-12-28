"""Compare angular power across repeated source resolutions and spatial extents."""
import argparse
import json
from pathlib import Path
import numpy as np


def versus(reference, comparison):
    ar, br = (json.loads(x.with_suffix(".json").read_text()) for x in (reference, comparison))
    paths = [x.with_name(x.stem+"_peaks.json") for x in (reference, comparison)]
    if all(path.is_file() for path in paths):
        peaks = [json.loads(path.read_text())["total"] for path in paths]
        p_ref, p_compare = (x["power_W_sr"] for x in peaks)
        d0, d1 = (np.array(x["flux_direction_uvs"]) for x in peaks)
        peak_method = "subgrid"
    else:
        p_ref, p_compare = (r["peak"]["total_W_sr"] for r in (ar,br))
        d0, d1 = (np.array(r["peak"]["direction_uvs"]) for r in (ar,br))
        peak_method = "fine_grid"
    angle = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(d0, d1)), d0@d1))
    delta_w = np.asarray(br["integrated_W"]["resolved"])-ar["integrated_W"]["resolved"]
    evidence = dict(compared_to=comparison.stem, peak_location_method=peak_method,
                    peak_direction_difference_deg=float(angle),
                    peak_power_relative_difference=float(p_compare/p_ref-1),
                    resolved_power_difference_W=delta_w.tolist())
    with np.load(reference.with_suffix(".npz"), allow_pickle=False) as a, np.load(
            comparison.with_suffix(".npz"), allow_pickle=False) as b:
        largest = 0.
        for group, dirs in (("global", "global_direction_uvs"), ("quadrature", "quadrature_normal_uvs")):
            if a[dirs].shape != b[dirs].shape or not np.allclose(a[dirs],b[dirs],rtol=0.,atol=1.e-8):
                continue
            band = a[f"{group}_resolved_band"] & b[f"{group}_resolved_band"]
            # Same frozen modal phase gauge on the same angular grid. Preserve
            # phase changes when measuring represented spectral convergence.
            amp = []
            for x in (a,b):
                k = np.linalg.norm(x[f"{group}_wavevector_rad_m"],axis=-1)
                scale = k/(2*np.pi*np.sqrt(x[f"{group}_jacobian"]))
                amp.append(scale*x[f"{group}_amplitude"])
            delta = np.where(band, abs(amp[0]-amp[1]), 0.)
            largest = max(largest, np.max(np.sum(delta**2, axis=-1)))
        model_tail = max(sum(ar["max_dP_dOmega_outside_band_model_W_sr"]),
                         sum(br["max_dP_dOmega_outside_band_model_W_sr"]))
        # This is measured inter-resolution variation, not a global error bound.
        evidence["common_band_amplitude_difference_as_power_W_sr"] = float(largest)
        evidence["common_band_difference_dB_peak"] = float(10*np.log10(largest/p_ref)) if largest else None
        evidence["outside_band_model_tail_W_sr"] = float(model_tail)
        evidence["outside_band_model_tail_below_common_band_difference"] = bool(model_tail < largest)
    return evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("coarse",nargs="+",type=Path)
    p.add_argument("--output",required=True,type=Path)
    args = p.parse_args()
    rows = [versus(args.reference, b) for b in args.coarse]
    result = dict(reference=args.reference.stem, comparisons=rows)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
