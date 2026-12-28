"""Compare frozen-exterior angular power with finite-window mode projections."""
import argparse
import json
from pathlib import Path
import numpy as np
from .angular import OUTPUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=OUTPUT.parent)
    parser.add_argument("--resolution",nargs="+",default=("pilot","standard","fine"))
    args = parser.parse_args()
    root = args.root
    direct = root/"angular"
    rows = {}
    for res in args.resolution:
        angles = json.loads((direct/f"{res}.json").read_text())
        window = json.loads((root/"wave"/res/"metrics.json").read_text())
        assert angles["frequency_Hz"] == window["frequency_Hz"] == 10.e6
        assert angles["source_shape_suv"] == [window["mesh_uvs"][i] for i in (2,0,1)]
        assert np.isclose(angles["reference_incident_irradiance_W_m2"],window["S_body_W_m2"],
                          rtol=5.e-13,atol=0.)
        assert np.isclose(angles["incident_power_W"],window["incident_power_W"],
                          rtol=5.e-13,atol=0.)
        sphere = np.array(angles["integrated_W"]["forward_resolved"])
        port = np.array(window["projected_difference_W"])
        rows[res] = dict(
            mode_order=["O","X"],
            frozen_angular_forward_W=sphere.tolist(),
            window_forward_deltafield_W=port.tolist(),
            fractional_difference_angular_minus_window=((sphere-port)/port).tolist(),
            window_reverse_differential_mode_projection_W=window["back_difference_W"],
            frozen_angular_to_window_incident_fraction=(sphere/window["incident_power_W"]).tolist(),
            incident_power_W=window["incident_power_W"])
    report = dict(rows=rows,
                  note="The comparison is for power in the difference field alone."
                  " The finite-window reverse projection does not set a 4π directional error bound.")
    files = [(res,direct/f"{res}_bounds.json") for res in args.resolution]
    bounds = {res:json.loads(p.read_text())["upper_bounds"] for res,p in files if p.is_file()}
    if bounds:
        ref = json.loads((direct/f"{args.resolution[-1]}.json").read_text())["peak"]["total_W_sr"]
        enclosing = {}
        for sector in next(iter(bounds.values())):
            res = max(bounds, key=lambda name: bounds[name][sector]["max_W_sr"])
            row = dict(bounds[res][sector],determining_resolution=res)
            row["max_dB_relative_peak"] = float(10*np.log10(row["max_W_sr"]/ref))
            enclosing[sector] = row
        report["continuous_model_extrema_across_resolutions"] = enclosing
    (direct/"window_power_comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(rows[args.resolution[-1]],indent=2))


if __name__=="__main__":
    main()
