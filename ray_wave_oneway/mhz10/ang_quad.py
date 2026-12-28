"""Check angular quadrature convergence for one fixed continuum source."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import c
from .angular import integration_grid, load_source, unit, wave_power
from .maxwell import tensor


def integrations(path, levels):
    src, meta = load_source(path)
    f = float(meta["freq_hz"])
    k0 = 2*np.pi*f/c
    eps = tensor(f,meta["ne_m3"],meta["b_local_T"],0.)
    normal = unit(src.carrier)
    report = {}
    for level in levels:
        directions, weights = integration_grid(normal,level)
        powers = wave_power(k0,eps,src,directions)
        band = powers["resolved_band"]
        values = powers["power_k_W_sr"]*weights[...,None]
        report[str(level)] = dict(
                polar_nodes=int(directions.shape[0]), azimuth_nodes=int(directions.shape[1]),
                resolved_W=np.sum(np.where(band,values,0.),axis=(0,1)).tolist(),
                model_W=np.sum(values,axis=(0,1)).tolist())
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--levels",nargs="+",type=int,default=[1,2,3])
    args=parser.parse_args()
    report=integrations(args.source,args.levels)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
