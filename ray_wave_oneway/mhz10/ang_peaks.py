"""Refine O, X and incoherent modal-sum energy directions on local 2-D charts."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import c
from .angular import energy_power, geographic, load_source, tangent_frame, unit
from .maxwell import tensor


def difference_angle(a, b):
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)))


def power_slices(out):
    p = np.where(out["resolved_band"], out["power_W_sr"], 0.)
    return np.concatenate((p, p.sum(axis=-1)[..., None]), axis=-1)


def initial_angles(data):
    # The globally searched quadrature includes both poles, and returns peak
    # seeds for each. The two polarizations may peak in different directions.
    q = data["quadrature_power_W_sr"]
    band = data["quadrature_resolved_band"]
    g = data["quadrature_energy_direction_uvs"]
    nom = np.where(band, q, 0.).reshape(-1, 2)
    dirs = g.reshape(-1, 2, 3)
    indices = nom.argmax(axis=0)
    seeds = dirs[indices, np.arange(2)]
    p = data["fine_power_W_sr"].sum(axis=-1).ravel()
    final = data["fine_peak_direction_uvs"].reshape(-1,3)[p.argmax()]
    return np.vstack([seeds, final])


def chart(directions, offsets_deg):
    frame = tangent_frame(directions)[..., :2]
    uv = np.tan(np.deg2rad(offsets_deg))
    return unit(directions[:,None,:]+np.einsum("nic,mc->nmi",frame,uv))


def approximate_maximum(k0, eps, source, seed, spacing_deg):
    offsets = np.arange(-3,4,dtype=float)
    pattern = np.stack(np.meshgrid(offsets,offsets,indexing="ij"),axis=-1).reshape(-1,2)
    directions = chart(seed, spacing_deg*pattern)
    data = energy_power(k0,eps,source,directions)
    p = power_slices(data)
    # fit the logarithm only in the immediate neighborhood of the best sample.
    x, y = pattern.T
    X = np.stack((np.ones_like(x),x,y,x*x,x*y,y*y),axis=-1)
    candidate = []
    for i in range(len(seed)):
        curve = p[i,:,i]
        best = int(curve.argmax())
        if curve[best] == 0.:
            candidate.append(seed[i])
            continue
        within = abs(pattern-pattern[best]).max(axis=-1) <= 2.
        coef, *_ = np.linalg.lstsq(X[within], np.log(np.maximum(curve[within],1.e-300)),rcond=None)
        H = np.array([[2*coef[3],coef[4]],[coef[4],2*coef[5]]])
        if np.linalg.eigvalsh(H).max() < 0.:
            vertex = -np.linalg.solve(H, coef[1:3])
        else:
            vertex = pattern[best]
        if np.max(abs(vertex-pattern[best])) > 1.5:
            vertex = pattern[best]
        candidate.append(chart(seed[i:i+1], spacing_deg*vertex[None,:])[0,0])
    return np.array(candidate)


def refine(source, samples):
    source, meta = load_source(source)
    f = float(meta["freq_hz"])
    k0 = 2.*np.pi*f/c
    eps = tensor(f, meta["ne_m3"], meta["b_local_T"], 0.)
    with np.load(samples,allow_pickle=False) as samples:
        grid = initial_angles(samples)
    trial = approximate_maximum(k0,eps,source,grid,.015)
    finer = approximate_maximum(k0,eps,source,trial,.003)
    final = approximate_maximum(k0,eps,source,finer,.0006)
    values = energy_power(k0,eps,source,final)
    basis, origin = meta["basis"],meta["origin_km"]
    out = dict(angular_step_last_deg=.0006)
    for i, name in enumerate(("O","X","total")):
        weights = np.where(values["resolved_band"][i],values["power_W_sr"][i],0.)
        dominant = i if i < 2 else int(np.argmax(weights))
        power = float(weights[i] if i<2 else weights.sum())
        az, el = geographic(final[i],basis,origin)
        k = values["wavevector_rad_m"][i,dominant]
        out[name] = dict(power_W_sr=power, dominant_mode=("O","X")[dominant],
                         flux_direction_uvs=final[i].tolist(), flux_direction_ecef=(final[i]@basis).tolist(),
                         wavevector_uvs_rad_m=k.tolist(), wavevector_ecef_rad_m=(k@basis).tolist(),
                         wave_normal_uvs=unit(k).tolist(), wave_normal_ecef=(unit(k)@basis).tolist(),
                         azimuth_enu_deg=az,elevation_enu_deg=el,
                         angular_change_last_refinement_deg=difference_angle(finer[i],final[i]),
                         angular_change_previous_refinement_deg=difference_angle(trial[i],finer[i]),
                         angle_from_s_deg=difference_angle(np.array([0.,0.,1.]),final[i]),
                         local_power_modes_W_sr=weights.tolist())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("samples",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    out=refine(args.source,args.samples)
    args.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
