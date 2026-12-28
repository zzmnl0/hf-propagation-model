"""Follow differential O-mode exit data, local radiation peaks, and the fixed receiver."""
from __future__ import annotations

import argparse
import json
import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.optimize import brentq, least_squares

from utils import enu_basis_wgs84
from .link import OUTPUT, ENVIRONMENT, RAYS, HALF, STEP, fetch, unit, folder
from .ray_engine import PLANET, RayEngine, summary
from .window import WAVE, json_scalar

OUT = OUTPUT/'paths'


def separation(a, b):
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))))


def ground_delta(origin, new):
    az, _, d = PLANET.inv(origin[1], origin[0], new[1], new[0])
    return dict(east_m=float(d*np.sin(np.deg2rad(az))), north_m=float(d*np.cos(np.deg2rad(az))),
                separation_m=float(d), bearing_deg=float(az % 360.))


def arrival(direction, rx_enu):
    local = -unit(direction) @ rx_enu
    return dict(az_deg=float(np.degrees(np.arctan2(*local[:2])) % 360.),
                el_deg=float(np.degrees(np.arcsin(local[2]))))


def phase_local(u, v, a, point, order=5):
    """Complex-field derivative, with no phase wrapping or moving origin."""
    iu, iv = abs(u) <= 1500., abs(v) <= 1500.
    wave = a[np.ix_(iu, iv)]
    r = RectBivariateSpline(u[iu], v[iv], wave.real, kx=order, ky=order)
    i = RectBivariateSpline(u[iu], v[iv], wave.imag, kx=order, ky=order)
    def val(dx=0, dy=0):
        return (r.ev(*point, dx=dx, dy=dy)+1j*i.ev(*point, dx=dx, dy=dy)).item()
    f = val()
    return complex(f), np.imag(np.array([val(dx=1), val(dy=1)])/f)


def exit_pair(fields, empty, order=5):
    q0 = empty['q_out_m']
    q1 = q0 + fields['on_line'][-1, :2]-fields['off_line'][-1, :2]
    x, y = fields['u'], fields['v']
    z0, p0 = phase_local(x, y, fields['off_field'][..., 0], q0, order)
    z1, p1 = phase_local(x, y, fields['on_field'][..., 0], q1, order)
    return q0, q1, p1-p0, z1/z0


def continue_exit(engine, fields, q, p, mode='O', step=STEP, terminal=False):
    R = fields['basis']
    r = fields['origin_km']+np.r_[q, HALF]@R/1000.
    k = engine.normal_wavevector(10., r, 1000.*p, R, mode, real_collision=True)
    return engine.trace(10., r, k, mode, max_step_km=step, real_collision=True, terminal_only=terminal,
                        integrator="native")


def ray_stats(ray, rx, enu):
    return {**summary(ray), 'at_rx_frame': arrival(ray['group_velocity_ecef_km_s'][-1], enu),
            **ground_delta(rx, ray['geodetic_deg_km'][-1])}


def project_chain(base, waves, tail, empty):
    """Preserve the unperturbed ray in the exact zero-contrast limit."""
    Q = waves['basis']
    o = waves['origin_km']
    points = base["trajectory_ecef_km"]
    signed = (points-o)@Q[2]*1000.
    # Select first crossing on the ascending branch.
    end = np.argmax(base['geodetic_deg_km'][:, 2])
    sel = (np.arange(len(signed)) < end) & (abs(signed) < HALF+250.)
    ref = CubicSpline(signed[sel], points[sel])(waves['s'])
    local = ref+(waves['on_line']-waves['off_line'])@Q*.001
    gap_m = 1000.*np.linalg.norm(local[-1]-tail["trajectory_ecef_km"][0])
    if gap_m > .02:
        raise ValueError(f"exit intersection mismatch {gap_m} m")
    local[-1] = tail["trajectory_ecef_km"][0]
    before = points[:np.flatnonzero(signed >= -HALF)[0]]
    xyz = np.vstack((before, local, tail['trajectory_ecef_km'][1:]))
    part = np.repeat([0, 1, 2], [len(before), len(local), len(tail['path_km'])-1])
    return xyz, part, gap_m


def store_ray(dest, engine, path, part):
    llh = engine.geodetic(path)
    ground = PLANET.inv(np.zeros(len(llh)), np.zeros(len(llh)), llh[:, 1], llh[:, 0])[2]*.001
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    np.savez_compressed(dest, trajectory_ecef_km=path, geodetic_deg_km=llh, path_km=distance,
                        ground_km=ground, segment=part)
    return dict(height_km=float(llh[:, 2].max()), path_km=float(distance[-1]), surface_km=float(ground[-1]))


def matched_ray(engine, waves, q, p_ref, rx, post):
    """Angular-spectrum component from the fixed illuminated point to RX.

    It leaves the wave window; no launch parameter at TX is changed.
    """
    target, axes = waves['rx'], waves['rx_basis']
    n = post['matrix'][:2, 2:]
    p = p_ref + np.linalg.solve(n, -post['q_out_m']-post['matrix'][:2, :2]@(q-post['q_in_m']))
    for _ in range(7):
        ray = continue_exit(engine, waves, q, p)
        if ray['termination'] != 'ground':
            raise ValueError(ray['termination'])
        delta = (ray['trajectory_ecef_km'][-1]-target)@axes[:2].T*1000.
        if np.linalg.norm(delta) < .008:
            return p, ray
        p -= np.linalg.solve(n, delta)
    raise ValueError(f'No connected receiver ray {delta}')


def cone_weight(w, p):
    """Directional spectrum at the matched ray. Center-plane scalar O flux amplitudes."""
    k = p-w["carrier"][:2]
    ph = np.exp(-1j*(w['u'][:, None]*k[0]+w['v'][None, :]*k[1]))
    out = {}
    for label, field in (('total', w['on_field']), ('scattered', w['on_field']-w['off_field'])):
        A = field[..., 0]
        a = abs(np.sum(ph*A))
        out[label+'_relative_to_upper_dB'] = float(20.*np.log10(a/np.sum(abs(A))))
    return out


def run(resolution, *, extra=False, accuracy=False):
    d = OUT/resolution
    d.mkdir(parents=True, exist_ok=True)
    center = folder(0)
    base = fetch(RAYS/'bubble_only.npz')
    m = json.loads((RAYS/'case.json').read_text())
    RX = np.array(m['rx_geodetic_deg_km'])
    enu = enu_basis_wgs84(*RX[:2])
    engine = RayEngine(ENVIRONMENT, bubble=m["bubble"])
    w = fetch(WAVE/resolution/'fields.npz')
    empty, post = fetch(center/'empty.npz'), fetch(center/'post.npz')
    q0, q1, dp, z10 = exit_pair(w, empty)
    p0 = empty['p_out_rad_m']
    p1 = p0+dp
    case2 = continue_exit(engine, w, q1, p1)
    if case2['termination'] != 'ground':
        raise RuntimeError(case2['termination'])
    off = continue_exit(engine, w, q0, p0)
    info = dict(rx_llh=RX, entry_uv_m=empty['q_in_m'], q0_m=q0, q1_m=q1, dq_m=q1-q0, p0_rad_m=p0, p1_rad_m=p1,
                delta_phase_k_rad_m=dp, exit_ratio=z10, n_s=len(w["s"]),
                energy_angle_deg=separation(off['group_velocity_ecef_km_s'][0], case2['group_velocity_ecef_km_s'][0]),
                wave_normal_angle_deg=separation(off['wavevector_ecef_rad_km'][0], case2['wavevector_ecef_rad_km'][0]),
                B_repeat=ray_stats(off, RX, enu), case2_tail=ray_stats(case2, RX, enu),
                local_shift=ground_delta(base['geodetic_deg_km'][-1], case2['geodetic_deg_km'][-1]),
                zero_contrast_m=1000.*np.linalg.norm(base['trajectory_ecef_km'][-1]-off['trajectory_ecef_km'][-1]))
    xyz, part, gap = project_chain(base, w, case2, empty)
    info['full_case2'] = store_ray(d/'case2.npz', engine, xyz, part)
    info['exit_join_gap_m'] = gap
    np.savez_compressed(d/'outgoing.npz', **{k:v for k,v in case2.items() if v is not None})
    (d/'actual.json').write_text(json.dumps(info, default=json_scalar, indent=2))
    print(resolution, 'representative', info['local_shift'], 'offset', info['case2_tail']['separation_m'], flush=True)

    if accuracy:
        refined = continue_exit(engine, w, q1, p1, step=STEP/2)
        p_only = continue_exit(engine, w, q0, p1)
        q_only = continue_exit(engine, w, q1, p0)
        info['numerics'] = dict(halfstep_m=1000.*np.linalg.norm(
            refined["trajectory_ecef_km"][-1]-case2["trajectory_ecef_km"][-1]),
            dp_cubic_rad_m=exit_pair(w, empty, order=3)[2])
        info['angle_alone'] = ground_delta(off['geodetic_deg_km'][-1], p_only['geodetic_deg_km'][-1])
        info['position_alone'] = ground_delta(off['geodetic_deg_km'][-1], q_only['geodetic_deg_km'][-1])
    if extra:
        pr, arm = matched_ray(engine, w, q1, p0, RX, post)
        info['connected'] = dict(**ray_stats(arm, RX, enu), exit_tangent_rad_m=pr, **cone_weight(w, pr),
                                 energy_separation_from_center_deg=separation(
                                    arm['group_velocity_ecef_km_s'][0], case2['group_velocity_ecef_km_s'][0]))
        store_ray(d/'connected.npz', engine, arm['trajectory_ecef_km'], np.full(len(arm['path_km']), 2))
        peak = json.loads((OUTPUT/'angular'/f'{resolution}_peaks.json').read_text())
        for mode in ['O', 'X']:
            # Continue at the center of the equivalent source through the *background*
            # magnetic medium. This diagnostic does not add a second copy of the field.
            ray = engine.trace(10., w["origin_km"], np.array(peak[mode]['wave_normal_ecef']),
                               mode=mode, max_step_km=STEP, real_collision=True, integrator="native")
            info['peak_'+mode] = ray_stats(ray, RX, enu)
            store_ray(d/f'peak_{mode}.npz', engine, ray['trajectory_ecef_km'], np.full(len(ray['path_km']), 2))
        print('matched', info["connected"]["separation_m"],'m; local O peak', info["peak_O"]["separation_m"],'m', flush=True)

    (d/'actual.json').write_text(json.dumps(info, default=json_scalar, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('size')
    p.add_argument('--extra', action='store_true')
    p.add_argument('--accuracy', action='store_true')
    args = p.parse_args()
    run(args.size, extra=args.extra, accuracy=args.accuracy)
