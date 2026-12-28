"""Fixed ECEF geometry, carrier and Gaussian beam transfer for the 10 MHz experiment."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from utils import enu_basis_wgs84
from .ray_engine import RayEngine, OUTPUT as STUDY
from .beam_optics import (Gaussian, RayMap, waist, pullback_curvature, matrix_in_metres,
                          map_path_from_bundle, gaussian_overlap)
from .maxwell import tensor

F0 = 10.e6
OUTPUT = STUDY/"production"
ENVIRONMENT = STUDY/"env/grid_0125.npz"
STEP = .015625
HALF = 1200.
SCALES = np.array([4000., 1200., 200.])
BODY = np.array([2000., 0., 0.])
AMP = .05
BEAM_RADIUS = 1800.
RX_RADIUS = 5000.
PORTS = OUTPUT/"links"
RAYS = OUTPUT/"rays"


def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


def frame(s, u):
    s = unit(s)
    v = unit(np.cross(s, u))
    return np.stack((np.cross(v, s), v, s), axis=-2)


def fetch(src):
    with np.load(src, allow_pickle=False) as z:
        return dict(z.items())


def at_height(ray, h):
    x = ray["path_km"]
    d = ray["geodetic_deg_km"][:, 2]
    i = np.flatnonzero((d[:-1] < h) & (d[1:] >= h))[0]
    g = CubicSpline(x, d)
    return observe(ray, brentq(lambda r: g(r)-h, x[i], x[i+1]))


def observe(ray, path):
    return tuple(CubicSpline(ray["path_km"], ray[k], axis=0)(path) for k in (
        "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_velocity_ecef_km_s"))


def ordinary_polarization(f, k_dir, ne, b, nu):
    """Local O eigenfield as the continuous high-index transverse root (below X=1)."""
    k = unit(k_dir)
    t = frame(k, b)
    bl = mv3(t, b)
    ref = tensor(f, np.maximum(ne, 1.e5), bl, nu)
    d = -ref[..., 2, :2]/ref[..., 2, 2, None]
    eff = ref[..., :2, :2]+ref[..., :2, 2, None]*d[..., None, :]
    root, vec = np.linalg.eig(eff)
    idx = np.argmax(root.real, axis=-1)
    pol = np.take_along_axis(vec, idx[..., None, None], axis=-1)[..., 0]
    es = (d*pol).sum(axis=-1)
    E = np.einsum("...ji,...j->...i", t, np.concatenate((pol, es[..., None]), axis=-1))
    H = np.cross(k, E)*np.sqrt(np.take_along_axis(root, idx[..., None], axis=-1))
    return unit(np.concatenate((E, H), axis=-1))


def mv3(mat, x):
    return np.einsum("...ij,...j->...i", mat, x)


def pol_line(engine, ray, f):
    # Below the ionized region the mode is degenerate. Propagate its limiting
    # polarization through the vacuum instead of allowing an artificial rotation.
    keep = np.r_[0, np.flatnonzero(np.diff(np.floor(ray["path_km"]/.25)) > 0)+1, len(ray["path_km"])-1]
    r = ray["trajectory_ecef_km"][keep]
    ne, nu, b = engine.sample(r)
    active = np.flatnonzero(ne > 1.e5)
    if not active.size:
        raise ValueError("Ray never enters plasma")
    i, j = active[0], active[-1]+1
    return ordinary_polarization(f, ray["wavevector_ecef_rad_km"][keep[i:j]], ne[i:j], b[i:j], nu[i:j])


def propagation_gauge(pol, source, receiver):
    """Parallel-transport the modal phase; project on the fixed end templates."""
    phase = np.angle((pol[1:].conj()*pol[:-1]).sum(axis=1)).sum()
    return np.vdot(pol[0], source)*np.vdot(receiver, pol[-1])*np.exp(1j*phase)


def geometry():
    cfg = json.loads((RAYS/"case.json").read_text())
    if not (cfg["elevation_deg"] == 25. and cfg["azimuth_deg"] == 0. and cfg["real_collision"]):
        raise ValueError("The selected 10 MHz reference geometry has changed")
    clear, foam = engines()
    a, b = [fetch(RAYS/(name+".npz")) for name in ("case1", "bubble_only")]
    center, k, group = at_height(b, 230.)
    ne, nu, B = foam.sample(center)
    R = frame(group, B)
    src = a["trajectory_ecef_km"][0]
    txbasis = frame(a["wavevector_ecef_rad_km"][0], np.array([0., 1., 0.]))
    target = np.array(cfg["rx_ecef_km"])
    enu = enu_basis_wgs84(*cfg["rx_geodetic_deg_km"][:2])
    rxbasis = frame(-enu[:, 2], enu[:, 0])
    rp = rxbasis[:2]@a["wavevector_ecef_rad_km"][-1]/1000.
    pol = pol_line(clear, a, F0)
    return dict(origin_km=center, basis=R, ref_ne=ne, ref_nu=nu, ref_b_T=R@B,
                k_center_rad_m=R@k/1000., tx=src, tx_basis=txbasis, rx=target,
                rx_basis=rxbasis, rx_tangent=rp, tx_pol=pol[0], rx_pol=pol[-1],
                body_uvs_m=BODY, scales_m=SCALES, amplitude=AMP,
                bubble_center_km=np.array(cfg["bubble"]["center_ecef_km"]))


def folder(df):
    return PORTS/("center" if df == 0 else "hz%+d" % df)


def engines():
    cfg = json.loads((RAYS/"case.json").read_text())
    return RayEngine(ENVIRONMENT), RayEngine(ENVIRONMENT, bubble=cfg["bubble"])


def path_cover(engine, f, start, end, bi, bo, origin, wave, *, step=STEP, scale=1.):
    tic = time.monotonic()
    ray, M = engine.bundle(f*1.e-6, origin, wave, bi, bo, (end, bo[2], 1),
                           dq_km=.030*scale, dp_rad_km=.02*scale, max_step_km=step,
                           real_collision=True, retain_neighbors=True, integrator="native")
    r, k = ray['trajectory_ecef_km'], ray['wavevector_ecef_rad_km']
    p = pol_line(engine, ray, f)
    phase = propagation_gauge(p, p[0], p[-1])
    loss = np.array([neighbor['absorption_dB'][-1] for neighbor in ray['beam_neighbors']])
    rays = (loss[1::2]-loss[::2])/(2.*np.array([30, 30, 2.e-5, 2.e-5])*scale)
    history = map_path_from_bundle(ray, M, bi, step_km=.25)
    mapping = RayMap(matrix_in_metres(M), bi[:2]@(r[0]-start)*1000., bi[:2]@k[0]/1000.,
                     bo[:2]@(r[-1]-end)*1000., bo[:2]@k[-1]/1000.,
                     ray['action_rad'][-1], ray['absorption_dB'][-1], lift=history)
    print(f"map {f:g} Hz {ray['path_km'][-1]:.3f} km, symplectic defect {mapping.symplectic_defect:.3g},"
          f" loss {mapping.absorption_dB:.4f} dB, {time.monotonic()-tic:.2f}s", flush=True)
    return dict(matrix=mapping.matrix, q_in_m=mapping.q_in_m, p_in_rad_m=mapping.p_in_rad_m,
                q_out_m=mapping.q_out_m, p_out_rad_m=mapping.p_out_rad_m,
                start=r[0], end=r[-1], k_start=k[0], k_end=k[-1],
                g_start=ray["group_velocity_ecef_km_s"][0], g_end=ray["group_velocity_ecef_km_s"][-1],
                action_rad=mapping.action_rad, absorption_dB=mapping.absorption_dB,
                lift=mapping.lift.determinant_phase_rad, pol0=p[0], pol1=p[-1], berry=phase,
                time_s=ray["group_time_s"][-1], loss_gradient=rays, defect=mapping.symplectic_defect,
                distance_km=ray["path_km"][-1], freq_hz=f, step_km=step, scale=scale)


def optical_map(data, ei=None, eo=None):
    d = data
    g = complex(d['berry'])
    if ei is not None:
        g *= np.vdot(d['pol0'], unit(ei))
    if eo is not None:
        g *= np.vdot(unit(eo), d['pol1'])
    return RayMap(d['matrix'], d['q_in_m'], d['p_in_rad_m'], d['q_out_m'], d['p_out_rad_m'],
                  float(d['action_rad']), float(d['absorption_dB']), float(d['lift']), g)


def transfer_parts(df, dest, *, scale=1., step=STEP, only=None, clear_window=False):
    f = F0+df
    clear, bubble = engines()
    meta = fetch(PORTS/"geometry.npz")
    tx, rx = meta['tx'], meta['rx']
    ti, to = meta['tx_basis'], meta['rx_basis']
    Q = meta['basis']
    o = meta['origin_km']
    left, right = (o+sign*HALF*.001*Q[2] for sign in (-1, 1))
    dest.mkdir(exist_ok=True, parents=True)

    def get(tag, *args):
        name = dest/(tag+".npz")
        if name.exists():
            a = fetch(name)
            if a['step_km'] != step or a['scale'] != scale or a['freq_hz'] != f:
                raise ValueError("Different integration settings in output directory")
            return a
        if only and tag not in only:
            return None
        print(f"{tag} at df={df:+} Hz", flush=True)
        a = path_cover(*args, step=step, scale=scale)
        np.savez(name, **a)
        return a

    if clear_window:
        enter = get('entry', clear, f, tx, left, ti, Q, tx, ti[2])
        body = get('empty', clear, f, left, right, Q, Q, enter['end'], enter['k_end'])
        get('post', clear, f, right, rx, Q, to, body['end'], body['k_end'])
        return
    if df == 0:
        get('design', clear, f, tx, meta["bubble_center_km"], ti, Q, tx, ti[2])
    enter = get('entry', bubble, f, tx, left, ti, Q, tx, ti[2])
    if enter is not None:
        body = get('empty', bubble, f, left, right, Q, Q, enter['end'], enter['k_end'])
        if body is not None:
            get('post', bubble, f, right, rx, Q, to, body['end'], body['k_end'])
    get('direct', clear, f, tx, rx, ti, to, tx, ti[2])
    if df == 0 or (only and 'fullB' in only):
        get('fullB', bubble, f, tx, rx, ti, to, tx, ti[2])


def source_rx(f, meta):
    design = fetch(folder(0)/"design.npz")
    z = pullback_curvature(design["matrix"], waist(BEAM_RADIUS).curvature_rad_m2)
    z = z.real*f/F0 + 1j*z.imag
    tx = Gaussian(np.zeros(2), np.zeros(2), z, np.linalg.det(z.imag)**.25/np.sqrt(np.pi))
    rx = waist(RX_RADIUS, tangent_rad_m=meta['rx_tangent']*f/F0)
    assert abs(tx.power_W - 1.) < 1.e-12
    return tx, rx


def direct(dest, name='direct'):
    data = fetch(dest/(name+'.npz'))
    meta = fetch(PORTS/'geometry.npz')
    tx, rx = source_rx(float(data['freq_hz']), meta)
    transport = optical_map(data, meta['tx_pol'], meta['rx_pol'])
    incoming = transport.forward(tx)
    return gaussian_overlap(rx, incoming), incoming


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--df', type=int, default=0)
    parser.add_argument('--half', action='store_true')
    parser.add_argument('--clear', action='store_true')
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--reset-geometry', action='store_true')
    args = parser.parse_args()
    PORTS.mkdir(exist_ok=True)
    if args.reset_geometry or not (PORTS/'geometry.npz').exists():
        np.savez(PORTS/'geometry.npz', **geometry())
    root = folder(args.df)
    if args.clear:
        root = root/'clear'
    if args.half:
        root = root/'half'
    transfer_parts(args.df, root, scale=.5 if args.half else 1., only=args.only, clear_window=args.clear)
