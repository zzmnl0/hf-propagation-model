"""Compute the matched O-source field through a finite magnetized inhomogeneity."""
import argparse
import json
import time
import gc
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline, RectBivariateSpline
from scipy.integrate import solve_ivp
from scipy.constants import c

from .link import (F0, SCALES, BODY, HALF, AMP, PORTS, OUTPUT, unit, fetch, folder,
                   engines, optical_map, source_rx)
from .maxwell import WaveBox, tensor, transform, spatial, ETA, flux, mv
from .beam_optics import ReceiverKernel, gaussian_overlap
from .beam_attenuation import attenuate_gaussian

WAVE = OUTPUT/'wave'
# u half-width relative to body; v half-width; du; dv; longitudinal step.
SIZES = {'pilot': (14000, 8000, 200, 200, 20), 'standard': (14000, 8000, 125, 125, 15),
         'fine': (16000, 9000, 100, 100, 10), 'wide': (16000, 9000, 125, 125, 15)}
FACES = ((-10000, 14000), (-3750, 3750), (-900, 900))


def taper(x, a, b):
    t = np.clip((np.abs(x)-a)/(b-a), 0., 1.)
    return 1.-t**3*(10.-15.*t+6.*t*t)


def initial_map(meta, f, root):
    d = fetch(root/'entry.npz')
    return optical_map(d, meta['tx_pol']), d


def illumination(meta, f, root):
    tx, receiver = source_rx(f, meta)
    m, d = initial_map(meta, f, root)
    return m.forward(attenuate_gaussian(tx, d["loss_gradient"], m.q_in_m, m.p_in_rad_m)), receiver


def field_earth(p, basis):
    return np.r_[p[:3]@basis, p[3:]@basis]


class Material:
    """Sample the full background on u,v and a spline in s; add the compact contrast analytically."""
    def __init__(self, meta, box, *, knots=25, clear=False):
        a, b = engines()
        if clear:
            b = a
        self.meta = meta
        self.box = box
        self.uv = np.stack(np.meshgrid(box.u, box.v, indexing='ij'), axis=-1)
        Q = meta['basis']
        plane = meta['origin_km']+self.uv@Q[:2]/1000.
        self.axes = box.u, box.v, box.s
        # Smoothly return the extreme transverse margin to the reference medium.
        self.guard = taper(self.uv[..., 0]-BODY[0], 12000., np.ptp(box.u)*.5)
        self.guard *= taper(self.uv[..., 1], 6000., np.ptp(box.v)*.5)
        uv = (self.uv-BODY[:2])/SCALES[:2]
        self.profile = AMP*np.exp(-np.sum(uv**2, axis=-1))*np.prod(taper(uv, 2.6, 3.), axis=-1)
        t = np.linspace(-HALF, HALF, knots)
        data = []
        for z in t:
            xyz = plane + z*Q[2]/1000.
            ne, en, ei, log, B = b.sample_components(xyz)
            alt = b.geodetic(xyz)[..., 2]
            x = (alt-300.)/30.
            chap = (9.5e6)**2/b.plasma_coefficient * np.exp(.5*(1-x-np.exp(-x)))
            data.append(np.concatenate(((B@Q.T), np.stack((ne, en, ei, log, chap), axis=-1)), axis=-1))
        self.spline = make_interp_spline(t, np.array(data), k=5)
        self.zprof = np.exp(-(box.s/SCALES[2])**2)*taper(box.s/SCALES[2], 3.5, 4.)

    def at(self, j, on=False):
        box = self.box
        data = self.spline(box.s[j])
        ne, en, ei, log, chap = np.moveaxis(data[..., 3:], -1, 0)
        if on:
            extra = self.zprof[j]*self.profile*chap
            ratio = 1.+extra/ne
            ei *= ratio*np.log1p(np.expm1(2.*log)/ratio)/(2.*log)
            ne += extra
        return (tensor(box.freq, ne, data[..., :3], en+ei)-box.eps)*self.guard[..., None, None]

    def medium(self, on, cache_mb):
        count = len(self.box.s)
        nbytes = np.prod(self.box.shape)*count*9*16
        if nbytes < cache_mb*1.e6:
            a = np.empty((count, *self.box.shape, 3, 3), complex)
            for j in range(count):
                a[j] = self.at(j, on)
            return a.__getitem__
        return lambda j: self.at(j, on)


def receiver_projection(post, meta, rx, e):
    q = optical_map(post, e, meta['rx_pol'])
    ker0 = q.receiver_kernel(rx)
    ker = ReceiverKernel(attenuate_gaussian(ker0.template_on_exit, post["loss_gradient"],
                                            q.q_in_m, q.p_in_rad_m))
    return q, ker


def flux_line(axes, S, seed):
    """Follow the time-averaged total energy flow without drawing a straight chord."""
    u, v, s = axes
    u = u[np.abs(u) <= 1000.]
    v = v[np.abs(v) <= 1000.]
    # Interpolate transverse neighbourhoods of the ray, then integrate in s.
    field = make_interp_spline(s, S, k=5)
    def derivative(z, x):
        q = field(z)
        p = np.array([RectBivariateSpline(u, v, q[..., i], kx=5, ky=5)(*x)[0, 0] for i in range(3)])
        if p[2] <= 0 or np.max(abs(x)) >= 800.:
            raise ValueError("central energy flow no longer intersects the patch")
        return p[:2]/p[2]
    sol = solve_ivp(derivative, (s[0], s[-1]), seed, t_eval=s, rtol=2.e-10,
                    atol=1.e-10, method='DOP853', max_step=40.)
    if not sol.success:
        raise RuntimeError(sol.message)
    return np.column_stack((sol.y.T, s))


def measurement_slices(axes):
    # Use actual grid locations. The v-faces are outside the smooth 3 e-folding cut.
    cut = []
    for axis, (lo, hi) in zip(axes, FACES):
        n, m = np.argmin(abs(axis-lo)), np.argmin(abs(axis-hi))
        assert 0 < n < m < len(axis)-1
        cut.append(slice(n, m+1))
    return cut


def create_box(meta, f, resolution):
    hu, hv, du, dv, dz = SIZES[resolution]
    axes = np.arange(-hu, hu, du)+BODY[0], np.arange(-hv, hv, dv), np.arange(-HALF, HALF+.1, dz)
    c0 = meta['k_center_rad_m']*f/F0
    eps = tensor(f, meta['ref_ne'], meta['ref_b_T'], meta['ref_nu'])
    return WaveBox(f, eps, axes, c0)


def input_data(box, meta, raw, tx, uv):
    e = field_earth(box.eh[0, 0, :, 0], meta['basis'])
    pin = np.vdot(unit(e), raw["pol1"])
    amp = tx.sample(uv, carrier_rad_m=box.carrier[:2])*pin
    amp *= np.exp(-1j*box.carrier[2]*box.s[0])
    in_field = np.zeros((*box.shape, 2), complex)
    in_field[..., 0] = transform(amp)
    in_W = float(np.vdot(in_field, in_field).real*box.area)
    err = in_W/tx.power_W-1.
    if abs(err) > 1.e-4:
        raise ValueError(f"Incident beam resolution or polarization {err}")
    return in_field, e, in_W


def json_scalar(x):
    if isinstance(x, complex) or np.iscomplexobj(x):
        return [float(x.real), float(x.imag)]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.number):
        return x.item()
    raise TypeError(type(x))


def solve(df=0, resolution='standard', *, cache_mb=780., root=None, work=None,
          save_volume=True, verbose=True, knots=25, tol=1.e-10, clear=False):
    f = F0+df
    root = folder(df) if root is None else Path(root)
    if work is None:
        work = WAVE/resolution if df == 0 else WAVE/resolution/f"hz{df:+d}"
    if clear:
        root, work = root/'clear', work/'clear'
    work.mkdir(parents=True, exist_ok=True)
    meta = fetch(PORTS/"geometry.npz")
    if clear:
        ne, nu, b = engines()[0].sample(meta['origin_km'])
        meta.update(ref_ne=ne, ref_nu=nu, ref_b_T=meta['basis']@b)
    tx, rx = illumination(meta, f, root)
    enter, post = fetch(root/'entry.npz'), fetch(root/'post.npz')
    box = create_box(meta, f, resolution)
    mat = Material(meta, box, knots=knots, clear=clear)
    incident, e, inc = input_data(box, meta, enter, tx, mat.uv)
    q, kernel = receiver_projection(post, meta, rx, e)
    spatial_kernel = kernel.sample(mat.uv, carrier_rad_m=box.carrier[:2])
    cut = measurement_slices(mat.axes)
    u_cut, v_cut, s_cut = cut
    measures = {d: a[i] for d, a, i in zip('uvs', mat.axes, cut)}
    patch = [(np.abs(t) <= 1000.) for t in mat.axes[:2]]
    ip = np.ix_(*patch)
    pos = mat.uv[ip]
    summary = dict(frequency_Hz=f, resolution=resolution, mesh_uvs=[len(a) for a in mat.axes],
                   spacing_m=[box.du, box.dv, box.h], incident_power_W=inc, tx_window_W=tx.power_W)
    arrays = dict(u=box.u, v=box.v, s=box.s, carrier=box.carrier, receiver_kernel=spatial_kernel,
                  local_e0=e, input_spec=incident[..., 0], patch_uv=pos, **meta)
    print(f"{work.name}: {f} Hz {summary['mesh_uvs']}, {inc:g} W illuminated", flush=True)
    for on in ((False,) if clear else (False, True)):
        tic = time.monotonic()
        tag = 'on' if on else 'off'
        if (work/f'{tag}.json').exists() and (work/f'{tag}.npz').exists():
            prior = json.loads((work/f'{tag}.json').read_text())
            if (prior['mesh_uvs'] != summary['mesh_uvs'] or prior['frequency_Hz'] != f
                    or abs(inc-prior["incident_power_W"]) > 1.e-12 or prior['tol'] > tol):
                raise ValueError('Existing field uses a different mesh, tolerance or source')
            print("loaded", tag, flush=True)
            summary[tag] = prior
            arrays.update(fetch(work/f'{tag}.npz'))
            continue

        side = {d+sign: [] for d in 'uvs' for sign in ('-', '+')}
        hits = {}
        track = []
        if df == 0 and on and save_volume:
            # Stream to a disk array to keep the pressure below the transverse solve.
            volume = np.lib.format.open_memmap(work/'polarization.npy', mode='w+', dtype=complex,
                                              shape=(len(box.s), *box.shape, 3))
        medium = mat.medium(on, cache_mb)
        def collect(j, eh, chi):
            if df != 0:
                return
            track.append(flux(eh[ip]))
            if j == len(box.s)//2:
                hits['center_EH'] = eh
                hits['body_S'] = flux(eh[np.argmin(abs(box.u-BODY[0])), np.argmin(abs(box.v-BODY[1]))])
                hits['beam_S'] = flux(eh[np.argmin(abs(box.u)), np.argmin(abs(box.v))])
            if s_cut.start <= j < s_cut.stop:
                for axis, name in enumerate('uv'):
                    for edge, sign in ((cut[axis].start, '-'), (cut[axis].stop-1, '+')):
                        uv_idx = list(cut[:2])
                        uv_idx[axis] = edge
                        side[name+sign].append(eh[tuple(uv_idx)].copy())
                if j in (s_cut.start, s_cut.stop-1):
                    side['s-' if j == s_cut.start else 's+'] = eh[u_cut, v_cut].copy()
            if on and save_volume:
                volume[j] = mv(chi-mat.at(j, False), eh[..., :3]) if mat.zprof[j] > 0 else 0.
        out = box.solve(incident, medium, matched=True, tol=tol, max_iter=30, capture=collect,
                        label=tag, verbose=verbose)
        del medium
        if df == 0 and on and save_volume:
            volume.flush()
            del volume
        gc.collect()
        amp = out.pop("exit")
        reflected = out.pop("reflected")
        channels = np.sum(abs(amp)**2, axis=(0, 1))*box.area
        field = spatial(amp.copy())*np.exp(1j*box.carrier[2]*box.s[-1])
        h = box.area*np.sum(spatial_kernel*field[..., 0])
        ku, kv, spectral = kernel.spectral_contributions(box.u, box.v, field[..., 0], box.carrier[:2])
        assert abs(spectral.sum()-h) < 1.e-11
        diag = dict(**out, incident_power_W=inc, channels_W=channels, H=h, tol=tol,
                    rx_W=abs(h)**2, rx_dB=-20.*np.log10(abs(h)),
                    frequency_Hz=f, mesh_uvs=summary['mesh_uvs'])
        content = dict(field=field, back=reflected, spectral=spectral, ku=ku, kv=kv)
        if df == 0:
            content.update(hits)
            track = np.stack(track)
            line = flux_line(mat.axes, track, enter["q_out_m"])
            content.update(line=line, patch_S=track)
            faces = {key: np.array(data) for key, data in side.items()}
            np.savez(work/f'faces_{tag}.npz', **measures, **faces)
        data = {tag+'_'+key: value for key, value in content.items()}
        arrays.update(data)
        np.savez(work/f'{tag}.npz', **data)
        (work/f'{tag}.json').write_text(json.dumps(diag, default=json_scalar, indent=2))
        summary[tag] = diag
        print(f"{tag}: {channels} W, H={h:.8g}, balance {out['balance']:.3e}, {time.monotonic()-tic:.1f}s", flush=True)

    if clear:
        np.savez(work/'fields.npz', **arrays)
        (work/'metrics.json').write_text(json.dumps(summary, default=json_scalar, indent=2))
        return
    if df == 0 and save_volume and (work/'polarization.npy').exists():
        s0 = float(np.linalg.norm(arrays["off_body_S"]))
        np.savez(work/'volume.npz', u=box.u, v=box.v, s=box.s, carrier=box.carrier,
                 polarization=np.load(work/'polarization.npy', mmap_mode='r'),
                 b_local_T=meta['ref_b_T'], ne_m3=meta['ref_ne'], nu_s=meta['ref_nu'],
                 freq_hz=f, basis=meta['basis'], origin_km=meta['origin_km'], S_inc_W_m2=s0,
                 incident_power_W=inc)
    phase = np.angle(arrays['on_field'][..., 0]*arrays['off_field'][..., 0].conj())
    envelope = abs(arrays['off_field'][..., 0])
    summary['phase_rad_at_peak'] = float(phase.ravel()[envelope.argmax()])
    diff = arrays['on_field']-arrays['off_field']
    summary['projected_difference_W'] = np.sum(abs(diff)**2, axis=(0,1))*box.area
    summary['back_difference_W'] = np.sum(abs(arrays['on_back']-arrays['off_back'])**2,
                                           axis=(0,1))*box.area
    summary['S_body_W_m2'] = np.linalg.norm(arrays['off_body_S']) if df == 0 else None
    summary['receiver_ratio'] = summary['on']['rx_W']/summary['off']['rx_W']
    np.savez(work/'fields.npz', **arrays)
    (work/'metrics.json').write_text(json.dumps(summary, default=json_scalar, indent=2))
    print('power ratio', summary['receiver_ratio'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--df', type=int, default=0)
    parser.add_argument('--size', default='standard', choices=SIZES)
    parser.add_argument('--cache', type=float, default=780.)
    parser.add_argument('--tol', type=float, default=1.e-10)
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--clear', action='store_true')
    args = parser.parse_args()
    solve(args.df, args.size, cache_mb=args.cache, verbose=not args.quiet, tol=args.tol, clear=args.clear)
