"""Fixed receive projection, delay by a frequency derivative and angular selectivity."""
import argparse
import json
import numpy as np
from scipy.constants import c
from scipy.optimize import minimize
from scipy.ndimage import maximum_filter

from .beam_optics import waist, gaussian_overlap
from .beam_attenuation import attenuate_gaussian
from .link import F0, OUTPUT, PORTS, RAYS, RX_RADIUS, folder, fetch, optical_map, source_rx
from .paths import OUT, phase_local
from .window import WAVE, receiver_projection, json_scalar

FREQ_AXIS = np.array([-2000, -1000, -500, 0, 500, 1000, 2000])
K0 = 2.*np.pi*F0/c


def offset_path(res, delta):
    w = WAVE/res
    return w/f"hz{delta:+d}" if delta else w


def central_delay(freq_delta, transfer, tref):
    """Positive phase slope for the exp(-i omega t) convention."""
    delta = np.asarray(freq_delta)
    H = np.asarray(transfer)
    zero = np.flatnonzero(delta == 0)[0]
    base = H/H[zero]*np.exp(-2j*np.pi*delta*tref)
    phases = np.angle(base)
    if np.any(abs(phases) >= np.pi/2):
        raise ValueError("phase not unambiguous in the chosen delay reference")
    steps = delta[zero+1:]
    central = (phases[zero+1:]-phases[zero-1::-1])/(4*np.pi*steps)+tref
    fit = tref+np.dot(delta, phases)/(np.dot(delta, delta)*2*np.pi)
    return dict(fit_s=float(fit), steps_Hz=steps.tolist(), central_s=central.tolist(),
                variation_s=float(np.ptp(central)), min_amplitude=float(abs(H).min()),
                max_phase_residual_rad=float(np.max(abs(phases-2*np.pi*delta*(fit-tref)))))


def time_test():
    tau = 1389.242e3/c
    v = np.exp(2j*np.pi*(FREQ_AXIS+F0)*tau)
    out = central_delay(FREQ_AXIS, v, .00465)
    assert abs(out["fit_s"]-tau) < 2.e-14
    return out


def power_change(z0, z1):
    pd, pi = abs(z1-z0)**2, 2.*np.real(z0.conjugate()*(z1-z0))
    diff = abs(z1)**2-abs(z0)**2
    assert abs(pd+pi-diff) < 3.e-15
    return dict(scatter_difference_W=pd, cross_W=pi, total_change_W=diff,
                change_percent=100.*diff/abs(z0)**2, delta_loss_dB=-20.*np.log10(abs(z1/z0)),
                phase_of_difference_deg=np.angle((z1-z0)/z0, deg=True),
                phase_change_deg=np.angle(z1/z0, deg=True))


def compute_delay(res, geometry="fine"):
    chain = json.loads((RAYS/'case.json').read_text())
    path = json.loads((OUT/geometry/'actual.json').read_text())
    H, f, qe, qd, d = [], [], np.asarray(path['q1_m']), np.asarray(path['q0_m']), []
    for delta in FREQ_AXIS:
        w = offset_path(res, delta)
        clear = json.loads((w/'clear/metrics.json').read_text())
        bubble = json.loads((w/'metrics.json').read_text())
        H.append([complex(*case["H"]) for case in (clear['off'], bubble['off'], bubble['on'])])
        fields = fetch(w/'fields.npz')
        e0 = phase_local(fields['u'], fields['v'], fields['off_field'][..., 0], qd)[0]
        e1 = phase_local(fields['u'], fields['v'], fields['on_field'][..., 0], qe)[0]
        d.append(e1/e0*np.exp(1j*fields['carrier'][:2]@(qe-qd)))
        f.append(delta)
    A, B, C = np.array(H).T
    tref = chain["case1"]["result"]["group_time_ms"]*.001
    antenna = {key: central_delay(f, v, t) for key, v, t in (
        ('case1', A, tref), ('B', B, tref), ('case2', C, tref),
        ('integrated_change', C/A, 0.), ('local_change', C/B, 0.),
        ('B_change', B/A, 0.), ('window_change_at_line', d, 0.), ('difference_signal', C-B, tref))}
    t_bg = chain['bubble_only']['result']['group_time_ms']*.001
    # Keep the observation points fixed for all frequencies.
    t_ray2 = (t_bg + antenna['window_change_at_line']['fit_s']
              + (path['case2_tail']['group_time_ms']-path['B_repeat']['group_time_ms'])*.001)
    assert abs(antenna['case2']['fit_s']-antenna['case1']['fit_s']-
               antenna['integrated_change']['fit_s']) < 1.e-12
    root = OUTPUT/'receive'/res
    root.mkdir(exist_ok=True, parents=True)
    results = dict(vacuum_control=time_test(), channels=antenna,
                   representative_case1_s=tref, representative_B_s=t_bg, representative_case2_s=t_ray2)
    (root/'delay.json').write_text(json.dumps(results, default=json_scalar, indent=2))
    np.savez(root/'transfer.npz', offset_Hz=FREQ_AXIS, A=A, B=B, C=C, window_ratio=d)
    print("delay (us)", {k: round(v["fit_s"]*1e6, 7) for k, v in antenna.items()}, flush=True)
    return results


def p_look(azel):
    az, el = np.moveaxis(np.deg2rad(azel), -1, 0)
    return K0*np.stack((-np.cos(el)*np.sin(az), np.cos(el)*np.cos(az)), axis=-1)


class LookScan:
    """Tilt only the diagnostic RX phase ramp. Physical boresight stays frozen.

    The adjoint Gaussian is quadratic in angle momentum and in position. Fit the
    exact exponent coefficients, then check them against direct projections.
    """
    def __init__(self, w, tag, post):
        self.u, self.v = w['u'], w['v']
        self.du = (self.u[1]-self.u[0])*(self.v[1]-self.v[0])
        self.uv = np.stack(np.meshgrid(self.u, self.v, indexing='ij'), axis=-1)
        self.p = w['rx_tangent']
        self.carrier = w['carrier'][:2]
        self.wave = w[tag+'_field'][..., 0]
        self.make = lambda p: receiver_projection(post, w, waist(RX_RADIUS, tangent_rad_m=p), w['local_e0'])[1]
        self.base = self.make(self.p)
        self.f = self.du*self.wave*self.base.sample(self.uv, self.carrier)
        self.h = 2.e-5

        def coefficients(i, j):
            g = self.make(self.p+self.h*np.array([i, j])).template_on_exit
            l = -1j*(g.tangent_rad_m-g.curvature_rad_m2.conj()@g.center_m)
            a = g.sample(np.zeros(2)).conjugate()
            return a, l

        b, l = coefficients(0, 0)
        dp = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1]])
        coef = [coefficients(*ij) for ij in dp]
        self.log = np.linalg.lstsq(self.poly(dp), np.log([a/b for a, _ in coef]), rcond=None)[0]
        self.grad = np.linalg.lstsq(dp, np.array([x-l for _, x in coef]), rcond=None)[0]

    @staticmethod
    def poly(xy):
        x, y = xy.T
        return np.array([x, y, x*x, x*y, y*y]).T

    def response(self, azel):
        k = p_look(azel)
        d = (k.reshape(-1, 2)-self.p)/self.h
        power = np.empty(len(d), complex)
        for a in range(0, len(d), 512):
            t = d[a:a+512]
            x, y = (t@self.grad).T
            C = np.exp(self.poly(t)@self.log)
            power[a:a+512] = C*np.sum((np.exp(np.outer(x, self.u))@self.f)*np.exp(np.outer(y, self.v)), axis=1)
        return power.reshape(k.shape[:-1])

    def direct(self, p):
        return self.make(p).project(self.uv, self.wave, self.du, self.carrier)

    def find(self, azel):
        val = self.response(azel)
        z = abs(val)**2
        i = np.unravel_index(z.argmax(), z.shape)
        idx = np.argwhere((maximum_filter(z, size=5) == z) & (z > .01*z[i]))
        best = minimize(lambda q: -1.e3*abs(self.response(q))**2, azel[i],
                        method='Nelder-Mead', options={'xatol':1.e-9, 'fatol':1.e-12})
        if not best.success:
            raise ValueError(best.message)
        peak = best.x
        assert np.all(peak < azel.max(axis=(0, 1))) and np.all(peak > azel.min(axis=(0, 1)))
        checks = np.vstack((peak, azel[20, 20], azel[-25, 22], azel[18, -18], azel[-20, -20]))
        direct = np.array([self.direct(p) for p in p_look(checks)])
        recover = self.response(checks)
        err = np.max(abs(direct-recover))/abs(self.direct(self.p))
        if err > 1.e-5:
            raise ValueError(f"RX steering projection error {err:g}")
        return z, dict(az_deg=peak[0], el_deg=peak[1], peak_W=abs(direct[0])**2,
                       fixed_W=abs(self.direct(self.p))**2, numerical_error=err,
                       peaks_within_20dB=len(idx))


def link_stats(res):
    root = OUTPUT/'receive'/res
    root.mkdir(parents=True, exist_ok=True)
    sources = [('case1', True, 'off'), ('B', False, 'off'), ('case2', False, 'on')]
    az = np.linspace(179.55, 180.75, 145)
    el = np.linspace(23.9, 25.6, 171)
    azel = np.stack(np.meshgrid(az, el), axis=-1)
    modes, scans, H = {}, dict(az=az, el=el), {}
    for key, clear, tag in sources:
        w = WAVE/res
        links = folder(0)
        if clear:
            w, links = w/'clear', links/'clear'
        scene = fetch(w/'fields.npz')
        met = json.loads((w/'metrics.json').read_text())
        post = fetch(links/'post.npz')
        scan = LookScan(scene, tag, post)
        scans[key], modes[key] = scan.find(azel)
        H[key] = complex(*met[tag]['H'])
        assert abs(H[key]-scan.direct(scene['rx_tangent'])) < 1.e-12
        entry, mid = fetch(links/'entry.npz'), fetch(links/'empty.npz')
        info = met[tag]
        window_heat_loss = 10*np.log10(info["input_W"]/info["output_W"])
        modes[key].update(H=H[key], power_W=info['rx_W'], loss_dB=info['rx_dB'],
                          outside_left_dB=float(entry['absorption_dB']), outside_right_dB=float(post['absorption_dB']),
                          window_abs_dB=window_heat_loss,
                          absorption_reference_dB=entry['absorption_dB']+post['absorption_dB']+window_heat_loss,
                          area_closure=info['balance'], incident_W=met['incident_power_W'])
        if key != "case2":
            full = fetch(folder(0)/('direct.npz' if clear else 'fullB.npz'))
            tx, rx = source_rx(F0, scene)
            op = optical_map(full, scene['tx_pol'], scene['rx_pol'])
            adjusted = attenuate_gaussian(tx, full['loss_gradient'], op.q_in_m, op.p_in_rad_m)
            h0 = gaussian_overlap(rx, op.forward(adjusted))
            modes[key].update(analytic_H=h0, empty_power_relative=abs(H[key]/h0)**2-1.,
                              empty_phase_rad=np.angle(H[key]/h0))
        print(key, 'peak', modes[key]['az_deg'], modes[key]['el_deg'], modes[key]['fixed_W'], flush=True)
    np.savez(root/'look.npz', **scans)
    result = dict(modes=modes, local=power_change(H["B"], H["case2"]),
                  all_changes=power_change(H["case1"], H["case2"]),
                  bubble_changes=power_change(H["case1"], H["B"]))
    (root/'power.json').write_text(json.dumps(result, default=json_scalar, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('size')
    p.add_argument('--time', action='store_true')
    p.add_argument('--power', action='store_true')
    args = p.parse_args()
    if args.power:
        link_stats(args.size)
    if args.time:
        compute_delay(args.size)
