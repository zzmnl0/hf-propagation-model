"""Frozen-medium equivalent radiation from the complete smooth depletion."""
import argparse
from math import factorial
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite_e import hermegauss, hermevander
from numpy.polynomial.legendre import Legendre, legvander
from scipy.constants import c
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.special import spherical_jn

from .angular import energy_jacobian, geographic, invert_energy, mode_fields, tangent_frame, unit
from .link import F0, OUTPUT, fetch
from .maxwell import ETA, tensor


ROOT = OUTPUT / "bubble"
K0 = 2 * np.pi * F0 / c
MODES = ("O", "X")


def multi_index(degree):
    return [(a, total - a) for total in range(degree + 1) for a in range(total + 1)]


def norm(i, j):
    return np.sqrt(factorial(i) * factorial(j))


def fade(s, width):
    # C6 termination suppresses high-frequency radiation from arbitrary port truncation.
    from scipy.special import betainc
    x = np.maximum(0., np.minimum(1., np.minimum(s - s[0], s[-1] - s) / width))
    return betainc(7, 7, x)


def hermite_mean(mean, cov, degree):
    lookup = {(0, 0): np.ones(mean.shape[:-1], complex)}
    for a, b in multi_index(degree)[1:]:
        if a == 0:
            value = mean[..., 1] * lookup[0, b - 1]
            if b > 1:
                value += (b - 1) * (cov[..., 1, 1] - 1) * lookup[0, b - 2]
        else:
            value = mean[..., 0] * lookup[a - 1, b]
            if a > 1:
                value += (a - 1) * (cov[..., 0, 0] - 1) * lookup[a - 2, b]
            if b > 0:
                value += b * cov[..., 0, 1] * lookup[a - 1, b - 1]
        lookup[a, b] = value
    return np.stack([v / norm(*index) for index, v in lookup.items()], axis=-1)


class FourierSource:
    """Analytic transverse transform and exponential quadrature along the bent beam."""
    def __init__(self, model, step=500., quadrature=5, fade_m=None, mode_order=24):
        s = model["s_m"]
        width = float(model["fade_m"] if fade_m is None else fade_m)
        self.degree = int(model["degree"])
        self.nodes = np.sort(np.cos(np.pi * np.arange(quadrature) / (quadrature - 1)))
        self.inverse = np.linalg.inv(legvander(self.nodes, quadrature - 1))
        polynomials = [Legendre.basis(j) for j in range(quadrature)]
        self.ibp_order = min(3, quadrature - 1)
        self.boundary_derivatives = np.array([
            [p.deriv(j)(np.array([-1., 1.])) for p in polynomials]
            for j in range(self.ibp_order)
        ])
        derivatives = [p.deriv(self.ibp_order - 1) for p in polynomials]
        self.variation = np.array([
            np.sum(abs(np.diff(p(np.r_[-1., p.deriv().roots(), 1.])))) for p in derivatives
        ])
        self.panels = int(np.ceil((s[-1] - s[0]) / step))
        self.half_width = (s[-1] - s[0]) / (2 * self.panels)
        centers = s[0] + (2 * np.arange(self.panels) + 1) * self.half_width
        z = (centers[:, None] + self.half_width * self.nodes).ravel()
        interp = lambda name: CubicSpline(s, model[name])(z)
        self.r = interp("r_m")
        self.b = interp("basis")[:, :2].swapaxes(-1, -2)
        self.phase = interp("action") - float(model["action"][int(model["axis_index"])])
        self.p = interp("tangential")
        self.scale = interp("scale")
        self.prefactor = interp("prefactor") * fade(z, width)
        self.projector = self.b @ self.scale
        self.p_scaled = np.einsum("si,sij->sj", self.p, self.scale)
        self.modal = "rotated_coeff_path" in model
        if not self.modal:
            self.cov = interp("covariance")
            self.coef = interp("coefficient")
            return
        self.order = min(int(mode_order), int(model["mode_degree"]))
        self.terms = np.array(multi_index(self.order))
        self.coef = np.load(Path(str(model["rotated_coeff_path"])), mmap_mode="r")
        self.angular = interp("angular_map")
        self.cov_imag = interp("imaginary_covariance")
        ds = s[1]-s[0]
        np.testing.assert_allclose(np.diff(s),ds,atol=1.e-7)
        j = np.clip(np.searchsorted(s,z)-2, 0, len(s)-4)
        x = (z-s[j])/ds
        self.ix = j[:,None]+np.arange(4)
        self.interp = np.stack((-(x-1)*(x-2)*(x-3)/6., x*(x-2)*(x-3)/2.,
                                -x*(x-1)*(x-3)/2., x*(x-1)*(x-2)/6.),axis=-1)

    def modal_envelope(self, delta):
        from .bubble_radiation_modes import functions

        t = np.einsum("sij,ksj->ksi",self.angular,delta)
        out = np.zeros((*t.shape[:2],3),complex)
        # The classically allowed region of the Hermite functions is inside this radius.
        inside = np.sum(t*t,axis=-1) < (np.sqrt(2*self.order+1)+8.)**2
        use = np.flatnonzero(inside.any(axis=0))
        size = len(self.terms)
        step = min(320, max(8, 420000//(size*len(t))))
        for b in range(0,len(use),step):
            ja = use[b:b+step]
            sub = t[:,ja,:]
            u = functions(sub[...,0].ravel(),self.order)[:,self.terms[:,0]]
            v = functions(sub[...,1].ravel(),self.order)[:,self.terms[:,1]]
            coef = self.interp[ja,0,None,None]*self.coef[self.ix[ja,0],:size]
            for off in (1,2,3):
                coef += self.interp[ja,off,None,None]*self.coef[self.ix[ja,off],:size]
            a = delta[:,ja,:]
            angle = -.5*np.einsum("kpi,pij,kpj->kp",a,self.cov_imag[ja],a)
            integrand = (u*v).reshape((*sub.shape[:2],size))
            out[:,ja] = (self.prefactor[ja]*np.exp(1j*angle)*inside[:,ja])[...,None] * np.einsum(
                "kpi,pic->kpc",integrand,coef)
        return out

    def spectral_envelope(self, k):
        delta = self.p_scaled - np.einsum("ki,sij->ksj", k, self.projector)
        if self.modal:
            return self.modal_envelope(delta)
        cov_detuning = np.einsum("sij,ksj->ksi", self.cov, delta)
        power = -.5 * (delta * cov_detuning).sum(-1)
        out = np.zeros((*power.shape, 3), complex)
        # shortcut: beyond 12.6 Gaussian widths the fitted source is at its numerical floor.
        # Revisit the support if a future input contains measured sub-beam structure.
        ik, it = np.where(power.real > -80.)
        if len(it):
            shifted_polynomial = hermite_mean(1j * cov_detuning[ik, it], self.cov[it], self.degree)
            fast = self.prefactor[it] * np.exp(power[ik, it])
            out[ik, it] = fast[:, None] * np.einsum("kt,ktc->kc", shifted_polynomial, self.coef[it])
        return out

    def evaluate(self, wavevector, *, bounds=True):
        kv = np.reshape(wavevector, (-1, 3))
        ans = np.empty((len(kv), 3), complex)
        bound = np.empty(len(kv))
        rates = np.empty((len(kv), 2))
        batch = max(1, min(16, 320000 // len(self.phase)))
        for i in range(0, len(kv), batch):
            k = kv[i:i + batch]
            e = self.spectral_envelope(k)
            phase = self.phase - k @ self.r.T
            phase = phase.reshape(len(k), self.panels, len(self.nodes))
            projected = e.reshape(*phase.shape, 3)
            center = (phase[..., 0] + phase[..., -1]) / 2
            z = (phase[..., -1] - phase[..., 0]) / 2
            interp = projected * np.exp(1j * (phase - center[..., None] - z[..., None] * self.nodes))[..., None]
            coef = np.einsum("xy,kpyc->kpxc", self.inverse, interp)
            mom = np.stack([
                2 * (1j)**j * spherical_jn(j, abs(z)) * (np.where(z < 0, -1, 1)**j)
                for j in range(len(self.nodes))
            ], axis=-1)
            panel = np.einsum("kpx,kpxc->kpc", mom, coef) * self.half_width
            ans[i:i + batch] = np.einsum("kp,kpc->kc", np.exp(1j * center), panel)
            if not bounds:
                continue
            limit = np.linalg.norm(panel, axis=-1).sum(-1)
            # A piecewise integration-by-parts bound includes the residual phase
            # and changes in carrier slope at every panel seam.
            nonstationary = np.min(abs(z), axis=1) > 1.
            nr = np.flatnonzero(nonstationary)
            if len(nr):
                lz = 1j * z[nr]
                weights = np.stack([
                    (-1)**j * self.half_width / lz**(j + 1)
                    for j in range(self.ibp_order)
                ], axis=-1)
                boundary = np.einsum("npj,jqe,npqc->npec", weights, self.boundary_derivatives,
                                     coef[nr], optimize=True)
                upper = np.linalg.norm(boundary[:, 0, 0], axis=-1)
                upper += np.linalg.norm(boundary[:, -1, 1], axis=-1)
                upper += np.linalg.norm(boundary[:, :-1, 1] - boundary[:, 1:, 0], axis=-1).sum(axis=1)
                derivative_max = np.linalg.norm(coef[nr], axis=-1) @ self.variation
                upper += np.sum(self.half_width * abs(lz)**(-self.ibp_order) * derivative_max, axis=1)
                limit[nr] = np.minimum(limit[nr], upper)
            bound[i:i + batch] = limit
            rates[i:i + batch] = np.stack((z.min(axis=1), z.max(axis=1)), axis=-1) / self.half_width
        shape = np.shape(wavevector)[:-1]
        if not bounds:
            return ans.reshape(*shape, 3), None, None
        return ans.reshape(*shape, 3), bound.reshape(shape), rates.reshape(*shape, 2)


class Radiation:
    def __init__(self, model, source):
        self.model = model
        self.source = source
        self.eps = tensor(F0, model["ne_m3"], model["b_ecef_T"], 0.)
        assert np.allclose(self.eps, self.eps.conj().T, atol=1e-12)
        self.s_inc = float(model["S_inc_W_m2"])

    def evaluate(self, direction, *, return_details=False):
        direction = np.array(direction, dtype=float)
        normals = invert_energy(K0, self.eps, direction)
        kv, e, g = mode_fields(K0, self.eps, normals)
        diag = lambda x: np.stack((x[..., 0, 0, :], x[..., 1, 1, :]), axis=-2)
        k, e, g = [diag(x) for x in (kv, e, g)]
        assert np.max(abs(g - direction[..., None, :])) < 1e-9
        jd = energy_jacobian(K0, self.eps, normals)
        jac = np.stack((jd[..., 0, 0], jd[..., 1, 1]), axis=-1)
        p, bound, rates = self.source.evaluate(k, bounds=return_details)
        amp = 1j * K0 / (4 * ETA) * np.einsum("...i,...i->...", e.conj(), p)
        f = (np.linalg.norm(k, axis=-1) / (2 * np.pi))**2 / jac
        power = abs(amp)**2 * f
        if return_details:
            triangle = (K0 / (4 * ETA) * np.linalg.norm(e, axis=-1) * bound)**2 * f
            return power, triangle, rates
        return power


def viewing(az, el):
    a, e = np.deg2rad(np.broadcast_arrays(az, el))
    return np.stack((np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)), axis=-1)


def nearby(ref, q):
    """Directions offset by two small orthogonal spherical angles."""
    axes = tangent_frame(ref)
    return unit(ref + np.tan(np.deg2rad(q)) @ axes[:, :2].T)


def guides(model, eps):
    """Candidate coherent lobes occur near simultaneous phase and direction matching."""
    s = model["s_m"]
    k_here = model["k_reference"]
    normal = unit(k_here)
    k, _, g = mode_fields(K0, eps, normal)
    rs = CubicSpline(s, model["r_m"])(s, 1)
    phase = CubicSpline(s, model["action"])(s, 1)
    rate = phase[:, None] - np.einsum("si,smi->sm", rs, k)
    envelope = model["central_contrast"] / np.max(model["central_contrast"])
    records = []
    for m in range(2):
        roots = np.flatnonzero(rate[:-1, m] * rate[1:, m] < 0)
        for j in roots:
            f = abs(rate[j, m]) / (abs(rate[j, m]) + abs(rate[j + 1, m]))
            if envelope[j] > 1e-4:
                records.append(dict(mode=MODES[m], path_km=(s[j] * (1 - f) + s[j + 1] * f) * .001,
                                    direction=unit(g[j, m] * (1 - f) + g[j + 1, m] * f),
                                    relative_source=float(envelope[j])))
        ids = np.flatnonzero(envelope > .015)
        for j in ids[::80]:
            records.append(dict(mode=MODES[m], path_km=s[j] * .001,
                                direction=g[j, m], relative_source=float(envelope[j])))
    return records


def optimize_peak(engine, ref, mode=None):
    def intensity(direction):
        output = engine.evaluate(direction[None])[0]
        return output.sum() if mode is None else output[mode]

    p0 = intensity(ref)
    if p0 == 0:
        return p0, ref
    solution = minimize(
        lambda v: -intensity(nearby(ref, v)) / p0,
        np.zeros(2), method="Nelder-Mead",
        options={"initial_simplex": [[0., 0.], [.013, 0.], [0., .013]],
                 "xatol": 1.e-5, "fatol": 3.e-7, "maxiter": 110},
    )
    if solution.fun >= -1.:
        return p0, ref
    return float(-solution.fun * p0), nearby(ref, solution.x)


def refined_peaks(engine, candidates):
    k = np.array([v["direction"] for v in candidates])
    proximity = np.r_[-.08, -.035, 0, .035, .08]
    x, y = np.meshgrid(proximity, proximity)
    q = np.column_stack((x.ravel(), y.ravel()))
    probes = np.vstack([nearby(ref, q) for ref in k])
    values = engine.evaluate(probes)
    peaks = []
    for m in range(2):
        scores = values[:, m]
        possible = scores.argsort()[::-1]
        picks = []
        for j in possible:
            if all(np.linalg.norm(probes[j] - probes[p]) >= np.deg2rad(.13) for p in picks):
                picks.append(j)
            if len(picks) == 6:
                break
        for j in picks:
            value, vector = optimize_peak(engine, probes[j], m)
            if not any(np.linalg.norm(vector - p[2]) < 1e-4 and p[1] == m for p in peaks):
                peaks.append((value, m, vector))
    return sorted(peaks, key=lambda p: -p[0])


def self_test():
    s = np.linspace(0., 12., 101)
    d = dict(s_m=s, r_m=np.c_[0*s, 0*s, s], action=.4*s, axis_index=0, degree=2, fade_m=.03,
             basis=np.broadcast_to(np.eye(3), (len(s), 3, 3)),
             tangential=np.zeros((len(s), 2)), scale=np.broadcast_to(np.eye(2), (len(s), 2, 2)),
             covariance=np.broadcast_to(np.eye(2), (len(s), 2, 2)), prefactor=np.full(len(s), 2*np.pi),
             coefficient=np.zeros((len(s), 6, 3), complex))
    d["coefficient"][:, 0, 1] = 1.
    # With phase detuning 0.1 rad/m and 83.6 cycles, compare a closed-form Gaussian.
    k = np.array([[.3, .6, .3], [0., 0., -43.4], [.21, -.12, .4]])
    source = FourierSource(d, .125, 7)
    source.prefactor[:] = 2 * np.pi
    ans, upper, _ = source.evaluate(k)
    rate = .4 - k[:, 2]
    exact = 2 * np.pi * np.exp(-.5 * (k[:, :2]**2).sum(1)) * 12
    exact = exact * np.exp(6j * rate) * np.sinc(6 * rate / np.pi)
    np.testing.assert_allclose(ans[:, 1], exact, rtol=5.e-12, atol=2.e-12)
    assert np.all(upper >= abs(ans[:, 1]) - 1.e-12)
    cov = np.eye(2, dtype=complex)[None]
    mean = np.array([[.71j, -.25j]])
    got = hermite_mean(mean, cov, 6)
    expect = np.array([mean[0, 0]**a * mean[0, 1]**b / norm(a, b)
                       for a, b in multi_index(6)])
    np.testing.assert_allclose(got[0], expect, atol=1e-15)
    curve = np.array([[.32, .2], [.2, -.4]])
    p0 = np.array([.81, -.23])
    cov = np.linalg.inv(np.eye(2) - 1j * curve)
    expected = (np.sqrt(np.linalg.det(cov)) * np.exp(-.5 * p0 @ cov @ p0)
                * hermite_mean(1j * cov @ p0, cov, 3)[multi_index(3).index((2, 1))])
    t, wt = hermegauss(36)
    x, y = np.meshgrid(t, t)
    q = np.stack((x, y), axis=-1)
    ph = .5 * np.einsum("...i,ij,...j->...", q, curve, q) + q @ p0
    got = np.sum(np.outer(wt, wt) * np.exp(1j * ph) * ((x**2 - 1) * y) / np.sqrt(2)) / (2*np.pi)
    np.testing.assert_allclose(got, expected, rtol=1.e-8)
    d["coefficient"][:] = 0.
    np.testing.assert_array_equal(FourierSource(d, .125).evaluate(k)[0], np.zeros_like(ans))


def main():
    from .bubble_radiation_modes import build, self_check_modes
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "beams/expanded.npz")
    parser.add_argument("--comparison", type=Path, default=ROOT / "beams/main.npz")
    parser.add_argument("--pe", type=Path, default=ROOT / "pe/expanded.npz")
    parser.add_argument("--pe-comparison", type=Path, default=ROOT / "pe/main.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "radiation")
    parser.add_argument("--model-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    self_check_modes()
    if args.self_test:
        print("Gaussian transform and oscillatory integration PASS", flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    def checked_model(source, pe_path, degree, full=False):
        stem = f"{source.stem}_preserved_pe_factor{degree}"
        path = args.output / f"{stem}.npz"
        archive = args.output / f"{stem}_modes.npy"
        dependencies = [source, pe_path, Path(__file__).with_name("bubble_faces.py"),
                        Path(__file__).with_name("bubble_pe.py"),Path(__file__).with_name("bubble_radiation_modes.py")]
        fresh = (path.exists() and archive.exists() and
                 all(path.stat().st_mtime >= d.stat().st_mtime for d in dependencies))
        m = fetch(path) if fresh else {}
        if str(m.get("pe_source", "")) != str(pe_path.resolve()):
            m = build(source, pe_path, degree, archive, full=full, with_center=full)
            m["pe_source"] = str(pe_path.resolve())
            np.savez_compressed(path, **m)
        print(source.name,"material-factor degree",degree,"actual-weight RMS",float(m["factor_actual_rms"]),
              "mode range",int(m["mode_degree"]),flush=True)
        return m
    models = {degree: checked_model(args.input,args.pe,degree,full=(degree==5)) for degree in (3,5)}
    centered = dict(models[5],rotated_coeff_path=models[5]["center_rotated_coeff_path"],mode_degree=24)
    if not args.model_only:
        from .bubble_radiation_fig import refine_report, render, run_angle_scan
        comparison = checked_model(args.comparison,args.pe_comparison,5)
        run_angle_scan(models, args.output, comparison, centered)
        refine_report(models[5], args.output)
        render(args.output / "angles.npz")


if __name__ == "__main__":
    main()
