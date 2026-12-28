"""Open-end, bidirectional Fourier volume integral Maxwell solver.

Right-handed (u,v,s), electric field in V/m, magnetic field stored as eta0 H.
Spatial phasors exp(+i k.r), exp(-i omega t). Envelopes omit one real carrier.
The two transverse dimensions are spectral. A vacuum/medium guard region and
a repeat with changed periods check image interactions on the measurement box.
"""
from __future__ import annotations

from math import factorial
import time

import numpy as np
from scipy.constants import c
from scipy.fft import fft2, ifft2, fftfreq
from config import AH3D_PLASMA_COEFFICIENT_SI as FP2
from models.geomagnetic_field_3d import GYRO_MHZ_PER_T
from models.vector_pe_3d import ETA0_OHM as ETA


def tensor(f_hz, ne, b, nu):
    """Same electron momentum tensor as vector_pe_3d, for a whole grid."""
    b = np.asarray(b)
    field = np.linalg.norm(b, axis=-1)
    unit = b / np.maximum(field, 1.e-30)[..., None]
    U = 1 + 1j * np.asarray(nu) / (2*np.pi*f_hz)
    X = FP2*np.asarray(ne)/f_hz**2
    Y = 1.e6*GYRO_MHZ_PER_T*field/f_hz
    S = 1-X*U/(U**2-Y**2)
    D = -X*Y/(U**2-Y**2)
    P = 1-X/U
    eps = (P-S)[..., None, None]*(unit[..., :, None]*unit[..., None, :])
    for i in range(3):
        j, l = (i+1) % 3, (i+2) % 3
        eps[..., i, i] += S
        eps[..., i, j] -= 1j*D*unit[..., l]
        eps[..., j, i] += 1j*D*unit[..., l]
    return eps


def flux(eh):
    return .5/ETA*np.cross(eh[..., :3], eh[..., 3:].conj()).real


def mv(A, v):
    return np.einsum('...ij,...j->...i', A, v)


def transform(x):
    return fft2(x, axes=(0, 1), norm='ortho', overwrite_x=True)


def spatial(x):
    return ifft2(x, axes=(0, 1), norm='ortho', overwrite_x=True)


def ports(k0, eps, ku, kv):
    """Homogeneous reference plane-wave ports with unit normal flux.

    Vectors y=(E_u,E_v,eta H_u,eta H_v) obey y' = i k0 (M y + F P),
    P = (eps_actual-eps) E. The normal polarization is eliminated analytically.
    """
    a, b = np.broadcast_arrays(ku/k0, kv/k0)
    m = np.zeros((*a.shape, 4, 4), complex)
    Q = np.zeros((*a.shape, 3, 4), complex)
    Q[..., 0, 0] = Q[..., 1, 1] = 1.
    Q[..., 2, :2] = -eps[2, :2]/eps[2, 2]
    Q[..., 2, 2] = b/eps[2, 2]
    Q[..., 2, 3] = -a/eps[2, 2]
    Hs = np.zeros_like(Q[..., 2, :])
    Hs[..., 0], Hs[..., 1] = -b, a
    m[..., 0, :] = a[..., None]*Q[..., 2, :]
    m[..., 1, :] = b[..., None]*Q[..., 2, :]
    m[..., 0, 3] += 1.
    m[..., 1, 2] -= 1.
    m[..., 2, :] = a[..., None]*Hs - eps[1, 2]*Q[..., 2, :]
    m[..., 3, :] = b[..., None]*Hs + eps[0, 2]*Q[..., 2, :]
    m[..., 2, :2] -= eps[1, :2]
    m[..., 3, :2] += eps[0, :2]
    F = np.zeros((*a.shape, 4, 3), complex)
    F[..., 0, 2], F[..., 1, 2] = -a/eps[2, 2], -b/eps[2, 2]
    F[..., 2, 1], F[..., 3, 0] = -1., 1.
    F[..., 2, 2], F[..., 3, 2] = eps[1, 2]/eps[2, 2], -eps[0, 2]/eps[2, 2]
    ks, V = np.linalg.eig(k0*m)
    sn = .5/ETA*(V[..., 0, :]*V[..., 3, :].conj()-V[..., 1, :]*V[..., 2, :].conj()).real
    evanescent = abs(ks.imag) > np.maximum(.5*abs(ks.real), 1.e-8*k0)
    plus = np.where(evanescent, ks.imag > 0., sn > 0.)
    if not np.all(plus.sum(axis=-1) == 2):
        raise ValueError("Cannot sort outgoing modes")
    # Undercritical O has the larger real squared phase index in this experiment.
    idx = np.argsort(np.where(plus, 0., 1.e6) - (ks**2).real, axis=-1)
    V /= np.sqrt(np.where(evanescent, 1., abs(sn)))[..., None, :]
    ks = np.take_along_axis(ks, idx, axis=-1)
    V = np.take_along_axis(V, idx[..., None, :], axis=-1)
    E = Q @ V
    ref = E.reshape(-1, 3, 4)[0].copy()
    largest = ref[np.argmax(abs(ref), axis=0), np.arange(4)]
    ref *= np.exp(-1j*np.angle(largest))
    phase = np.exp(-1j*np.angle(np.einsum('ij,...ij->...j', ref.conj(), E)))
    V *= phase[..., None, :]
    E *= phase[..., None, :]
    H = np.concatenate((V[..., 2:, :], Hs[..., None, :] @ V), axis=-2)
    return ks, E, H, 1j*k0*np.linalg.solve(V, F)


def weights(rate, step, nodes):
    """Exponential product integration by polynomial interpolation on 'nodes'."""
    z = rate*step
    n = len(nodes)
    # Moments of exp(z*(1-x)); a series near zero avoids catastrophic cancellation.
    moments = np.zeros((n, *z.shape), complex)
    small = abs(z) < 2.
    w = z[small]
    for j in range(n):
        term = np.full(w.shape, 1./(j+1), complex)
        series = term.copy()
        for l in range(1, 25):
            term *= w/(j+l+1)
            series += term
        moments[j][small] = series
        if j == 0:
            moments[0][~small] = np.expm1(z[~small])/z[~small]
        else:
            moments[j][~small] = (j*moments[j-1][~small]-1.)/z[~small]
    return step*(np.linalg.inv(np.vander(nodes, n, increasing=True)).T @
                 moments.reshape(n, -1)).reshape(moments.shape)


def terms(rate, step, order):
    off = order//2-1
    x = np.arange(order)
    return [weights(rate, step, x-j) for j in range(order-1)], off


def weighted(history, j, n, W, offset):
    start = min(max(j-offset, 0), n-len(W[0]))
    w = W[j-start]
    value = w[0]*history[start]
    for l in range(1, len(w)):
        value += w[l]*history[start+l]
    return value


class WaveBox:
    """Two sweeps impose incident amplitudes on one end and radiation on the other.

    Each forward step uses the just-updated volume polarization. Future stencil
    nodes and the counterpropagating wave are corrected on successive sweeps.
    """
    def __init__(self, freq, eps, axes, carrier, order=6, stretch=1.):
        self.freq = freq
        self.k0 = 2*np.pi*freq/c
        self.eps = eps
        self.u, self.v, self.s = [np.asarray(x, float) for x in axes]
        self.shape = (len(self.u), len(self.v))
        self.du, self.dv, self.h = [x[1]-x[0] for x in (self.u, self.v, self.s)]
        if min(self.du, self.dv, self.h) <= 0 or any(not np.allclose(np.diff(x), x[1]-x[0]) for x in axes):
            raise ValueError("Need uniform increasing coordinates")
        self.area = self.du*self.dv
        self.carrier = np.asarray(carrier)
        ku = 2*np.pi*fftfreq(self.shape[0], self.du)/stretch+carrier[0]
        kv = 2*np.pi*fftfreq(self.shape[1], self.dv)/stretch+carrier[1]
        self.ks, self.E, self.H, self.L = ports(self.k0, eps, ku[:, None], kv[None, :])
        self.eh = np.concatenate((self.E, self.H), axis=-2)
        self.rate = 1j*(self.ks-carrier[2])
        self.F = np.exp(self.h*self.rate[..., :2])
        self.R = np.exp(-self.h*self.rate[..., 2:])
        if max(abs(self.F).max(), abs(self.R).max()) > 1.+1.e-9:
            raise ValueError("An outgoing mode grows away from its source")
        self.fw = terms(self.rate[..., :2], self.h, order)
        self.bw = terms(self.rate[..., 2:], -self.h, order)

    def _radiating(self, gb):
        """One-sided transparent continuation of a slowly varying background."""
        # Particular solution of b'=lambda b+g with no free incoming wave.
        m = 5
        d = np.linalg.inv(np.vander(-np.arange(m), increasing=True))
        z = self.h*self.rate[..., 2:]
        if np.min(abs(z)) < .2:
            raise ValueError("Slow radiation closure inapplicable to this scale")
        b = np.zeros_like(gb[-1])
        for j in range(m):
            w = sum(factorial(k)*d[k, j]/z**(k+1) for k in range(m))
            b -= self.h*w*gb[-1-j]
        return b

    def solve(self, incident, medium, *, matched=False, tol=1.e-9, max_iter=24, capture=None,
              label="wave", verbose=False):
        """incident is a forward O/X spectrum. medium(i) gives eps(r)-eps_ref.

        capture(i,eh,chi) is called on a final consistent sweep, with the real
        carrier suppressed. Power includes dissipation, not the carrier.
        """
        n = len(self.s)
        fsrc = np.zeros((n, *self.shape, 2), complex)
        back = np.zeros_like(fsrc)
        norm = np.linalg.norm(incident)
        if not norm > 0 or not np.isfinite(norm):
            raise ValueError("Missing illumination")
        start = time.monotonic()
        errors = []
        settled = False
        for iteration in range(max_iter+1):
            f = incident.copy()
            err, heat = 0., 0.
            for j in range(n):
                if j:
                    f = self.F*f+weighted(fsrc, j-1, n, *self.fw)
                a = np.concatenate((f, back[j]), axis=-1)
                chi = medium(j)
                E = spatial(mv(self.E, a))
                # D_s is constrained by the transverse curl, including P_s.
                E[..., 2] -= np.einsum('...i,...i->...', chi[..., 2, :], E)/(self.eps[2, 2]+chi[..., 2, 2])
                P = mv(chi, E)
                if settled:
                    EH = np.concatenate((E, spatial(mv(self.H, a))), axis=-1)
                    eps = chi + self.eps
                    heat_j = self.k0/(2*ETA)*self.area*np.vdot(E, mv(eps, E)).imag
                    heat += self.h*heat_j*(.5 if j in (0, n-1) else 1.)
                    if capture is not None:
                        capture(j, EH, chi)
                    if j in (0, n-1):
                        pn = self.area*flux(EH)[..., 2].sum()
                        if j == 0:
                            incoming = pn
                            reflection = back[j].copy()
                        else:
                            outgoing = pn
                g = mv(self.L, transform(P))
                err = max(err, np.linalg.norm(fsrc[j]-g[..., :2]))
                fsrc[j], back[j] = g[..., :2], g[..., 2:]
            if settled:
                return dict(exit=f, reflected=reflection, errors=errors, input_W=float(incoming),
                            output_W=float(outgoing), heat_W=float(heat),
                            balance=float((incoming-outgoing-heat)/incoming),
                            elapsed_s=time.monotonic()-start)
            # Reverse the depth index to reuse the same interpolation stencil.
            right = self._radiating(back) if matched else np.zeros_like(back[-1])
            src = back[::-1]
            off = self.bw[1]
            # A rolling stencil keeps the full volume footprint to two (s,u,v,2) arrays.
            buffer = [right]
            for j in range(n-1):
                right = self.R*right + weighted(src, j, n, *self.bw)
                buffer.append(right)
                if j >= 2*off+1:
                    src[j-(2*off+1)] = buffer.pop(0)
            src[n-len(buffer):] = buffer
            rel = err*self.h/norm
            errors.append(float(rel))
            if verbose:
                print(label, iteration+1, 'dSource %.2e   %.1f s' % (rel, time.monotonic()-start), flush=True)
            if rel < tol and iteration >= 2:
                settled = True
        raise RuntimeError(f"{label}: source convergence failed {errors}")
