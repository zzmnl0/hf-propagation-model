"""Check radiation scales and absolute power against independent Yee FDFD."""
import json
from pathlib import Path
import numpy as np
from scipy.constants import c

from .angular import SourceSpectrum, energy_jacobian, integration_grid, mode_fields, wave_power, OUTPUT
from .maxwell import WaveBox, tensor, ETA, mv

CHECK_WAVE = OUTPUT.parent/"check_wave"


def check_fourier():
    rng = np.random.default_rng(321)
    u = 8. + np.arange(9)*1.7
    v = -8.9 + np.arange(12)*.9
    s = -6.3 + np.arange(19)*2.3
    shape = (len(s), len(u), len(v), 3)
    data = rng.normal(size=shape)+1j*rng.normal(size=shape)
    src = SourceSpectrum((u,v,s), data, [.03,-.01,.2], order=0)
    waves = rng.normal(size=(13,3))
    fourier, _ = src.evaluate(waves)
    numerical_error = np.linalg.norm(fourier-src.direct_check(waves))/np.linalg.norm(fourier)
    assert numerical_error < 1.e-8, numerical_error

    # A shifted Gaussian checks the full sinc-filtered, nonperiodic Fourier map.
    u, v, s = (np.arange(-96.,97.,1.), np.arange(-62., 63.,1.),
               np.arange(-46., 47.,1.))
    scales = np.array([18., 11., 7.])
    shift = np.array([5., -3., 6.])
    d = np.meshgrid(s-shift[2], u-shift[0], v-shift[1], indexing="ij", sparse=True)
    coeff = np.array([1.4+1j,.8-.6j,-2.3+.05j])
    env = np.exp(-sum((x/y)**2 for x,y in zip(d, scales[[2,0,1]])))
    src = SourceSpectrum((u,v,s), env[...,None]*coeff, [.03,-.01,.2], order=5)
    vec = np.r_[0.04*rng.normal(size=(29,3)), [[2*np.pi,.0,.0],[-4*np.pi,.0,.0]]]
    actual, _ = src.evaluate(vec+src.carrier)
    exact = np.pi**1.5*scales.prod()*np.exp(-.25*np.sum((vec*scales)**2,axis=-1)-1j*vec@shift)
    expected = exact[:,None]*coeff
    spline_error = np.max(abs(actual-expected))/np.max(abs(expected))
    assert spline_error < 1.e-8, spline_error
    return dict(discrete_sum_relative_error=float(numerical_error),
                gaussian_spline_relative_error=float(spline_error))


def check_modes():
    # Analytic polarization projection and half-space normalization.
    eps = .86*np.eye(3)
    k0 = .209
    rng = np.random.default_rng(21)
    dirs = rng.normal(size=(128,3))
    dirs /= np.linalg.norm(dirs,axis=-1)[:,None]
    kv, e, g = mode_fields(k0,eps,dirs)
    jac = energy_jacobian(k0,eps,dirs)
    assert np.max(abs(g-dirs[:,None,:])) < 1.e-14
    assert np.max(abs(jac-1.)) < 4.e-9
    P = rng.normal(size=(128,3)) + 1j*rng.normal(size=(128,3))
    proj = P - np.einsum('ni,ni->n',P,dirs)[:,None]*dirs
    expected = np.sqrt(.86)*k0**4/(32*np.pi**2*ETA)*np.sum(abs(proj)**2,axis=-1)
    amp = 1j*k0/(4*ETA)*np.einsum('nmi,ni->nm',e.conj(),P)
    actual = np.sum(abs(amp)**2*np.sum(kv**2,axis=-1)/(2*np.pi)**2,axis=-1)
    assert np.max(abs(actual-expected))/np.max(expected) < 2.e-16+5.e-15
    # Three local directions agree with the explicit vector Maxwell operator.
    eps = tensor(10.e6, 1.e11, [34.e-6,-8.e-6,15.e-6], 0.)
    kv, e, g = mode_fields(k0,eps,dirs)
    kk = kv/k0
    res = np.linalg.norm(np.sum(kk**2,axis=-1)[...,None]*e -
                         kk*np.sum(kk*e,axis=-1)[...,None] - mv(eps,e), axis=-1)
    assert np.max(res)/np.max(np.linalg.norm(e,axis=-1)) < 3.e-15
    return dict(isotropic_jacobian_max_error=float(np.max(abs(jac-1.))),
                analytic_power_max_error_W_sr=float(np.max(abs(actual-expected))),
                cold_plasma_wave_equation_max_error=float(np.max(res)))


def small_reference(n, width, dz):
    ref = json.loads((CHECK_WAVE/"h2.json").read_text())
    f = ref["frequency_Hz"]
    fields = ref["B_uvs_T"]
    ne = ref["Ne_m3"]
    nu = ref["collision_s"]
    eps = tensor(f,ne,fields,nu)
    delta = (eps-np.eye(3))*(ref["delta_Ne_peak_m3"]/ne)
    ks = complex(*ref["incident_ks_rad_m"])
    amp = ref["incident_E0_V_m"][0][0]
    a = (np.arange(n)-n//2)*width/n
    z = np.arange(-42.,42.+.1*dz,dz)
    carrier = np.array([0.,0.,ks.real])
    box = WaveBox(f,eps,(a,a,z),carrier)
    incident = np.zeros((n,n,2),complex)
    incident[0,0,0] = n*amp*np.exp(-ks.imag*z[0])/box.E[0,0,0,0]
    u,v,s = ref["Gaussian_one_over_e_scales_uvs_m"]
    masku, maskv, masks = abs(a)<=4.7*u, abs(a)<=4.7*v, abs(z)<=4.7*s
    envelope = np.empty((masks.sum(),masku.sum(),maskv.sum(),3),complex)
    gauss = np.exp(-((a[:,None]/u)**2+(a[None,:]/v)**2))
    transverse = gauss[...,None,None]*delta
    def medium(j):
        return transverse*np.exp(-(z[j]/s)**2)
    captured = 0
    def capture(j, eh, chi):
        nonlocal captured
        if masks[j]:
            subset = eh[masku,:][:,maskv,:3]
            envelope[captured] = mv(chi[masku,:][:,maskv],subset)
            captured += 1
    out = box.solve(incident, medium, tol=3.e-13, capture=capture)
    assert captured == masks.sum()
    src = SourceSpectrum((a[masku],a[maskv],z[masks]),envelope,carrier)
    eps_ref = tensor(f,ne,fields,0.)
    k0 = 2*np.pi*f/c
    reports = {}
    for level in (1, 2, 3):
        directions, weight = integration_grid(np.array([0.,0.,1.]),level=level)
        power = wave_power(k0,eps_ref,src,directions)
        assert np.all(power["resolved_band"]), "small reference must resolve all modes"
        W = power["power_k_W_sr"]*weight[...,None]
        reports[str(level)] = W.sum(axis=(0,1)).tolist()
    return dict(n=n,width_m=width,dz_m=dz,integrated_W=reports,iterations=len(out["errors"]),
                absolute_correction_last=out["errors"][-1])


def main():
    import sys
    report = dict(fourier=check_fourier(),modes=check_modes())
    if len(sys.argv) >= 4:
        n, width, dz = map(float,sys.argv[1:4])
        report["maxwell_vs_yee"] = small_reference(int(n),width,dz)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    suffix = "_"+"_".join(sys.argv[1:4]) if len(sys.argv)>=4 else ""
    (OUTPUT/f"ang_check{suffix}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
