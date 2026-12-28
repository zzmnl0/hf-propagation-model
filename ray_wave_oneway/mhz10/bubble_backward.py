"""Axial O-mode reflected-wave estimate for the original smooth bubble."""
import csv
import json
from math import fsum
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.constants import c
from scipy.interpolate import CubicSpline

from .link import ENVIRONMENT, OUTPUT, RAYS, fetch
from .ray_engine import RayEngine
from models.geomagnetic_field_3d import GYRO_MHZ_PER_T


def axial_profiles(ray, engine, case, fraction, collisions):
    k = ray["wavevector_ecef_rad_km"]
    k_hat = k / np.linalg.norm(k, axis=1)[:, None]
    group = ray["group_velocity_ecef_km_s"]
    g_hat = group / np.linalg.norm(group, axis=1)[:, None]
    r = ray["trajectory_ecef_km"]
    n0, en, ei, _, b = engine.sample_components(r)
    np.testing.assert_allclose(n0, ray["electron_density_m3"], rtol=2e-13)
    np.testing.assert_allclose(en+ei, ray["nu_e_s"], rtol=2e-13)
    np.testing.assert_allclose(b, ray["b_ecef_T"], rtol=2e-13)
    bubble = case["bubble"]
    engine.set_bubble(**{**bubble, "amplitude": bubble["amplitude"] * fraction})
    n1, en1, ei1, _, b1 = engine.sample_components(r)
    np.testing.assert_array_equal(b, b1)
    np.testing.assert_array_equal(en, en1)
    frequency = float(case["frequency_MHz"]) * 1e6
    omega = 2*np.pi*frequency
    y = b * (1e6 * GYRO_MHZ_PER_T / frequency)
    longitudinal = np.sum(y*k_hat, axis=1)
    ell = longitudinal**2
    t = np.sum((y-longitudinal[:, None]*k_hat)**2, axis=1)
    k_projected = (omega/c) * np.sum(k_hat*g_hat, axis=1)

    def susceptibility(ne, nu):
        # Booker O sheet, using the same passive sign as the production Maxwell code.
        x = float(case["plasma_coefficient"])*ne/frequency**2
        u = 1 + 1j*nu/omega if collisions else 1.
        p = u-x
        q = 2*ell*p/(t+np.sqrt(t*t+4*ell*p*p))
        return x/(u+q)

    chi_a, chi_b = susceptibility(n0,en+ei), susceptibility(n1,en1+ei1)
    ka, kb = (k_projected*np.sqrt(1-x) for x in (chi_a,chi_b))
    assert np.min(ka.real) > .17 and np.min(kb.real) > .17
    if collisions:
        assert min(np.min(ka.imag), np.min(kb.imag)) >= 0.
        np.testing.assert_allclose((1-chi_a).real, ray["n2"], atol=2e-12, rtol=0)
    # Difference of squared axial wavenumbers. Form it before subtracting near-unity n^2.
    beta = k_projected**2*(chi_a-chi_b)/(2*np.sqrt(ka*kb))
    return ka,kb,beta


def oscillatory_bound(theta, envelope):
    """Calculate i times the integral of the cubic envelope times exp(i*theta)."""
    spline = CubicSpline(theta,envelope)
    left, width = theta[:-1], np.diff(theta)
    moments = [np.expm1(1j*width)/1j]
    for degree in range(1,4):
        moments.append((width**degree*np.exp(1j*width)-degree*moments[-1])/1j)
    small = width < .2
    if np.any(small):
        nodes,weights = leggauss(8)
        t = width[small,None]*(nodes+1)/2
        for degree in range(4):
            moments[degree][small] = (t**degree*np.exp(1j*t)) @ weights * width[small]/2
    parts = 1j*np.exp(1j*left)*np.sum(spline.c*np.array(moments[::-1]),axis=0)
    value = complex(fsum(parts.real),fsum(parts.imag))
    end = theta[[0,-1]]
    boundary = float(np.sum(abs(spline(end))))
    derivative_boundary = float(np.sum(abs(spline(end,1))))
    # |G''| is convex on each spline cell. Its trapezoid integral bounds the remainder.
    g3,g2 = spline.c[:2]
    curvature = .5*width*(abs(2*g2)+abs(6*g3*width+2*g2))
    bound = fsum((boundary,derivative_boundary,fsum(curvature)))
    assert abs(value) <= bound+1e-14
    return value,bound,boundary,derivative_boundary


def diagnostics(s,ka,kb,beta,*,limits_km=None,stride=1):
    phase_rate = ka+kb
    rate_spline = CubicSpline(s,phase_rate)
    phase = rate_spline.antiderivative()
    h = np.diff(s)
    # Bound the continuous phase rate from below inside each cubic cell.
    trailing = np.sum(abs(rate_spline.c[:3].real)*h**np.arange(3,0,-1)[:,None],axis=0)
    rate_lower_bound = float(np.min(rate_spline.c[3].real-trailing))
    assert rate_lower_bound > .36
    total = phase(s)-phase(s[0])
    envelope = beta*np.exp(-total.imag)/phase_rate.real
    if limits_km:
        lo,hi = np.array(limits_km)*1000.
        keep = np.flatnonzero((s > lo) & (s < hi))[::stride]
        q = np.r_[lo,s[keep],hi]
        env = CubicSpline(s,envelope)(q)
        theta = (phase(q)-phase(s[0])).real
    else:
        keep = np.unique(np.r_[np.arange(0,s.size,stride),s.size-1])
        q, env, theta = s[keep],envelope[keep],total.real[keep]
    value,bound,edge,slope = oscillatory_bound(theta,env)
    return dict(
        first_s_km=float(q[0]/1000), last_s_km=float(q[-1]/1000), samples=len(q),
        max_spacing_m=float(np.max(np.diff(q))), stride=stride,
        phase_rate_min_rad_m=float(np.min(phase_rate.real)),
        phase_rate_lower_bound_rad_m=rate_lower_bound,
        amplitude_upper_bound=bound, power_ratio_upper_bound=bound**2,
        power_ratio_upper_bound_dB=20*np.log10(bound) if bound else None,
        oscillatory_integral_abs_numerical=abs(value),
        amplitude_boundary_term=edge, derivative_boundary_term=slope,
        amplitude_second_derivative_integral_upper_bound=bound-edge-slope,
    )


def check_integral():
    # Exact polynomial integral through both recurrence and small-cell quadrature.
    theta = np.array([0.,.001,.16,1.,8.3,50.])
    p = np.polynomial.Polynomial([.8+.2j,-1.+.3j,.012-.008j,.002])
    def primitive(t):
        return np.exp(1j*t)*sum(1j**j*p.deriv(j)(t) for j in range(4))
    expected = primitive(theta[-1])-primitive(theta[0])
    result, *_ = oscillatory_bound(theta,p(theta))
    np.testing.assert_allclose(result,expected,rtol=3e-13,atol=3e-13)
    assert oscillatory_bound(theta,np.zeros_like(theta))[1] == 0.


def main():
    check_integral()
    case = json.loads((RAYS/"case.json").read_text())
    ray = fetch(RAYS/"case1.npz")
    assert case["mode"] == "O" and case["frequency_MHz"] == 10.
    assert case["case1"]["result"]["termination"] == "ground"
    s = ray["path_km"]*1000.
    assert s[0] == 0. and s[-1] > 1.3e6 and np.all(np.diff(s)>0.)
    assert np.max(np.diff(s)) <= 15.626
    rows = []
    for collisions,fraction in ((True,0.),(True,.5),(True,1.),(False,1.)):
        engine = RayEngine(ENVIRONMENT)
        args = axial_profiles(ray,engine,case,fraction,collisions)
        del engine
        for limits,stride in ((None,1),(None,2),(None,4),(None,8),(None,16),
                              ((300.,1050.),1),((240.,1100.),1),((180.,1160.),1)):
            rows.append(dict(
                collision_model="matched" if collisions else "disabled",
                bubble_amplitude_fraction=fraction,
                support="full_path" if limits is None else "hard_cut_diagnostic",
                **diagnostics(s,*args,limits_km=limits,stride=stride),
            ))
    main_rows = [r for r in rows if r["support"]=="full_path" and r["stride"]==1]
    control,half,full,lossless = main_rows
    cut = [r for r in rows if r["collision_model"]=="matched" and r["bubble_amplitude_fraction"]==1.
           and r["support"]=="hard_cut_diagnostic"][0]
    refined = [r for r in rows if r["collision_model"]=="matched" and r["bubble_amplitude_fraction"]==1.
               and r["support"]=="full_path"]
    assert control["amplitude_upper_bound"] == control["oscillatory_integral_abs_numerical"] == 0.
    assert 0. < half["amplitude_upper_bound"] < full["amplitude_upper_bound"]
    assert np.ptp([r["power_ratio_upper_bound_dB"] for r in refined]) < .1
    assert cut["amplitude_boundary_term"] > 100.*full["oscillatory_integral_abs_numerical"]
    assert abs(cut["oscillatory_integral_abs_numerical"]/cut["amplitude_boundary_term"]-1.) < .03
    dest = OUTPUT/"bubble/backward"
    dest.mkdir(exist_ok=True,parents=True)
    data = Path(__file__).resolve().parents[2]/"word/AH3D_10MHz_单程反射散射_V1.0/data"
    for name,records in (("bubble_backward.csv",main_rows),("bubble_backward_convergence.csv",rows)):
        for folder in (dest,data):
            with (folder/name).open("w",newline="",encoding="utf-8") as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(records)
    evidence = dict(
        scope="Mono-frequency axial 1-D O-mode scalar WKB return on the complete A ray.",
        normalization="Unit incident power in the axial O mode at the TX ground reference.",
        bound="Two integrations by parts of the continuous interpolated phase envelope.",
        validation="Analytic cubic quadrature, zero and half amplitude, step and support sensitivity.",
        reference_path="rays/case1.npz", full=full, full_lossless=lossless, cut_diagnostic=cut,
    )
    (dest/"summary.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    print(json.dumps(evidence,indent=2),flush=True)


if __name__=="__main__":
    main()
