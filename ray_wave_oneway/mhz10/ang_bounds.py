"""Bound weak angular radiation of the continuous reconstructed source.

For a centered cardinal spline B_p, its m-th derivative up to m=p+1
is the m-th finite difference of B_(p-m), interpreting B_-1 as a delta
measure. Positivity and unit integral of B give componentwise Fourier bounds
using the L1 norm of the coefficient difference. These are non-asymptotic
bounds on the model spline, not on unresolved physical wave components.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import c
from config import AH3D_PLASMA_COEFFICIENT_SI as FP2
from models.geomagnetic_field_3d import GYRO_MHZ_PER_T
from .angular import COVERAGE_LIMIT, ETA, load_source
from .maxwell import tensor


def difference_bounds(src):
    # Axis order s,u,v. Component order u,v,s. Rows m=1..p+1.
    orders = src.order+1
    values = np.empty((3, orders, 3))
    baseline = np.empty(3)
    scale = np.prod(src.steps)
    for i in range(3):
        vol = src.coefficients(i)
        norm = scale*sum(np.sum(abs(block)) for block in np.array_split(vol,max(1,len(vol)//8)))
        baseline[i] = norm
        for dim in range(3):
            pad = [(0,0)]*3
            pad[dim] = (orders,orders)
            cross_dim = (dim+1)%3
            blocks = max(1,int(np.ceil(vol.size/1_000_000)))
            values[dim,:,i] = 0.
            for block in np.array_split(vol,blocks,axis=cross_dim):
                diff = np.pad(block, pad)
                for m in range(1,orders+1):
                    diff = np.diff(diff, axis=dim)
                    values[dim,m-1,i] += scale*np.sum(abs(diff))
            # Small conservative allowance for subtractive cancellation.
            m = np.arange(1,orders+1)
            values[dim,:,i] += np.finfo(float).eps * (2**m*(m+8))*norm
    return baseline, values


def projection_bound(freq, ne, b):
    """Global radial index, energy Jacobian and unit radial flux bounds.

    Let n(mu) be either AH phase index and mu=cos(theta_B). Birefringent
    normals preserve longitude about B. The ray direction has polar angle
    theta_g = theta_B - atan(n_theta/n). The returned J lower bound follows
    from dtheta_g/dtheta and sin(theta_g)/sin(theta_B), bounding n and
    its first two derivatives in mu analytically on the whole interval.
    """
    x = FP2*ne/freq**2
    y = 1.e6*GYRO_MHZ_PER_T*np.linalg.norm(b)/freq
    k0 = 2*np.pi*freq/c
    if not 0. <= x < 1.:
        raise ValueError("analytic directional bounds require an undercritical reference")
    a = .5*y*y/(1.-x)
    dmin = 1.-a-y
    dmax = 1.+y
    if not 0. <= x < dmin:
        raise ValueError("analytic directional bounds require an undercritical reference")
    nmin = np.sqrt(1.-x/dmin)
    nmax = np.sqrt(1.-x/dmax)
    if y != 0.:
        h = y*y-2*a*a
        if h <= 0.:
            raise ValueError("analytic directional bounds require y² > 2a²")
        dp = 2*a+y*y/np.sqrt(h)
        dpp = 2*a+max((h+6*a*a)/a, y**4/(h*a))
        nprime = .5*x*dp/(nmin*dmin*dmin)
        nsecond = (x*(dpp/dmin**2+2*dp*dp/dmin**3)+2*nprime**2)/(2*nmin)
    else:
        nprime = nsecond = 0.
    jlower = ((nmin-nprime)/np.hypot(nmax,nprime) *
             (1.- nmax*(nprime+nsecond)/nmin**2))
    if nmin <= nprime or not jlower > 0.:
        raise ValueError("analytic modal energy-sphere Jacobian lower bound is nonpositive")
    skew = np.arctan(nprime/nmin)
    lo, _, hi = np.linalg.eigvalsh(tensor(freq,ne,b,0.))
    emax2 = 2*ETA/nmin*(1+((hi-lo)/(2*lo))**2)
    # Both outgoing sheets contribute to the modal sum. This coefficient is per mode.
    scale = (k0/(4*ETA))**2 * (k0*nmax/(2*np.pi))**2 * emax2 / jlower
    return scale, k0*nmin, k0*nmax, skew, jlower


def source_bound(base, diff, detuning):
    """Componentwise spectral bounds for any specified lower detunings |q_i h_i|."""
    orders = 1.+np.arange(diff.shape[1])
    q = np.asarray(detuning)
    positive = q > 0
    inverse = np.full_like(q, np.inf, dtype=float)
    np.divide(1., q, out=inverse, where=positive)
    with np.errstate(invalid="ignore", over="ignore"):
        remainder = np.where(positive[...,None,None], diff*inverse[...,None,None]**orders[:,None], np.inf)
    return np.minimum(base, np.min(remainder, axis=(-3,-2)))


def scaled_sector(base, diff, scale, threshold, mode_count=2):
    upper = source_bound(base,diff,threshold)
    return float(mode_count*scale*np.sum(upper**2))


def sampled_evidence(src, data, base, diff, scale):
    grid_report = {}
    for group in ("global","quadrature","circle","azcut"):
        k = data[f"{group}_wavevector_rad_m"]
        p = data[f"{group}_power_W_sr"]
        band = data[f"{group}_resolved_band"]
        detuning = abs((k-src.carrier)[..., [2,0,1]])*src.steps
        upper = scale*np.sum(source_bound(base,diff,detuning)**2,axis=-1)
        # Keep tiny floating variation in the numerical NUFFT out of the test.
        surplus = np.maximum(0.,p-upper)
        worst = float(np.max(surplus))
        if worst > 2.e-9*np.max(p)+1.e-30:
            raise ArithmeticError(f"continuous spline upper bound violated by {worst} W/sr")
        grid_report[group] = dict(max_unresolved_bound_W_sr=float(
                np.max(np.sum(np.where(band,0.,upper),axis=-1))),
                max_unresolved_estimate_W_sr=float(np.max(np.sum(
                    np.where(band,0.,p),axis=-1))),
                largest_sample_above_bound_W_sr=worst)
    return grid_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("angular",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    src, meta = load_source(args.source)
    base, diff = difference_bounds(src)
    scale, klow, khigh, skew, jlower = projection_bound(
        float(meta["freq_hz"]),float(meta["ne_m3"]),meta["b_local_T"])
    ir = json.loads(args.angular.with_suffix(".json").read_text())
    peak = ir["peak"]["total_W_sr"]
    # For a point beyond the demonstrated band's threshold, at least one
    # component violates the threshold. Cover all possibilities analytically.
    eye = np.eye(3)
    unknown = max(scaled_sector(base,diff,scale,ii*COVERAGE_LIMIT*np.pi) for ii in eye)
    back_detuning = max(0.,src.carrier[2]-khigh*np.sin(skew))*src.steps[0]
    backward = scaled_sector(base,diff,scale,eye[0]*back_detuning)
    def belt(theta_deg):
        # If g lies theta_deg or more from either pole, k_t has a lower bound.
        tangent = max(0.,klow*np.sin(max(0.,np.deg2rad(theta_deg)-skew))
                      - np.linalg.norm(src.carrier[:2]))
        return max(scaled_sector(base,diff,scale,eye[i]*tangent*src.steps[i]/np.sqrt(2))
                   for i in (1,2))
    side = belt(45.)
    # g_s <= cos(5°) is covered by the [5°,90°] forward belt and the rear hemisphere.
    away = max(belt(5.),backward)
    def entry(upper, area_sr):
        return dict(max_W_sr=upper,max_dB_relative_peak=float(10*np.log10(upper/peak)) if upper>0 else None,
                    max_integrated_W=upper*area_sr)
    conditional = dict(
        unresolved_band=entry(unknown,4*np.pi),rear_hemisphere=entry(backward,2*np.pi),
        transverse_belt_45_to_135deg=entry(side,4*np.pi*np.cos(np.pi/4)),
        outside_forward_5deg=entry(away,2*np.pi*(1+np.cos(np.deg2rad(5.)))))
    with np.load(args.angular,allow_pickle=False) as data:
        sampled = sampled_evidence(src,data,base,diff,scale)
        jac_min_sampled = float(np.min(data["quadrature_jacobian"]))
    assert jac_min_sampled >= jlower
    result = dict(polarization_L1_V_m_times_m3=base.tolist(),
                  dimensionless_derivative_L1_suv_order_component=diff.tolist(),
                  energy_direction_jacobian_lower_bound=float(jlower),
                  sampled_minimum_jacobian=jac_min_sampled,
                  skew_abs_upper_deg=float(np.rad2deg(skew)),
                  upper_bounds=conditional, sampled_verification=sampled,
                  reference_model="quintic continuous interpolation and frozen lossless exterior only")
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(conditional,indent=2))


if __name__=="__main__":
    main()
