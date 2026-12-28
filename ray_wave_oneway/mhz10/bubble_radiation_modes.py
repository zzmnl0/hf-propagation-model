"""Transverse transforms that retain the solved PE modes before convergence truncation."""
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from .bubble_pe import hermite
from .link import F0, engines, fetch
from .maxwell import flux, tensor
from .scene import BUBBLE


def multi_index(order):
    return [(a, n - a) for n in range(order + 1) for a in range(n + 1)]


def multiplication_by_x(p, axis):
    q = np.swapaxes(p, axis, -1)
    t = np.arange(1, q.shape[-1])
    r = np.zeros_like(q)
    r[..., 1:] = np.sqrt(t / 2) * q[..., :-1]
    r[..., :-1] += np.sqrt(t / 2) * q[..., 1:]
    return np.swapaxes(r, axis, -1)


def multiplied_modes(p, order, axis):
    out = [p]
    if order:
        out.append(np.sqrt(2.) * multiplication_by_x(p, axis))
    for j in range(2, order + 1):
        out.append(np.sqrt(2./j) * multiplication_by_x(out[-1], axis) -
                   np.sqrt((j-1.)/j) * out[-2])
    return out


def multiply_factor(co, factor, degree):
    """Exact multiplication of the complete PE polynomial by the fitted factor."""
    n = co.shape[-1]
    p = np.pad(co, [(0, 0), (0, degree), (0, degree)])
    out = np.zeros((*p.shape, 3), complex)
    ix = {v: i for i, v in enumerate(multi_index(degree))}
    for i, pu in enumerate(multiplied_modes(p, degree, 1)):
        for j, puv in enumerate(multiplied_modes(pu, degree - i, 2)):
            out += puv[..., None] * factor[:, ix[i, j], None, None]
    assert out.shape[1] == n + degree
    return out


def rotate_modes(co, U, last, archive):
    """Apply the Hermite rotation independently in each conserved total order."""
    width = co.shape[1]
    change = np.ones((len(co), 1, 1), complex)
    index = 0
    for n in range(last + 1):
        if n:
            previous = change
            change = np.zeros((len(co), n + 1, n + 1), complex)
            j = np.arange(1, n+1)
            fac = np.sqrt(j[:, None]/j)
            dec = np.sqrt(j[::-1, None]/j)
            change[:, 1:, 1:] = U[:, 0,0,None,None] * fac * previous
            change[:, :-1, 1:] += U[:, 1,0,None,None] * dec * previous
            change[:, 1:, 0] = U[:, 0,1,None] * np.sqrt(j/n) * previous[:, :, 0]
            change[:, :-1, 0] += U[:, 1,1,None] * np.sqrt(j[::-1]/n) * previous[:, :, 0]
        i = np.arange(max(0, n-width+1), min(n,width-1)+1)
        archive[:, index:index+n+1] = change[:, :, i] @ co[:, i, n-i]
        index += n+1


def gaussian_transform(curvature, scale):
    """Fourier transform of a chirped Hermite basis with positive phase convention."""
    cov = np.linalg.inv(np.eye(2) - 1j*curvature)
    eig, axes = np.linalg.eigh(cov.real)
    angular = (axes * np.sqrt(eig)[:, None, :]) @ axes.swapaxes(-1,-2)
    rotation = 1j * cov @ np.linalg.inv(angular)
    np.testing.assert_allclose(rotation @ rotation.conj().swapaxes(-1,-2),
                               np.broadcast_to(np.eye(2), rotation.shape), atol=3e-11)
    prefactor = 2*np.pi * np.sqrt(np.linalg.det(cov)) * np.linalg.det(scale)
    return angular, cov.imag, rotation, prefactor


def functions(x, n):
    values = np.empty((len(x), n+1))
    values[:, 0] = np.exp(-.5*x*x)
    if n:
        values[:, 1] = np.sqrt(2.) * x * values[:, 0]
    for j in range(2,n+1):
        values[:, j] = np.sqrt(2./j)*x*values[:, j-1] - np.sqrt((j-1.)/j)*values[:, j-2]
    return values


def build(input_path, pe_path, degree, archive_path, *, full=False, with_center=False):
    from .bubble_faces import field, scalar_and_grad

    d, pe = fetch(input_path), fetch(pe_path)
    for k in ("coef", "inverse_L", "A_coef", "A_inverse_L"):
        if k not in pe:
            raise ValueError(f"{pe_path} is missing paired PE data {k}")
    np.testing.assert_allclose(pe["s_km"], d["s_km"], rtol=0., atol=1e-11)
    s = 1000*d["s_km"]
    origin_km = np.array(BUBBLE["center_ecef_km"])
    basis = d["basis"]
    axes = basis[:, :2]
    origin = 1000*(d["origin_km"]-origin_km)
    r = origin + np.einsum("si,sij->sj", d["B_center_m"], axes)
    ref = np.linalg.norm(origin, axis=1).argmin()
    ii = np.arange(ref-3,ref+4)
    curve = CubicSpline(s[ii], origin[ii])
    s0 = minimize_scalar(lambda t: np.sum(curve(t)**2), method="bounded", bounds=(s[ii[0]],s[ii[-1]])).x
    u, _, vt = np.linalg.svd(CubicSpline(s[ii], basis[ii])(s0))
    control, bubble = engines()
    uv0 = -np.einsum("sij,sj->si", axes[ii], origin[ii])
    inc = np.linalg.norm(flux(field(d,"A",control,ii,uv0,pe)),axis=-1)
    s_inc = float(CubicSpline(s[ii],inc)(s0))
    n0, _, b0 = control.sample(origin_km)
    scale = np.linalg.inv(pe["inverse_L"])
    C = d["B_curvature_rad_m2"]
    scaled = scale.swapaxes(-1,-2) @ C @ scale
    np.testing.assert_allclose(scaled.imag, np.broadcast_to(np.eye(2),scaled.shape), atol=1e-9)
    angular, imag, rotation, prefactor = gaussian_transform(scaled.real, scale)
    jac0 = np.sum(CubicSpline(s,r)(s,1)*basis[:,2],axis=-1)
    jac2 = np.einsum("sij,sj->si", CubicSpline(s,axes)(s,1), basis[:,2])
    p, phase = d["B_tangent_rad_m"], d["B_action_rad"]
    normal = np.sum(flux(d["B_pol"])*basis[:,2],axis=-1)
    assert np.min(normal)>0. and s_inc>0.
    center_pol = d["B_pol"][:, :3]/np.sqrt(normal[:,None])
    n = pe["coef"].shape[-1]
    last = 2*(n-1)+degree if full else 24
    index = multi_index(last)
    outpath = Path(archive_path)
    out = np.lib.format.open_memmap(outpath, mode="w+", dtype=np.complex128,
                                     shape=(len(s),len(index),3))
    if with_center:
        center_path = outpath.with_name(outpath.stem+"_center.npy")
        alt = np.lib.format.open_memmap(center_path, mode="w+", dtype=np.complex128,
                                         shape=(len(s),len(multi_index(24)),3))
    nodes, weight = hermgauss(12)
    grid = np.column_stack([q.ravel() for q in np.meshgrid(nodes,nodes,indexing="ij")])
    w = np.outer(weight,weight).ravel()/np.pi
    w1 = w*np.exp(.5*np.sum(grid**2,axis=-1))
    hu, hv = [hermite(coord,degree+1) for coord in grid.T]
    sampling = np.column_stack([hu[:,i]*hv[:,j] for i,j in multi_index(degree)])
    err, refpower = np.zeros(4), np.zeros(4)
    exposure = np.zeros(len(s))
    pol_error, pol_weight = 0., 0.
    minjac, fallback_count, fallback_fraction, fallback_amplitude = 1., 0, 0., 0.
    stored_high_weight, full_weight = 0., 0.
    total = np.arange(n+degree)
    past = total[:,None]+total[None,:] > 24
    for begin in range(0,len(s),32):
        end = min(begin+32,len(s))
        ids = np.arange(begin,end)
        delta = np.einsum("xj,sij->sxi",grid,scale[ids])
        uv = d["B_center_m"][ids,None]+delta
        xyz = origin_km+(r[ids,None]+delta @ axes[ids])*.001
        jac = jac0[ids,None]+np.einsum("sxi,si->sx",delta,jac2[ids])
        minjac = min(minjac,jac.min())
        eps = tensor(F0,*reorder(bubble.sample(xyz)))-tensor(F0,*reorder(control.sample(xyz)))
        scalar, grad, p_gauss, amp0 = scalar_and_grad(d,"B",ids[:,None],uv,pe)
        eh = field(d,"B",bubble,ids[:,None],uv,pe)
        c = np.broadcast_to(center_pol[ids,None,:],eh[...,:3].shape).copy()
        pol = np.divide(eh[...,:3],scalar[...,None],out=c,where=abs(scalar[...,None])>1.e-30)
        mat = np.einsum("sxij,sxj->sxi",eps,pol)*jac[...,None]
        carrier = phase[ids,None]-d["A_action_rad"][ids,None]
        carrier = carrier+np.einsum("sxi,si->sx",delta,p[ids])
        carrier = carrier-np.einsum("sxi,si->sx",uv,d["A_tangent_rad_m"][ids])
        carrier = carrier+.5*np.einsum("sxi,sij,sxj->sx",delta,C[ids],delta)
        bamp = d["B_amplitude_sqrtW_m"][ids]*np.exp(-1j*phase[ids])
        envelope = scalar * np.exp(-1j*carrier)
        mod = abs(envelope / bamp[:,None])
        W = w[None,:]*mod**2
        least = np.einsum("xj,sx,xk->sjk",sampling,W,sampling,optimize=True)
        def fit_factor(values):
            rhs = np.einsum("xj,sx,sxc->sjc",sampling,W,values,optimize=True)
            coef = np.linalg.solve(least,rhs)
            return coef, np.einsum("xj,sjc->sxc",sampling,coef,optimize=True)
        src, prediction = fit_factor(mat)
        e2 = np.sum(abs(mat)**2,axis=-1)
        d2 = np.sum(abs(mat-prediction)**2,axis=-1)
        physical = (abs(bamp)**2*np.linalg.det(scale[ids]))[:,None]
        for i, metric in enumerate((np.broadcast_to(w,W.shape),W)):
            err[i] += np.sum(physical * metric * d2)
            refpower[i] += np.sum(physical * metric * e2)
            weight_l1 = (abs(bamp)*np.linalg.det(scale[ids]))[:,None]*w1
            if i:
                weight_l1 = weight_l1*mod
            err[i+2] += np.sum(weight_l1*np.sqrt(d2))
            refpower[i+2] += np.sum(weight_l1*np.sqrt(e2))
        exposure[ids] = np.sqrt(np.sum(physical*W*e2,axis=1))
        product = multiply_factor(pe["coef"][ids],src*bamp[:,None,None],degree)
        energy = np.sum(abs(product)**2,axis=-1)
        volume = np.linalg.det(scale[ids])
        stored_high_weight += np.sum(energy[:,past]*volume[:,None])
        full_weight += np.sum(energy*volume[:,None,None])
        rotate_modes(product,rotation[ids],last,out[begin:end])
        if with_center:
            mat0 = np.einsum("sxij,sj->sxi",eps,center_pol[ids])*jac[...,None]
            coef0,_ = fit_factor(mat0)
            rotate_modes(multiply_factor(pe["coef"][ids],coef0*bamp[:,None,None],degree),
                         rotation[ids],24,alt[begin:end])
            pol_error += np.sum(physical*W*np.sum(abs(mat-mat0)**2,axis=-1))
            pol_weight += np.sum(physical*W*e2)
            momentum = np.divide(grad,(1j*scalar)[...,None],out=p_gauss.astype(complex),
                                 where=(abs(scalar)>np.maximum(amp0*1e-8,1.e-30))[...,None]).real
            fallback = np.linalg.norm(momentum,axis=-1)>=.4*2*np.pi*F0/299792458.
            l1 = weight_l1*np.sqrt(e2)
            fallback_count += np.count_nonzero(fallback)
            fallback_fraction += l1[fallback].sum()
            if np.any(fallback):
                rel_amp = abs(scalar)/abs(scalar).max(axis=1,keepdims=True)
                fallback_amplitude = max(fallback_amplitude,rel_amp[fallback].max())
    assert minjac>0.
    out.flush()
    if with_center:
        alt.flush()
    model = dict(s_m=s,r_m=r,origin_km=origin_km,basis=basis,axis_index=ref,axis_path_km=s0*.001,
                 freeze_basis=u@vt,k_reference=d["B_k_rad_m"],group=d["B_group"],prefactor=prefactor,
                 action=phase,tangential=p,scale=scale,angular_map=angular,imaginary_covariance=imag,
                 rotated_coeff_path=str(outpath),mode_degree=last,degree=degree,fade_m=35000.,
                 minimum_volume_jacobian=minjac,central_contrast=exposure,ne_m3=n0,b_ecef_T=b0,
                 S_inc_W_m2=s_inc,factor_gaussian_rms=np.sqrt(err[0]/refpower[0]),
                 factor_actual_rms=np.sqrt(err[1]/refpower[1]),factor_gaussian_l1=err[2]/refpower[2],
                 factor_actual_l1=err[3]/refpower[3],modal_tail_24_rms=np.sqrt(stored_high_weight/full_weight))
    if with_center:
        model.update(center_polarization_source_rms=np.sqrt(pol_error/pol_weight),
                     gaussian_momentum_fallback_nodes=fallback_count,
                     gaussian_momentum_fallback_relative_amplitude=fallback_amplitude,
                     gaussian_momentum_fallback_source_l1_fraction=fallback_fraction/refpower[-1],
                     center_rotated_coeff_path=str(center_path))
    return model


def reorder(data):
    n, nu, b = data
    return n, b, nu


def self_check_modes():
    from numpy.polynomial.hermite_e import hermegauss

    rng = np.random.default_rng(53)
    co = rng.normal(size=(1,3,3)) + 1j*rng.normal(size=(1,3,3))
    factor = rng.normal(size=(1,6,3))
    c = multiply_factor(co,factor,2)
    G = np.array([[[.22,.29],[.29,-.31]]])
    scale = np.eye(2)[None]
    y, phi, U, K = gaussian_transform(G,scale)
    t = np.array([[.42,-.63]])
    last = 6
    mode = multi_index(last)
    rotated = np.empty((1,len(mode),3),complex)
    rotate_modes(c,U,last,rotated)
    hu, hv = [functions(v,last) for v in np.einsum("sij,sj->si",y,t).T]
    b = np.array([hu[0,i]*hv[0,j] for i,j in mode])
    transformed = (b @ rotated[0])*K[0]*np.exp(-.5j*t[0]@phi[0]@t[0])
    x, w = hermegauss(50)
    X,V = np.meshgrid(x,x,indexing="ij")
    z = np.stack((X,V),axis=-1)
    h = hermite(x,len(co[0]))
    exact_poly = h@co[0]@h.T
    f = np.stack([h[:,i,None]*h[None,:,j] for i,j in multi_index(2)],axis=-1)@factor[0]
    e = np.exp(1j*(.5*np.einsum("...i,ij,...j->...",z,G[0],z)+z@t[0]))
    exact = np.einsum("ij,ij,ij,ijc->c",np.outer(w,w),e,exact_poly,f)
    np.testing.assert_allclose(transformed,exact,atol=1e-10,rtol=2e-10)
    np.testing.assert_allclose(np.sum(abs(rotated)**2,axis=(0,1)),np.sum(abs(c)**2,axis=(0,1,2)),rtol=1e-13)
