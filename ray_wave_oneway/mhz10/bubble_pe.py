"""Shared O-mode Hermite operators for the two-arm 10 MHz bubble PE.

Use section power coordinates and exp(-i omega t). The production entry point
is bubble_pair. This module's optional contrast-only control keeps the A beam
quadratic and propagates B using a spatial potential difference.
"""
import argparse
import json
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.constants import c

from .link import OUTPUT, PORTS, F0, engines, fetch, source_rx
from .ray_engine import GYRO_MHZ_PER_T

ROOT = OUTPUT/'bubble'
DIR = ROOT/'pe'


def hermite(x, n):
    """H_j/sqrt(2**j j!), orthonormal for exp(-x**2)/sqrt(pi)."""
    a = np.empty(np.shape(x)+(n,), float)
    a[...,0] = 1.
    if n > 1:
        a[...,1] = np.sqrt(2.)*x
    for j in range(2,n):
        a[...,j] = np.sqrt(2./j)*x*a[...,j-1]-np.sqrt((j-1.)/j)*a[...,j-2]
    return a


def correction(data, pe, index, uv_m, gradient=False, tag='B'):
    """Multiplier for the selected Gaussian and its transverse gradient."""
    if tag not in ('A','B'):
        raise ValueError(tag)
    if tag=='A' and 'A_coef' not in pe:
        if 'coef' not in pe:
            raise ValueError('missing PE modal data')
        value=np.ones(np.asarray(uv_m).shape[:-1],complex)
        return (value,np.zeros(value.shape+(2,),complex)) if gradient else value
    prefix='A_' if tag=='A' else ''
    inv = pe[prefix+'inverse_L'][index]
    q = np.asarray(uv_m)-data[tag+'_center_m'][index]
    x = np.einsum('...ij,...j->...i',inv,q)
    co = pe[prefix+'coef'][index]
    n = co.shape[-1]
    a,b = (hermite(t,n) for t in np.moveaxis(x,-1,0))
    def product(left,right):
        return np.einsum('...i,...ij,...j->...',left,co,right,optimize=True)
    z = product(a,b)
    if not gradient:
        return z
    def deriv(h):
        return np.concatenate((h[...,:1]*0,h[...,:-1]*np.sqrt(2*np.arange(1,n))),axis=-1)
    d = np.stack((product(deriv(a),b),product(a,deriv(b))),axis=-1)
    return z, np.einsum('...i,...ij->...j',d,inv)


def sqrt_spd(a):
    w,v = np.linalg.eigh(a)
    assert w.min()>0.
    return (v*np.sqrt(w)[...,None,:]) @ v.swapaxes(-1,-2)


def modes(data, tag='B'):
    """Rotations between normalized Hermite bases transported by a real canonical map."""
    tx,_ = source_rx(float(data['frequency_hz']),fetch(PORTS/'geometry.npz'))
    m = data[tag+'_matrix']
    iz = sqrt_spd(data[tag+'_curvature_rad_m2'].imag)
    a = m[:,:2,:2]+m[:,:2,2:]@tx.curvature_rad_m2.conj()
    unit = iz@a@np.linalg.inv(sqrt_spd(tx.curvature_rad_m2.imag))
    assert np.max(abs(unit@unit.conj().transpose(0,2,1)-np.eye(2))) < 1.e-8
    return iz,unit


def forward_root(engine, r, p_t, normal, frequency=F0, frame=None):
    """Solve k_s^2+|p|^2 = k0^2 Re(n_O^2), with the ray kernel's lossy Booker sheet."""
    ne,nu,B = engine.sample(r)
    X = engine.plasma_coefficient*ne/frequency**2
    y = B*(GYRO_MHZ_PER_T*1.e6/frequency)
    pb = (y*p_t).sum(axis=-1)
    z = (y*normal).sum(axis=-1)
    yy = (y*y).sum(axis=-1)
    w = 1.+1j*nu/(2*np.pi*frequency)
    k0 = 2*np.pi*frequency/c
    pp = (p_t*p_t).sum(axis=-1)
    ks = np.full(X.shape,k0)
    for _ in range(10):
        ell = (pb+ks*z)**2/(pp+ks**2)
        t = yy-ell
        d = w-X
        n2 = 1.-X/(w+2*ell*d/(t+np.sqrt(t*t+4*ell*d*d)))
        v = k0*k0*n2.real-pp
        if np.min(v)<=0:
            raise ArithmeticError('O port near cutoff in transverse quadrature')
        nxt = np.sqrt(v)
        if np.max(abs(nxt-ks))<3.e-15:
            if frame is not None:
                # Implicit derivatives of G=|k|²-k0² Re(n²) on the forward O sheet.
                vec=np.einsum('...ij,...j->...i',frame,p_t+nxt[...,None]*normal)
                gyro=np.einsum('...ij,...j->...i',frame,y)
                den=pp+nxt**2
                dl=2*((pb+nxt*z)[...,None]*gyro-ell[...,None]*vec)/den[...,None]
                h=np.sqrt(t*t+4*ell*d*d)
                dh=(2*d*d-t)/h
                f=w+(h-t)/(2*d)
                df=(1+dh)/(2*d)
                d2f=(1-dh*dh)/(2*d*h)
                n1=k0*k0*(X*df/f**2).real
                n2p=k0*k0*(X*(d2f-2*df*df/f)/f**2).real
                grad=2*vec-n1[...,None]*dl
                slope=-grad[...,:2]/grad[...,2:]
                # Contract the Hessian on the two tangent vectors (e_i, dk_s/dp_i).
                gy,kt,lt=[a[...,:2]+slope*a[...,2:] for a in (gyro,vec,dl)]
                outer=lambda a,b: a[...,None]*b[...,None,:]
                I=np.eye(2)+outer(slope,slope)
                hess_l=2*(outer(gy,gy)-ell[...,None,None]*I-
                          outer(kt,lt)-outer(lt,kt))/den[...,None,None]
                hess=2*I-n1[...,None,None]*hess_l-n2p[...,None,None]*outer(lt,lt)
                return nxt,slope,-hess/grad[...,2,None,None]
            return nxt
        ks = nxt
    raise ArithmeticError('longitudinal O root did not converge')


def potential(data, inv, nodes, step_m, start=0, stop=None, moving=False, medium='contrast',
              mixed=False):
    """Remove the central jet from the bubble contrast or the full A/B index."""
    if medium not in ('contrast','A','B'):
        raise ValueError('unknown PE medium')
    tag = 'A' if medium == 'A' else 'B'
    clear, foam = engines()
    s = data['s_km']*1e3
    axis = data['basis']
    curvature = np.einsum('nij,nj->ni',axis[:,:2],np.gradient(axis[:,2],s,axis=0,edge_order=2))
    n = len(nodes)
    xi = np.stack(np.meshgrid(nodes,nodes,indexing='ij'),axis=-1).reshape(-1,2)
    # Fourth-order central differentiation of K for the reference ray.
    t = np.arange(-2,3.)
    stencil = np.stack(np.meshgrid(t,t,indexing='ij'),axis=-1).reshape(-1,2)*step_m
    one = np.array([1,-8,0,8,-1])/(12.*step_m)
    two = np.array([-1,16,-30,16,-1])/(12.*step_m**2)
    j = slice(start,stop)
    indices = np.arange(len(s))[j]
    out = np.empty((len(indices),n,n))
    if mixed:
        if moving or medium=='contrast':
            raise ValueError('the paired operator uses a fixed central wavevector')
        M=data[tag+'_matrix']
        # In a moving normal section dq/ds=-K_p, dp/ds=K_q for K=J k_s.
        # Take the quadratic part already propagated by the discrete ray bundle.
        step=M[1:]@np.linalg.inv(M[:-1])
        ident=np.eye(4)
        rate=(2/np.diff(s))[:,None,None]*((step-ident)@np.linalg.inv(step+ident))
        H=np.concatenate((rate[:,2:],-rate[:,:2]),axis=1)
        H=.5*(H+H.transpose(0,2,1))
        jet2=np.concatenate((H[:1],.5*(H[:-1]+H[1:]),H[-1:]))
        hqq,hqp,hpp=jet2[:,:2,:2],jet2[:,:2,2:],jet2[:,2:,2:]
        first=np.empty(out.shape+(2,))
        second=np.empty(out.shape+(2,2))
    diagnostics = []
    for offset in range(0,len(indices),32):
        ii = indices[offset:offset+32]
        e = axis[ii]
        R = data[tag+'_ray_km'][ii]
        q_c = 1.e3*np.einsum('nij,nj->ni',e[:,:2],R-data['origin_km'][ii])
        q = data[tag+'_center_m'][ii,None,:]+xi@np.linalg.inv(inv[ii]).transpose(0,2,1)
        dq = np.concatenate((q-q_c[:,None,:],np.broadcast_to(stencil,(len(ii),25,2))),axis=1)
        xyz = R[:,None,:]+(dq*.001)@e[:,:2]
        jac = 1.-np.einsum('ni,nji->nj',curvature[ii],dq+q_c[:,None,:])
        assert np.min(jac)>.5
        normal = e[:,None,2,:]
        k = data[tag+'_k_rad_m'][ii,None,:]
        tangent = k-(k*normal).sum(axis=-1,keepdims=True)*normal
        if moving:
            tangent = tangent+dq@data[tag+'_curvature_rad_m2'][ii].real@e[:,:2]
        kb = forward_root(clear if tag == 'A' else foam,xyz,tangent,normal,float(data['frequency_hz']),
                          e[:,None] if mixed else None)
        if mixed:
            kb,dp,dpp=kb
            dp*=jac[...,None]
            dpp*=jac[...,None,None]
            rows=slice(offset,offset+len(ii))
            first[rows]=(dp[:,:-25]-dp[:,[-13]]-dq[:,:-25]@hqp[ii]).reshape(-1,n,n,2)
            second[rows]=(dpp[:,:-25]-hpp[ii,None]).reshape(-1,n,n,2,2)
        ka = forward_root(clear,xyz,tangent,normal,float(data['frequency_hz'])) if medium == 'contrast' else 0.
        val = jac*(kb-ka)
        f = val[:,-25:].reshape(-1,5,5)
        c0 = f[:,2,2]
        grad = np.stack((f[:,:,2]@one,f[:,2,:]@one),axis=-1)
        d2 = np.stack((f[:,:,2]@two,f[:,2,:]@two),axis=-1)
        mix = one@f@one
        if mixed:
            d2=np.diagonal(hqq[ii],axis1=1,axis2=2)
            mix=hqq[ii,0,1]
        x = dq[:,:-25]
        jet = c0[:,None]+np.sum(x*(grad[:,None,:]+.5*x*d2[:,None,:]),axis=-1)
        jet += mix[:,None]*x[:,:,0]*x[:,:,1]
        out[offset:offset+len(ii)] = (val[:,:-25]-jet).reshape(-1,n,n)
        diagnostics.append(np.c_[c0,kb[:,-13]-(k*normal).sum(axis=-1).ravel(),jac.min(axis=1)])
    diag = np.concatenate(diagnostics)
    if np.max(abs(diag[:,1]))>1.e-7:
        raise ValueError(f'central wavenumber mismatch {np.max(abs(diag[:,1])):g}')
    return (out,diag,first,second) if mixed else (out,diag)


def spin(co,h):
    """Second quantization of a skew-Hermitian 2 by 2 infinitesimal rotation."""
    i = np.arange(len(co))
    y = (i[:,None]*h[0,0]+i[None,:]*h[1,1])*co
    strength = np.sqrt(i[1:,None]*i[None,1:])
    y[1:,:-1] += h[0,1]*strength*co[:-1,1:]
    y[:-1,1:] += h[1,0]*strength*co[1:,:-1]
    return y


def propagate(s, unit, potential, nodes, weights, *, transport=None, initial=None):
    n = len(nodes)
    tr = np.sqrt(weights[:,None]/np.sqrt(np.pi))*hermite(nodes,n)
    np.testing.assert_allclose(tr.T@tr,np.eye(n),atol=5e-14)
    co = np.zeros((len(s),n,n),complex)
    if initial is None:
        co[0,0,0] = 1.
    else:
        co[0]=initial
    trn = unit[1:]@unit[:-1].conj().transpose(0,2,1)
    assert np.max(abs(trn-np.eye(2)))<.4
    w,v = np.linalg.eigh((trn-trn.conj().transpose(0,2,1))/(2j))
    generators = (v*(1j*np.arcsin(w))[:,None,:])@v.conj().transpose(0,2,1)
    for i,(ds,h) in enumerate(zip(np.diff(s),generators)):
        a = tr.T@((tr@co[i]@tr.T)*np.exp(.5j*ds*potential[i]))@tr
        if transport is not None:
            a=transport(a,i,ds*.5)
        # Split only the unitary rotation when high orders see large Gouy increments.
        reps = max(1,int(np.ceil(2*(n-1)*np.max(abs(np.arcsin(w[i])))/.7)))
        for _ in range(reps):
            term = a
            for m in range(1,17):
                term = spin(term,h)/(m*reps)
                a = a+term
                if np.max(abs(term))<1.e-16:
                    break
        if transport is not None:
            a=transport(a,i+1,ds*.5)
        co[i+1] = tr.T@((tr@a@tr.T)*np.exp(.5j*ds*potential[i+1]))@tr
    return co


def run(order, jet_m, stride, name, moving=False,df=0):
    if name in ('main','expanded'):
        raise ValueError('use bubble_pair to produce the two-arm field')
    part=f'df{df:+d}' if df else ''
    dest = DIR/part
    dest.mkdir(exist_ok=True,parents=True)
    d = fetch(ROOT/'beams'/part/'main.npz')
    assert float(d['frequency_hz']) == F0+df
    inv,unit = modes(d)
    g,w = hermgauss(order)
    v,diag = potential(d,inv,g,jet_m,moving=moving)
    s = d['s_km']*1000
    j = slice(None,None,stride)
    coef = propagate(s[j],unit[j],v[j],g,w)
    norm = np.sum(abs(coef)**2,axis=(1,2))
    correction_norm = np.sqrt(np.sum(abs(coef[:,1:,:])**2,axis=(1,2))+
                              np.sum(abs(coef[:,0,1:])**2,axis=1)+abs(coef[:,0,0]-1)**2)
    high = (np.arange(order)[:,None]>=order-2)|(np.arange(order)[None,:]>=order-2)
    checks = dict(order=order, jet_m=jet_m, stride=stride, moving=moving,
                  central_contrast_phase_rad=float(np.trapezoid(diag[:,0],s)),
                  max_ks_error_rad_m=float(np.max(abs(diag[:,1]))),
                  min_metric=float(diag[:,2].min()),max_power_error=float(np.max(abs(norm-1))),
                  max_high_power=float(np.max(np.sum(abs(coef[:,high])**2,axis=1))),
                  max_change_norm=float(correction_norm.max()),end_change_norm=float(correction_norm[-1]),
                  overlap=[float(coef[-1,0,0].real),float(coef[-1,0,0].imag)])
    print(json.dumps(checks),flush=True)
    assert checks['max_power_error']<1.e-8
    np.savez_compressed(dest/(name+'.npz'),s_km=d['s_km'][j],inverse_L=inv[j],coef=coef,
                        contrast_rad_m=diag[j,0],correction_norm=correction_norm)
    (dest/(name+'.json')).write_text(json.dumps(checks,indent=2),encoding='utf8')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--order',type=int,default=16)
    p.add_argument('--jet-m',type=float,default=125.)
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--name',default='contrast')
    p.add_argument('--moving',action='store_true')
    p.add_argument('--df',type=int,nargs='+',default=[0])
    args = p.parse_args()
    for df in args.df:
        run(args.order,args.jet_m,args.stride,args.name,args.moving,df)
