"""Two-arm curved-section O-mode PE with spatially variable paraxial diffraction.

K=J k_s is expanded to second order in transverse momentum at the central ray
of each arm. The Gaussian bundle carries the joint quadratic part in (q,p).
The residual operator uses (g·P+P·g)/2 + P_i D_ij P_j/2 in flux coordinates.
"""
import argparse
import json

import numpy as np
from numpy.polynomial.hermite import hermgauss

from .bubble_pe import ROOT, DIR, correction, hermite, modes, potential, propagate
from .bubble_transfer import gaussian, kernel
from .link import F0, fetch


def mixed_operator(d,tag,inv,x,w,g,D,stride):
    """Hermitian residual drift and diffraction on the Gaussian-weighted grid."""
    T=np.sqrt(w[:,None]/np.sqrt(np.pi))*hermite(x,len(x))
    ladder=np.diag(np.sqrt(np.arange(1,len(x))*.5),1)
    diff=T@(ladder-ladder.T)@T.T
    grid=np.stack(np.meshgrid(x,x,indexing='ij'),axis=-1)
    z=d[tag+'_curvature_rad_m2'].real
    dp=d[tag+'_tangent_rad_m']-np.einsum('nij,nj->ni',d['basis'][:,:2],d[tag+'_k_rad_m'])
    ramp=z@np.linalg.inv(inv)
    def evolve(co,index,ds):
        i=index*stride
        slope=grid@ramp[i].T+dp[i]
        h=-1j*inv[i]
        fu,fv=np.moveaxis(g[i],-1,0)
        uu,uv,vv=D[i,...,0,0],D[i,...,0,1],D[i,...,1,1]
        def p(f,j):
            return slope[...,j]*f+h[0,j]*(diff@f)+h[1,j]*(f@diff.T)
        def apply(f):
            a,b=p(f,0),p(f,1)
            return .5*(fu*a+fv*b+p(fu*f+uu*a+uv*b,0)+p(fv*f+uv*a+vv*b,1))
        y=T@co@T.T
        term=y
        for k in range(1,25):
            term=(1j*ds/k)*apply(term)
            y=y+term
            if np.max(abs(term))<3.e-16:
                break
        else:
            raise ArithmeticError('PE transverse operator did not converge')
        return T.T@y@T
    return evolve


def arm(d,tag,n,jet,stride,spatial=False):
    x,w=hermgauss(n)
    inv,U=modes(d,tag)
    V,diag,g,D=potential(d,inv,x,jet,medium=tag,mixed=True)
    transport=None if spatial else mixed_operator(d,tag,inv,x,w,g,D,stride)
    sl=slice(None,None,stride)
    co=propagate(d['s_km'][sl]*1000,U[sl],V[sl],x,w,transport=transport)
    error=np.max(abs(np.sum(abs(co)**2,axis=(1,2))-1.))
    top=(np.arange(n)[:,None]>=n-2)|(np.arange(n)[None,:]>=n-2)
    assert error<1.e-8 and np.isfinite(co).all()
    stats=dict(norm_error=error,top_power=np.max(np.sum(abs(co[:,top])**2,axis=1)),
               exit_norm=np.sqrt(max(0.,2.-2.*co[-1,0,0].real)),
               root_error=np.max(abs(diag[:,1])),metric_min=np.min(diag[:,2]))
    return inv[sl],co,stats


def extend(d,pe):
    extra=fetch(ROOT/'beams/expanded.npz')
    s=extra['s_km']
    start,stop=np.searchsorted(s,d['s_km'][[0,-1]])
    np.testing.assert_array_equal(s[start:stop+1],d['s_km'])
    out=dict(s_km=s)
    for tag,prefix in (('A','A_'),('B','')):
        inv,U=modes(extra,tag)
        np.testing.assert_allclose(inv[start:stop+1],pe[prefix+'inverse_L'],rtol=1e-11,atol=1e-15)
        base=pe[prefix+'coef']
        n=base.shape[-1]
        x,w=hermgauss(n)
        co=np.zeros((len(s),n,n),complex)
        co[:start,0,0]=1.
        co[start:stop+1]=base
        co[stop:]=propagate(s[stop:]*1.e3,U[stop:],np.zeros((len(s)-stop,n,n)),x,w,initial=base[-1])
        assert np.max(abs(np.sum(abs(co)**2,axis=(1,2))-1))<1.e-8
        out[prefix+'inverse_L']=inv
        out[prefix+'coef']=co
    return out


def solve(df,n,jet,stride,spatial,name):
    sub=f'df{df:+d}' if df else ''
    port=ROOT/'beams'/sub
    data=fetch(port/'main.npz')
    assert data['frequency_hz']==F0+df
    assert (len(data['s_km'])-1)%stride==0
    pe={'s_km':data['s_km'][::stride]}
    stamp=dict(order=n,jet_m=jet,stride=stride,frequency_offset_Hz=df,spatial_only=spatial)
    h=[]
    for tag,prefix in (('A','A_'),('B','')):
        inv,co,stats=arm(data,tag,n,jet,stride,spatial)
        pe[prefix+'coef']=co
        pe[prefix+'inverse_L']=inv
        a=np.arange(-20000.,20000.1,125.)
        q=np.stack(np.meshgrid(a,a,indexing='ij'),axis=-1)
        field=gaussian(data,tag).sample(q)*correction(data,pe,-1,q,tag=tag)
        H=kernel(data,tag,port).project(q,field,125.**2)
        stats.update(power_mW=abs(H)**2*1000,phase_deg=np.angle(H,deg=True))
        h.append(H)
        stamp[tag]=stats
        print(df,tag,stats,flush=True)
    stamp.update(loss_change_dB=-20*np.log10(abs(h[1]/h[0])),
                 phase_change_deg=np.angle(h[1]/h[0],deg=True))
    dest=DIR/sub
    dest.mkdir(parents=True,exist_ok=True)
    if name=='main' and (stride!=1 or spatial):
        raise ValueError('reserved production output')
    (dest/(name+'.json')).write_text(json.dumps(stamp,indent=2),encoding='utf8')
    np.savez_compressed(dest/(name+'.npz'),**pe)
    if df==0 and name=='main':
        np.savez_compressed(dest/'expanded.npz',**extend(data,pe))
    print('loss/phase',stamp['loss_change_dB'],stamp['phase_change_deg'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--order', type=int,default=32)
    parser.add_argument('--jet',type=float,default=7.8125)
    parser.add_argument('--stride',type=int,default=1)
    parser.add_argument('--df',type=int,nargs='+',default=[0])
    parser.add_argument('--spatial',action='store_true')
    parser.add_argument('--name',default='main')
    a=parser.parse_args()
    for df in a.df:
        solve(df,a.order,a.jet,a.stride,a.spatial,a.name)
