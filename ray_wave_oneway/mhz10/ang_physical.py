"""Independent whole-sphere integration with the prescribed finite C2 body.

Only the slow response after division by the Gaussian and taper is interpolated.
Complex coefficients retain absolute phase. This tests angular reconstruction of
a resolved Maxwell field, not missing subgrid fields or real ionospheric clutter.
"""
import json
import numpy as np
from scipy.constants import c
from scipy.interpolate import make_interp_spline
from scipy.linalg import svd
from scipy.special import roots_legendre
from .angular import load_source, mode_fields, unit, ETA
from .ang_bounds import projection_bound
from .link import OUTPUT, BODY, SCALES
from .maxwell import tensor
from .window import taper

ANG = OUTPUT/'angular'
# Volume axes are s, u, v. Split precisely at all physical taper breakpoints.
PROFILES = [(BODY[i], SCALES[i], *( (3.5,4.) if i==2 else (2.6,3.) )) for i in (2,0,1)]


def profile(x, spec):
    centre, scale, lo, hi = spec
    t = (x-centre)/scale
    return np.exp(-t*t)*taper(t,lo,hi)


def compact(src):
    keep = [np.flatnonzero(profile(x,spec)>0) for x,spec in zip(src.axes,PROFILES)]
    nodes = [x[i] for x,i in zip(src.axes,keep)]
    sample = src.envelope[np.ix_(*keep)]
    # Sequential orthogonal compression. Errors are checked on the physical grid.
    core = sample
    factors = []
    for dim in range(3):
        v = np.moveaxis(core,dim,0)
        a,s,b = svd(v.reshape(len(v),-1),full_matrices=False,check_finite=False)
        r = np.count_nonzero(s > 1.e-11*s[0])
        factors.append(a[:,:r].copy())
        core = np.moveaxis((s[:r,None]*b[:r]).reshape(r,*v.shape[1:]),0,dim)
    return core, nodes, factors


def response(nodes, factors, degree):
    # The material shape is evaluated at each integration point. Its support
    # edges have two continuous derivatives even for a quintic slow response.
    def axis(x, u, spec):
        g=profile(x,spec)
        slow=make_interp_spline(x,u/g[:,None],k=degree)
        return lambda t: profile(t,spec)[:,None]*slow(t)
    return [axis(n,u,spec) for n,u,spec in zip(nodes,factors,PROFILES)]


def crosscheck(src, core, basis, projection, peak):
    keep=[np.flatnonzero(profile(x,spec)>0) for x,spec in zip(src.axes,PROFILES)]
    a=[f(x[j]) for f,x,j in zip(basis,src.axes,keep)]
    l1=scale=0.
    for start in range(0,len(a[0]),10):
        part = a[0][start:start+10]
        p = np.einsum('abcj,ia,kb,lc->iklj',core,part,a[1],a[2],optimize=True)
        truth=src.envelope[np.ix_(keep[0][start:start+10],*keep[1:])]
        l1 += np.linalg.norm(p-truth,axis=-1).sum()
        scale += np.linalg.norm(truth,axis=-1).sum()
    bound=2.*projection*(l1*np.prod(src.steps))**2
    return dict(relative_l1=float(l1/scale), sampled_difference_ceiling_dBr=float(10.*np.log10(bound/peak)))


def fourier(x, spec, k, basis, order):
    centre, scale, lo, hi = spec
    cuts=np.unique(np.r_[x,centre+scale*np.array([-hi,-lo,lo,hi])])
    h=np.diff(cuts)[:,None]*.5
    t,w=roots_legendre(order)
    points=(.5*(cuts[:-1]+cuts[1:])[:,None]+h*t).ravel()
    modes=(h*w).ravel()[:,None]*basis(points)
    result=np.empty((k.size,modes.shape[-1]),complex)
    for first in range(0,k.size,256):
        region=slice(first,first+256)
        result[region]=np.exp(-1j*np.outer(k[region],points))@modes
    return result


def integrate(core, nodes, basis, detuning, order):
    v = [fourier(n,spec,q,f,order) for n,spec,q,f in zip(nodes,PROFILES,detuning.T,basis)]
    data = np.empty((len(detuning),3),complex)
    for start in range(0,len(data),256):
        ix = slice(start,start+256)
        data[ix]=np.einsum('abcj,ia,ib,ic->ij',core,*(p[ix] for p in v),optimize=['einsum_path',(0,1),(0,2),(0,1)])
    return data


def project(k0, eps, kv, jac):
    k,e,_=mode_fields(k0,eps,unit(kv))
    m=np.arange(2)
    np.testing.assert_allclose(k[:,m,m],kv,atol=2.e-13,rtol=1.e-11)
    return k0/(4*ETA)*e[:,m,m].conj()*(np.linalg.norm(kv,axis=-1)/(2*np.pi*np.sqrt(jac)))[...,None]


def main():
    fine,meta=load_source(OUTPUT/'wave/fine/volume.npz')
    freq,ne,b=float(meta['freq_hz']),float(meta['ne_m3']),meta['b_local_T']
    coef=projection_bound(freq,ne,b)[0]
    p0=json.loads((ANG/'fine_peaks.json').read_text())['O']['power_W_sr']
    eps=tensor(freq,ne,b,0.)
    groups=['global','circle','quadrature']
    grids={}
    with np.load(ANG/'fine.npz') as data:
        for key in groups:
            grids[key]=[data[key+'_'+f] for f in ('wavevector_rad_m','jacobian','power_W_sr','resolved_band')]
    report={'interpretation':'C2 Gaussian body times the slow Maxwell response. Conditional on saved fields. '
                'The L1 comparison bounds the discrete residual transform at all angles, not subgrid fields.'}
    powers={}
    for label in ['fine','wide']:
        src=fine if label=='fine' else load_source(OUTPUT/'wave/wide/volume.npz')[0]
        np.testing.assert_allclose(src.carrier,fine.carrier,rtol=0,atol=1.e-14)
        core,nodes,factors=compact(src)
        print(label,core.shape,flush=True)
        for degree in (5,3) if label=='fine' else (5,):
            tag=label+str(degree)
            functions=response(nodes,factors,degree)
            result=dict(rank=list(core.shape[:3]), on_fine_nodes=crosscheck(fine,core,functions,coef,p0))
            print(tag,result,flush=True)
            for key in groups:
                kv,jac,prior,mask=grids[key]
                v=kv.reshape(-1,2,3)
                q=(v-fine.carrier).reshape(-1,3)[:,[2,0,1]]
                coeff=project(2*np.pi*freq/c,eps,v,jac.reshape(-1,2))
                a=integrate(core,nodes,functions,q,22)
                if key=='global':
                    # Include forward, rear and both sign transverse directions.
                    probes=np.unique(np.r_[np.arange(0,len(q),503),np.arange(0,len(q),121*2)])
                    bq=integrate(core,nodes,functions,q[probes],28)
                    result['higher_quadrature_relative_to_peak_amplitude']=float(
                        np.linalg.norm(a[probes]-bq,axis=1).max()/np.linalg.norm(a,axis=1).max())
                h=np.sum(coeff*a.reshape(-1,2,3),axis=-1)
                power=(abs(h)**2).reshape(prior.shape)
                powers[tag+'_'+key]=power
                visible=prior.sum(axis=-1)>=p0*1e-6
                total=power.sum(axis=-1)
                db=10*np.log10(total[visible]/prior.sum(axis=-1)[visible])
                outside=np.sum(np.where(mask,0.,power),axis=-1)
                result[key]=dict(count=int(total.size),max_displayed_dB_change=float(np.max(abs(db))),
                                max_unresolved_dBr=float(10*np.log10(outside.max()/p0)),
                                max_W_sr=float(total.max()),new_above_floor=int(np.sum((total>=p0*1e-6)&~mask.all(axis=-1))))
                print(tag,key,result[key],flush=True)
            report[tag]=result
    np.savez_compressed(ANG/'physical_source.npz',**powers)
    (ANG/'physical_source.json').write_text(json.dumps(report,indent=2))
    assert report['fine5']['on_fine_nodes']['relative_l1']<1e-8
    for tag in ('fine5','fine3','wide5'):
        assert report[tag]['higher_quadrature_relative_to_peak_amplitude']<1e-8
        for key in groups:
            assert not report[tag][key]['new_above_floor']


if __name__=='__main__':
    main()
