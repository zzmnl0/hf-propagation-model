"""Coherent projection of all six measured difference fields on outgoing O/X modes.

With exp(-i wt), the flux bilinear in a Hermitian reference is
  (dE cross Href* + Eref* cross dH) / 4.
Its integral includes re-polarization of the ambient plasma inside the box.
The compact direct contrast source in angular.py separates out that effect.
"""
import json
import numpy as np
from scipy.constants import c
from scipy.optimize import minimize
from .angular import energy_jacobian, mode_fields, invert_energy, unit, geographic
from .maxwell import ETA, tensor
from .link import OUTPUT, fetch
from .window import json_scalar

DIR = OUTPUT/'angular'


def surface_terms(path):
    off, on = [fetch(path/f'faces_{t}.npz') for t in ('off','on')]
    for d in 'suv':
        i = 'uvs'.index(d)
        x,y = (off[k] for k in 'uvs' if k!=d)
        for side, sign in [('+',1),('-',-1)]:
            tag=d+side
            eh=on[tag]-off[tag]
            if d!='s':
                eh=eh.swapaxes(0,1)
            assert eh.shape==(len(x),len(y),6)
            weights=np.ones(eh.shape[:2])
            weights[[0,-1],:] *=.5
            weights[:,[0,-1]] *=.5
            weights*=sign*(x[1]-x[0])*(y[1]-y[0])/(4*ETA)
            yield i, x, y, off[d][-1 if sign==1 else 0], eh*weights[...,None]


def projection(size):
    path=OUTPUT/'wave'/size
    w=fetch(path/'fields.npz')
    eps=tensor(1.e7,w['ref_ne'],w['ref_b_T'],0.)
    k0=2*np.pi*1.e7/c
    faces=list(surface_terms(path))
    def coherent(g, mode=0, resolved=True):
        g=np.atleast_2d(g)
        n=invert_energy(k0,eps,g)[:,mode]
        kv,E,S=mode_fields(k0,eps,n)
        kv,E=kv[:,mode],E[:,mode]
        H=np.cross(kv/k0,E)
        jac=energy_jacobian(k0,eps,n)[:,mode]
        dk=kv-w['carrier']
        if resolved:
            step=np.array([np.diff(w[j])[0] for j in 'uvs'])
            assert np.max(abs(dk*step))<.6*np.pi
        result=[]
        for i,x,y,where,eh in faces:
            j,l=[ix for ix in range(3) if ix!=i]
            xx=np.exp(-1j*np.outer(dk[:,j],x))
            yy=np.exp(-1j*np.outer(dk[:,l],y))
            # Exact phase origin is shared across parallel and perpendicular faces.
            F=np.zeros((len(n),6),complex)
            for ii in (j,l,j+3,l+3):
                F[:,ii]=np.sum((xx@np.ascontiguousarray(eh[...,ii]))*yy,axis=1)
            amp=(np.cross(F[:,:3],H.conj())+np.cross(E.conj(),F[:,3:]))[:,i]
            result.append(np.exp(-1j*where*dk[:,i])*amp)
        amp=np.stack(result,axis=-1)*np.linalg.norm(kv,axis=1)[:,None]/(2.*np.pi*np.sqrt(jac[:,None]))
        return abs(amp.sum(axis=-1))**2,amp
    return coherent,w


def dirs(offset):
    offset=np.atleast_2d(offset)
    return unit(np.column_stack((np.tan(np.radians(offset)),np.ones(len(offset)))))


def run(size):
    test,w=projection(size)
    # Coarse pass followed by a continuous search. The two axes are tangent angles to +s.
    q=np.linspace(-.5,.5,11)
    offsets=np.stack(np.meshgrid(q,q),-1).reshape(-1,2)
    vals,_=test(dirs(offsets))
    seed=offsets[vals.argmax()]
    opt=minimize(lambda t:-test(dirs(t))[0][0],seed,method='Nelder-Mead',
                 options=dict(xatol=1.e-9,fatol=1.e-12))
    assert opt.success and max(abs(opt.x))<.3
    g=dirs(opt.x)[0]
    p,complex_terms=test(g)
    x=np.linspace(-1.3,1.3,261)
    t=dirs(np.vstack([np.column_stack((x,x*0))+opt.x,np.column_stack((x*0,x))+opt.x]))
    profile=test(t)[0].reshape(2,-1)
    widths=[]
    for curve in profile:
        j=x.size//2
        lo=np.interp(.5*p[0],curve[:j+1],x[:j+1])
        hi=np.interp(.5*p[0],curve[j:][::-1],x[j:][::-1])
        widths.append(hi-lo)
    a,b=geographic(g,w['basis'],w['origin_km'])
    assert .3<widths[0]<.6 and .5<widths[1]<.85
    back=test(np.array([[0.,0.,-1.]]),resolved=False)[0][0]
    # The backwards quadrature is deliberately not used as a physical amplitude.
    report=dict(size=size, tangent_angles_deg=opt.x, energy_uvs=g, peak_W_sr=p[0],hp_width_deg=widths,
                az_deg=a,el_deg=b, surface_order=['s+','s-','u+','u-','v+','v-'],
                O_peak_terms_real=complex_terms[0].real,O_peak_terms_imag=complex_terms[0].imag,
                X_at_O_peak_W_sr=test(g,mode=1)[0][0],rear_unresolved_diagnostic_W_sr=back)
    np.savez(DIR/f'{size}_six_face.npz',angles=x, power=profile)
    return report


if __name__=='__main__':
    results=[run(key) for key in ['standard','wide','fine','expanded']]
    (DIR/'six_face.json').write_text(json.dumps(results,default=json_scalar,indent=2))
    for v in results:
        print(v['size'],v['tangent_angles_deg'],v['peak_W_sr'],v['hp_width_deg'])
