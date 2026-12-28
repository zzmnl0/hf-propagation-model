"""Connect a Poynting streamline in each O-mode PE field to the AH3D rays."""
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from utils import enu_basis_wgs84
from .bubble_faces import field, scalar_and_grad
from .bubble_pe import ROOT
from .bubble_transfer import dataset
from .link import engines, STEP, RAYS, fetch, unit
from .maxwell import flux
from .paths import ground_delta, separation, store_ray, ray_stats
from .scene import RX, chart
from .window import json_scalar
from .receive import FREQ_AXIS, central_delay

DEST=ROOT/'path'


def reference_q(d,tag):
    delta=d[tag+'_ray_km']-d['origin_km']
    return 1e3*np.einsum('nij,nj->ni',d['basis'][:,:2],delta)


def trace_line(d,pe,engine,tag='B',stride=1):
    """Integrate the absolute Poynting velocity using offsets from the AH ray."""
    s=d['s_km']*1.e3
    geom=d['basis']
    kappa=np.einsum('nij,nj->ni',geom[:,:2],CubicSpline(s,geom[:,2])(s,1))
    q=reference_q(d,tag)
    j=np.arange(0,len(s),stride)
    assert j[-1]==len(s)-1
    def velocity(pos,model):
        out=[]
        for start in range(0,len(j),500):
            rows=j[start:start+500]
            uv=pos[rows]
            f=field(d,tag,engine,rows,uv,model)
            vec=np.einsum('nij,nj->ni',geom[rows],flux(f))
            assert vec[:,2].min()>0.
            metric=1.-np.sum(kappa[rows]*uv,axis=1)
            out.append(metric[:,None]*vec[:,:2]/vec[:,2,None])
        return np.concatenate(out)
    # q0 is an AH ray, not a streamline of the finite reference beam.
    ref=CubicSpline(s,q)(s[j],1)
    # Linearization about the current solution, iterated until the full field closes.
    x=np.zeros_like(q)
    residual=[]
    for it in range(6):
        y=q+x
        dv=velocity(y,pe)-ref
        jac=np.stack([velocity(y+t,pe)-velocity(y-t,pe) for t in .5*np.eye(2)],axis=-1)
        lin=CubicSpline(s[j],np.column_stack((dv-np.einsum('nij,nj->ni',jac,x[j]),jac.reshape(-1,4))))
        def rhs(t,z):
            k=lin(t)
            return k[:2]+k[2:].reshape(2,2)@z
        sol=solve_ivp(rhs, (s[0],s[-1]),np.zeros(2),method='DOP853',t_eval=s,
                      max_step=125.*stride,atol=1.e-10,rtol=1.e-9)
        if not sol.success:
            raise ValueError(sol.message)
        err=np.linalg.norm(sol.y.T-x,axis=1).max()
        residual.append(err)
        x=sol.y.T
        if err<1.e-6:
            return x,residual
    raise ValueError('energy streamline iteration did not converge')


def launch(d,pe,x,tag='B'):
    q=reference_q(d,tag)[-1]
    psi,grad,_,envelope=scalar_and_grad(d,tag,-1,q+x,pe)
    assert abs(psi)>.5*envelope
    R=d['basis'][-1]
    p=R[:2]@d[tag+'_k_rad_m'][-1]
    dp=np.imag(grad/psi)-p
    return q,p,dp


def tail(engine,d,q,p,step=STEP):
    basis=d['basis'][-1]
    r=d['origin_km'][-1]+q@basis[:2]*.001
    k=engine.normal_wavevector(10.,r,1.e3*p,basis,'O',real_collision=True)
    z=engine.trace(10.,r,k,'O',max_step_km=step,real_collision=True,integrator='native')
    assert z['termination']=='ground'
    return z


def exit_delay(q,tag,engine):
    """Fit the co-polar electric field at one physical point across the frequency sweep."""
    fields=[]
    for df in FREQ_AXIS:
        d,pe,_=dataset(df)
        e=field(d,tag,engine,-1,q,pe)[:3]
        carrier=d['A_action_rad'][-1]+q@d['A_tangent_rad_m'][-1]
        fields.append(e*np.exp(1j*carrier))
        if df==0:
            axis=e/np.linalg.norm(e)
            tref=float(d[tag+'_time_s'][-1])
    delay=central_delay(FREQ_AXIS,np.array(fields)@axis.conj(),tref)
    delay.update(ray_time_s=tref,correction_s=delay['fit_s']-tref)
    return delay


def solve(tag):
    DEST.mkdir(parents=True,exist_ok=True)
    d,pe,_=dataset()
    assert 'A_coef' in pe
    suffix='_A' if tag=='A' else ''
    engine=engines()['AB'.index(tag)]
    base=fetch(RAYS/('case1.npz' if tag=='A' else 'bubble_only.npz'))
    x,errors=trace_line(d,pe,engine,tag)
    coarse,_=trace_line(d,pe,engine,tag,stride=2)
    q,p,dp=launch(d,pe,x[-1],tag)
    z=tail(engine,d,q+x[-1],p+dp)
    ref=tail(engine,d,q,p)
    stats=ray_stats(z,RX,enu_basis_wgs84(*RX[:2]))
    entrance,exit=d[tag+'_ray_s_km'][[0,-1]]
    initial=base['trajectory_ecef_km'][base['path_km']<entrance]
    mid=d[tag+'_ray_km']+.001*np.einsum('ni,nij->nj',x,d['basis'][:,:2])
    assert np.linalg.norm(mid[-1]-z['trajectory_ecef_km'][0])<1.e-9
    assert np.linalg.norm(initial[-1]-mid[0])<STEP*1.01
    path=np.vstack((initial,mid,z['trajectory_ecef_km'][1:]))
    segment=np.repeat([0,1,2],[len(initial),len(mid),len(z['path_km'])-1])
    result=store_ray(DEST/f'hybrid{suffix}.npz',engine,path,segment)
    # Use the arclength of a smooth energy line, resolving subsegment curvature.
    s=d['s_km']
    curve=CubicSpline(s,mid)
    nodes,weights=np.polynomial.legendre.leggauss(5)
    offsets=np.diff(s)/2
    derivative=curve(s[:-1,None]+offsets[:,None]*(1.+nodes),1)
    length_km=offsets@(np.linalg.norm(derivative,axis=-1)@weights)
    geom=entrance+length_km+z['path_km'][-1]
    delay=exit_delay(q+x[-1],tag,engine)
    time=delay['fit_s']+z['group_time_s'][-1]
    end=base['geodetic_deg_km'][-1]
    direction=unit(z['group_velocity_ecef_km_s'][0])
    origin=unit(ref['group_velocity_ecef_km_s'][0])
    compare={}
    for name,shift,slope,h in [('position',x[-1],0.,STEP),('momentum',0.,dp,STEP),
                               ('repeat',0.,0.,STEP),('fine',x[-1],dp,STEP*.5),
                               ('coarse',coarse[-1],launch(d,pe,coarse[-1],tag)[-1],STEP)]:
        y=tail(engine,d,q+shift,p+slope,h)
        compare[name]=ground_delta(z['geodetic_deg_km'][-1] if name in ('coarse','fine') else end,
                                   y['geodetic_deg_km'][-1])
    report=dict(x_m=x[-1],dp_rad_m=dp,tilt_deg=separation(direction,origin),
                end=stats,turning_km=result['height_km'],geom_km=geom,representative_time_s=time,
                longitudinal_delay=delay,case=tag,entrance_exit_km=[entrance,exit],position=ground_delta(end,z['geodetic_deg_km'][-1]),
                comparisons=compare,iteration_m=errors,coarse_line_m=np.max(np.linalg.norm(x-coarse,axis=1)),
                max_offset_m=np.linalg.norm(x,axis=1).max(),max_offset_s_km=s[np.argmax(np.linalg.norm(x,axis=1))])
    print(json.dumps(report,default=json_scalar,indent=1),flush=True)
    (DEST/f'summary{suffix}.json').write_text(json.dumps(report,indent=2,default=json_scalar),encoding='utf8')
    np.savez_compressed(DEST/f'energy{suffix}.npz',s_km=s,delta_m=x,foot_km=chart(engine.geodetic(mid)),
                        ref_uv_m=reference_q(d,tag),corrected_km=mid)


if __name__=='__main__':
    for tag in 'AB':
        solve(tag)
