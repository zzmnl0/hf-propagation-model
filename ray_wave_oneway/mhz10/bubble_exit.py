"""Propagate the actual difference spectrum at the downstream O-mode port to ground."""
import json
import numpy as np
from scipy.constants import c
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize, root, brentq
from scipy.ndimage import maximum_filter

from utils import enu_basis_wgs84
from .angular import invert_energy, mode_fields, energy_jacobian
from .bubble_faces import field, normal_wavevector
from .bubble_pe import ROOT
from .bubble_transfer import dataset
from .link import STEP, F0, engines, PORTS, fetch, unit
from .paths import ray_stats, ground_delta, separation
from .scene import RX
from .maxwell import flux,tensor
from .window import json_scalar

DEST=ROOT/'exit'
K0=2*np.pi*F0/c
TAU=2*np.pi


def two_angles(v):
    r=np.linalg.norm(v[...,:2],axis=-1)
    return np.rad2deg(np.divide(np.arctan2(r,v[...,2]),r,
                     out=np.ones_like(r),where=r>1e-15)[...,None]*v[...,:2])


def direction(uv_deg):
    t=np.linalg.norm(uv_deg,axis=-1)
    return np.concatenate((np.deg2rad(uv_deg)*np.sinc(t[...,None]/180.),np.cos(np.deg2rad(t))[...,None]),axis=-1)


class Port:
    """Map two-dimensional wavevector density to energy-angle density for the local O root."""
    def __init__(self,d,pe,eng,step=100.,extent=16000.):
        self.basis=d['basis'][-1]
        self.origin=d['origin_km'][-1]
        self.reference=d['A_tangent_rad_m'][-1]
        self.t=np.arange(-extent,extent+step/2,step)
        self.uv=np.stack(np.meshgrid(self.t,self.t,indexing='ij'),axis=-1)
        self.area=step*step
        self.ne,self.nu,self.b=eng[0].sample(self.origin)
        self.eps=tensor(F0,self.ne,self.b,0.)
        self.fields={}
        for tag,medium in zip('AB',eng):
            self.fields[tag]=field(d,tag,medium,-1,self.uv,pe)
        self.fields['D']=self.fields['B']-self.fields['A']
        self.w=self.fields['D']
        self.n=self.basis[2]
        self.q=flux(self.w)@self.n
        self.power=self.q.sum()*self.area
        self.centroid=(self.q[...,None]*self.uv).sum(axis=(0,1))/self.q.sum()
        self.powers={k:float(np.sum(flux(w)@self.n)*self.area) for k,w in self.fields.items()}
        self.samples={}

    def forward(self,p):
        k=normal_wavevector(p,self.basis,np.broadcast_to(self.ne,p.shape[:-1]),self.b,0.,F0)
        normal=unit(k)
        _,_,gv=mode_fields(K0,self.eps,normal)
        g=gv[...,0,:]
        jg=energy_jacobian(K0,self.eps,normal)[...,0]
        jac=(k*k).sum(axis=-1)*(g@self.n)/((g*normal).sum(axis=-1)*jg)
        return two_angles(g@self.basis.T),jac

    def inverse(self,angles):
        g=direction(angles)@self.basis
        normal=invert_energy(K0,self.eps,g)[...,0,:]
        k=mode_fields(K0,self.eps,normal)[0][...,0,:]
        jg=energy_jacobian(K0,self.eps,normal)[...,0]
        jac=(k*k).sum(axis=-1)*(g@self.n)/((g*normal).sum(axis=-1)*jg)
        return k@self.basis[:2].T,jac

    def grid(self,tag,axis):
        e=np.exp(-1j*np.outer(axis,self.t))
        w=self.fields[tag]
        W=np.stack([e@v@e.T for v in np.moveaxis(w,-1,0)],axis=-1)*self.area
        z=(flux(W)@self.n)/TAU**2
        self.samples[tag]=RectBivariateSpline(axis,axis,z,kx=5,ky=5)
        return z

    def density(self,p,tag='D'):
        dp=p-self.reference
        return self.samples[tag].ev(dp[...,0],dp[...,1]).reshape(dp.shape[:-1])

    def exact(self,p,tag='D'):
        dk=np.asarray(p)-self.reference
        ph=np.exp(-1j*(self.uv@dk))
        G=ph[...,None]*self.fields[tag]
        z=G.sum(axis=(0,1))
        def pair(g):
            return (np.cross(g[:3],z[3:].conj())+np.cross(z[:3].conj(),g[3:]))@self.n
        q=np.array([np.real(pair((G*t[...,None]).sum(axis=(0,1)))/pair(z))
                    for t in np.moveaxis(self.uv,-1,0)])
        return q,float((flux(z)@self.n)*(self.area/TAU)**2)

    def trace(self,engine,p,q,step=STEP,terminal=False):
        r=self.origin+(q*.001)@self.basis[:2]
        k=engine.normal_wavevector(10.,r,1000.*p,self.basis,'O',real_collision=True)
        return engine.trace(10.,r,k,'O',max_step_km=step,real_collision=True,
                            terminal_only=terminal,integrator='native')


def solve():
    DEST.mkdir(exist_ok=True,parents=True)
    d,pe,folder=dataset()
    engines_pair=engines()
    o=Port(d,pe,engines_pair)
    meta=fetch(PORTS/'geometry.npz')
    enu=enu_basis_wgs84(*RX[:2])
    paxis=np.linspace(-.012,.012,481)
    stats=dict(physical_W=o.powers,centroid_m=o.centroid,components={},normal=o.n)
    grid={}
    for tag in 'ABD':
        z=o.grid(tag,paxis)
        integral=float(z.sum()*(paxis[1]-paxis[0])**2)
        assert abs(integral/o.powers[tag]-1.)<2e-6
        stats[tag+'_spectral_W']=integral
        grid[tag]=z
    # Independent resampling at equal energy angles, with the full solid-angle Jacobian.
    a=np.linspace(-1.85,1.85,371)
    angles=np.stack(np.meshgrid(a,a),axis=-1)
    values={tag:[] for tag in 'ABD'}
    for k in range(0,len(a),16):
        p,jac=o.inverse(angles[k:k+16])
        for tag in values:
            values[tag].append(o.density(p,tag)*jac)
    values={tag:np.concatenate(rows) for tag,rows in values.items()}
    rad=np.linalg.norm(angles,axis=-1)
    solid=np.sinc(rad/180)*np.deg2rad(a[1]-a[0])**2
    stats['angular_W']={tag:float(np.sum(zz*solid)) for tag,zz in values.items()}
    for tag in 'ABD':
        assert abs(stats['angular_W'][tag]/o.powers[tag]-1)<1.e-3
    def intensity(ang,tag='D'):
        p,jac=o.inverse(np.asarray(ang))
        return o.density(p,tag)*jac
    def peak_from(seed,tag):
        best=minimize(lambda v:-float(intensity(v,tag)),seed,method='Nelder-Mead',
                      options={'xatol':2e-8,'fatol':2.e-8,'maxiter':300})
        assert best.success
        p,jac=o.inverse(best.x)
        q,amp=o.exact(p,tag)
        assert abs(-best.fun/(amp*jac)-1)<5.e-7
        return dict(angle_deg=best.x,p=p,phase_centre_m=q,W_sr=amp*jac)
    peaks={}
    for tag in 'ABD':
        z=values[tag]
        where=np.argwhere((maximum_filter(z,5)==z)&(z>.01*z.max()))
        peaks[tag]=sorted([peak_from(angles[i,j],tag) for i,j in where],
                          key=lambda item:-item['W_sr'])
    stats['peaks']=peaks
    pk=peaks['D'][0]
    def cuts(k):
        def eq(t):
            return intensity(pk['angle_deg']+t*np.eye(2)[k])-pk['W_sr']/2.
        def where(sign):
            scale=sign*np.arange(1,201)*.01
            ix=np.where([eq(t)<0 for t in scale])[0][0]
            return brentq(eq,0.,scale[ix])
        return np.array([where(-1.),where(1.)])
    widths=np.stack([cuts(k) for k in (0,1)])
    stats['cuts_deg']=widths
    stats['width_deg']=np.diff(widths,axis=1).ravel()
    az=np.linspace(0,360,721)
    theta=np.array([.2,.3,.5])
    cs=np.stack((np.cos(np.deg2rad(az)),np.sin(np.deg2rad(az))),axis=-1)
    rings=np.stack([intensity(t*cs) for t in theta])
    np.testing.assert_allclose(rings[:,0],rings[:,-1],rtol=1e-10)
    stats['rings_span_dB']=np.ptp(10*np.log10(rings),axis=1)
    stats['rings_min_W_sr']=rings.min(axis=1)
    stats['rings_max_W_sr']=rings.max(axis=1)
    stats['port_position_km']=o.origin
    stats['reference_p']=o.reference
    for name,tag in [('difference','D'),('total','B')]:
        top=peaks[tag][0]
        def run(p,step=STEP,save=True):
            q,rho=o.exact(p,tag)
            ray=o.trace(engines_pair[1],p,q,step=step,terminal=not save)
            assert ray['termination']=='ground'
            return ray,q,rho
        def offset(t):
            ray,_,_=run(.001*t,save=False)
            return meta['rx_basis'][:2]@(ray['trajectory_ecef_km'][-1]-meta['rx'])*1000.
        component_engine=engines_pair[1]
        def record(branch,p):
            ray,q,rho=run(p)
            stat=ray_stats(ray,RX,enu)
            ang,jac=o.forward(p)
            ord0=ray['geodetic_deg_km'][0]
            ev=enu_basis_wgs84(*ord0[:2])
            gv=unit(ray['group_velocity_ecef_km_s'][0])
            geo=gv@ev
            stat.update(phase_centre_m=q,p=p,port_angle_deg=ang,peak_ratio_dB=10*np.log10(rho*jac/top['W_sr']),
                        launch_from_port_deg_km=ord0,port_az_deg=np.degrees(np.arctan2(geo[0],geo[1]))%360,
                        port_el_deg=np.rad2deg(np.arcsin(geo[2])),port_off_axis_deg=separation(gv,o.n))
            ray2=o.trace(component_engine,p,q,step=STEP*.5,terminal=True)
            stat['halfstep_distance_m']=ground_delta(ray['geodetic_deg_km'][-1],ray2['geodetic_deg_km'][-1])['separation_m']
            stats['components'][name+'_'+branch]=stat
            np.savez_compressed(DEST/(name+'_'+branch+'.npz'),**{key:ray[key] for key in
                                ('geodetic_deg_km','trajectory_ecef_km','path_km','group_velocity_ecef_km_s')})
            print(name,branch,q,p,stat['separation_m'],stat['peak_ratio_dB'],flush=True)
            return stat
        record('peak',top['p'])
        solutions=[]
        # A difference spectrum can have several phase centres. Select the brightest RX-connected branch.
        seeds=[o.reference,d['B_tangent_rad_m'][-1],top['p']]
        if tag=='D':
            seeds.extend([t['p'] for t in peaks[tag][1:]])
        for seed in seeds:
            try:
                sol=root(offset,seed*1000.,method='hybr',options={'xtol':2e-9,'eps':1.e-10,'maxfev':42})
                if np.linalg.norm(sol.fun)<.005 and np.linalg.norm(sol.x*.001-o.reference)<.009:
                    p=sol.x*.001
                    if not any(np.linalg.norm(p-v[1])<1.e-8 for v in solutions):
                        solutions.append((o.exact(p,tag)[1]*o.forward(p)[1],p))
            except (ValueError,ArithmeticError):
                continue
        if not solutions:
            raise ValueError('no receiver-centred phase component from main lobe')
        solutions.sort(key=lambda v:-v[0])
        stats[name+'_solutions']=solutions
        assert record('connected',solutions[0][1])['separation_m']<.005
    np.savez_compressed(DEST/'angular.npz',angle_deg=a,phi_deg=az,theta_deg=theta,rings_W_sr=rings,**values)
    (DEST/'metrics.json').write_text(json.dumps(stats,default=json_scalar,indent=2),encoding='utf8')
    print('solid angle, integral',stats['angular_W'],'widths',stats['width_deg'],'peaks',peaks,flush=True)


if __name__=='__main__':
    solve()
