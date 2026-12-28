"""Phase centre of the forward O-mode difference spectrum on the physical exit."""
import json
import numpy as np
from scipy.optimize import root
from .link import OUTPUT, fetch, engines, unit, STEP
from .window import create_box, WAVE, json_scalar
from .maxwell import transform, spatial, flux
from .diagnostics import spectrum
from .paths import OUT, continue_exit, store_ray, ray_stats, separation, ground_delta
from .scene import RX
from utils import enu_basis_wgs84


def plane(w, box, A):
    x, y = np.meshgrid(w['u'], w['v'], indexing='ij')
    E = spatial(transform(A.copy())[..., None]*box.eh[..., 0])
    q = flux(E)[..., 2]
    power = np.sum(q)*box.area
    assert np.isclose(power,np.sum(abs(A)**2)*box.area,rtol=2.e-8,atol=1.e-18)
    centroid = np.array([np.sum(u*q)/np.sum(q) for u in (x,y)])
    return x,y,A,E,centroid,power


def phase_centre(w, plane_data, p):
    """Power inner product of the vector Fourier mode with i times its derivative."""
    x,y,A,E,centroid,power = plane_data
    dk = p-w['carrier'][:2]
    ph = np.exp(-1j*(x*dk[0]+y*dk[1]))
    G = ph[...,None]*E
    z = G.sum(axis=(0,1))
    def normal_flux(v):
        return (np.cross(v[:3],z[3:].conj())+np.cross(z[:3].conj(),v[3:]))[2]
    phase = np.array([np.real(normal_flux((u[...,None]*G).sum((0,1)))/normal_flux(z)) for u in (x,y)])
    scalar = np.array([np.real(np.sum(u*ph*A)/np.sum(ph*A)) for u in (x,y)])
    return phase, centroid, scalar, power


def match_phase_ray(engine, w, plane_data, seed, peak):
    """Find the angular component whose own phase centre maps to the RX centre."""
    def ray_for(p):
        q=phase_centre(w,plane_data,p)[0]
        return continue_exit(engine,w,q,p),q
    def residual(k):
        ray,_=ray_for(k*.001)
        if ray['termination']!='ground':
            raise ValueError('RX-centre search left the single-hop branch')
        return w['rx_basis'][:2]@(ray['trajectory_ecef_km'][-1]-w['rx'])*1000.
    sol=root(residual,seed*1000.,method='hybr',options={'xtol':2.e-9,'eps':1.e-11})
    if np.linalg.norm(sol.fun)>.005:
        raise ValueError(f'RX-centre residual {sol.fun}')
    p=sol.x*.001
    ray,q=ray_for(p)
    ref=ray_stats(ray,RX,enu_basis_wgs84(*RX[:2]))
    x,y,A,E,centroid,power=plane_data
    def magnitude(k):
        ku,kv=k-w['carrier'][:2]
        return np.abs(np.sum(A*np.exp(-1j*(x*ku+y*kv))))
    ref.update(centre_uv_m=q,tangent_rad_m=p,relative_to_peak_dB=20.*np.log10(magnitude(p)/magnitude(peak)),
               direction_uvs=w['basis']@unit(ray['group_velocity_ecef_km_s'][0]))
    assert ref['separation_m']<.005 and ref['relative_to_peak_dB']<=1.e-6
    return ref,ray


def compute(size):
    engine = engines()[1]
    path = OUT/size
    w = fetch(WAVE/size/'fields.npz')
    report = json.loads((path/'actual.json').read_text())
    pr = np.asarray(report['connected']['exit_tangent_rad_m'])
    spec = spectrum(w,pr)
    p = np.array(spec['O_difference']['peak_tangent_rad_m'])
    box = create_box(w, 1.e7, size)
    planes = {'O_total':plane(w,box,w['on_field'][...,0]),
              'O_difference':plane(w,box,(w['on_field']-w['off_field'])[...,0])}
    q, centroid, scalar, power = phase_centre(w,planes['O_difference'],p)
    ray = continue_exit(engine,w,q,p)
    assert ray['termination']=='ground'
    start, end = ray['geodetic_deg_km'][[0,-1]]
    v = unit(ray['group_velocity_ecef_km_s'][0])
    enu = enu_basis_wgs84(*start[:2])
    z = v @ enu
    info = dict(phase_centre_uv_m=q, centroid_uv_m=centroid, scalar_centre_uv_m=scalar,
                centre_separation_m=np.linalg.norm(q-centroid), spectrum=spec, forward_O_W=power,
                exit_start_llh=start, energy_az_deg=np.degrees(np.arctan2(z[0],z[1]))%360,
                energy_el_deg=np.degrees(np.arcsin(z[2])), energy_uvs=w['basis']@v,
                offset_from_s_deg=separation(v,w['basis'][2]), start_p_rad_m=p,
                ground=ray_stats(ray,RX,enu_basis_wgs84(*RX[:2])))
    for slug,seed,step in [('centroid',centroid,STEP),('halfstep',q,STEP/2)]:
        check=continue_exit(engine,w,seed,p,step=step)
        info[slug+'_sensitivity_m']=ground_delta(end,check['geodetic_deg_km'][-1])['separation_m']
    # The reference peak in a uniform host has no assigned exit position.
    # This curve is the O-difference lobe representative, never an extra signal at RX.
    store_ray(path/'scatter_O.npz', engine, ray['trajectory_ecef_km'], np.full(len(ray['path_km']),2))
    for tag,values in planes.items():
        check,trace=match_phase_ray(engine,w,values,pr,np.asarray(spec[tag]['peak_tangent_rad_m']))
        info['connected_'+tag]=check
        store_ray(path/f'connected_{tag}.npz',engine,trace['trajectory_ecef_km'],np.full(len(trace['path_km']),2))
    (path/'exit_lobe.json').write_text(json.dumps(info,default=json_scalar,indent=2))
    return info


if __name__ == '__main__':
    rows = [compute(res) for res in ('standard','fine')]
    assert abs(rows[0]['ground']['separation_m']-rows[1]['ground']['separation_m'])<.02
    for r in rows:
        print(r['phase_centre_uv_m'],r['ground']['separation_m'],r['centroid_sensitivity_m'])
