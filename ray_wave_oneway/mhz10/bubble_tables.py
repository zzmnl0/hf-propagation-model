"""Export the bubble-only ray pair, shared sections, angular port and ground components."""
import numpy as np
from scipy.interpolate import PchipInterpolator, RectBivariateSpline

from .art import read_json
from .bubble_atlas import crossed_bubble, depletion
from .bubble_pe import ROOT
from .diagnostics import absorption, csv_write
from .fig_path import environment
from .link import fetch
from .paths import ground_delta
from .scene import chart, RX


def path_tables():
    lines={}
    stats={}
    energies=[]
    beams=fetch(ROOT/'beams/main.npz')
    along=beams['s_km']
    for tag,suffix in [('A','_A'),('B','')]:
        path=fetch(ROOT/f'path/hybrid{suffix}.npz')
        status=read_json(ROOT/f'path/summary{suffix}.json')
        assert status['case']==tag
        llh=path['geodetic_deg_km']
        track=chart(llh)
        assert (np.diff(track[:,0])>0).all()
        e=fetch(ROOT/f'path/energy{suffix}.npz')
        np.testing.assert_array_equal(along,e['s_km'])
        idx=path['segment']==1
        np.testing.assert_allclose(path['trajectory_ecef_km'][idx],e['corrected_km'],rtol=0,atol=1e-10)
        energies.extend([e['ref_uv_m'],e['delta_m']])
        depleted=depletion(path['trajectory_ecef_km']) if tag=='B' else np.zeros(len(track))
        keep=np.unique(np.r_[np.arange(0,len(track),24),np.flatnonzero(idx),len(track)-1,
                              np.argmax(track[:,2]),np.argmax(depleted)])
        csv_write('bubble_path_'+tag+'.csv',
                  ['segment_0_AH_1_PE_2_AH','polyline_length_km','ground_km','along_km','cross_km',
                   'height_km','lat_deg','lon_deg','X_km','Y_km','Z_km','depletion_percent'],
                  np.column_stack((path['segment'],path['path_km'],path['ground_km'],track,llh[:,:2],
                                   path['trajectory_ecef_km'],depleted))[keep])
        lines[tag]=track
        stats[tag]=status
        stats[tag]['surface_km']=path['ground_km'][-1]
        stats[tag]['location']=llh[-1]
        if tag=='B':
            v,x,L=crossed_bubble(path)
            print('crossing',x,L,v.max(),track[v.argmax()])
    tr=ground_delta(*(stats[t]['location'] for t in 'AB'))
    print('A-to-B',tr)
    x=np.linspace(0.,min(a[-1,0] for a in lines.values()),4801)
    a,b=[PchipInterpolator(v[:,0],v[:,1:])(x) for v in lines.values()]
    csv_write('bubble_path_delta.csv',['along_km','cross_A_km','height_A_km','cross_B_km',
              'height_B_km','cross_B_minus_A_km','height_B_minus_A_km'],
              np.column_stack((x,a,b,b-a)))
    diff=b-a
    print('height and cross extrema',diff.min(0),diff.max(0),x[diff.argmin(0)],x[diff.argmax(0)])
    csv_write('bubble_sections.csv',['ref_s_km','X_km','Y_km','Z_km',
              *[f'{axis}_{a}' for axis in 'uvs' for a in 'XYZ'],
              *[f'{tag}_{k}_{axis}_m' for tag in 'AB' for k in ('ref','increment') for axis in 'uv']],
              np.column_stack([along,beams['origin_km'],beams['basis'].reshape(len(along),-1),*energies]))
    rx=read_json(ROOT/'rx/metrics.json')
    assert rx['local_body_enabled'] is False
    np.testing.assert_allclose(rx['ray_delay_s'],[stats[t]['representative_time_s'] for t in 'AB'],
                               rtol=0,atol=2.e-14)
    rows=[]
    for tag in 'AB':
        info=stats[tag]
        end=info['end']
        np.testing.assert_allclose(end['separation_m'],ground_delta(RX,info['location'])['separation_m'],atol=.001)
        rows.append([tag,info['surface_km'],info['geom_km'],info['turning_km'],*info['location'][:2],
                     end['east_m'],end['north_m'],end['separation_m'],end['arrival_az_deg'],
                     end['arrival_el_deg'],info['representative_time_s']*1.e6,
                     *info['x_m'],info['tilt_deg'],info['position']['separation_m'],
                     info['comparisons']['position']['separation_m'],info['comparisons']['momentum']['separation_m']])
    csv_write('bubble_path_metrics.csv',['case','ground_from_TX_km','geom_km','turning_km','lat_deg',
              'lon_deg','east_of_RX_m','north_of_RX_m','miss_RX_m','arrival_az_deg','arrival_el_deg',
              'representative_us','exit_delta_u_m','exit_delta_v_m','exit_tilt_deg','shift_vs_AH_m',
              'position_only_shift_m','direction_only_shift_m'],rows)


def exit_tables():
    data=fetch(ROOT/'exit/angular.npz')
    info=read_json(ROOT/'exit/metrics.json')
    u,v=np.meshgrid(data['angle_deg'],data['angle_deg'])
    csv_write('bubble_exit_spectrum.csv',['u_deg','v_deg','A_W_sr','B_W_sr','diff_W_sr'],
              zip(*(x.ravel() for x in (u,v,data['A'],data['B'],data['D']))))
    peak=info['peaks']['D'][0]['W_sr']
    ring=data['rings_W_sr']
    np.testing.assert_allclose(ring[:,0],ring[:,-1],rtol=1.e-10)
    theta=data['theta_deg'][:,None]
    phi=np.deg2rad(data['phi_deg'])
    xy=theta*np.cos(phi),theta*np.sin(phi)
    a,b,check=[RectBivariateSpline(data['angle_deg'],data['angle_deg'],data[t],kx=5,ky=5)
               .ev(xy[1],xy[0]) for t in 'ABD']
    np.testing.assert_allclose(check,ring,rtol=1.e-6,atol=1.e-5)
    csv_write('bubble_exit_rings.csv',['theta_deg','phi_deg','diff_W_sr','relative_dB',
              'A_W_sr','B_W_sr','interference_in_difference_W_sr'],
              zip(*(q.ravel() for q in (*np.meshgrid(data['theta_deg'],data['phi_deg'],indexing='ij'),
                  ring,10*np.log10(ring/peak),a,b,ring-a-b))))
    rows=[]
    for k,b in info['components'].items():
        rows.append([k,*b['phase_centre_m'],*b['p'],*b['port_angle_deg'],b['port_az_deg'],b['port_el_deg'],
                     b['peak_ratio_dB'],b['east_m'],b['north_m'],b['separation_m'],b['arrival_az_deg'],
                     b['arrival_el_deg']])
    csv_write('bubble_branches.csv',['component','center_u_m','center_v_m','ku_rad_m','kv_rad_m',
              'port_u_deg','port_v_deg','geodetic_az_deg','geodetic_el_deg','relative_to_own_peak_dB',
              'east_of_RX_m','north_of_RX_m','distance_to_RX_m','arrival_az_deg','arrival_el_deg'],rows)
    print('exit percent',100*10**(info['components']['difference_connected']['peak_ratio_dB']/10))
    print('rings locations',data['phi_deg'][ring.argmax(1)],data['phi_deg'][ring.argmin(1)])


if __name__=='__main__':
    environment(absorption())
    path_tables()
    exit_tables()
