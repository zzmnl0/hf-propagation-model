"""S4w: compare accepted one-way AH O-ray segments with PHaRLAP 3-D SP.

The PH solver receives the same physical medium and explicit entrance state.
It computes its own trajectories; comparison ends at the fixed AH exit plane.
Run: python -B -m ray_wave_oneway.pharlap_validation
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.constants import c
from scipy.io import loadmat, savemat

from .ecef_tid_ground import _models
from .ecef_tid05_corrected import _batch_ne
from .ecef_ground_scatter_screen import _sample_ne
from .ecef_wideband_ground import fixed_contract

ROOT = Path(__file__).resolve().parents[1]
S4 = ROOT / 'output2/ray_wave_oneway/s4'
OUT = ROOT / 'output2/ray_wave_oneway/pharlap_validation_20261109'
MATLAB = Path('D:/Matlab2024a/bin/matlab.exe')
PHARLAP = Path('D:/pharlap/pharlap_4.7.4')
NAMES = ('smooth', 'tid01', 'tid05')


def _load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: np.array(f[k]) for k in f.files}


def load_accepted():
    reference = fixed_contract()
    a = reference['arrays']
    cases = []
    entries = [
        ('smooth', 0.0, S4/'s4v_tid05', 'smooth', S4/'s4r_ground_link/background_fine.npz', False),
        ('tid01', .01, S4/'s4u_tid', 'tid', S4/'s4u_tid/tid_beam_01.npz', True),
        ('tid05', .05, S4/'s4v_tid05', 'tid', S4/'s4u_tid/tid_beam_05.npz', True),
    ]
    for name, amp, folder, key, beam_file, prefixed in entries:
        s = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        result, beamfile = _load_npz(folder/'results.npz'), _load_npz(beam_file)
        beam = {k[6:]: v for k, v in beamfile.items() if k.startswith('beam__')} if prefixed else beamfile
        samples = np.asarray(beam['samples_relative_m'][0], float)
        path = a['start_ecef_km'] + samples[:, :3]/1000.
        np.testing.assert_allclose(path, result[key+'_path_ecef_km'], rtol=0, atol=2e-9)
        np.testing.assert_allclose(samples[-1,6], s[key]['group_time_ah_s'], rtol=2e-12, atol=1e-12)
        case, smooth, tid, params = _models(amp)
        model = smooth if amp == 0 else tid
        k0 = 2*np.pi*case.frequency_mhz*1e6/c
        k_in = samples[0,3:6]  # rad/m
        p = k_in/k0
        n2 = float(model.n2_raw(path[0], k_in*1000., t=case.medium_time_s))
        residual = float(np.dot(p,p)-n2)
        assert abs(residual) < 1e-7 and 0 < np.linalg.norm(p) < 2
        cases.append(dict(name=name, amp=amp, case=case, model=model, params=params,
                          summary=s[key], result=result, beam=beam, samples=samples,
                          path=path, initial_p=p, initial_k_rad_m=k_in, initial_n2=n2,
                          initial_dispersion_residual=residual,
                          source_summary=str((folder/'summary.json').relative_to(ROOT)),
                          source_npz=str((folder/'results.npz').relative_to(ROOT)),
                          source_beam=str(beam_file.relative_to(ROOT))))
    return cases, reference


def build_input(cases):
    # The matching segment lies inside this grid; 401 height nodes is the PH limit.
    lat = np.linspace(-.5, 2.5, 121)
    lon = np.linspace(-.2, .2, 17)
    height = np.linspace(120., 320., 401)
    lat3, lon3, height3 = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), height, indexing='ij')
    radius = 6371. + height3
    points = np.stack((radius*np.cos(lat3)*np.cos(lon3),
                       radius*np.cos(lat3)*np.sin(lon3), radius*np.sin(lat3)), axis=-1)
    fields = []
    for case_data in cases:
        # The zero-amplitude parameterized provider equals the original smooth provider
        # and allows the vectorized sampler to be used for the gridded smooth field.
        local_case, _, provider, _ = _models(case_data['amp'])
        ne = _batch_ne(local_case, provider.provider, points)
        probe = points[[7,60,113], [3,8,13], [80,200,320]]
        np.testing.assert_allclose(_batch_ne(local_case, provider.provider, probe),
                                   _sample_ne(local_case, case_data['model'].provider, probe),
                                   rtol=3e-12, atol=1e-4)
        assert np.all(np.isfinite(ne)) and np.min(ne)>=0
        fields.append(ne/1e6)  # PH electrons/cm^3
    ne4 = np.stack(fields, axis=-1)
    # Constant ECEF B, not a local ENU vector; use a regular PH geomagnetic grid.
    b_lat = np.linspace(-.5, 2.5, 7)
    b_lon = np.linspace(-.2, .2, 5)
    b_h = np.linspace(120, 320, 11)
    bshape = (len(b_lat),len(b_lon),len(b_h))
    b = np.asarray(cases[0]['model'].geomagnetic_provider.get_B_ecef_T(cases[0]['path'][0], t=0), float)
    assert np.isclose(np.linalg.norm(b),45e-6, rtol=1e-12)
    gp = np.array([lat[0],lat[1]-lat[0],len(lat),lon[0],lon[1]-lon[0],len(lon),
                   height[0],height[1]-height[0],len(height)], float)
    bp = np.array([b_lat[0],b_lat[1]-b_lat[0],len(b_lat),b_lon[0],b_lon[1]-b_lon[0],len(b_lon),
                   b_h[0],b_h[1]-b_h[0],len(b_h)], float)
    data = dict(ne_cm3=ne4, collision_Hz=np.zeros(ne4.shape[:3]),
                iono_grid_parms=gp, geomag_grid_parms=bp,
                Bx_T=np.full(bshape,b[0]), By_T=np.full(bshape,b[1]), Bz_T=np.full(bshape,b[2]),
                initial_position_km=np.array([d['path'][0] for d in cases]),
                initial_p=np.array([d['initial_p'] for d in cases]),
                tol=np.array([1e-8, .01, 10.]))
    savemat(OUT/'pharlap_input.mat', data, do_compression=True)
    return gp, bp, b


def run_matlab():
    q = lambda p: str(p).replace('\\','/').replace("'", "''")
    expression = (f"addpath('{q(ROOT/'ray_wave_oneway/matlab')}'); "
                  f"oneway_s4w_pharlap('{q(OUT/'pharlap_input.mat')}','{q(OUT)}')")
    prefs = OUT/'matlab_preferences'
    prefs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, NRT_NUM_THREADS='1', DIR_MODELS_REF_DAT=str(PHARLAP/'dat'),
               MATLAB_PREFDIR=str(prefs))
    proc = subprocess.run([str(MATLAB), '-batch', expression], cwd=ROOT, env=env,
                          capture_output=True, text=True, errors='replace', timeout=900)
    (OUT/'matlab.log').write_text((proc.stdout or '')+'\n'+(proc.stderr or '')+
                                  f'\nexit_code={proc.returncode}\n', encoding='utf-8')
    print((proc.stdout or '')[-1500:], flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f'MATLAB/PHaRLAP failed; exit={proc.returncode}; see matlab.log')


def _vector(struct, key):
    return np.asarray(struct[key], float).reshape(-1)


def read_ph(path):
    raw = loadmat(path, simplify_cells=True)
    state, data, ray = raw['ray_state_vec'], raw['ray_path_data'], raw['ray_data']
    pos = np.column_stack([_vector(state, k) for k in ('pos_x','pos_y','pos_z')])/1000.
    p = np.column_stack([_vector(state, k) for k in ('dir_x','dir_y','dir_z')])
    group = _vector(state, 'group_path')/c
    geom = _vector(state, 'geometrical_path')/1000.
    assert len(pos)>5 and len(pos)==len(p)==len(group)==len(geom)
    assert np.all(np.isfinite(pos)) and np.all(np.isfinite(p)) and np.all(np.isfinite(group))
    return dict(pos=pos, p=p, group_s=group, geometric_km=geom,
                label=int(np.asarray(ray['ray_label']).reshape(-1)[-1]),
                path_data=data, runtime=raw['runtime'])


def cut_to_plane(ph, center, normal):
    signed = (ph['pos']-center)@normal
    assert signed[0] < 0, 'PH start is not on entrance side of exit plane'
    cross = np.flatnonzero((signed[:-1] < 0) & (signed[1:] >= 0))
    if not len(cross):
        raise RuntimeError(f"PH path did not cross fixed exit plane; stop label={ph['label']}")
    i = int(cross[0]); alpha = float(-signed[i]/(signed[i+1]-signed[i]))
    def cut(a):
        end = (1-alpha)*a[i]+alpha*a[i+1]
        return np.concatenate((a[:i+1], np.expand_dims(end,0)), axis=0)
    return {k: cut(ph[k]) for k in ('pos','p','group_s','geometric_km')}, i, alpha


def arclength(pos):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(pos,axis=0),axis=1))]


def interp_vec(s, pos, at):
    return np.column_stack([np.interp(at,s,pos[:,i]) for i in range(pos.shape[1])])


def apex(pos, radius):
    heights = np.linalg.norm(pos,axis=1)-radius
    i = int(np.argmax(heights)); s = arclength(pos)
    assert 0<i<len(pos)-1, 'Path does not contain a bracketed reflection apex'
    x = s[i-1:i+2]-s[i]
    a,b,c0 = np.polyfit(x,heights[i-1:i+2],2)
    t = np.clip(-b/(2*a), x[0], x[-1]) if a < 0 else 0.
    return float(a*t*t+b*t+c0)


def ground_intersection(endpoint, direction, rx, rx_normal):
    u = direction/np.linalg.norm(direction)
    distance = float(np.dot(rx-endpoint,rx_normal)/np.dot(u,rx_normal))
    assert distance>0
    return endpoint+distance*u, distance


def arrival(point, direction):
    direction = direction/np.linalg.norm(direction)
    up = point/np.linalg.norm(point)
    lon = np.arctan2(up[1],up[0]); east=np.array([-np.sin(lon),np.cos(lon),0.]); north=np.cross(up,east)
    az = float(np.degrees(np.arctan2(-direction@east,-direction@north)) % 360)
    el = float(np.degrees(np.arcsin(np.clip(-direction@up,-1.,1.))))
    return az,el


def analyze(cases, reference, gp, bp, b, tol=None):
    a, rx_contract = reference['arrays'], reference['rx']
    target, normal = a['target_ecef_km'], a['output_normal']
    rx, tx = rx_contract['center_ecef_km'], cases[0]['result']['tx_ecef_km']
    rx_normal = rx_contract['basis_ecef'][:,0]
    all_arrays = {}
    records = {}
    for d in cases:
        name = d['name']
        ph = read_ph(OUT/f'ph_{name}_native.mat')
        seg, cross_index, alpha = cut_to_plane(ph,target,normal)
        ah, phpos = d['path'], seg['pos']
        np.testing.assert_allclose(phpos[0],ah[0],rtol=0,atol=1e-8)
        assert abs(float((phpos[-1]-target)@normal))<1e-8
        assert abs(float((ah[-1]-target)@normal))<1e-6
        # Integrated path avoids sparse-node chord-length bias near reflection.
        s_ah = np.asarray(d['beam']['planes_m'], float)/1000.
        s_ph = seg['geometric_km']-seg['geometric_km'][0]
        assert len(s_ah)==len(ah) and len(s_ph)==len(phpos)
        assert np.all(np.diff(s_ah)>0) and np.all(np.diff(s_ph)>0)
        common=np.linspace(0.,min(s_ah[-1],s_ph[-1]),1001)
        ah_aligned,ph_aligned=interp_vec(s_ah,ah,common),interp_vec(s_ph,phpos,common)
        difference=(ah_aligned-ph_aligned)*1000.
        norms=np.linalg.norm(difference,axis=1)
        ah_h,ph_h=apex(ah,6371.),apex(phpos,6371.)
        ah_dir=d['samples'][-1,3:6]; ph_dir=seg['p'][-1]
        ah_rx,ah_low=ground_intersection(ah[-1],ah_dir,rx,rx_normal)
        ph_rx,ph_low=ground_intersection(phpos[-1],ph_dir,rx,rx_normal)
        label_key='smooth' if name=='smooth' else 'tid'
        np.testing.assert_allclose(ah_rx,d['result'][label_key+'_rx_intersection_ecef_km'],rtol=0,atol=1e-8)
        ah_az,ah_el=arrival(ah_rx,ah_dir); ph_az,ph_el=arrival(ph_rx,ph_dir)
        low_tx=np.linalg.norm(ah[0]-tx)
        ah_segment_ms=float(d['samples'][-1,6]*1000)
        ph_segment_ms=float(seg['group_s'][-1]*1000)
        ah_total_ms=ah_segment_ms+(low_tx+ah_low)*1e6/c
        ph_total_ms=ph_segment_ms+(low_tx+ph_low)*1e6/c
        np.testing.assert_allclose(ah_total_ms,d['summary']['group_time_total_s']*1000,rtol=2e-12,atol=1e-9)
        az_error=float((ah_az-ph_az+180)%360-180)
        metrics=dict(path_rms_m=float(np.sqrt(np.mean(norms**2))),path_max_m=float(np.max(norms)),
            apex_height_ah_km=ah_h,apex_height_ph_km=ph_h,apex_height_error_m=(ah_h-ph_h)*1000,
            end_plane_error_m=float(np.linalg.norm(ah[-1]-phpos[-1])*1000),
            rx_intersection_error_m=float(np.linalg.norm(ah_rx-ph_rx)*1000),
            group_delay_segment_ah_ms=ah_segment_ms,group_delay_segment_ph_ms=ph_segment_ms,
            group_delay_segment_error_us=(ah_segment_ms-ph_segment_ms)*1000,
            group_delay_total_ah_ms=ah_total_ms,group_delay_total_ph_ms=ph_total_ms,
            group_delay_total_error_us=(ah_total_ms-ph_total_ms)*1000,
            arrival_az_ah_deg=ah_az,arrival_az_ph_deg=ph_az,arrival_az_error_deg=az_error,
            arrival_el_ah_deg=ah_el,arrival_el_ph_deg=ph_el,arrival_el_error_deg=ah_el-ph_el)
        all_arrays.update({f'{name}_ah_ecef_km':ah, f'{name}_ph_raw_ecef_km':ph['pos'],
            f'{name}_ph_segment_ecef_km':phpos, f'{name}_s_common_km':common,
            f'{name}_ah_aligned_ecef_km':ah_aligned,f'{name}_ph_aligned_ecef_km':ph_aligned,
            f'{name}_position_error_ecef_m':difference,f'{name}_position_error_norm_m':norms,
            f'{name}_ph_raw_group_time_s':ph['group_s'],f'{name}_ph_segment_group_time_s':seg['group_s'],
            f'{name}_ah_group_time_s':d['samples'][:,6],f'{name}_ph_segment_p':seg['p'],
            f'{name}_ah_phase_k_rad_m':d['samples'][:,3:6],
            f'{name}_ah_rx_intersection_ecef_km':ah_rx,f'{name}_ph_rx_intersection_ecef_km':ph_rx})
        path_data=ph['path_data']
        raw_ne=np.asarray(path_data['electron_density'],float).reshape(-1)*1e6
        n=min(len(raw_ne),cross_index+1)
        analytic=_batch_ne(d['case'],d['model'].provider,ph['pos'][:n])
        relative=np.abs(raw_ne[:n]-analytic)/np.maximum(analytic,1.)
        mask=analytic>1e6
        medium_audit=dict(sample_count=int(n),ne_relative_rms=float(np.sqrt(np.mean(relative[mask]**2))),
            ne_relative_max=float(np.max(relative[mask])),ne_absolute_max_m3=float(np.max(np.abs(raw_ne[:n]-analytic))),
            relative_denominator_floor_m3=1e6)
        if all(k in path_data for k in ('geomag_x','geomag_y','geomag_z')):
            ph_b=np.column_stack([_vector(path_data,k) for k in ('geomag_x','geomag_y','geomag_z')])[:n]
            medium_audit['B_ecef_error_max_T']=float(np.max(np.linalg.norm(ph_b-b,axis=1)))
        records[name]=dict(tid_amplitude=d['amp'], source_summary=d['source_summary'],source_npz=d['source_npz'],
            source_beam=d['source_beam'], metrics=metrics,
            ph_stop=dict(ray_label=ph['label'],raw_points=len(ph['pos']),crossing_index=cross_index,
                         crossing_fraction=alpha,raw_last_ecef_km=ph['pos'][-1].tolist(),
                         crossed_fixed_exit_plane=True,matlab_elapsed_s=float(ph['runtime']['elapsed_s'])),
            start_state=dict(position_ecef_km=ah[0].tolist(),wavevector_rad_m=d['initial_k_rad_m'].tolist(),
                             ph_dir_k_over_k0=d['initial_p'].tolist(),phase_index=float(np.linalg.norm(d['initial_p'])),
                             ah_n2=d['initial_n2'],ah_n2_dispersion_residual=d['initial_dispersion_residual']),
            plane_contract=dict(center_ecef_km=target.tolist(),normal_ecef=normal.tolist(),
                                ah_exit_ecef_km=ah[-1].tolist(),ph_exit_ecef_km=phpos[-1].tolist(),
                                rx_plane_center_ecef_km=rx.tolist(),rx_plane_normal_ecef=rx_normal.tolist(),
                                low_layer_tx_km=float(low_tx),low_layer_rx_ah_km=ah_low,low_layer_rx_ph_km=ph_low),
            medium_audit=medium_audit)
        print(f"S4W {name}: label={ph['label']} RMS={metrics['path_rms_m']:.3f} m max={metrics['path_max_m']:.3f} m",flush=True)
    summary=dict(task='AH3D-ONEWAY-HYBRID-20261105',stage='S4w',
        scope='PHaRLAP external background ray comparison on the fixed entrance-to-exit segment; scattering fields and receiver power are not evaluated.',
        error_convention='AH minus PH; position RMS/max and plane/RX offset are nonnegative norms; azimuth difference wrapped to [-180,180) degrees.',
        alignment='Integrated geometric path from each solver, measured from common entrance; positions linearly interpolated on 1001 shared samples through the shorter segment. Plane endpoint and RX intersection compared separately.',
        group_delay='PH state group_path in metres divided by c versus AH integrated group time; total adds identical TX continuation and each outgoing phase-normal vacuum continuation to the fixed RX plane. Only the segment is independently traced by PH.',
        ground_and_arrival='Existing S4u/v convention: phase normal continued in vacuum to fixed RX tangent plane; arrival is the reversed phase normal in the local ENU frame. It is not a separately traced PH low-layer group ray.',
        medium=dict(earth_radius_km=6371.,frequency_mhz=8.,OX_mode='O (+1)',
            geomagnetic_ECEF_T=b.tolist(),collision_Hz=0.,time_s=0.,
            ionosphere_grid_parms=gp.tolist(),geomagnetic_grid_parms=bp.tolist(),
                    electron_density_grid_units='electrons/cm^3',
                    tol=list(tol) if tol is not None else [1e-8,.01,10.]),cases=records)
    np.savez_compressed(OUT/'results.npz',**all_arrays)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def main():
    started=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    cases, reference = load_accepted()
    gp,bp,b = build_input(cases)
    run_matlab()
    analyze(cases,reference,gp,bp,b)
    print(f'S4W_COMPLETE elapsed={time.perf_counter()-started:.1f} s output={OUT}',flush=True)


if __name__=='__main__':
    main()
