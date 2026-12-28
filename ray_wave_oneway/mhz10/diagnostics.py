"""Physical diagnostics for the one-way 10 MHz experiment."""
import csv
import json
import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import minimize

from .link import OUTPUT, fetch
from .maxwell import flux
from .window import json_scalar
from .scene import environmental_points
from .art import DATA, read_json


def csv_write(name, labels, rows):
    with (DATA/name).open("w", encoding="utf-8-sig", newline="") as fp:
        f = csv.writer(fp)
        f.writerow(labels)
        f.writerows(rows)


def face_data(root):
    off, on = (fetch(root/f"faces_{k}.npz") for k in ('off', 'on'))
    for d in 'uvs':
        assert np.array_equal(off[d], on[d])
    for d in 'suv':
        x, y = {'s': ('u', 'v'), 'u': ('v', 's'), 'v': ('u', 's')}[d]
        for sign in '+-':
            tag = d+sign
            diff = on[tag]-off[tag]
            if d == 's':
                diff = diff.transpose(1, 0, 2)
            field = np.linalg.norm(diff[..., :3], axis=-1)
            q = flux(diff)[..., 'uvs'.index(d)]*(1. if sign == '+' else -1.)
            assert q.shape == (len(off[y]), len(off[x]))
            yield tag, off[x], off[y], field, q, off[d][-1 if sign == '+' else 0]


def faces(root):
    out = {}
    for tag, x, y, field, q, value in face_data(root):
        area = np.ptp(x)*np.ptp(y)
        def integral(a):
            return trapezoid(trapezoid(a, x=x, axis=1), x=y)
        iy, ix = np.unravel_index(q.argmax(), q.shape)
        out[tag] = dict(coord_m=value, area_m2=area, peak_E_V_m=field.max(),
                        peak_W_m2=q.max(), net_W=integral(q), outward_W=integral(np.maximum(q, 0.)),
                        outward_mean_W_m2=integral(np.maximum(q, 0.))/area,
                        peak_xy_m=[x[ix], y[iy]])
    total = sum(d['outward_W'] for d in out.values())
    for d in out.values():
        d['outward_fraction'] = d['outward_W']/total
    assert 0.99 < out['s+']['outward_fraction'] <= 1.
    return out


def spectrum(w, p):
    """Finite aperture Fourier weights, relative to each continuous O-spectrum maximum."""
    result = {}
    k0 = w['carrier'][:2]
    u, v = w['u']*.001, w['v']*.001
    for name, field in [('O_total', w['on_field'][..., 0]),
                        ('O_difference', (w['on_field']-w['off_field'])[..., 0])]:
        scale = np.sum(abs(field))
        def magnitude(q):
            return abs(np.exp(-1j*q[0]*u)@field@np.exp(-1j*q[1]*v))/scale
        peak = minimize(lambda q: -magnitude(q), np.zeros(2), method='Nelder-Mead',
                        options={'xatol': 1.e-10, 'fatol': 1.e-14})
        match = magnitude((p-k0)*1000.)
        mp = -peak.fun
        assert peak.success and 0 < match <= mp and np.max(abs(np.fft.fft2(field)))/scale <= mp+1e-12
        result[name] = dict(peak_tangent_rad_m=peak.x*.001+k0, matched_to_peak_dB=20.*np.log10(match/mp))
    return result


def absorption():
    h = environmental_points()
    top = h['h'].argmax()
    levels = np.array([0., 90., 150., 200., h['h'][top]])
    up = np.interp(levels, h['h'][:top+1], h['cumulative'][:top+1])
    down = np.interp(levels, h['h'][:top-1:-1], h['cumulative'][:top-1:-1])
    total = np.diff(up-down)
    assert abs(sum(total)-h['cumulative'][-1]) < 1.e-9
    csv_write('absorption.csv', ['lower_km','upper_km','up_dB','down_dB','total_dB','share_percent'],
              zip(levels[:-1], levels[1:], np.diff(up), -np.diff(down), total, 100.*total/total.sum()))
    cols = [h['x'], h['ds'], h['h'], h['ne'], np.linalg.norm(h['B'], axis=1), h['chi'],
            h['en'], h['ei'], h['cumulative']]
    csv_write('environment.csv', ['along_km', 'length_km', 'height_km', 'Ne_per_m3', 'B_microT',
              'k_B_degree', 'electron_neutral_s-1', 'electron_ion_s-1', 'cumulative_absorption_dB'],
              np.column_stack(cols)[np.unique(np.r_[np.arange(0, len(cols[0]), 32), top, len(cols[0])-1])])
    return dict(boundaries_km=levels, up_dB=np.diff(up), down_dB=-np.diff(down),
                total_dB=total, fraction=total/total.sum(), B_min_max_uT=[cols[4].min(), cols[4].max()])


def summary_tables():
    ray = read_json(OUTPUT/'rays/case.json')
    joined = read_json(OUTPUT/'paths/fine/actual.json')
    power = read_json(OUTPUT/'receive/fine/power.json')
    delay = read_json(OUTPUT/'receive/fine/delay.json')
    A, B, C = ray['case1']['result'], ray['bubble_only']['result'], joined['case2_tail']
    turn = joined['full_case2']
    names = ['case1', 'B', 'case2']
    rows = [
        ('surface_to_landing_km', A['surface_km'], B['surface_km'], turn['surface_km']),
        ('geometric_km', A['geometric_km'], B['geometric_km'], turn['path_km']),
        ('turning_height_km', A['turning_height_km'], B['turning_height_km'], turn['height_km']),
        ('distance_to_RX_m', 0., joined['B_repeat']['separation_m'], C['separation_m']),
        ('arrival_at_landing_ms', *(delay['representative_'+s+'_s']*1e3 for s in names)),
        ('fixed_RX_group_delay_ms', *(delay['channels'][s]['fit_s']*1e3 for s in names))]
    rows.extend(('landing_'+key, A[key], B[key], C[key]) for key in
                ['end_lat_deg','end_lon_deg','arrival_az_deg','arrival_el_deg'])
    rows.extend(('RX_'+key, *(power['modes'][s][key] for s in names)) for key in
                ['az_deg','el_deg','peak_W','fixed_W','loss_dB','absorption_reference_dB'])
    assert np.isclose(power['all_changes']['total_change_W'],
                      power['bubble_changes']['total_change_W']+power['local']['total_change_W'],atol=1e-14)
    csv_write('metrics.csv', ['metric', *names, 'case2_minus_case1', 'B_minus_case1', 'case2_minus_B'],
              ([key, a, b, c, c-a, b-a, c-b] for key, a, b, c in rows))
    lobe = read_json(OUTPUT/'paths/fine/exit_lobe.json')
    peaks = [('difference_peak', lobe['ground'], lobe['phase_centre_uv_m'], lobe['start_p_rad_m'], 0.)]
    for name in ('connected_O_difference','connected_O_total'):
        d = lobe[name]
        peaks.append((name,d,d['centre_uv_m'],d['tangent_rad_m'],d['relative_to_peak_dB']))
    csv_write('branches.csv', ['component','u_m','v_m','ku_rad_m','kv_rad_m','relative_to_own_peak_dB',
              'east_of_RX_m','north_of_RX_m','distance_to_RX_m','arrival_az_deg','arrival_el_deg'],
              ([name,*q,*p,db,d['east_m'],d['north_m'],d['separation_m'],d['arrival_az_deg'],d['arrival_el_deg']]
               for name,d,q,p,db in peaks))


def main():
    results = {'absorption': absorption()}
    for key in ('standard', 'wide', 'fine', 'expanded'):
        d = OUTPUT/'wave'/key
        if not (d/'faces_on.npz').exists():
            continue
        F = faces(d)
        results[key] = {'faces': F}
        path = OUTPUT/'paths'/key/'actual.json'
        if path.exists() and 'connected' in (pair := read_json(path)):
            w = fetch(d/'fields.npz')
            results[key]['spectrum'] = spectrum(w, np.asarray(pair['connected']['exit_tangent_rad_m']))
            e = w['off_center_EH']
            x, y = np.meshgrid(w['u'], w['v'], indexing='ij')
            S = flux(e)[..., 2]
            scale = w['scales_m'][:2]
            z = ((x-w['body_uvs_m'][0])/scale[0])**2 + (y/scale[1])**2
            results[key]['illumination'] = dict(incident_fraction_in_1e_ellipse=S[z<=1.].sum()/S.sum(),
                weighted_mean=np.sum(S*np.exp(-z))/S.sum(), center_to_axis=np.linalg.norm(w['off_body_S'])/
                np.linalg.norm(w['off_beam_S']))
        print(key, 's+', F['s+'], flush=True)
    keys = list(results['fine']['faces']['s+'])
    csv_write('six_faces.csv', ['face']+[k for k in keys if k != 'peak_xy_m'],
              ([tag]+[row[k] for k in keys if k != 'peak_xy_m'] for tag, row in results['fine']['faces'].items()))
    (OUTPUT/'diagnostics.json').write_text(json.dumps(results, default=json_scalar, indent=2))
    summary_tables()


if __name__ == "__main__":
    main()
