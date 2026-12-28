"""Fixed-receiver angle, power and delay diagnostics for the paired whole-bubble PE."""
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize, minimize_scalar
from scipy.special import sinc
from scipy.integrate import simpson

from . import art
from .art import BLUE, TEAL, RED, VIOLET, INK, MUTED, axes_style, export, panel, plt, read_json
from .beam_attenuation import attenuate_gaussian
from .beam_optics import gaussian_overlap, waist
from .bubble_pe import correction
from .bubble_transfer import DEST as TRANSFER, dataset, gaussian, kernel
from .diagnostics import csv_write
from .link import F0, OUTPUT, PORTS, RX_RADIUS, fetch, folder, optical_map, source_rx
from .receive import FREQ_AXIS, K0, LookScan, central_delay, p_look
from .window import json_scalar


DEST = OUTPUT / 'bubble/rx'
COLORS = (BLUE, TEAL, VIOLET)
LABELS = ('A  无泡', 'B  有泡', 'B−A  复响应差')


def port_fields(d, pe, coordinates, carrier):
    if 'A_coef' not in pe:
        raise ValueError('Both reference and bubble wave fronts must come from the paired PE.')
    return tuple(gaussian(d, tag).sample(coordinates, carrier) *
                 correction(d, pe, -1, coordinates, tag=tag) for tag in 'AB')


def transfer(center_dataset):
    data = fetch(TRANSFER / 'transfer.npz')
    offsets = data['offset_Hz']
    np.testing.assert_array_equal(offsets, FREQ_AXIS)
    field = np.empty((3, len(offsets)), complex)
    step = 125.
    x = np.arange(-19500., 19500. + step*.5, step)
    coordinates = np.stack(np.meshgrid(x, x, indexing='ij'), axis=-1)
    center_data = center_dataset[0]
    for i, df in enumerate(offsets):
        d, pe, port = dataset(df) if df else center_dataset
        for key in ('s_km', 'basis', 'origin_km'):
            np.testing.assert_allclose(d[key], center_data[key], atol=5e-11, rtol=0)
        carrier = d['A_tangent_rad_m'][-1]
        ka, kb = (kernel(d, tag, port) for tag in 'AB')
        a, b = port_fields(d, pe, coordinates, carrier)
        np.testing.assert_allclose([step**2*np.sum(abs(e)**2)/gaussian(d, tag).power_W
                                    for tag, e in zip('AB', (a, b))], 1., atol=2e-9, rtol=0)
        field[:, i] = [ka.project(coordinates, a, step**2, carrier),
                       kb.project(coordinates, b, step**2, carrier),
                       kb.overlap(gaussian(d, 'B'))]
    reference = np.stack([data[k] for k in ('A','B','quadratic')])
    np.testing.assert_allclose(field, reference, atol=2e-10, rtol=0)
    a, b, q = reference
    return offsets, np.array([a, b, b-a]), q, float(np.max(abs(field-reference)))


class ExitScan(LookScan):
    def __init__(self, axis, coordinates, field, steering, carrier, make):
        self.u = self.v = axis
        self.du = (axis[1] - axis[0])**2
        self.uv = coordinates
        self.wave = field
        self.p, self.carrier = steering, carrier
        self.make = make
        self.f = self.du * self.wave * make(steering).sample(coordinates, carrier)
        self.h = 2.e-5

        def coefficients(j):
            template = make(steering + self.h*j).template_on_exit
            phase_ramp = -1j*(template.tangent_rad_m-template.curvature_rad_m2.conj()@template.center_m)
            return template.sample(np.zeros(2)).conjugate(), phase_ramp

        base, ramp = coefficients(np.zeros(2))
        shifts = np.array([[1,0], [-1,0], [0,1], [0,-1], [1,1], [-1,-1]])
        nearby = [coefficients(q) for q in shifts]
        self.log = np.linalg.lstsq(self.poly(shifts), np.log([v/base for v, _ in nearby]), rcond=None)[0]
        self.grad = np.linalg.lstsq(shifts, np.stack([g-ramp for _, g in nearby]), rcond=None)[0]


def angle_scan(d, pe, port, center):
    axis = np.arange(-20000., 20000. + 50., 100.)
    coordinates = np.stack(np.meshgrid(axis, axis, indexing='ij'), axis=-1)
    p = fetch(PORTS / 'geometry.npz')['rx_tangent']
    boresight = np.rad2deg([np.arctan2(-p[0], p[1]), np.arccos(np.linalg.norm(p)/K0)])
    boresight[0] %= 360
    az = boresight[0] + np.linspace(-.65, .65, 145)
    el = boresight[1] + np.linspace(-.86, .86, 171)
    azel = np.stack(np.meshgrid(az, el), axis=-1)
    carrier = d['A_tangent_rad_m'][-1]
    scans = [ExitScan(axis, coordinates, field, p, carrier,
                      lambda k, kind=tag: kernel(d, kind, port, waist(RX_RADIUS, tangent_rad_m=k)))
             for tag, field in zip('AB', port_fields(d, pe, coordinates, carrier))]

    def fields(angles, direct=False):
        a, b = (s.direct(p_look(angles)) if direct else s.response(angles) for s in scans)
        return np.array([a, b, b-a])

    values = fields(azel)
    powers = abs(values)**2
    integral = fields(boresight, direct=True)
    np.testing.assert_allclose(integral, center, atol=3e-11, rtol=0)
    spectral = [s.make(p).spectral_contributions(axis, axis, s.wave, carrier)[2].sum() for s in scans]
    np.testing.assert_allclose(spectral, integral[:2], atol=5e-13, rtol=0)
    peaks = []
    for i, pmap in enumerate(powers):
        index = np.unravel_index(pmap.argmax(), pmap.shape)
        fit = minimize(lambda q: -1e3*abs(fields(q)[i])**2, azel[index],
                       method='Nelder-Mead', options={'xatol': 1e-8, 'fatol': 1e-11})
        assert fit.success and az[0] < fit.x[0] < az[-1] and el[0] < fit.x[1] < el[-1]
        v = abs(fields(fit.x, direct=True)[i])**2
        edge = np.max([pmap[0].max(), pmap[-1].max(), pmap[:, 0].max(), pmap[:, -1].max()])
        assert edge < .01 * v
        peaks.append([*fit.x, v])
    peaks = np.array(peaks)
    # Compare the accelerated complex scan with direct quadrature at all peaks and across the grid.
    probes = np.vstack((peaks[:, :2], boresight, azel[::20, ::18].reshape(-1, 2)))
    direct = np.stack([fields(q, direct=True) for q in probes], axis=1)
    scan_error = np.max(abs(fields(probes)-direct))
    assert scan_error < 1e-5 * max(abs(center[:2]))
    return az, el, values, peaks, boresight, float(scan_error)


def check_analytic(center):
    meta = fetch(PORTS / 'geometry.npz')
    tx, rx = source_rx(F0, meta)
    result = {}
    for i, name in enumerate(('direct', 'fullB')):
        d = fetch(folder(0) / (name + '.npz'))
        mapping = optical_map(d, meta['tx_pol'], meta['rx_pol'])
        incident = attenuate_gaussian(tx, d['loss_gradient'], mapping.q_in_m, mapping.p_in_rad_m)
        h = gaussian_overlap(rx, mapping.forward(incident))
        result['AB'[i]] = dict(H=h, power_W=abs(h)**2,
                             paired_power_relative=abs(center[i]/h)**2-1.,
                             paired_phase_rad=np.angle(center[i]/h))
    return result


def show_angles(az, el, values, peaks, boresight):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.6, 4.55))
    fig.subplots_adjust(left=.09, right=.908, bottom=.156, top=.876, wspace=.30)
    powers = 1e3*abs(values)**2
    panel(ax, 'a', '无泡与有泡的固定站来波方向')
    panel(bx, 'b', '同一固定站的复响应差')
    for i, (color, style) in enumerate(((BLUE, 'solid'), (TEAL, 'dashed'))):
        ax.contour(az, el, powers[i]/(1e3*peaks[i, 2]), [.1, .5],
                   colors=[color], linewidths=[.85, 1.8], linestyles=style)
        ax.scatter(*peaks[i, :2], marker=('o', 'D')[i], s=42, c=color,
                   ec='white', linewidth=.8, label=LABELS[i]+'主峰', zorder=4)
    mesh = bx.pcolormesh(az, el, powers[2], vmin=0, cmap='cividis',
                        shading='nearest', rasterized=True)
    bx.scatter(*peaks[2, :2], marker='D', s=40, c=VIOLET, ec='white', linewidth=.9,
               label='B−A 最大值', zorder=4)
    for a in (ax, bx):
        a.scatter(*boresight, marker='+', s=80, c=INK if a is ax else 'white',
                  linewidth=1.7, label='固定指向', zorder=5)
        a.set(xlim=(az[0], az[-1]), ylim=(el[0], el[-1]),
              xlabel='来波方位角 (°)', ylabel='来波仰角 (°)')
        a.xaxis.set_major_locator(art.MaxNLocator(5))
        a.yaxis.set_major_locator(art.MaxNLocator(5))
        a.ticklabel_format(axis='both', style='plain', useOffset=False)
    ax.legend(loc='upper left', fontsize=8.9)
    bx.legend(loc='upper left', fontsize=8.9, labelcolor='white')
    cb_ax = fig.add_axes([.923, .156, .013, .72])
    cb = fig.colorbar(mesh, cax=cb_ax)
    cb.outline.set_visible(False)
    cb.ax.set_title('mW', fontsize=9., pad=8)
    fig.text(.09, .035, '等值线为各自主峰功率的 10% 和 50%。', color=MUTED, fontsize=9.2)
    fig.text(.553, .035, '每个方向先做复投影相减，再取模平方。', color=MUTED, fontsize=9.2)
    export(fig, 'bubble_rx_angles', axes=[ax, bx])


def show_power(center, peaks, terms):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.6, 4.55))
    fig.subplots_adjust(left=.09, right=.97, bottom=.18, top=.876, wspace=.33)
    panel(ax, 'a', '接收功率与固定指向')
    panel(bx, 'b', '固定指向下的相干功率变化')
    resolved = 1e3*np.array([abs(center[0])**2, peaks[1, 2], abs(center[1])**2])
    height = resolved.max()
    ax.bar(range(3), resolved, width=.59, color=[BLUE, '#58A899', TEAL])
    ax.set(xlim=(-.6, 2.6), ylim=(0, 1.19*height), ylabel='接收功率 (mW)', xticks=range(3),
           xticklabels=['A\n固定方向', 'B\n峰值方向', 'B\n固定方向'])
    for x, value in enumerate(resolved):
        ax.text(x, value + .031*height, f'{value:.2f}', ha='center', color=INK, fontsize=9.6)
    terms = 1e3*np.asarray(terms)
    bottom, top = min(0., terms.min()), max(0., terms.max())
    span = top - bottom
    bx.bar(range(3), terms, width=.59, color=[VIOLET, RED, INK])
    bx.axhline(0, color=MUTED, lw=.8)
    bx.set(xlim=(-.6, 2.6), ylim=(bottom-.13*span, top+.13*span),
           ylabel='功率分量 (mW)', xticks=range(3),
           xticklabels=['复响应差平方', '相干交叉项', '净变化'])
    for x, value in enumerate(terms):
        bx.text(x, value + .027*span*(1 if value >= 0 else -1), f'{value:+.2f}', ha='center',
                va='bottom' if value > 0 else 'top', color=INK, fontsize=9.6)
    for a in (ax, bx):
        axes_style(a)
    export(fig, 'bubble_rx_power', axes=[ax, bx])


def synthesis(offsets, field, reference):
    """Use the computed frequency band after rephasing to the A delay."""
    spectrum = field*np.exp(-2j*np.pi*offsets*reference)
    frequency = np.linspace(offsets[0], offsets[-1], 2001)
    bandwidth = np.ptp(offsets)
    interpolated = CubicSpline(offsets, spectrum, axis=1)(frequency)

    def evaluate(t, channels=interpolated, f=frequency):
        weights = np.exp(-2j*np.pi*np.atleast_1d(t)[:, None]*f)
        return abs(simpson(channels[None, :, :]*weights[:, None, :], x=f, axis=2)/bandwidth)**2

    time = np.linspace(-2.5/bandwidth, 2.5/bandwidth, 1251)
    response = np.concatenate([evaluate(t) for t in np.array_split(time, 12)])
    centers = []
    for i, j in enumerate(np.argmax(response, axis=0)):
        assert 0 < j < len(time)-1
        interval_us = time[[j-1, j+1]]*1e6
        def peak(channels, freq):
            ans = minimize_scalar(lambda t: -evaluate(t*1e-6, channels, freq)[0, i],
                                  method='bounded', bounds=interval_us, options={'xatol': 1e-5})
            assert ans.success
            return ans.x
        fine = peak(interpolated, frequency)
        coarse = peak(interpolated[:, ::2], frequency[::2])
        assert abs(fine-coarse) < 1e-3
        centers.append(fine)
    # A flat transfer across this rectangular band synthesizes a sinc-squared power kernel.
    np.testing.assert_allclose(evaluate(np.array([0., .5/bandwidth, 1./bandwidth]),
                                       np.ones((1, len(frequency))))[:, 0],
                               sinc(np.array([0., .5, 1.]))**2, atol=1e-10, rtol=0)
    return time, response / response[:, 0].max(), np.array(centers)


def show_time(offsets, relative_phase, delays, time, response, band):
    fig = plt.figure(figsize=(10.6, 7.65))
    grid = fig.add_gridspec(2, 2, wspace=.32, hspace=.49, left=.119, bottom=.092,
                           right=.97, top=.923, height_ratios=[.9, 1.1])
    ax = fig.add_subplot(grid[0, 0])
    bx = fig.add_subplot(grid[0, 1])
    cx = fig.add_subplot(grid[1, :])
    panel(ax, 'a', '回地与固定站的时延差')
    left, right = min(0., delays.min()), max(0., delays.max())
    span = right-left
    for y, val, color in zip((2, 1, 0), delays, COLORS):
        ax.barh(y, val, height=.49, color=color)
        ax.text(val + .022*span*(1 if val >= 0 else -1), y, f'{val:+.2f}', va='center', color=INK,
                ha='left' if val >= 0 else 'right', fontsize=9.4)
    ax.axvline(0, color=MUTED, lw=.8)
    ax.set(xlim=(left-.23*span, right+.23*span), ylim=(-.6, 2.6), yticks=[0, 1, 2],
           yticklabels=['复响应差相对 A', '固定站 B 减 A', '各自回地 B 减 A'], xlabel='时延差 (μs)')
    panel(bx, 'b', '固定站七频差相位')
    for i, (color, label) in enumerate(zip(COLORS[1:], ('B 与 A', '复响应差与 A'))):
        bx.plot(offsets*.001, 2*np.pi*offsets*delays[i+1]*1e-3,
                c=color, ls=('-', '--')[i], lw=1.4, label=label)
        bx.scatter(offsets*.001, relative_phase[i]*1e3, s=27, c=color, ec='white',
                   linewidth=.65, zorder=4)
    bx.set(xlim=(1.1e-3*offsets[0], 1.1e-3*offsets[-1]), xlabel='相对 10 MHz 的频偏 (kHz)',
           ylabel='去中心相位后的差相位 (mrad)', xticks=np.linspace(offsets[0]*.001, offsets[-1]*.001, 5))
    bx.legend(loc='best', fontsize=9)
    panel(cx, 'c', f'{band/1000:g} kHz 频带合成的时延响应')
    for i, (color, label) in enumerate(zip(COLORS, LABELS)):
        cx.plot(time*1e6, response[:, i], c=color, lw=1.85, ls=('-', '--', ':')[i], label=label)
    cx.axvspan(-1e6/band, 1e6/band, alpha=.5, color='#F0F4F7', zorder=0)
    cx.set(xlim=(1e6*time[0], 1e6*time[-1]), ylim=(0, 1.08*response.max()), xlabel='相对无泡群时延 (μs)',
           ylabel='功率（相对于 A 的峰值）')
    cx.legend(loc='upper right', fontsize=9.)
    cx.text(.016, .76, f'矩形频带首零点间距  {2e6/band:.0f} μs',
            transform=cx.transAxes, color=MUTED, fontsize=9.2)
    export(fig, 'bubble_rx_delay', axes=[ax, bx, cx])


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    art.QA = DEST / 'figure_checks'
    art.QA.mkdir(exist_ok=True)
    central = dataset()
    offsets, field, quadratic, repeat_error = transfer(central)
    zero = np.flatnonzero(offsets == 0).item()
    center = field[:, zero]
    a, b, d = field
    if not np.isfinite(field).all() or np.any(abs(field) == 0.):
        raise ValueError('A, B and B-A need nonzero finite spectra for phase-slope diagnostics.')
    path = TRANSFER.parent / 'path'
    t0, t1 = (read_json(path/name)['representative_time_s'] for name in ('summary_A.json', 'summary.json'))
    fits = {key: central_delay(offsets, h, ref) for key, h, ref in (
        ('A', a, t0), ('B', b, t0), ('B_minus_A', d, t0), ('B_over_A', b/a, 0.),
        ('difference_over_A', d/a, 0.))}
    pe_metrics = read_json(TRANSFER / 'metrics.json')
    for key, reference in [('A', 'A'), ('B', 'B'), ('B_over_A', 'bubble'), ('B_minus_A', 'difference')]:
        assert abs(fits[key]['fit_s']-pe_metrics[reference]['delay']['fit_s']) < 2e-12
    delays = 1e6*np.array([t1-t0, fits['B_over_A']['fit_s'],
                          fits['difference_over_A']['fit_s']])
    assert abs(fits['B_minus_A']['fit_s']-fits['A']['fit_s']-delays[2]*1e-6) < 2e-12
    relative = field[1:]/a
    relative_phase = np.angle(relative/relative[:, zero, None])
    tv, response, synthesized = synthesis(offsets, field, fits['A']['fit_s'])
    az, el, scan, peaks, boresight, scan_error = angle_scan(*central, center)
    powers = abs(center)**2
    terms = (powers[2], 2*np.real(center[0].conjugate()*center[2]), powers[1]-powers[0])
    assert abs(terms[0]+terms[1]-terms[2]) < 3e-15
    angular_powers = abs(scan)**2
    angular_cross = 2*np.real(scan[0].conjugate()*scan[2])
    np.testing.assert_allclose(angular_powers[2]+angular_cross, angular_powers[1]-angular_powers[0],
                               atol=3e-15, rtol=0)
    d, _, port = central
    absorption = [float(d[tag+'_absorption_dB'][-1] + fetch(port/f'tail_{tag}_1050.npz')['absorption_dB'])
                  for tag in 'AB']
    band = int(np.ptp(offsets))
    metrics = dict(frequency_Hz=F0, exit_reference_arclength_km=d['s_km'][-1], local_body_enabled=False,
                   A_H=center[0], B_H=center[1], difference_H=center[2],
                   A_W=powers[0], B_W=powers[1], A_loss_dB=-10*np.log10(powers[0]),
                   B_loss_dB=-10*np.log10(powers[1]), fixed_rx_loss_increase_dB=-10*np.log10(powers[1]/powers[0]),
                   change_percent=100*terms[2]/powers[0], difference_field_W=terms[0], cross_W=terms[1],
                   net_change_W=terms[2], phase_B_over_A_deg=np.angle(center[1]/center[0], deg=True),
                   phase_difference_over_A_deg=np.angle(center[2]/center[0], deg=True),
                   fixed_arrival_azel_deg=boresight, scan_peaks_az_el_W=peaks,
                   scan_peaks_relative_to_fixed_loss_dB=10*np.log10(peaks[:2, 2]/powers[:2]),
                   A_B_reference_collision_absorption_dB=absorption,
                   absolute_delay_s={k: fits[k]['fit_s'] for k in ['A', 'B', 'B_minus_A']},
                   delays_ray_fixed_difference_us=delays, ray_delay_s=[t0, t1],
                   delays_and_frequency_step_response=fits,
                   synthesis_band_Hz=band, synthesis_first_null_us=1e6/band,
                   synthesis_peak_relative_to_A_us=synthesized, repeat_transfer_abs_error=repeat_error,
                   steering_complex_max_abs_error=scan_error, whole_link_paraxial=check_analytic(center),
                   B_quadratic_H=quadratic[zero], B_quadratic_W=abs(quadratic[zero])**2)
    (DEST / 'metrics.json').write_text(json.dumps(metrics, default=json_scalar, indent=2)+'\n', encoding='utf-8')
    np.savez_compressed(DEST / 'complex_response.npz', offset_Hz=offsets, transfer=field,
                        quadratic_transfer=quadratic, az_deg=az,
                        el_deg=el, angle_response=scan, delays_relative_to_A_s=tv,
                        synthesized_relative_power=response)
    csv_write('bubble_rx_metrics.csv', ['quantity', 'A', 'B', 'B_minus_A', 'unit'], [
        ('fixed_power', powers[0], powers[1], terms[2], 'W'),
        ('fixed_mode_loss', metrics['A_loss_dB'], metrics['B_loss_dB'], metrics['fixed_rx_loss_increase_dB'], 'dB'),
        ('arrival_peak_azimuth', peaks[0, 0], peaks[1, 0], peaks[1, 0]-peaks[0, 0], 'deg'),
        ('arrival_peak_elevation', peaks[0, 1], peaks[1, 1], peaks[1, 1]-peaks[0, 1], 'deg'),
        ('steering_peak_power', peaks[0, 2], peaks[1, 2], peaks[1, 2]-peaks[0, 2], 'W'),
        ('group_delay', fits['A']['fit_s'], fits['B']['fit_s'], delays[1]*1e-6, 's'),
        ('representative_path_time', t0, t1, delays[0]*1e-6, 's'),
        ('difference_group_delay', '', '', fits['B_minus_A']['fit_s'], 's'),
        ('difference_group_delay_relative_to_A', '', '', delays[2]*1e-6, 's'),
        ('difference_power', '', '', terms[0], 'W'),
        ('cross_power', '', '', terms[1], 'W'),
        ('quadratic_B_power', '', metrics['B_quadratic_W'], '', 'W'),
        ('relative_phase_B_to_A', '', '', metrics['phase_B_over_A_deg'], 'deg'),
        ('relative_phase_difference_to_A', '', '', metrics['phase_difference_over_A_deg'], 'deg')])
    csv_write('bubble_rx_frequency.csv', ['frequency_Hz', 'A_real', 'A_imag', 'B_real', 'B_imag',
             'quadratic_B_real', 'quadratic_B_imag', 'difference_real', 'difference_imag',
             'phase_B_over_A_relative_to_f0_rad',
             'phase_difference_over_A_relative_to_f0_rad'],
              zip(F0+offsets, a.real, a.imag, b.real, b.imag, quadratic.real, quadratic.imag,
                  field[2].real, field[2].imag, *relative_phase))
    csv_write('bubble_rx_angles.csv', ['az_deg', 'el_deg', 'A_W', 'B_W', 'difference_W', 'cross_W', 'net_W'],
              zip(*(x.ravel() for x in (*np.meshgrid(az, el), *angular_powers, angular_cross,
                                      angular_powers[1]-angular_powers[0]))))
    csv_write('bubble_rx_delay.csv', ['relative_time_us', 'A_power_rel', 'B_power_rel', 'difference_power_rel'],
              zip(tv*1e6, *response.T))
    show_angles(az, el, scan, peaks, boresight)
    show_power(center, peaks, terms)
    show_time(offsets, relative_phase, delays, tv, response, band)


if __name__ == '__main__':
    main()
