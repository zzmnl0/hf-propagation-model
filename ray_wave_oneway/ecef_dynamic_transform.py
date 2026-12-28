"""Joint physical-delay / Doppler transform for the S4t ECEF link."""

from __future__ import annotations

import numpy as np

from .wideband import _pulse


def weights(n, name):
    if name == "rectangular":
        return np.ones(n)
    if name == "hann":
        return .5-.5*np.cos(2.*np.pi*np.arange(n)/n)
    raise ValueError("window must be rectangular or periodic hann")


def transform(frequency_hz, slow_time_s, values, frequency_window, time_window,
              tau_ref_s, *, f0_hz=8_000_000.):
    """Use exp(-i omega t): FFT in f, IFFT in physical slow time."""
    f = np.asarray(frequency_hz, float)
    t = np.asarray(slow_time_s, float)
    values = np.asarray(values, complex)
    if (values.shape != (len(f), len(t)) or len(t) < 2 or
            not np.all(np.isfinite(values)) or not np.all(np.isfinite(t))):
        raise ValueError("joint response must be a finite frequency x slow-time array")
    dt = float(t[1]-t[0])
    if dt <= 0 or not np.allclose(np.diff(t), dt, rtol=0., atol=1.e-10):
        raise ValueError("slow time must be uniformly increasing")
    wf, wt = weights(len(f), frequency_window), weights(len(t), time_window)
    delay, pulses = _pulse(values, f, wf, tau_ref_s, carrier_frequency_hz=f0_hz)
    doppler = np.fft.fftshift(np.fft.fftfreq(len(t), dt))
    field = np.fft.fftshift(np.fft.ifft(pulses*wt[None, :], axis=1), axes=1)
    field *= np.exp(2j*np.pi*doppler*t[0])[None, :]
    return delay, doppler, field, wf, wt


def direct_transform(frequency_hz, slow_time_s, values, delay_s, doppler_hz,
                     frequency_window, time_window, *, f0_hz=8_000_000.):
    """Independent direct sum on the absolute time and delay coordinates."""
    f, t = np.asarray(frequency_hz), np.asarray(slow_time_s)
    wf, wt = weights(len(f), frequency_window), weights(len(t), time_window)
    kf = np.exp(-2j*np.pi*np.outer(delay_s, f-f0_hz))/len(f)
    kt = np.exp(2j*np.pi*np.outer(t, doppler_hz))/len(t)
    return kf@(np.asarray(values)*wf[:, None]*wt[None, :])@kt


def products(frequency_hz, slow_time_s, bg, delta, tau_ref_s, *,
             frequency_window="rectangular", time_window="rectangular", source_power_W=1.):
    if not np.isfinite(source_power_W) or source_power_W <= 0.:
        raise ValueError("source power must be finite and positive")
    bg, delta = np.asarray(bg, complex), np.asarray(delta, complex)
    total = bg+delta
    delay, doppler, hbg, wf, wt = transform(frequency_hz, slow_time_s, bg,
                                             frequency_window, time_window, tau_ref_s)
    _, _, hdelta, _, _ = transform(frequency_hz, slow_time_s, delta,
                                    frequency_window, time_window, tau_ref_s)
    _, _, htotal, _, _ = transform(frequency_hz, slow_time_s, total,
                                    frequency_window, time_window, tau_ref_s)
    pbg, pdelta, ptotal = abs(hbg)**2, abs(hdelta)**2, abs(htotal)**2
    cross = 2.*np.real(hbg*hdelta.conj())
    energy = np.mean(abs(wf[:, None]*wt[None, :]*total)**2)
    parseval = abs(np.sum(ptotal)-energy)/max(energy, 1.e-300)
    identity = np.max(abs(ptotal-pbg-pdelta-cross))/max(np.max(ptotal), 1.e-300)
    closure = np.linalg.norm(htotal-hbg-hdelta)/max(np.linalg.norm(htotal), 1.e-300)
    direct = direct_transform(frequency_hz, slow_time_s, total, delay, doppler,
                              frequency_window, time_window)
    direct_error = np.linalg.norm(htotal-direct)/max(np.linalg.norm(direct), 1.e-300)
    return {"frequency_hz": np.asarray(frequency_hz), "slow_time_s": np.asarray(slow_time_s),
            "delay_s": delay, "doppler_hz": doppler, "frequency_window": wf, "time_window": wt,
            "h_bg": hbg, "h_delta": hdelta, "h_total": htotal,
            "P_bg": pbg, "P_delta": pdelta, "P_total": ptotal, "P_cross": cross,
            "parseval_error": float(parseval), "power_identity_error": float(identity),
            "field_closure_error": float(closure), "direct_dft_error": float(direct_error),
            "tau_ref_s": float(tau_ref_s), "source_power_W": float(source_power_W),
            "frequency_window_mean_square": float(np.mean(wf**2)),
            "time_window_mean_square": float(np.mean(wt**2)),
            "window_gain_compensated": False}


def verify_synthetic(tau_ref_s):
    n = 32
    f = 8_000_000.+500.*np.arange(-n//2, n//2)
    t = -20.+1.25*np.arange(n)
    expected_delay = tau_ref_s+3./16_000.
    expected_doppler = 4./40.
    signal = np.exp(1j*(.37+2.*np.pi*((f[:, None]-8_000_000.)*expected_delay-
                                      expected_doppler*t[None, :])))
    delay, doppler, h, _, _ = transform(f, t, signal, "rectangular", "rectangular", tau_ref_s)
    index = np.unravel_index(np.argmax(abs(h)), h.shape)
    direct = direct_transform(f, t, signal, delay, doppler, "rectangular", "rectangular")
    return {"delay_error_s": float(abs(delay[index[0]]-expected_delay)),
            "doppler_error_hz": float(abs(doppler[index[1]]-expected_doppler)),
            "peak_complex_error": float(abs(h[index]-np.exp(.37j))),
            "direct_dft_error": float(np.linalg.norm(h-direct)/np.linalg.norm(direct))}
