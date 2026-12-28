"""Independent vacuum angular-spectrum check of the RX field functional."""
from pathlib import Path
import sys

import numpy as np
from scipy.constants import c

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ecef_receiver_integral import (analytic_gaussian_response,
    grid_integral, receiver_kernel)  # noqa: E402


def main():
    frequency = 8.e6
    k0 = 2.*np.pi*frequency/c
    length, calibration_radius, rx_radius = 20000., 1000., 1200.
    z0 = 2j*np.eye(2)/calibration_radius**2
    qmap = np.eye(2)+length*z0/k0
    z1 = z0@np.linalg.inv(qmap)
    amplitudes = np.array([1.+0j, 1./np.sqrt(np.linalg.det(qmap))])
    samples = np.zeros((1, 2, 8))
    samples[0, 1, 7] = k0*length
    beam = {"planes_m": np.array([0., length]),
            "A": np.array([np.eye(2), np.eye(2)]),
            "B": np.array([np.zeros((2, 2)), length/k0*np.eye(2)]),
            "C": np.zeros((2, 2, 2)), "D": np.array([np.eye(2), np.eye(2)]),
            "Z_rad_m2": np.array([z0, z1]), "amplitude_sqrtW_m": amplitudes,
            "samples_relative_m": samples, "connection_integral": np.zeros(2, complex)}
    arrays = {"source_coefficient_O": 1.+0j}
    rx = {"vacuum_distance_m": 0., "natural_to_ground": np.eye(2), "ground_flux": 1.,
          "center_amplitude": amplitudes[1]*np.exp(1j*k0*length)}
    kernel = receiver_kernel(beam, arrays, 0, receiver_radius_m=rx_radius, rx=rx)
    n, width = 512, 20000.
    dx = width/n
    axis = (np.arange(n)-n//2)*dx
    u, v = np.meshgrid(axis, axis, indexing="ij")
    coordinates = np.stack((u, v), axis=-1)
    receiver = np.sqrt(2./(np.pi*rx_radius**2))*np.exp(-(u*u+v*v)/rx_radius**2)
    k = 2.*np.pi*np.fft.fftfreq(n, d=dx)
    ku, kv = np.meshgrid(k, k, indexing="ij")
    paraxial_transfer = np.exp(1j*k0*length-1j*length*(ku*ku+kv*kv)/(2.*k0))
    exact_transfer = np.exp(1j*length*np.sqrt(np.maximum(k0*k0-ku*ku-kv*kv, 0.)))
    tilt_scale = .001
    comparisons = []
    fields, amplitudes_by_kernel = [], []
    for offset, tilt, factor in ((np.array([500., -300.]), np.array([tilt_scale, 0.]), 1.+.2j),
                                 (np.array([-400., 250.]), np.array([0., -tilt_scale]), -.3+.7j)):
        radius = 800.
        linear = 2.*offset/radius**2+1j*tilt
        constant = -np.dot(offset, offset)/radius**2
        field = factor*np.exp(-((u-offset[0])**2+(v-offset[1])**2)/radius**2
                              +1j*(tilt[0]*u+tilt[1]*v))
        analytic = factor*analytic_gaussian_response(kernel, 2.*np.eye(2)/radius**2,
                                                      linear, constant)
        integral = grid_integral(kernel, field, coordinates, dx)
        spectrum = np.fft.fft2(field)
        independently = np.fft.ifft2(spectrum*paraxial_transfer)
        angular = np.sum(receiver*independently)*dx**2
        exact = np.sum(receiver*np.fft.ifft2(spectrum*exact_transfer))*dx**2
        comparisons.append((abs(integral-analytic)/abs(analytic),
                            abs(integral-angular)/abs(angular),
                            abs(integral-exact)/abs(exact)))
        fields.append(field)
        amplitudes_by_kernel.append(integral)
    combined = grid_integral(kernel, fields[0]+fields[1], coordinates, dx)
    linearity = abs(combined-sum(amplitudes_by_kernel))/max(abs(combined), 1.e-30)
    # Compare a receiver fixed away from the ray axis against an independent
    # propagated field and a displaced physical aperture.
    ray_offset = np.array([800., -500.])
    shifted_rx = dict(rx, receiver_offset_ground_m=ray_offset)
    shifted_kernel = receiver_kernel(beam, arrays, 0, receiver_radius_m=rx_radius, rx=shifted_rx)
    shifted_receiver = (np.sqrt(2./(np.pi*rx_radius**2))
                        *np.exp(-((u+ray_offset[0])**2+(v+ray_offset[1])**2)/rx_radius**2))
    shifted_integral = grid_integral(shifted_kernel, fields[0], coordinates, dx)
    shifted_fft = np.sum(shifted_receiver*np.fft.ifft2(np.fft.fft2(fields[0])*paraxial_transfer))*dx**2
    shifted_error = abs(shifted_integral-shifted_fft)/abs(shifted_fft)
    reference_carrier = np.array([.034, -.057])
    current_carrier = reference_carrier+np.array([5.e-5, -8.e-5])
    carrier_rx = dict(shifted_rx, carrier_current_ground_rad_m=current_carrier,
                      carrier_reference_ground_rad_m=reference_carrier)
    carrier_kernel = receiver_kernel(beam, arrays, 0, receiver_radius_m=rx_radius, rx=carrier_rx)
    carrier_integral = grid_integral(carrier_kernel, fields[0], coordinates, dx)
    carrier_phase = np.exp(1j*(current_carrier[0]*u+current_carrier[1]*v)
                           -1j*(reference_carrier[0]*(u+ray_offset[0])
                                +reference_carrier[1]*(v+ray_offset[1])))
    carrier_fft = np.sum(shifted_receiver*carrier_phase
                         *np.fft.ifft2(np.fft.fft2(fields[0])*paraxial_transfer))*dx**2
    carrier_error = abs(carrier_integral-carrier_fft)/abs(carrier_fft)
    values = np.max(np.asarray(comparisons), axis=0)
    print(f"analytic Gaussian relative error {values[0]:.6g}")
    print(f"independent paraxial angular-spectrum complex error {values[1]:.6g}")
    print(f"independent exact vacuum angular-spectrum complex error {values[2]:.6g}")
    print(f"two shifted/tilted envelopes superposition error {linearity:.6g}")
    print(f"fixed-offset ground receiver complex error {shifted_error:.6g}")
    print(f"fixed-offset tilted-carrier receiver complex error {carrier_error:.6g}")
    assert values[0] < 1.e-5
    assert values[1] < 1.e-5
    assert values[2] < .01
    assert linearity < 1.e-12
    assert shifted_error < 1.e-5
    assert carrier_error < 1.e-5
    print("PASS: ground receiver integral")


if __name__ == "__main__":
    main()
