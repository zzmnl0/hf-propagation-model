"""Freeze the 25° O-mode background and bubble-only ray trajectories."""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.integrate import trapezoid

from .ray_engine import C_KM_S, ENVIRONMENT, GYRO_MHZ_PER_T, OUTPUT, PLANET, RayEngine, summary


ELEVATION = 25.0
AZIMUTH = 0.0
FREQUENCY = 10.0


def _save_ray(directory, name, engine, ray):
    r = ray["trajectory_ecef_km"]
    ne, nue_n, nue_i, _, b = engine.sample_components(r)
    np.savez_compressed(directory/f"{name}.npz", **{
        key: value for key, value in ray.items() if value is not None
    }, electron_density_m3=ne, nu_e_s=nue_n+nue_i, nu_en_s=nue_n, nu_ei_s=nue_i, b_ecef_T=b)


def _difference(a, b):
    return dict(
        end_to_end_m=float(1000.*np.linalg.norm(
            a["trajectory_ecef_km"][-1]-b["trajectory_ecef_km"][-1])),
        group_time_ns=float(1.e9*(a["group_time_s"][-1]-b["group_time_s"][-1])),
        phase_action_rad=float(a["action_rad"][-1]-b["action_rad"][-1]),
        absorption_dB=float(a["absorption_dB"][-1]-b["absorption_dB"][-1]),
        arrival_el_deg=float(summary(a)["arrival_el_deg"]-summary(b)["arrival_el_deg"]),
        arrival_az_deg=float(summary(a)["arrival_az_deg"]-summary(b)["arrival_az_deg"]),
    )


def _crossing_length(s, ratio, threshold):
    switches = np.flatnonzero((ratio[1:] >= threshold) != (ratio[:-1] >= threshold))
    roots = [s[i]+(s[i+1]-s[i])*(threshold-ratio[i])/(ratio[i+1]-ratio[i]) for i in switches]
    refined = np.sort(np.r_[s, roots])
    centers = 0.5*(refined[1:]+refined[:-1])
    mask = np.interp(centers, s, ratio) >= threshold
    return float(np.sum(np.diff(refined)[mask]))


def _absorption_linearization(engine, ray):
    """Check the first-order imaginary wavevector against the complex AH shell."""
    r = ray["trajectory_ecef_km"]
    ne, nu, magnetic = engine.sample(r)
    omega = 2.0*np.pi*1.e6*FREQUENCY
    k0 = omega/C_KM_S
    x = ne*engine.plasma_coefficient/(1.e6*FREQUENCY)**2
    u = 1. + 1j*nu/omega
    p = u-x
    y = magnetic*(GYRO_MHZ_PER_T/FREQUENCY)
    y2 = np.einsum("ni,ni->n", y, y)
    q = ray["wavevector_ecef_rad_km"]/k0
    vg = ray["group_velocity_ecef_km_s"]
    energy_direction = vg/np.linalg.norm(vg, axis=-1, keepdims=True)

    def dispersion(shift):
        k = q + shift[:, None]*energy_direction
        mag2 = np.einsum("ni,ni->n", k, k)
        l = np.einsum("ni,ni->n", y, k)**2/mag2
        t = y2-l
        d = t+np.sqrt(t*t+4.*l*p*p)
        return mag2 - (1.-x/(u+2.*p*l/d))

    shift = np.zeros(len(ne), dtype=complex)
    h = 1.e-6
    derivative = (dispersion(shift+h)-dispersion(shift-h))/(2.*h)
    linear_im = -dispersion(shift).imag/derivative.real
    for _ in range(4):
        derivative = (dispersion(shift+h)-dispersion(shift-h))/(2.*h)
        shift -= dispersion(shift)/derivative
    residual = float(np.max(np.abs(dispersion(shift))))
    assert residual < 2.e-13
    db = (20./np.log(10.))*k0
    s = ray["path_km"]
    exact = db*trapezoid(shift.imag, s)
    linear = db*trapezoid(linear_im, s)
    return dict(
        max_complex_shell_residual=residual,
        max_normalized_imaginary_wavevector=float(np.max(shift.imag)),
        max_normalized_real_correction=float(np.max(np.abs(shift.real))),
        exact_projected_absorption_dB=float(exact),
        first_order_projected_absorption_dB=float(linear),
        exact_minus_linear_dB=float(exact-linear),
    )


def run(environment=ENVIRONMENT, directory=OUTPUT/"rays", *, highest_step_km=0.03125, integrator="scipy"):
    directory.mkdir(exist_ok=True, parents=True)
    base = RayEngine(environment)
    modes = {
        "case1": base,
        "bubble_only": RayEngine(environment),
    }
    meta = dict(
        frequency_MHz=FREQUENCY, elevation_deg=ELEVATION, azimuth_deg=AZIMUTH,
        tx_lat_deg=0.0, tx_lon_deg=0.0, tx_height_km=0.0, mode="O", environment=str(environment),
        plasma_coefficient=base.plasma_coefficient,
        height_convention="WGS84 ellipsoid", real_collision=True, integrator=integrator,
        absorption_convention="Power dB from first-order Im(k) projected onto the group velocity",
    )
    for label, engine in modes.items():
        primary = engine.trace_launch(FREQUENCY, ELEVATION, AZIMUTH, max_step_km=highest_step_km,
                                      real_collision=True, integrator=integrator)
        coarser = engine.trace_launch(FREQUENCY, ELEVATION, AZIMUTH,
                                    max_step_km=2.*highest_step_km, real_collision=True, integrator=integrator)
        no_real_correction = engine.trace_launch(FREQUENCY, ELEVATION, AZIMUTH,
                                                 max_step_km=highest_step_km, integrator=integrator)
        assert all(ray["termination"] == "ground" for ray in (primary, coarser, no_real_correction))
        assert primary["max_shell_residual"] < 2.e-8
        assert summary(primary)["surface_km"] > 1000.
        assert primary["geodetic_deg_km"][-1, 2] < 1.e-7
        assert np.min(primary["geodetic_deg_km"][:, 2]) > -1.e-7
        assert np.all(np.diff(primary["group_time_s"]) > 0.0)
        assert np.min(np.diff(primary["absorption_dB"])) > -1.e-10
        _save_ray(directory, label, engine, primary)
        record = dict(
            result=summary(primary),
            integration_check=_difference(primary, coarser),
            real_collision_impact=_difference(primary, no_real_correction),
            collisionless_geometry=summary(no_real_correction),
            weak_damping_check=_absorption_linearization(engine, primary),
        )
        if label == "case1":
            meta["rx_ecef_km"] = primary["trajectory_ecef_km"][-1].tolist()
            meta["rx_geodetic_deg_km"] = primary["geodetic_deg_km"][-1].tolist()
            meta["bubble"] = modes["bubble_only"].place_bubble(primary)
            bubble_center = meta["bubble"]["center_ecef_km"]
            bubble_geo = base.geodetic(bubble_center)
            arc = PLANET.inv(0.0, 0.0, bubble_geo[1], bubble_geo[0])[2]*1.e-3
            meta["bubble_center_geodetic_deg_km"] = bubble_geo.tolist()
            meta["bubble_center_surface_km"] = float(arc)
        if label == "bubble_only":
            r = primary["trajectory_ecef_km"]
            n0, _, _ = base.sample(r)
            nb, _, _ = engine.sample(r)
            depletion = 1.0 - np.divide(nb, n0, out=np.ones_like(n0), where=n0 > 0.)
            record["peak_depletion_percent"] = float(100.*np.max(depletion))
            record["path_length_above_2p5_percent_km"] = _crossing_length(primary["path_km"], depletion, 0.025)
            rx_lat, rx_lon, _ = meta["rx_geodetic_deg_km"]
            geo = primary["geodetic_deg_km"][-1]
            azimuth, _, dist = PLANET.inv(rx_lon, rx_lat, geo[1], geo[0])
            record["miss_rx_m"] = float(dist)
            record["miss_east_m"] = float(dist*np.sin(np.deg2rad(azimuth)))
            record["miss_north_m"] = float(dist*np.cos(np.deg2rad(azimuth)))
        meta[label] = record
        print(json.dumps({label: record}, indent=2), flush=True)
    out = directory/"case.json"
    tmp = out.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    tmp.replace(out)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, default=ENVIRONMENT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT/"rays")
    parser.add_argument("--step-km", type=float, default=0.03125)
    parser.add_argument("--integrator", choices=("scipy", "native"), default="scipy")
    args = parser.parse_args()
    run(args.environment, args.output_dir, highest_step_km=args.step_km, integrator=args.integrator)
