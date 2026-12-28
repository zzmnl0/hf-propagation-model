"""Uniform magnetized Gaussian: exact vector angular spectrum versus AH WKB."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.ne_provider_geocentric import GeocentricNeProvider3D
from models.vector_pe_3d import ETA0_OHM
from ray_wave_oneway.local_wave import MediumSnapshot, modal_ports
from ray_wave_oneway.parameterized_incident import _model
from ray_wave_oneway.ray_bundle_transport import align_phase, field_vector, select_mode
from ray_wave_oneway.source_incident import OUT, reconstruct_incident, run_incident_bundle, source_geometry
from ray_wave_oneway.source_incident_config import SourceIncidentCase


class UniformNe(GeocentricNeProvider3D):
    name = "s4o_uniform_ne_control"

    def __init__(self, earth_radius_km, ne_m3):
        self.earth_radius_km, self.ne_m3 = earth_radius_km, ne_m3

    def get_Ne_geocentric(self, lat_deg, lon_deg, height_km, t=0.):
        return self.ne_m3

    def get_metadata(self):
        return {**super().get_metadata(), "earth_radius_km": self.earth_radius_km}


def relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-30))


def evaluate_exact(model, basis, start, distance_m, tangent, hessian, query, label):
    """All 32x32 spatial Fourier modes of a finite complex Gaussian."""
    n, width, radius = 32, 40000., 5000.
    dx = width/n
    axis = (np.arange(n)-n//2)*dx
    u, v = np.meshgrid(axis, axis, indexing="ij")
    uv = np.stack((u, v), axis=-1)
    envelope = np.exp(-(u*u+v*v)/radius**2 +
                      .5j*np.einsum("...i,ij,...j->...", uv, hessian, uv))
    spectrum = np.fft.fft2(np.fft.ifftshift(envelope))
    q = 2*np.pi*np.fft.fftfreq(n, d=dx)
    qu, qv = np.meshgrid(q, q, indexing="ij")
    ku, kv = tangent[0]+qu, tangent[1]+qv
    snap = MediumSnapshot.from_ah_model(model, start, 0.)
    center = field_vector(select_mode(modal_ports(snap, basis, *tangent), label))
    vectors = np.empty((n*n, 6), complex)
    ks = np.empty(n*n)
    for i, (x, y) in enumerate(zip(ku.ravel(), kv.ravel())):
        mode = select_mode(modal_ports(snap, basis, x, y), label)
        vector = field_vector(mode)
        vectors[i] = vector*align_phase(center, vector)
        ks[i] = mode.k_suv_rad_m[0]
    phase = np.exp(1j*(distance_m*ks[None, :] + query[:, 0, None]*ku.ravel() +
                       query[:, 1, None]*kv.ravel()))
    exact = phase @ (vectors*spectrum.reshape(-1, 1))/n**2
    spectral_edge = ((np.abs(qu) > .8*np.max(np.abs(q))) |
                     (np.abs(qv) > .8*np.max(np.abs(q))))
    edge_fraction = float(np.sum(np.abs(spectrum[spectral_edge])**2)/np.sum(np.abs(spectrum)**2))
    return exact, edge_fraction


def worker(case, start, basis, target, distance_m, initial, label):
    provider = UniformNe(case.earth_radius_km, 8e8)
    model = _model(case, provider, label)
    uniform_initial = dict(initial)
    uniform_initial["initial_phase_rad"] = np.array(0.)
    bundle, refinement = run_incident_bundle(case, model, start, basis, distance_m, label, uniform_initial)
    qc = bundle["uv_m"][0, -1]
    query = qc + np.array([(u, v) for u in (-200., -100., 0., 100., 200.)
                           for v in (-200., -100., 0., 100., 200.)])
    approximation, details = reconstruct_incident(
        case, model, basis, target, bundle, refinement, uniform_initial, label, query,
        envelope=lambda q: np.exp(-np.sum(q*q, axis=1)/5000.**2))
    exact, spectral_edge = evaluate_exact(model, basis, start, distance_m,
        uniform_initial["tangent_rad_m"], uniform_initial["hessian_rad_m2"], query, label)
    scaled_exact = np.column_stack((exact[:, :3], ETA0_OHM*exact[:, 3:]))
    scaled_approx = np.column_stack((approximation[:, :3], ETA0_OHM*approximation[:, 3:]))
    errors = {"electric_relative": relative(approximation[:, :3], exact[:, :3]),
              "magnetic_relative": relative(approximation[:, 3:], exact[:, 3:]),
              "combined_relative": relative(scaled_approx, scaled_exact),
              "spectral_edge_power_fraction": spectral_edge,
              "max_eikonal_neighbor_error_rad": float(np.max(np.abs(bundle["eikonal_neighbor_error_rad"]))),
              "mode_fit_relative": details["mode_fit_relative"]}
    return label, query, exact, approximation, errors


def main():
    case = SourceIncidentCase()
    _, _, basis, _, start, target, distance_m = source_geometry(case)
    with np.load(OUT/"source_projection.npz", allow_pickle=False) as saved:
        initial = {key: saved[key].copy() for key in saved.files}
    outputs = {}
    with ProcessPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(worker, case, start, basis, target, distance_m, initial, label)
                   for label in ("O", "X")]
        for future in as_completed(futures):
            label, query, exact, approximate, errors = future.result()
            outputs[label] = errors
            np.savez_compressed(OUT/f"uniform_gaussian_{label}.npz", query_uv_m=query,
                                exact_eh_ecef=exact, wkb_eh_ecef=approximate,
                                start_ecef_km=start, basis_suv_ecef=basis, distance_m=distance_m,
                                tangent_rad_m=initial["tangent_rad_m"], hessian_rad_m2=initial["hessian_rad_m2"])
            print("S4o uniform Gaussian", label, errors, flush=True)
    passed = all(max(v["electric_relative"], v["magnetic_relative"], v["combined_relative"]) <= .05
                 and v["spectral_edge_power_fraction"] <= 1e-8 for v in outputs.values())
    result = {"format": "s4o_uniform_gaussian_v1", "status": "PASS" if passed else "FAIL",
              "limit_relative": .05, "Ne_m3": 8e8, "distance_m": distance_m,
              "source": "Finite Gaussian 5 km field radius; full 32x32 magnetoionic spectrum, no mode truncation.",
              "branches": outputs}
    (OUT/"uniform_gaussian_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
