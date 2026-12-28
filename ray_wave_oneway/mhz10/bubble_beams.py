"""Paired O-mode paraxial fields on shared, ray-normal WGS84 sections."""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.optimize import brentq

from .beam_attenuation import attenuate_gaussian
from .beam_optics import (Gaussian, MetaplecticLift, RayMap, gaussian_overlap,
                          matrix_in_metres, symplectic_matrix)
from .link import (F0, OUTPUT, PORTS, RAYS, STEP, engines, fetch, folder, optical_map,
                   ordinary_polarization, path_cover, source_rx, unit)
from .maxwell import flux
from .receive import FREQ_AXIS

DEST = OUTPUT / "bubble" / "beams"
STEP_SECTION_KM = .125
END_KM = 1050.
START_KM = 300.
EXPANDED_KM = (190.,1125.)


def position_spline(ray):
    """Use dECEF/ds from the ray's physical energy direction."""
    return CubicHermiteSpline(ray["path_km"], ray["trajectory_ecef_km"],
                              unit(ray["group_velocity_ecef_km_s"]), extrapolate=False)


def reference_sections(ray, geometry, s_km):
    """Make right-handed section frames parallel-transported from the 230 km anchor."""
    curve = position_spline(ray)
    h = CubicSpline(ray["path_km"], ray["geodetic_deg_km"][:, 2])
    i = np.flatnonzero((h.x > 0.) & (h(h.x) >= 230.))[0]
    anchor = brentq(lambda s: h(s)-230., h.x[i-1], h.x[i], xtol=1.e-12)
    s = np.unique(np.r_[s_km, anchor])
    center, direction = curve(s), unit(curve(s, 1))
    j = np.searchsorted(s, anchor)
    u = np.empty_like(direction)
    north = direction[j]
    ref = geometry["basis"][0]
    u[j] = unit(ref - (ref @ north)*north)
    for step, end in ((1, len(s)), (-1, -1)):
        for i in range(j+step, end, step):
            old, new = direction[i-step], direction[i]
            u[i] = unit(u[i-step]-(u[i-step] @ new)/(1.+old @ new)*(old+new))
    frame = np.stack((u, np.cross(direction, u), direction), axis=1)
    np.testing.assert_allclose(frame@frame.swapaxes(1, 2),
                               np.broadcast_to(np.eye(3), frame.shape), atol=2.e-13)
    indices = np.searchsorted(s, s_km)
    return center[indices], frame[indices]


def section_intersections(ray, reference_s, origins, normals):
    """Find each crossing on its own ray parameter by Newton on the Hermite curve."""
    curve = position_spline(ray)
    t_end = curve.x[-1]
    t = np.clip(reference_s, 0., t_end)
    for _ in range(12):
        r = curve(t)
        delta = np.einsum("ij,ij->i", r-origins, normals)
        forward = np.einsum("ij,ij->i", curve(t, 1), normals)
        # The physical RX plane is horizontal and the ray crosses at about 25°.
        if np.min(forward) < .30:
            raise ValueError("ray is not transverse to the common sections")
        if np.max(abs(delta)) < 2.e-10:
            return t, r
        t = np.clip(t-delta/forward, 0., t_end)
    raise ValueError(f"common section crossing error: {np.max(abs(delta)):.3g} km")


def transported_polarization(engine, ray, s_km, k, r, frequency_hz, tx_pol):
    """Parallel-transport the local O modes in one phase convention fixed at TX."""
    x = ray["path_km"]
    native = np.unique(np.r_[0, np.flatnonzero(np.diff(np.floor(x/.125))>0)+1, len(x)-1])
    s = np.unique(np.r_[x[native], s_km])
    idx = np.searchsorted(s, s_km)
    r_full = position_spline(ray)(s)
    k_full = CubicSpline(x, ray["wavevector_ecef_rad_km"])(s)
    r_full[idx], k_full[idx] = r, k
    ne, nu, b = engine.sample(r_full)
    active = np.flatnonzero(ne > 1.e5)
    if not active.size:
        raise ValueError("no resolved O-mode polarization on the ray")
    raw = ordinary_polarization(frequency_hz, k_full[active], ne[active], b[active], nu[active])
    adjacent = np.einsum("ij,ij->i", raw[1:].conj(), raw[:-1])
    if np.min(abs(adjacent)) < .95:
        raise ValueError("O-mode polarization changes too rapidly for adiabatic transport")
    launch = np.vdot(raw[0], unit(tx_pol))
    phase = np.r_[0., np.cumsum(np.angle(adjacent))]+np.angle(launch)
    indices = np.searchsorted(active, idx, side="right").clip(1, len(active))-1
    pol = raw[indices]*np.exp(1j*phase[indices, None])
    return pol, abs(launch)


def gaussian_on(data, case, index):
    p = case+"_"
    return Gaussian(*(data[p+k][index] for k in (
        "center_m", "tangent_rad_m", "curvature_rad_m2", "amplitude_sqrtW_m")))


def sample_scalar(data, case, index, uv_m, carrier_rad_m=(0., 0.)):
    """Sample a Gaussian envelope normalized to its common section power."""
    return gaussian_on(data, case, index).sample(np.asarray(uv_m, dtype=float), carrier_rad_m)


def sample_field(data, case, index, uv_m, carrier_rad_m=(0., 0.)):
    """Sample E and eta0 H in ECEF, including common TX phase and O-mode transport."""
    pol = data[case+"_pol"][index]
    normal_flux = float(flux(pol) @ data["basis"][index, 2])
    if normal_flux <= 0.:
        raise ValueError("mode must carry forward flux through its common section")
    return sample_scalar(data, case, index, uv_m, carrier_rad_m)[..., None]*(pol/np.sqrt(normal_flux))


def make_case(ray, engine, frequency_hz, geometry, tx_beam, s, origins, frames):
    native_s, center = section_intersections(ray, s, origins, frames[:, 2])
    slopes = CubicSpline(ray["path_km"], ray["group_velocity_ecef_km_s"])(native_s)
    k = CubicSpline(ray["path_km"], ray["wavevector_ecef_rad_km"])(native_s)
    def integral(key):
        return CubicSpline(ray["path_km"], ray[key])(native_s)
    action, loss, time = (integral(k) for k in ("action_rad", "absorption_dB", "group_time_s"))
    q_frames = frames[:, :2]
    q_ref = 1.e3*np.einsum("nij,nj->ni", q_frames, center-origins)
    p_ref = 1.e-3*np.einsum("nij,nj->ni", q_frames, k)
    p_tx = 1.e-3*(geometry["tx_basis"][:2] @ ray["wavevector_ecef_rad_km"][0])
    ns, neighbor_losses = [], []
    for neighbor in ray["beam_neighbors"]:
        t, r = section_intersections(neighbor, native_s, origins, frames[:, 2])
        mom = CubicSpline(neighbor["path_km"], neighbor["wavevector_ecef_rad_km"])(t)
        ns.append(np.column_stack((
            np.einsum("nij,nj->ni", q_frames, r-center),
            np.einsum("nij,nj->ni", q_frames, mom))))
        neighbor_losses.append(CubicSpline(neighbor["path_km"], neighbor["absorption_dB"])(t))
    ns, neighbor_losses = np.asarray(ns), np.asarray(neighbor_losses)
    separation = np.diag((ray["beam_initial_offsets"][1::2]-ray["beam_initial_offsets"][::2]))
    jacobians = (ns[1::2]-ns[::2])/separation[:, None, None]
    jacobians = matrix_in_metres(np.moveaxis(jacobians, 0, -1))
    dloss = ((neighbor_losses[1::2]-neighbor_losses[::2]) /
             (separation*np.array([1.e3,1.e3,1.e-3,1.e-3]))[:, None]).T
    balancing = np.array([2000.,2000.,.0005,.0005])
    balanced = jacobians*balancing/balancing[:,None]
    I = np.eye(2)
    zero2 = np.zeros_like(I)
    J = np.block([[zero2,I],[-I,zero2]])
    raw_error = np.linalg.norm(balanced.swapaxes(1,2)@J@balanced-J,ord=2,axis=(1,2))
    print(f"raw canonical defect: median {np.median(raw_error):.4g}, max {max(raw_error):.4g} at {s[raw_error.argmax()]:.3f} km",flush=True)
    checked = [symplectic_matrix(m,max_defect=.04) for m in jacobians]
    matrices = np.array([m for m, _ in checked])
    defect = np.array([d for _, d in checked])
    z = tx_beam.curvature_rad_m2
    q = matrices[:, :2, :2]+matrices[:, :2, 2:]@z
    assert np.min(np.linalg.svd(q, compute_uv=False)) > 1.e-10
    lifted_phase = np.unwrap(np.angle(np.linalg.det(q)))
    assert abs(lifted_phase[0]) < 1.e-9
    assert np.max(abs(np.diff(lifted_phase))) < np.pi/2.
    pol, launch_factor = transported_polarization(
        engine, ray, native_s, k, center, frequency_hz, geometry["tx_pol"])
    zero = np.zeros(2)
    propagated = []
    for j in range(len(s)):
        mapping = RayMap(matrices[j], zero, p_tx, q_ref[j], p_ref[j],
                         action[j], loss[j], MetaplecticLift(z, lifted_phase[j]), launch_factor)
        corrected_beam = attenuate_gaussian(tx_beam, dloss[j], zero, p_tx)
        propagated.append(mapping.forward(corrected_beam))
    out = {key: np.asarray([getattr(b,key) for b in propagated])
           for key in ("center_m", "tangent_rad_m", "curvature_rad_m2", "amplitude_sqrtW_m", "power_W")}
    correction = (matrices-jacobians)*balancing/balancing[:,None]
    relative_correction = np.linalg.norm(correction,axis=(1,2))/np.linalg.norm(balanced,axis=(1,2))
    out.update(pol=pol, k_rad_m=k*.001, group=unit(slopes), ray_km=center, ray_s_km=native_s,
               action_rad=action, absorption_dB=loss, time_s=time, matrix=matrices,
               symplectic_defect=defect, relative_matrix_correction=relative_correction, loss_gradient=dloss)
    assert np.all(np.isfinite(out["amplitude_sqrtW_m"]))
    assert np.min(np.einsum("ij,ij->i", flux(pol), frames[:,2]))>0.
    return out, propagated


def rx_projection(tail, beam, receiver):
    return gaussian_overlap(receiver, tail.forward(beam))


def _complex(x):
    return [float(x.real), float(x.imag)]


def _difference(out, ref):
    return dict(transfer=_complex(out), transfer_reference=_complex(ref),
                power_W=float(abs(out)**2), relative_power=float(abs(out/ref)**2-1.),
                phase_rad=float(np.angle(out/ref)), abs_transfer=float(abs(out-ref)))


def solve(step=STEP, scale=.5, *, frequency_hz=F0, common=None):
    g = fetch(PORTS/"geometry.npz")
    tx, rx = g["tx"], g["rx"]
    tx_frame, rx_frame = g["tx_basis"], g["rx_basis"]
    beam, receiver = source_rx(frequency_hz, g)
    clear, bubble = engines()
    path = {tag: engine.bundle(frequency_hz*1.e-6, tx, tx_frame[2], tx_frame, rx_frame,
                               (rx, rx_frame[2], 1), dq_km=.030*scale, dp_rad_km=.02*scale,
                               max_step_km=step, real_collision=True, retain_neighbors=True,
                               integrator="native")[0]
            for tag,engine in zip("AB",(clear,bubble))}
    if common is None:
        s = np.arange(0.,EXPANDED_KM[1]+STEP_SECTION_KM*.5,STEP_SECTION_KM)
        origins, frames = reference_sections(path["A"], g, s)
        start = EXPANDED_KM[0]
    else:
        start = float(common["s_km"][0])
        s = np.r_[np.arange(0.,start,STEP_SECTION_KM),common["s_km"]]
        origins, frames = reference_sections(fetch(RAYS/"case1.npz"), g, s)
        keep = s >= start
        np.testing.assert_allclose(origins[keep],common["origin_km"],rtol=0.,atol=2.e-8)
        np.testing.assert_allclose(frames[keep],common["basis"],rtol=0.,atol=2.e-8)
        origins[keep], frames[keep] = common["origin_km"], common["basis"]
    # The RX physical plane provides an independent endpoint comparison.
    keep = s >= start
    s_compute = np.r_[s,path["A"]["path_km"][-1]]
    centers = np.vstack((origins, rx))
    basis_compute = np.concatenate((frames, rx_frame[None,...]))
    data = dict(s_km=s[keep], origin_km=origins[keep], basis=frames[keep],
                frequency_hz=frequency_hz, ray_step_km=step, offset_scale=scale)
    qa = dict(freq_hz=frequency_hz, section_interval_km=STEP_SECTION_KM, step_km=step,
              ray_offset_scale=scale, cases={})
    delta = int(round(frequency_hz-F0))
    for tag,engine,name in zip("AB",(clear,bubble),("direct","fullB")):
        print(f"paired paraxial field {tag}, df={delta:+d} Hz", flush=True)
        fields, beams = make_case(path[tag], engine, frequency_hz, g, beam, s_compute, centers, basis_compute)
        data.update({tag+"_"+key: a[:-1][keep] for key,a in fields.items()})
        pol = fields["pol"]
        projected = complex(np.vdot(unit(g["rx_pol"]), pol[-1]))*gaussian_overlap(receiver,beams[-1])
        reference_file = folder(delta)/(name+".npz")
        if not reference_file.is_file():
            raise FileNotFoundError(f"{reference_file} missing. Run link --df {delta} --only design direct fullB")
        reference = fetch(reference_file)
        mapping = optical_map(reference, g["tx_pol"], g["rx_pol"])
        adjusted = attenuate_gaussian(beam, reference["loss_gradient"],mapping.q_in_m,mapping.p_in_rad_m)
        target = rx_projection(mapping, adjusted, receiver)
        target_model = "Gaussian ray-bundle transport"
        check = dict(direct=_difference(projected,target), target_model=target_model, tails={},
                     min_flux_W_m2=float(np.min(np.einsum("ij,ij->i",flux(pol),basis_compute[:,2]))),
                     max_raw_symplectic_defect=float(max(fields["symplectic_defect"])),
                     max_relative_matrix_correction=float(max(fields["relative_matrix_correction"])),
                     initial_power_W=float(fields["power_W"][0]))
        qa["cases"][tag] = check
        print(tag, check, flush=True)
        assert check["direct"]["abs_transfer"] < 8.e-4
    return data, qa


def check_tails(data, qa, dest=DEST, sections=(925.,975.,1050.)):
    g = fetch(PORTS/"geometry.npz")
    frequency_hz = float(data["frequency_hz"])
    receiver = source_rx(frequency_hz,g)[1]
    for tag,engine in zip("AB",engines()):
        cases = qa["cases"][tag]
        projected = complex(*cases["direct"]["transfer"])
        for dist in sections:
            i = np.searchsorted(data["s_km"],dist)
            assert data["s_km"][i] == dist
            tail = path_cover(engine,frequency_hz,data["origin_km"][i],g["rx"],data["basis"][i],g["rx_basis"],
                              data[tag+"_ray_km"][i],data[tag+"_k_rad_m"][i]*1000.,
                              step=float(data["ray_step_km"]),scale=float(data["offset_scale"]))
            m = optical_map(tail,data[tag+"_pol"][i],g["rx_pol"])
            b = attenuate_gaussian(gaussian_on(data,tag,i),tail["loss_gradient"],m.q_in_m,m.p_in_rad_m)
            np.savez(dest/f"tail_{tag}_{int(dist)}.npz",**tail,
                     section_origin_km=data["origin_km"][i],basis_in=data["basis"][i],reference_s_km=dist)
            res = _difference(rx_projection(m,b,receiver),projected)
            cases["tails"][str(int(dist))] = res
            print(tag,dist,res,flush=True)
            assert res["abs_transfer"]<1.5e-3


def convergence(base, fine):
    """Compare invariant scalar and complex quantities over all common sections."""
    np.testing.assert_array_equal(fine["s_km"],base["s_km"])
    out = {}
    for case in "AB":
        p = case+"_"
        out[case] = {
            "max_center_difference_m": float(np.max(np.linalg.norm(
                fine[p+"ray_km"]-base[p+"ray_km"],axis=1))*1000.),
            "max_action_difference_rad": float(np.max(abs(fine[p+"action_rad"]-base[p+"action_rad"]))),
            "max_loss_difference_dB": float(np.max(abs(fine[p+"absorption_dB"]-base[p+"absorption_dB"]))),
            "max_relative_power_difference": float(np.max(abs(fine[p+"power_W"]/base[p+"power_W"]-1.))),
            "max_beam_center_difference_m": float(np.max(np.linalg.norm(
                fine[p+"center_m"]-base[p+"center_m"],axis=1))),
            "max_mode_field_difference": float(max(np.linalg.norm(
                sample_field(fine,case,i,np.zeros(2))-sample_field(base,case,i,np.zeros(2))) /
                np.linalg.norm(sample_field(base,case,i,np.zeros(2)))
                for i in range(0,len(base["s_km"]),25))),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine", action="store_true", help="also use half ray step and half neighbor offset")
    parser.add_argument("--skip-tail", action="store_true", help="omit independent downstream bundle comparisons")
    parser.add_argument("--sweep", type=int, nargs="*", default=None,
                        help="export additional supported frequency offsets on the 10 MHz geometry")
    args = parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    if args.sweep is not None:
        allowed = [int(df) for df in FREQ_AXIS if df]
        offsets = args.sweep or allowed
        if any(df not in allowed for df in offsets):
            parser.error(f"supported nonzero offsets in Hz are {allowed}")
        common = fetch(DEST/"main.npz")
        assert common["frequency_hz"] == F0
        for df in dict.fromkeys(offsets):
            root = DEST/f"df{df:+d}"
            root.mkdir(exist_ok=True)
            data, qa = solve(frequency_hz=F0+df,common=common)
            check_tails(data,qa,root,(1050.,))
            np.savez_compressed(root/"main.npz",**data)
            (root/"validation.json").write_text(json.dumps(qa,indent=2)+"\n",encoding="utf-8")
        return
    data, qa = solve()
    s = data["s_km"]
    keep = (s >= START_KM) & (s <= END_KM)
    main = {k:(v[keep] if np.ndim(v) else v) for k,v in data.items()}
    np.savez_compressed(DEST/"main.npz",**main)
    np.savez_compressed(DEST/"expanded.npz",**data)
    if not args.skip_tail:
        check_tails(data,qa)
    (DEST/"validation.json").write_text(json.dumps(qa,indent=2)+"\n",encoding="utf-8")
    if args.refine:
        refined, refqa = solve(STEP*.5,.25)
        comparison = dict(refined=refqa, paired_difference=convergence(data,refined))
        (DEST/"convergence.json").write_text(json.dumps(comparison,indent=2)+"\n",encoding="utf-8")
        print(comparison,flush=True)


if __name__ == "__main__":
    main()

