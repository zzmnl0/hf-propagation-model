"""Check the saved local ECEF Gaussian candidate and aperture controls."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    base = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4r_ecef_natural"
    case = base
    summary = json.loads((case/"summary.json").read_text(encoding="utf-8"))
    data = np.load(case/"natural_beam.npz")
    aperture = json.loads((base/"finite_aperture_probe.json").read_text(encoding="utf-8"))
    cross = json.loads((base/"finite_cross_aperture_probe.json").read_text(encoding="utf-8"))
    checks = []
    def check(name, condition):
        checks.append((name, bool(condition)))
        print(f"{'PASS' if condition else 'FAIL'} {name}")
    check("source power and waist", summary["source_waist_m"] == 1000. and abs(data["beam_power_W"][0]-1.) < 1.e-8)
    check("ordered propagation sections", np.all(np.diff(data["planes_m"]) > 0.))
    basis = data["basis_suv_ecef"]
    check("orthonormal moving bases", np.max(abs(np.swapaxes(basis, -1, -2)@basis-np.eye(3))) < 1.e-10)
    check("initial canonical position map", np.linalg.norm(data["A"][0]-np.eye(2)) < 1.e-7 and np.linalg.norm(data["B"][0]) < 1.e-4)
    check("initial canonical momentum map", np.linalg.norm(data["C"][0]) < 1.e-8 and np.linalg.norm(data["D"][0]-np.eye(2)) < 1.e-6)
    z = data["Z_rad_m2"]
    imaginary = .5*(z.imag+z.imag.transpose(0, 2, 1))
    check("positive Gaussian curvature", np.min(np.linalg.eigvalsh(imaginary)) > 0.)
    check("Gaussian curvature symmetry", np.max(abs(z-z.transpose(0, 2, 1))) < 1.e-7)
    power = abs(data["amplitude_sqrtW_m"])**2*np.pi/np.sqrt(np.linalg.det(imaginary))
    check("saved power follows E/H beam normalization", np.max(abs(power-data["beam_power_W"])) < 1.e-10)
    check("lossless 1 W power", np.max(abs(power-1.)) < .05)
    check("canonical map residual", np.max(data["symplectic_residual"]) < .05)
    check("resolved complex phase", np.max(abs(np.diff(data["log_det_Q"].imag))) < .03)
    check("coarse to fine endpoint complex amplitude", summary["endpoint_amplitude_refinement_relative"] < .05)
    fields = data["fields_ecef"][0]
    expected_flux = .5*np.einsum("ij,ij->i", np.real(np.cross(fields[:, :3], fields[:, 3:].conj())), basis[:, :, 0])
    check("physical Poynting normal flux", np.max(abs(data["normal_flux"]-expected_flux)) < 1.e-12)
    check("unit-normalized forward modal flux", np.max(abs(expected_flux-1.)) < 1.e-10)
    check("Maxwell bilinear and Poynting convention", np.max(abs(data["maxwell_bilinear_flux"]+4.*expected_flux)) < 1.e-10)
    check("AH and Maxwell wavevectors", float(data["max_mode_wave_error_rad_m"]) < 2.e-6)
    check("AH Hamiltonian shell", float(data["max_ray_shell_residual"]) < 1.e-6)
    focus_offsets = [x for x in aperture if abs(x["offset_m"][1]) == 1000.]
    representative = focus_offsets+cross
    check("two transverse finite source directions", len(focus_offsets) == 2 and len(cross) == 1)
    check("finite aperture ray arrivals", all(x.get("termination") == "receiver_plane_crossed" for x in representative))
    check("finite aperture position errors", all(x.get("position_error_relative", 1.) < .05 for x in representative))
    check("finite aperture wavefront phase errors", all(abs(x.get("quadratic_wavefront_phase_error_rad", 1.)) < .05 for x in representative))
    count = sum(passed for _, passed in checks)
    print(f"{count}/{len(checks)} checks passed")
    return 0 if count == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
