"""Independent open-space comparison of the spectral solver and staggered Yee FDFD."""
import json
from pathlib import Path
import numpy as np
from scipy.fft import fftfreq, fft2
from .maxwell import WaveBox, tensor, transform

ROOT = Path(__file__).resolve().parents[2]/"output2/ray_wave_oneway/mhz10_v1/check_wave"


def complex_array(x):
    z = np.asarray(x)
    return z[..., 0]+1j*z[..., 1]


def compare(n=96, w=360., step=1., gamma=.17):
    ref = json.loads((ROOT/'h3.json').read_text())
    f = ref['frequency_Hz']
    eps = tensor(f, ref['Ne_m3'], ref['B_uvs_T'], ref['collision_s'])
    assert np.max(abs(eps-complex_array(ref['epsilon_background']))) < 1.e-12
    k = complex(*ref['incident_ks_rad_m'])
    amp = np.r_[complex_array(ref['incident_E0_V_m']), complex_array(ref['incident_eta0H0_V_m'])]
    xyz = np.array(ref['probe_coords_uvs_m'])
    a = (np.arange(n)-n//2)*w/n
    z = np.arange(-42., 42.+.1*step, step)
    # Analytic transverse coordinate dilation of the Gaussian damps periodic images.
    stretch = 1+1j*gamma
    box = WaveBox(f, eps, (a, a, z), np.array([0., 0., k.real]), stretch=stretch)
    src = np.zeros((n, n, 2), complex)
    src[0, 0, 0] = n*amp[0].real/box.E[0, 0, 0, 0]*np.exp(-k.imag*z[0])
    assert np.linalg.norm(box.eh[0, 0, :, 0]*src[0, 0, 0]/n*np.exp(k.imag*z[0])-amp) < 1.e-9
    du, dv, ds = ref['Gaussian_one_over_e_scales_uvs_m']
    env = np.exp(-stretch**2*((a[:, None]/du)**2+(a[None, :]/dv)**2))
    contrast = (eps-np.eye(3))*ref['delta_Ne_peak_m3']/ref['Ne_m3']
    transverse = env[..., None, None]*contrast
    def medium(j):
        return transverse*np.exp(-(z[j]/ds)**2)

    # Invert the deformed transform on the real probe locations.
    d = 2*np.pi*fftfreq(n, w/n)/stretch
    test = np.zeros((len(xyz), 6), complex)
    def collect(j, eh, chi):
        for i in np.flatnonzero(np.isclose(xyz[:, 2], z[j])):
            u, v, s = xyz[i]
            spectrum = fft2(eh-amp*np.exp(-k.imag*s), axes=(0, 1))/n**2
            weight = np.exp(1j*(d[:, None]*u+d[None, :]*v+k.real*s))
            weight *= (-1.)**np.add.outer(np.arange(n), np.arange(n))
            test[i] = np.einsum('ij,ijc->c', weight, spectrum)
    out = box.solve(src, medium, tol=1.e-12, capture=collect, verbose=True)
    diag = dict(n=n, w_m=w, step_m=step, dilation=gamma, iterations=len(out["errors"]),
                probes=np.stack((test.real, test.imag), axis=-1).tolist())
    for p in ROOT.glob('h*.json'):
        q = json.loads(p.read_text())
        if 'probe_delta_E_V_m' not in q:
            continue
        ref_eh = np.c_[complex_array(q['probe_delta_E_V_m']), complex_array(q['probe_eta0_delta_H_V_m'])]
        err = np.linalg.norm(test-ref_eh)/np.linalg.norm(ref_eh)
        diag[p.stem] = float(err)
        print(p.stem, 'relative field error', err)
    dest = ROOT/f'volume_n{n}_w{int(w)}_dz{step:g}_g{gamma:g}.json'
    dest.write_text(json.dumps(diag, indent=2))
    return test


if __name__ == '__main__':
    import sys
    compare(int(sys.argv[1]), *map(float, sys.argv[2:]))
