"""Cones about the incident energy axis. One fixed transmitter, three viewing angles."""
import numpy as np
from scipy.constants import c
from .angular import load_source, energy_power
from .link import OUTPUT
from .maxwell import tensor


def compute():
    path = OUTPUT/'wave/fine/volume.npz'
    src, m = load_source(path)
    f = float(m['freq_hz'])
    eps = tensor(f, m['ne_m3'], m['b_local_T'], 0.)
    az, angles = np.arange(721)*.5, np.array([.20,.30,.50])
    phi, theta = np.deg2rad(np.meshgrid(az, angles))
    g = np.stack([np.cos(phi)*np.sin(theta),np.sin(phi)*np.sin(theta),np.cos(theta)],axis=-1)
    data = energy_power(2*np.pi*f/c, eps, src, g)
    assert np.all(data['resolved_band'])
    power = data['power_W_sr'].sum(axis=-1)
    dbsm = 10*np.log10(power*4*np.pi/m["S_inc_W_m2"])
    assert np.allclose(dbsm[:,0], dbsm[:,-1], atol=1.e-8)
    np.savez(OUTPUT/'angular/rings.npz', az=az, theta=angles, W_sr=power, dbsm=dbsm, direction_uvs=g)
    for a, z in zip(angles, dbsm):
        print(a,z.min(),z.max(),az[z.argmax()],az[z.argmin()])
    # Resolve the cap directly so the plotted pole never spans a coarse 3-degree cell.
    theta = np.r_[np.arange(0.,2.001,.025), 2.5, np.arange(3.,181.,3.)]
    phi = np.arange(0.,361.,3.)
    a,t = np.deg2rad(np.meshgrid(phi, theta))
    g = np.stack([np.cos(a)*np.sin(t),np.sin(a)*np.sin(t),np.cos(t)],axis=-1)
    table = energy_power(2*np.pi*f/c, eps, src, g)
    p = table['power_W_sr'].sum(axis=-1)
    mask = table['resolved_band'].all(axis=-1)
    assert p[~mask].max() < 1.e-6*p.max() and np.allclose(p[:,0],p[:,-1],atol=2.e-11)
    assert np.allclose(p[12],power[1,::6],atol=1.e-10)
    np.savez(OUTPUT/'angular/sphere.npz', az=phi, theta=theta, W_sr=p, resolved=mask, direction_uvs=g)


if __name__ == "__main__":
    compute()
