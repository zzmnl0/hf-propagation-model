"""Physical coordinates shared by the manuscript and free-rotation plots."""
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from utils import ecef_to_geodetic, geodetic_to_ecef
from .link import OUTPUT, RAYS, PORTS, ENVIRONMENT, fetch, frame
from .ray_engine import PLANET, RayEngine

META = json.loads((RAYS/"case.json").read_text())
RX = np.array(META["rx_geodetic_deg_km"])
AZ, _, RANGE_M = PLANET.inv(0., 0., RX[1], RX[0])
RANGE = RANGE_M/1000.
BUBBLE = META['bubble']


def chart(llh):
    lat, lon, height = np.moveaxis(llh, -1, 0)
    zero = np.zeros_like(lat)
    az, _, d = PLANET.inv(zero, zero, lon, lat)
    t = np.deg2rad(az-AZ)
    return np.stack((d*.001*np.cos(t), d*.001*np.sin(t), height), axis=-1)


def xyz(llh):
    return geodetic_to_ecef(*np.moveaxis(llh, -1, 0))


def latlon(x, y, h):
    x, y, h = np.broadcast_arrays(x, y, h)
    zero = np.zeros_like(x)
    lon, lat, _ = PLANET.fwd(zero, zero, AZ+np.rad2deg(np.arctan2(y,x)), 1000.*np.hypot(x,y))
    return np.stack((lat, lon, h), axis=-1)


def env_slice(x, h):
    env = RayEngine(ENVIRONMENT)
    llh = latlon(*np.meshgrid(x, [0.], h, indexing='ij'))
    return env.sample(xyz(llh[:, 0]))[0].T*1.e-11


def bubble_surface(nu=75, nv=37):
    """The true 2.5% electron depletion isosurface, including the bottom gate."""
    b = BUBBLE
    r = np.array(b['center_ecef_km'])
    R = frame(np.array(b['axis_ecef']), np.array([0., 1., 0.]))
    t, p = np.meshgrid(np.linspace(0., 2.*np.pi, nu), np.linspace(-np.pi/2, np.pi/2, nv))
    a, l = b['sigma_perpendicular_km'], b['sigma_parallel_km']
    v = np.stack((a*np.cos(t)*np.cos(p), a*np.sin(t)*np.cos(p), l*np.sin(p)), axis=-1)@R
    lower = np.zeros_like(p)
    upper = np.full_like(p, 1.2)
    for _ in range(36):
        x = .5*(lower+upper)
        llh = ecef_to_geodetic(r+x[...,None]*v)
        D = b['amplitude']*.5*(1.+np.tanh((llh[...,2]-200.)/20.))*np.exp(-x**2/2.)
        lower, upper = np.where(D>.025, x, lower), np.where(D>.025, upper, x)
    assert np.max(abs(D-.025)) < 1.e-9
    return chart(llh)


def tracks(root=OUTPUT):
    a, b = (fetch(root/'rays'/f'{name}.npz') for name in ('case1','bubble_only'))
    case = fetch(root/'paths/fine/case2.npz')
    w = fetch(root/'links/geometry.npz')
    data = dict(A=chart(a['geodetic_deg_km']), C=chart(case['geodetic_deg_km']),
                B=chart(b['geodetic_deg_km']), window=chart(ecef_to_geodetic(w['origin_km'])),
                bubble=chart(np.array(META['bubble_center_geodetic_deg_km'])))
    for tag in ('scatter_O','connected_O_difference','connected_O_total'):
        file = root/'paths/fine'/f'{tag}.npz'
        if file.is_file():
            data[tag] = chart(fetch(file)['geodetic_deg_km'])
    return data


def along(xyz, axis):
    x = xyz[:, 0]
    assert np.all(np.diff(x) > 0.)
    return PchipInterpolator(x, xyz[:,1:], extrapolate=False)(axis)


def environmental_points():
    raw = fetch(RAYS/'case1.npz')
    llh = raw['geodetic_deg_km']
    arr = chart(llh)
    B = raw['b_ecef_T']*1.e6
    vel = raw["group_velocity_ecef_km_s"]
    k = raw["wavevector_ecef_rad_km"]
    chi = np.rad2deg(np.arccos(np.clip(np.sum(B*k, axis=1)/
                   (np.linalg.norm(B,axis=1)*np.linalg.norm(k,axis=1)), -1., 1.)))
    return dict(x=arr[:,0], h=arr[:,2], llh=llh, B=B, chi=chi, ne=raw['electron_density_m3'],
                nu=raw['nu_e_s'], en=raw['nu_en_s'], ei=raw['nu_ei_s'], cumulative=raw['absorption_dB'],
                ds=raw['path_km'], time=raw['group_time_s'])
