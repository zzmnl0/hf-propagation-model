"""Common-frame six-face Poynting diagnostics for the 10 MHz bubble pair."""
import argparse
import csv
import json

import numpy as np
from scipy.constants import c, epsilon_0
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.special import roots_hermite
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .art import DATA, BLUE, RED, TEAL, INK, MUTED, Line2D, export, mpl, panel, plt
from .bubble_beams import DEST as BEAMS, sample_field
from .link import OUTPUT, engines, fetch, ordinary_polarization
from .maxwell import ETA, FP2, GYRO_MHZ_PER_T, flux, tensor
from .scene import bubble_surface, chart, ecef_to_geodetic, env_slice, tracks

ROOT = OUTPUT/"bubble"
DEST = ROOT/"faces"
FACES = (("s+", 2, 1), ("s-", 2, -1), ("u-", 0, -1), ("u+", 0, 1),
         ("v-", 1, -1), ("v+", 1, 1))
LABELS = dict(zip("s+ s- u- u+ v- v+".split(),
                  ("+s 下游", "−s 上游", "−u 侧面", "+u 侧面", "−v 侧面", "+v 侧面")))
DIMENSIONS = {"s": "uv", "u": "sv", "v": "su"}


def normal_wavevector(tangent, frame, ne, b, nu, frequency):
    """Local O root with the two phase-gradient components held fixed."""
    k0 = 2*np.pi*frequency/c
    transverse = np.einsum("...i,...ij->...j", tangent/k0, frame[..., :2, :])
    forward = frame[..., 2, :]
    p2 = np.sum(transverse**2, axis=-1)
    normal = np.sqrt(1.-p2)
    y = b*(1.e6*GYRO_MHZ_PER_T/frequency)
    y2 = np.sum(y*y, axis=-1)
    X = FP2*ne/frequency**2
    U = 1.+1j*nu/(2*np.pi*frequency)
    P = U-X
    for _ in range(12):
        k = transverse+normal[..., None]*forward
        direction = k/np.linalg.norm(k, axis=-1, keepdims=True)
        L = np.sum(direction*y, axis=-1)**2
        T = np.maximum(0., y2-L)
        disc = T+np.sqrt(T**2+4.*L*P**2)
        bterm = np.divide(2.*L*P, disc, out=np.zeros_like(P), where=abs(disc)>1.e-28)
        n2 = 1.-X/(U+bterm)
        if np.any(n2.real <= p2):
            raise ValueError("non-propagating local O root on an observation face")
        updated = np.sqrt(n2.real-p2)
        step = np.max(abs(updated-normal))
        normal = updated
        if step < 2.e-12:
            return k0*(transverse+normal[..., None]*forward)
    raise ValueError(f"local wavevector iteration has not converged: {step:g}")


def scalar_and_grad(data, case, ids, uv, pe=None):
    """Return the scalar field and its physical transverse derivative, in one shared gauge."""
    prefix = case+"_"
    center = data[prefix+"center_m"][ids]
    z = data[prefix+"curvature_rad_m2"][ids]
    p = data[prefix+"tangent_rad_m"][ids]
    d = uv-center
    slope = np.einsum("...ij,...j->...i", z, d)
    phase = np.sum(d*(p+.5*slope), axis=-1)-np.sum(uv*data["A_tangent_rad_m"][ids], axis=-1)
    base = data[prefix+"amplitude_sqrtW_m"][ids]*np.exp(1j*(phase-data["A_action_rad"][ids]))
    grad = 1j*(p+slope)*base[..., None]
    if pe is not None:
        from .bubble_pe import correction
        mul, dmul = correction(data, pe, ids, uv, gradient=True, tag=case)
        return base*mul, grad*mul[..., None]+base[..., None]*dmul, p+slope.real, abs(base)
    return base, grad, p+slope.real, abs(base)


def field(data, case, engine, ids, uv, pe=None):
    """Adiabatic O polarization and leading transverse curl of the envelope."""
    frame = data["basis"][ids]
    r = data["origin_km"][ids]+1.e-3*np.einsum("...i,...ij->...j", uv, frame[..., :2, :])
    frequency = float(data["frequency_hz"])
    ne, nu, b = engine.sample(r)
    scalar, grad, p_gauss, amp0 = scalar_and_grad(data, case, ids, uv, pe)
    k0 = 2*np.pi*frequency/c
    momentum = np.divide(grad, (1j*scalar)[..., None], out=p_gauss.astype(complex),
                         where=(abs(scalar)>np.maximum(amp0*1.e-8, 1.e-30))[..., None]).real
    # A phase singularity in a dark interference null cannot set a resolved O direction.
    good = np.linalg.norm(momentum, axis=-1) < .4*k0
    axis_amplitude = abs(data[case+"_amplitude_sqrtW_m"][ids])
    # Near an interference node grad(arg psi) can diverge despite a finite
    # field and curl. Use the smooth ray-bundle carrier in these dark cells
    # and retain the complete complex transverse derivative in Faraday's law.
    if np.any(~good & (abs(scalar) > axis_amplitude*.01)):
        raise ValueError("bright field outside the paraxial reconstruction cone")
    carrier = np.where((np.linalg.norm(p_gauss,axis=-1)<.4*k0)[...,None],p_gauss,
                       data[case+"_tangent_rad_m"][ids])
    tangent = np.where(good[..., None], momentum, carrier)
    k = normal_wavevector(tangent, frame, ne, b, nu, frequency)
    pol = ordinary_polarization(frequency, k, ne, b, nu)
    alignment = np.sum(pol.conj()*data[case+"_pol"][ids], axis=-1)
    direction = np.sum(flux(pol)*frame[..., 2, :], axis=-1)
    if np.any(direction <= 0.) or np.min(abs(alignment)) < .85:
        raise ValueError("local polarization is inconsistent with the transported O mode")
    pol *= (alignment/abs(alignment)/np.sqrt(direction))[..., None]
    # Faraday's law for the transverse amplitude gradient supplements the local modal curl.
    slow = np.einsum("...i,...ij->...j", grad-1j*tangent*scalar[..., None], frame[..., :2, :])
    eh = scalar[..., None]*pol
    eh[..., 3:] += np.cross(slow, pol[..., :3])/(1j*k0)
    return eh


def areas(x, y, curve_factor, values):
    return simpson(simpson(curve_factor*values, x=x*1000., axis=1), x=y*1000., axis=0)


def section_curvature(data):
    basis = data["basis"]
    return np.einsum("ni,nji->nj", CubicSpline(data["s_km"],basis[:,2,:])(data["s_km"],1),basis[:,:2,:])


def section_metrics(data, boxes, stride, samples, pe=None):
    eng = engines()
    section = data["s_km"]
    beam_ids = np.arange(0, section.size, stride)
    if beam_ids[-1] != section.size-1:
        raise ValueError("sampling stride must land on the final section")
    basis = data["basis"]
    curvature = section_curvature(data)
    bounds = [np.linspace(-half, half, samples) for half in boxes]
    maps, stats = {}, {}
    for tag, normal_axis, sign in FACES:
        if normal_axis == 2:
            idx = np.array([0 if sign < 0 else section.size-1])
            x, y = bounds
            uu, vv = np.meshgrid(x, y)
            uv = np.stack((uu,vv), axis=-1)
            J = 1.
        else:
            idx = beam_ids
            x, y = section[idx], bounds[1-normal_axis]
            uv = np.full((len(idx), len(y), 2), sign*boxes[normal_axis])
            uv[..., 1-normal_axis] = y[None, :]
            J = (1.-np.sum(uv*curvature[idx,None,:], axis=-1)).T
            if np.min(J) <= .70:
                raise ValueError("measurement domain exceeds the smooth ray-normal chart")
        U = uv*1000.
        # Slab both the end planes and walls to bound the Hermite reconstruction workspace.
        slabs = []
        for j in range(0,len(U),32):
            ticks = idx[0] if normal_axis == 2 else idx[j:j+32,None]
            qa = field(data, "A", eng[0], ticks, U[j:j+32], pe)
            qb = field(data, "B", eng[1], ticks, U[j:j+32], pe)
            qd = qb-qa
            normal = sign*basis[ticks, normal_axis, :]
            normal_part = lambda q: np.sum(flux(q)*normal, axis=-1)
            fa, fb, fd = (normal_part(q) for q in (qa,qb,qd))
            fc = .5/ETA*np.sum((np.cross(qa[..., :3], qd[..., 3:].conj())+
                                 np.cross(qd[..., :3], qa[..., 3:].conj())).real*normal, axis=-1)
            np.testing.assert_allclose(fb-fa, fd+fc, rtol=5.e-9, atol=5.e-21)
            slabs.append(np.stack((np.linalg.norm(qd[..., :3],axis=-1), fa, fb, fd, fc)))
        vals = np.concatenate(slabs,axis=1)
        e, a, b, d, cross = vals if normal_axis == 2 else vals.transpose(0,2,1)
        i = np.unravel_index(np.argmax(abs(d)), d.shape)
        stats[tag] = dict(
            area_km2=areas(x,y,J,np.ones_like(d))*1.e-6,
            minimum_jacobian=float(np.min(J)),
            E_peak_V_m=float(e.max()),
            flux_peak_out_W_m2=float(np.maximum(d, 0).max()),
            flux_peak_in_W_m2=float(np.maximum(-d, 0).max()),
            flux_peak_abs_xy_km=[float(x[i[1]]), float(y[i[0]])],
            differential_out_W=areas(x,y,J,np.maximum(d,0)),
            differential_in_W=areas(x,y,J,np.maximum(-d,0)),
            differential_net_W=areas(x,y,J,d),
            A_net_W=areas(x,y,J,a),
            B_net_W=areas(x,y,J,b),
            cross_net_W=areas(x,y,J,cross),
            power_balance_error_W=abs(areas(x,y,J,b-a-d-cross)),
        )
        for k,z in zip(("x_km","y_km","electric_V_m","A_W_m2","B_W_m2","delta_W_m2","cross_W_m2"),
                       (x,y,e,a,b,d,cross)):
            maps[tag+"_"+k] = z
        print(tag, "net/out", stats[tag]["differential_net_W"], stats[tag]["differential_out_W"], flush=True)
    return stats, maps


def comparison(data, pe, width, stride, samples):
    s = data["s_km"]
    tests = {}
    main = None
    for tag, boxes, skip, n in (
        ("base",width,stride,samples), ("sampling",width,stride//2,2*samples-1),
        ("wider",width+2.,stride,samples)):
        print(tag, "halfwidth km", boxes, "section stride", skip, "transverse samples", n, flush=True)
        face, maps = section_metrics(data, boxes, skip, n, pe)
        tests[tag] = dict(halfwidth_km=boxes.tolist(), transverse_samples=n,
                          longitudinal_sampling_km=float((s[1]-s[0])*skip), faces=face)
        if tag == "sampling":
            main = maps
    return tests, main


def side_integrals(data, maps, faces, width):
    """Partition wall flux using the 2.5% crossings of the B reference ray."""
    s = data["s_km"]
    clear, bubble = engines()
    reference = data["B_ray_km"]
    depletion = 1.-bubble.sample(reference)[0]/clear.sample(reference)[0]
    cuts = np.flatnonzero(np.diff(depletion>=.025))
    if len(cuts) != 2:
        raise ValueError("the B reference must enter and exit the plotted bubble isosurface")
    crossings = s[cuts]+np.diff(s)[cuts]*(.025-depletion[cuts])/np.diff(depletion)[cuts]
    curvature = section_curvature(data)
    rows = []
    for tag, axis, sign in FACES[2:]:
        x, y = (maps[tag+"_"+key] for key in ("x_km","y_km"))
        kappa = CubicSpline(s,curvature)(x)
        J = 1.-sign*width[axis]*kappa[:,axis][None,:]-y[:,None]*kappa[:,1-axis][None,:]
        f = maps[tag+"_delta_W_m2"]
        # Use even cut indices so composite Simpson pieces add to the same full-face sum.
        i = 2*np.rint(np.interp(crossings,x,np.arange(len(x)))/2.).astype(int)
        bounds = np.r_[0,i,len(x)-1]
        for phase, left, right in zip(("before","overlap","after"),bounds[:-1],bounds[1:]):
            section = slice(left,right+1)
            q = f[:,section]
            measures = [areas(x[section],y,J[:,section],a) for a in (np.maximum(q,0.),np.maximum(-q,0.),q)]
            rows.append(dict(face=tag,segment=phase,s_start_km=x[left],s_end_km=x[right],
                             differential_out_W=measures[0],differential_in_W=measures[1],
                             differential_net_W=measures[2]))
        for key in ("differential_out_W","differential_in_W","differential_net_W"):
            np.testing.assert_allclose(sum(r[key] for r in rows[-3:]),faces[tag][key],rtol=1.e-10,atol=1.e-22)
    return crossings, rows


def checks(data):
    eng = engines()
    for case, medium in zip("AB",eng):
        for j in np.linspace(0,len(data["s_km"])-1,9,dtype=int):
            uv = data[case+"_center_m"][j]
            base = sample_field(data,case,j,uv)
            phase = data["A_action_rad"][j]+uv@data["A_tangent_rad_m"][j]
            calc = field(data,case,medium,j,uv)*np.exp(1j*phase)
            assert np.linalg.norm(calc-base)/np.linalg.norm(base) < 2.e-4
            normal = data["basis"][j,2]
            np.testing.assert_allclose(flux(calc)@normal,flux(base)@normal,rtol=2.e-6)
    test = np.linspace(-2.,2.,33)
    assert abs(areas(test,test,1.,np.ones((33,33)))-16.e6) < 1.e-7


def collisional_heating(data, pe, boxes, faces, order=22, stride=4):
    """Check the volume loss independently of the six surface integrals."""
    nodes, weights = roots_hermite(order)
    qn = np.stack(np.meshgrid(nodes,nodes),axis=-1).reshape(-1,2)
    weights = (weights[:,None]*weights*np.exp(nodes[:,None]**2+nodes**2)).ravel()
    s = data["s_km"]
    kappa = section_curvature(data)
    ids = np.arange(0,len(s),stride)
    frequency = float(data["frequency_hz"])
    report = {}
    for case, medium in zip("AB",engines()):
        p = case+"_"
        widths = np.linalg.cholesky(np.linalg.inv(data[p+"curvature_rad_m2"].imag))
        losses = []
        for start in range(0,len(ids),32):
            ii = ids[start:start+32]
            i = ii[:,None]
            uv = data[p+"center_m"][i]+qn@widths[ii].swapaxes(-2,-1)
            J = 1.-np.einsum("nqk,nk->nq",uv*.001,kappa[ii])
            E = field(data,case,medium,i,uv,pe)[...,:3]
            frame = data["basis"][i]
            r = data["origin_km"][i]+.001*np.einsum("...j,...jk->...k",uv,frame[...,:2,:])
            ne, nu, b = medium.sample(r)
            eps = tensor(frequency,ne,b,nu)
            heat = np.pi*frequency*epsilon_0*np.einsum("...i,...ij,...j->...",E.conj(),eps,E).imag
            mask = np.all(abs(uv) <= 1000.*boxes,axis=-1)
            losses.extend(np.linalg.det(widths[ii])*((heat*mask*J)@weights))
        volume = float(simpson(losses,x=s[ids]*1000.))
        surface = -sum(face[p+"net_W"] for face in faces.values())
        assert volume > 0. and surface > 0.
        assert abs(volume/surface-1.) < .005
        report[case] = dict(volume_dissipated_W=volume, incoming_minus_outgoing_W=surface,
                            volume_minus_surface_W=volume-surface,
                            relative_difference_percent=100.*(volume/surface-1.))
    return report


def plot_fields(maps, faces):
    fig, ax = plt.subplots(3,4,figsize=(12.2,9.4))
    fig.subplots_adjust(left=.070,right=.887,bottom=.108,top=.859,wspace=.30,hspace=.69)
    floor_db = -60.
    signed = mpl.colors.SymLogNorm(linthresh=1.e-3, vmin=-1., vmax=1., base=10, linscale=.65)
    for i,(tag,_,_) in enumerate(FACES):
        x,y = (maps[tag+"_"+key] for key in ("x_km","y_km"))
        e = maps[tag+"_electric_V_m"]
        f = maps[tag+"_delta_W_m2"]
        e_peak = faces[tag]["E_peak_V_m"]
        f_peak = max(faces[tag]["flux_peak_in_W_m2"],faces[tag]["flux_peak_out_W_m2"])
        e_relative = e/e_peak if e_peak > 0. else e
        f_relative = f/f_peak if f_peak > 0. else f
        row,col = divmod(i, 2)
        a,b = ax[row,col*2:col*2+2]
        A = a.pcolormesh(x,y,20*np.log10(np.maximum(e_relative,10.**(floor_db/20.))),
                         cmap="magma", vmin=floor_db, vmax=0., shading="nearest", rasterized=True)
        B = b.pcolormesh(x,y,f_relative,cmap="RdBu_r", norm=signed,shading="nearest",rasterized=True)
        for item,data in ((a,x),(b,x)):
            item.set_xlim(data[0],data[-1])
            item.set_ylim(y[0],y[-1])
            item.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4, min_n_ticks=3))
            item.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4, min_n_ticks=3))
        p,q = DIMENSIONS[tag[0]]
        a.set(xlabel=f"{p} (km)",ylabel=f"{q} (km)")
        b.set_xlabel(f"{p} (km)")
        b.tick_params(labelleft=False)
        es, eu = (1.e-3,"mV/m") if e_peak >= 1.e-3 else (1.e-6,"µV/m")
        fs, fu = next(((scale,unit) for scale,unit in
                      [(1.e-9,"nW/m²"),(1.e-12,"pW/m²"),(1.e-15,"fW/m²")] if f_peak >= scale),
                      (1.e-18,"aW/m²"))
        panel(a,chr(97+i*2),f"{LABELS[tag]} · {e_peak/es:.3g} {eu}",pad=7)
        panel(b,chr(98+i*2),f"法向通量 · {f_peak/fs:.3g} {fu}",pad=7)
        if i == 0 and e_peak > 0.:
            a.contour(x,y,e_relative,levels=[.1,10**(-3./20)],colors=["#61BCD0","white"],linewidths=[.72,.88])
    ca = fig.add_axes([.071,.911,.295,.015])
    fig.colorbar(A,cax=ca,orientation="horizontal",ticks=[-60,-40,-20,0]).outline.set_visible(False)
    ca.set_title("电场幅值 / 本面峰值 (dB)",fontsize=9.5,pad=7)
    cb = fig.add_axes([.479,.911,.405,.015])
    powers = [-1.,-.1,-.01,-.001,0.,.001,.01,.1,1.]
    cbar = fig.colorbar(B,cax=cb,orientation="horizontal",ticks=powers)
    cbar.ax.set_xticklabels(["−1","−10⁻¹","−10⁻²","−10⁻³","0","10⁻³","10⁻²","10⁻¹","1"])
    cbar.outline.set_visible(False)
    cb.set_title("有符号法向通量 / 本面绝对峰值",fontsize=9.5,pad=7)
    fig.text(.071,.050,"各面分别按本面的峰值归一。标题列出绝对峰值，跨面强弱以标题数值为准。",color=MUTED)
    fig.text(.071,.024,"前向 O 模 PE 的 B−A 复场。红色向外，蓝色向内。−s 为上游端口的入射差分。",color=MUTED)
    export(fig,"bubble_faces_fields",axes=list(ax.flat),row_groups=[list("abcd"),list("efgh"),list("ijkl")],
           column_groups=[list("aei"),list("bfj"),list("cgk"),list("dhl")])


def plot_geometry(data, width, faces):
    fig = plt.figure(figsize=(11.25,5.9))
    geo = fig.add_axes([.012,.14,.609,.705],projection="3d",computed_zorder=False)
    s, basis, center = data["s_km"], data["basis"], data["origin_km"]
    bundle = {"A":chart(fetch(OUTPUT/'rays/case1.npz')['geodetic_deg_km']),
              "B":chart(fetch(OUTPUT/'rays/bubble_only.npz')['geodetic_deg_km'])}
    x = np.linspace(0., bundle["A"][-1,0], 192)
    z = np.linspace(64.,316.,112)
    rainbow = mpl.colormaps["rainbow"](np.linspace(0.,1.,256))
    rainbow[..., :3] = .5+.5*rainbow[..., :3]
    background = mpl.colors.ListedColormap(rainbow)
    density = mpl.colors.Normalize(0.,11.2)
    xx,zz = np.meshgrid(x,z)
    geo.plot_surface(xx,np.zeros_like(xx),zz,facecolors=background(density(env_slice(x,z))),
                     rstride=1,cstride=1,shade=False,
                     linewidth=0,antialiased=False,zorder=0,rasterized=True)
    bubble = bubble_surface(61,31)
    green = "#6AAF8D"
    xyz = np.moveaxis(bubble,-1,0)
    geo.plot_surface(*xyz,rstride=1,cstride=1,color=green,alpha=.18,shade=False,
                     linewidth=0,antialiased=False,zorder=1,rasterized=True)
    geo.plot_wireframe(*xyz, rstride=6,cstride=9,color=green,lw=.55,alpha=.76,zorder=2)
    corners = width*np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])
    idx = np.r_[np.arange(0,len(s)-1,16),len(s)-1]
    r = center[idx,None,:]+np.einsum("ij,kjl->kil",corners*.001,basis[idx,:2,:])
    chart_box = chart(ecef_to_geodetic(r))
    for wall in chart_box.transpose(1,0,2)[:4]:
        geo.plot(*wall.T,color=TEAL,lw=1.22,alpha=.87,zorder=4)
    for face in chart_box[[0,-1]]:
        geo.plot(*face.T,color=TEAL,lw=1.75,zorder=5)
    geo.add_collection3d(Poly3DCollection(chart_box[[0,-1],:4],facecolors=TEAL,
                                         alpha=.33,edgecolor="none",zorder=5))
    for at in (455.,605.,765.,925.):
        i = np.searchsorted(s[idx],at)
        geo.plot(*chart_box[i].T,color=TEAL,lw=.8,alpha=.73,zorder=5)
    for case,col in (("A",BLUE),("B",RED)):
        ray = np.vstack((bundle[case][:-1:12],bundle[case][-1]))
        geo.plot(*ray.T,color=col,lw=1.9,ls="-" if case=="A" else "--",zorder=3)
    ends = chart(ecef_to_geodetic(center[[0,-1]]))
    geo.scatter(*ends.T,color=TEAL,s=13,zorder=9)
    geo.view_init(25,-71)
    geo.set(xlim=(0,x[-1]),ylim=(-66,66),zlim=(0,318),zlabel="大地高度 (km)")
    geo.set_box_aspect((2.4,.80,1.03),zoom=1.16)
    geo.set_yticks([-60,0,60])
    geo.tick_params(axis="y",labelsize=7,pad=-1.)
    geo.tick_params(axis="z",labelsize=8,pad=-1.)
    for coordinate in (geo.xaxis,geo.yaxis,geo.zaxis):
        coordinate.set_pane_color((1.,1.,1.,0.))
    geo.grid(False)
    fig.text(.324,.178,"沿收发方向地程 (km)",ha="center",fontsize=9.5,color=MUTED)
    for symbol, point in zip(("−s","+s"),ends):
        px,py,_ = proj3d.proj_transform(*point,geo.get_proj())
        geo.annotate(symbol,(px,py),xytext=(0,-11),textcoords="offset points",ha="center",va="top",
                     color=TEAL,fontsize=9.3)
    fig.text(.07,.941,"a   跨上行、转折与下行的六面观测盒",fontsize=11.4,weight="bold")
    fig.legend(handles=[Line2D([],[],c=BLUE,lw=1.9,label="A 无泡"),
                        Line2D([],[],c=RED,lw=1.9,ls='--',label="B 有泡"),
                        Line2D([],[],c=green,lw=2.5,alpha=.85,label="2.5% 耗减面"),
                        Line2D([],[],c=TEAL,lw=1.5,label="观测盒")],
               loc="upper left",bbox_to_anchor=(.066,.915),ncols=4,columnspacing=1.25,fontsize=9.2)
    inset = fig.add_axes([.475,.740,.102,.103])
    inset.set(xlim=(-1.45,1.45),ylim=(-1.5,1.55))
    inset.axis("off")
    inset.fill([-1,1,1,-1],[-1,-1,1,1],facecolor="#D6EFED",edgecolor=TEAL,lw=1.)
    for end, lab, at in [((1.21,0.),"u",(1.34,-.15)),((0.,1.24),"v",(.25,1.26))]:
        inset.annotate("",end,(0.,0.),arrowprops=dict(arrowstyle="-|>",lw=.85,color=TEAL,shrinkA=0,shrinkB=0))
        inset.text(*at,lab,ha="center",color=TEAL,fontsize=8.)
    inset.text(-.92,-.87,f"{2*width[0]:g} × {2*width[1]:g} km",color=INK,fontsize=7.7)
    fig.text(.526,.876,"u–v 横截面放大",ha="center",va="center",fontsize=8.8,color=TEAL)
    py0, height = geo.get_position().y0, geo.get_position().height
    ax = fig.add_axes([.735,py0,.225,height])
    fig.text(.735,.941,"b   六面带符号差分功率",fontsize=11.4,weight="bold")
    power = 1.e9*np.array([faces[tag]["differential_net_W"] for tag,_,_ in FACES])
    rows = np.arange(6)
    colors = np.where(power>=0,RED,BLUE)
    magnitude = abs(power)
    nonzero = magnitude > 0.
    dec = np.floor(np.log10(magnitude[nonzero])).astype(int)
    lower = dec.min() if dec.size else -1
    upper = dec.max()+1 if dec.size else 1
    left, right = .9*10.**lower, 1.2*10.**upper
    ticks = 10.**np.arange(lower,upper+1,max(1,int(np.ceil((upper-lower)/5))))
    ax.hlines(rows[nonzero],left,magnitude[nonzero],color=colors[nonzero],lw=2.6,zorder=3)
    ax.scatter(magnitude[nonzero],rows[nonzero],s=30,color=colors[nonzero],zorder=4)
    ax.set_yticks(rows,[LABELS[tag] for tag,_,_ in FACES])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set(xlim=(left,right),xticks=ticks,xlabel="差分净功率绝对值 (nW)")
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    for j, (factor, unit) in enumerate(((1.e-6,"mW"),(1.e-3,"µW"))):
        ax.text(.56,j+.3,f"{magnitude[j]*factor:.4g} {unit}",transform=ax.get_yaxis_transform(),
                fontsize=9.2,color=colors[j])
    ca = fig.add_axes([.195,.121,.264,.012])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=density,cmap=background),cax=ca,
                      orientation="horizontal",ticks=np.arange(0.,12.,2.))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2,pad=1,labelsize=8.)
    ca.set_title("案例 A 电子密度 (10¹¹ m⁻³)",fontsize=8.6,loc="left",pad=3.)
    fig.text(.07,.061,f"前向 O 模 PE 观测面取共同弧长 {s[0]:.0f}–{s[-1]:.0f} km，横向半宽 u = {width[0]:g} km、v = {width[1]:g} km。",
             color=MUTED,fontsize=9.3)
    fig.text(.07,.027,"左图为无泡 A 与含泡 B 的 AH 参考射线。右图橙色表示净能流向外，蓝色表示向内。",
             color=MUTED,fontsize=9.2)
    export(fig,"bubble_faces_geometry",axes=[geo,ax],row_groups=[["a","b"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pe",action="store_true",help="use the resolved transverse potential correction")
    parser.add_argument("--replot",action="store_true",help="render saved production results")
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    data = fetch(BEAMS/"main.npz")
    path = DEST/("pe" if args.pe else "quadratic")
    if args.replot:
        report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        maps = fetch(path.with_suffix(".npz"))
        width = np.asarray(report["width_km"])
        np.testing.assert_allclose(data["s_km"][[0,-1]],report["section_km"],atol=1.e-9,rtol=0.)
    else:
        pe = fetch(ROOT/"pe/main.npz") if args.pe else None
        radius = [np.sqrt(2*np.diagonal(np.linalg.inv(data[case+"_curvature_rad_m2"].imag),
                                      axis1=-1,axis2=-2)) for case in "AB"]
        width = np.ceil(np.maximum(*[np.max(abs(data[case+"_center_m"])+2.8*w,axis=0)
                                     for case,w in zip("AB",radius)])/1000.)
        print("box halfwidth",width, "km, max 1/e radius", np.max(radius,axis=(0,1))/1000.,flush=True)
        checks(data)
        tests, maps = comparison(data,pe,width,8,81)
        losses = collisional_heating(data,pe,width,tests["sampling"]["faces"])
        report = dict(bubble_only=True, local_body=False, frequency_hz=float(data["frequency_hz"]),
                      pe_corrected=bool(args.pe), section_km=data["s_km"][[0,-1]].tolist(),
                      width_km=width.tolist(), tests=tests, collisional_heating=losses)
        path.with_suffix(".json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        tmp = path.with_suffix(".writing.npz")
        np.savez_compressed(tmp,**maps)
        tmp.replace(path.with_suffix(".npz"))
    faces = report["tests"]["sampling"]["faces"]
    with (DATA/"bubble_faces_flux.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f,fieldnames=["face",*faces["s+"]])
        writer.writeheader()
        writer.writerows(dict(face=tag,**face) for tag,face in faces.items())
    crossings, regions = side_integrals(data,maps,faces,width)
    print("B reference 2.5% depletion crossings, shared s (km)",crossings,flush=True)
    with (DATA/"bubble_faces_side_regions.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f,fieldnames=list(regions[0]))
        writer.writeheader()
        writer.writerows(regions)
    plot_fields(maps,faces)
    plot_geometry(data,width,faces)


if __name__ == "__main__":
    main()
