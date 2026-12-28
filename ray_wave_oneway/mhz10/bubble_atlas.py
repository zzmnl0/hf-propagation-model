"""Full-link and exit diagnostics for the paired 10 MHz bubble-only experiment."""
import shutil

import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.spatial import ConvexHull

from utils import enu_basis_wgs84
from .art import ART, OUTPUT, QA, BLUE, GOLD, GRID, INK, RED, TEAL, VIOLET, MUTED, axes_style, export, plt, read_json
from .scene import BUBBLE, PLANET, RANGE, RX, bubble_surface, chart, ecef_to_geodetic, env_slice, fetch, latlon, xyz
from .uvs_atlas import curtain, rule, title
from .uvs_example import arrow, flat, label

NAME = 'bubble_atlas'
ROOT = OUTPUT/'bubble'
AXIS_COLOR = (BLUE, TEAL, RED)
FACE_TAGS = ('s+', 's-', 'u-', 'u+', 'v-', 'v+')


def representative():
    clear = fetch(ROOT/'path/hybrid_A.npz')
    bubble = fetch(ROOT/'path/hybrid.npz')
    stats = [read_json(ROOT/'path'/f'summary{tag}.json') for tag in ('_A','')]
    sections = fetch(ROOT/'beams/main.npz')
    faces = read_json(ROOT/'faces/pe.json')
    for track in (clear,bubble):
        np.testing.assert_array_equal(np.unique(track['segment']), [0, 1, 2])
    assert faces['local_body'] is False and faces['bubble_only'] and faces['pe_corrected']
    return clear, bubble, stats, sections, np.array(faces['width_km'])


def section_outline(data, widths):
    origin, axis = data['origin_km'], data['basis'][:,:2]
    corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])*widths
    return origin[:,None]+np.einsum('ki,nij->nkj',corners,axis)


def link_view(ax, clear, bubble, stats, data, widths):
    """Use the Earth-fixed geometry for the density slice, section tube, and paths."""
    origin, basis = data['origin_km'], data['basis']
    p = np.linalg.norm(origin-np.asarray(BUBBLE['center_ecef_km']),axis=1).argmin()
    frame = enu_basis_wgs84(*ecef_to_geodetic(origin[p])[:2])
    az, el = np.deg2rad([-24., 18.])
    orthographic = np.array([[-np.sin(az),np.cos(az),0.],
                             [-np.cos(az)*np.sin(el),-np.sin(az)*np.sin(el),np.cos(el)]]).T
    project = lambda r: (r-origin[p])@frame@orthographic
    map_project = lambda x,y,z: project(xyz(latlon(x,y,z)))
    flat(ax, (-655, 790), (-405, 210))

    x = np.linspace(-25,RANGE+28,81)
    y = np.linspace(-195,195,13)
    floor = map_project(*np.meshgrid(x,y),0.)
    rim = np.vstack([floor[0],floor[1:,-1],floor[-1,-2::-1],floor[-2:0:-1,0]])
    ax.fill(*rim.T,fc='#E9F2F6',ec='#94AFC0',lw=.68)
    for row in [*floor[::2],*floor[:,::8].transpose(1,0,2)]:
        ax.plot(*row.T,color='#AEC7D4',lw=.59,zorder=1)
    ax.plot(*map_project(x,0.,0.).T,color='#54758D',ls=(0,(4,3)),lw=.85,zorder=1)
    for t in range(0,1201,200):
        ax.text(*(map_project(t,195.,0.)+[0,-23]),str(t),fontsize=9.8,va='top',color=MUTED)
    ax.text(310.,-349.,'沿收发方向的地程 (km)',fontsize=10.1,color=MUTED,ha='center')
    ax.text(649.,-285.,'WGS84 地表',fontsize=10.1,color=MUTED,ha='center')

    x, h = np.linspace(0.,RANGE,401),np.linspace(58.,348.,290)
    im = curtain(ax,map_project(*np.meshgrid(x,0.,h,indexing='ij'))[:,0].transpose(1,0,2),env_slice(x,h))
    ax.plot(*map_project(0.,0.,np.array([0.,348.])).T,color=MUTED,lw=.86,zorder=3)
    for height in (100.,200.,300.):
        xy=map_project(0.,0.,height)
        ax.plot(*map_project(x,0.,height).T,lw=.58,ls=(0,(4,4)),color='white',alpha=.84,zorder=3)
        ax.text(*(xy+[-25,12 if height==200 else 3]),f'{height:g}',color=MUTED,ha='right',va='center',fontsize=9.8)
    xy=map_project(0.,0.,348.)
    ax.text(*(xy+[-39.,31.]),'高度 (km)',fontsize=10.1,ha='center',color=MUTED)
    for tag, at, height, color in [('E 层',84.,117.,'#283559'),('F2 层',998.,318.,'#7E2346')]:
        ax.text(*map_project(at,0.,height),tag,fontsize=10.6,color=color,weight='bold',ha='center',zorder=6)

    foam = map_project(*np.moveaxis(bubble_surface(),-1,0))
    points = foam.reshape(-1,2)
    bubble_rim = points[ConvexHull(points).vertices]
    ax.fill(*bubble_rim.T,fc=TEAL,alpha=.16,zorder=4)
    ax.plot(*np.vstack([bubble_rim,bubble_rim[0]]).T,c=TEAL,lw=1.15,zorder=4)
    for row in [*foam[3::6],*foam.transpose(1,0,2)[::7]]:
        ax.plot(*row.T,c=TEAL,lw=.55,alpha=.72,zorder=4)
    label(ax,bubble_rim[bubble_rim[:,1].argmax()],'场向泡  ·  耗减 2.5% 等值面',TEAL,(25,52),10.4,leader=True)

    tube = project(section_outline(data,widths))
    sl = np.unique(np.r_[np.arange(0,len(origin),30),len(origin)-1])
    for edge in tube[sl,:4].transpose(1,0,2):
        ax.plot(*edge.T,c=VIOLET,lw=1.,alpha=.75,zorder=5)
    for j in (0,p,-1):
        ax.plot(*tube[j].T,c=VIOLET,lw=1.,alpha=.8,zorder=5)

    a, b = [project(d['trajectory_ecef_km']) for d in (clear,bubble)]
    for line,col,wid,ls in [(a,'white',5.7,'-'),(a,INK,4.05,'-'),(b,RED,2.25,(0,(5,3)))]:
        ax.plot(*line.T,c=col,lw=wid,ls=ls,zorder=7)
    for ix in (.16,.77):
        j=int(ix*(len(b)-1))
        arrow(ax,b[j-800],b[j],INK,2.0,14,z=8)
    station=project(xyz(RX))
    ax.scatter(*np.stack([a[0],station]).T,marker='s',s=49,c=INK,edgecolors='white',lw=1,zorder=9)
    ax.annotate('TX   25°',xy=a[0],xytext=(-39,-50),textcoords='offset points',
                ha='center',va='center',color=INK,weight='bold',fontsize=10.7,zorder=16,
                arrowprops=dict(arrowstyle='-',lw=.8,color=INK,shrinkB=3))
    label(ax,station,'固定 RX',INK,(50,43),10.7,leader=True)

    shown = project(origin)
    k = bubble['geodetic_deg_km'][:,2].argmax()
    label(ax,b[k],f'B 转折  {stats[1]["turning_km"]:.2f} km',RED,(123,60),10.25,leader=True)
    for j,tag,delta in [(0,'入射面',(-38,65)),(-1,'出射面',(22,38))]:
        ax.scatter(*shown[j],marker='D',s=41,c=VIOLET,ec='white',lw=.9,zorder=10)
        label(ax,shown[j],f'{tag}  {data["s_km"][j]:g} km',VIOLET,delta,10.6,leader=True)

    q = shown[p]
    for v,c,t,shift in zip((basis[p]@frame@orthographic)*102,AXIS_COLOR,'uvs',[(11,-1),(-11,9),(7,34)]):
        arrow(ax,q,q+v,'white',4.0,18,z=11)
        arrow(ax,q,q+v,c,2.6,15,z=12)
        label(ax,q+v,'+'+t,c,shift,12,leader=t=='s')
    ax.scatter(*q,marker='o',s=34,c=GOLD,ec='white',lw=.9,zorder=13)
    label(ax,q,f'Pₐ  {data["s_km"][p]:.1f} km',INK,(-6,-66),9.9,leader=True)
    start=np.array([-577.,127.])
    for vec,desc,offset in zip(orthographic,'东北天',[(11,-4),(8,1),(0,7)]):
        arrow(ax,start,start+62*vec,MUTED,1.2,9,z=8)
        label(ax,start+62*vec,desc,MUTED,offset,9.4)
    return im


def overview(fig, clear, bubble, stats, data, widths):
    ax = fig.add_axes([.011,.477,.642,.405])
    im = link_view(ax,clear,bubble,stats,data,widths)
    cax = fig.add_axes([.661,.602,.009,.211])
    cb = fig.colorbar(im,cax=cax,ticks=[0,2,4,6,8,10,11.2])
    cb.outline.set_visible(False)
    cax.set_title('无泡电子密度\n'+r'$10^{11}$ m$^{-3}$',fontsize=10,pad=11)
    title(fig,.026,.881,'A','全程主路径与场向泡')
    fig.legend(handles=[Line2D([],[],c=INK,lw=2.8,label='A   无泡背景主路径'),
                        Line2D([],[],c=RED,lw=2.4,ls='--',label='B   含泡混合主路径'),
                        Line2D([],[],c=VIOLET,lw=1.55,label='共同截面管')],
               loc='center right',bbox_to_anchor=(.695,.882),ncol=3,columnspacing=1.25,fontsize=10.35)
    fig.text(.026,.481,
             f'背景是 A 的电子密度，透明度 50%。共同截面按无泡 AH 参考弧长 Sₐ 定位，u、v 半宽为 {widths[0]:g}、{widths[1]:g} km。',
             fontsize=10.5,color=MUTED)


def reception(fig, clear, bubble, stats, rx, exit_info):
    heading = (.710,.845,.908,.974)
    y = .838
    title(fig,.71,.881,'B','主路径与固定 RX 响应')
    for j,(x,name,col) in enumerate(zip(heading,['量（单位）','A 无泡','B 带泡','B 减 A'],[MUTED,INK,RED,MUTED])):
        fig.text(x,y,name,ha='left' if j==0 else 'right',color=col,weight='bold',fontsize=10.4)
    rule(fig,heading[0],heading[-1],y-.008)
    angles = np.asarray(rx['scan_peaks_az_el_W'])[:2,:2].T
    rows = [
        ('转折高度  km',*[q['turning_km'] for q in stats],3),
        ('回地地程  km',clear['ground_km'][-1],bubble['ground_km'][-1],3),
        ('三维几何路程  km',*[q['geom_km'] for q in stats],3),
        ('RX 群时延  μs',1e6*rx['absolute_delay_s']['A'],1e6*rx['absolute_delay_s']['B'],2),
        ('RX 到达主峰仰角  °',*angles[1],4),
        ('RX 来向主峰方位  °',*angles[0],4),
        ('RX 固定功率  mW',1e3*rx['A_W'],1e3*rx['B_W'],3),
        ('模式损耗  dB',rx['A_loss_dB'],rx['B_loss_dB'],3),
    ]
    for i,(tag,a,b,n) in enumerate(rows,1):
        at=y-.0245*i
        fig.text(heading[0],at,tag,fontsize=10.4)
        for x,z,col,spec in zip(heading[1:],(a,b,b-a),(INK,RED,MUTED),('', '', '+')):
            fig.text(x,at,f'{z:{spec}.{n}f}'.replace('-','−'),ha='right',color=col,fontsize=10.4)
    rule(fig,heading[0],heading[-1],at-.011)

    a_m,b_m = [q['end']['separation_m'] for q in stats]
    lat_a,lon_a = clear['geodetic_deg_km'][-1,:2]
    lat_b,lon_b = bubble['geodetic_deg_km'][-1,:2]
    gap_m = PLANET.inv(lon_a,lat_a,lon_b,lat_b)[2]
    fig.text(.71,.610,f'距 RX  A {a_m:.2f} m / B {b_m:.2f} m    A–B {gap_m:.2f} m',
             weight='bold',fontsize=10.5)
    ax = fig.add_axes([.735,.518,.228,.078])
    items = [(bubble,RED,'B 落点',(-7,13)),
             (fetch(ROOT/'exit/difference_peak.npz'),VIOLET,'D₁ 差分峰',(3,8)),
             (fetch(ROOT/'exit/difference_connected.npz'),TEAL,'D_RX 到站',(17,-19))]
    for path,col,tag,offset in items:
        geo=path['geodetic_deg_km']
        lat,lon,h=geo[geo[:,2]<20.].T
        angle,_,distance=PLANET.inv(np.full(len(lat),RX[1]),np.full(len(lat),RX[0]),lon,lat)
        direction=np.deg2rad(angle)
        e,n=.001*distance*np.sin(direction),.001*distance*np.cos(direction)
        ii=(n>=-5.8)&(n<=5.8)
        ax.plot(n[ii],e[ii],c=col,lw=1.6,zorder=2)
        ax.scatter(n[-1],e[-1],c=col,s=37,marker='s' if col==TEAL else 'o',ec='white',lw=.8,zorder=5)
        label(ax,(n[-1],e[-1]),tag,col,offset,9.5,leader=True)
    a=stats[0]['end']
    a_landing=np.array([a['north_m'],a['east_m']])*.001
    ax.scatter(*a_landing,facecolors='none',edgecolors=INK,marker='o',s=65,lw=1.15,zorder=6)
    label(ax,a_landing,'A 落点',INK,(-27,-23),9.5,leader=True)
    ax.set(xlim=(-5.8,5.75),ylim=(-.69,.11),xticks=[-5,-2.5,0,2.5,5],yticks=[-.5,0],
           xlabel='北 (km)',ylabel='东 (km)')
    ax.xaxis.labelpad=1.3
    c = exit_info['components']
    fig.text(.711,.481,
             f'D₁ 距 RX {c["difference_peak"]["separation_m"]*.001:.3f} km，D_RX 相对 D₁ 为 {c["difference_connected"]["peak_ratio_dB"]:.3f} dB。'.replace('-','−'),
             fontsize=9.7,color=TEAL)


def depletion(ecef):
    q = np.asarray(ecef)
    vector = q-np.asarray(BUBBLE['center_ecef_km'])
    longitude = vector@BUBBLE['axis_ecef']
    perpendicular2 = np.sum(vector*vector,axis=-1)-longitude**2
    h = ecef_to_geodetic(q)[...,2]
    gate = .5*(1.+np.tanh((h-200.)/20.))
    return 100.*BUBBLE['amplitude']*gate*np.exp(-.5*((longitude/BUBBLE['sigma_parallel_km'])**2+
                             perpendicular2/BUBBLE['sigma_perpendicular_km']**2))


def crossed_bubble(track):
    curve = track['trajectory_ecef_km']
    s = track['path_km']
    value = depletion(curve)
    active = np.flatnonzero(np.diff(value>=2.5))
    assert active.size==2
    curve_s = PchipInterpolator(s,curve)
    ends = np.array([brentq(lambda t: float(depletion(curve_s(t))-2.5),*s[i:i+2]) for i in active])
    x = chart(ecef_to_geodetic(curve_s(ends)))[:,0]
    return value, x, np.diff(ends).item()


def profile_xlim(ax):
    ax.set(xlim=(0,1220),xticks=[0,300,600,900,1200],xlabel='沿线地程 (km)')


def absorption(ax, clear):
    reference = fetch(OUTPUT/'rays/bubble_only.npz')
    for case,color,style,tag in [(clear,INK,'-','无泡 AH 参考线'),(reference,TEAL,'--','带泡 AH 参考线')]:
        ax.plot(chart(case['geodetic_deg_km'])[:,0],case['absorption_dB'],c=color,ls=style,lw=1.9,label=tag)
    ax.set(ylabel='累计碰撞吸收 (dB)',ylim=(0,9.9),yticks=[0,2,4,6,8])
    profile_xlim(ax)
    ax.legend(loc='upper left',fontsize=9.1,handlelength=1.5)
    return ['无泡与带泡 AH 分别为 {:.3f}、{:.3f} dB。'.format(
             clear['absorption_dB'][-1],reference['absorption_dB'][-1])]


def depletion_profile(ax, bubble):
    q,x,length = crossed_bubble(bubble)
    r = chart(bubble['geodetic_deg_km'])[:,0]
    j=q.argmax()
    ax.axvspan(*x,fc=TEAL,ec='none',alpha=.10,zorder=0)
    ax.plot(r,q,c=TEAL,lw=2.05)
    ax.axhline(2.5,ls=':',lw=.9,c=MUTED,zorder=1)
    ax.scatter(r[j],q[j],s=30,c=TEAL,ec='white',lw=.8,zorder=4)
    label(ax,(r[j],q[j]),f'{q[j]:.3f}%',TEAL,(54,1),9.8,leader=True)
    ax.text(1130,2.94,'2.5%',ha='right',va='bottom',color=MUTED,fontsize=9.3)
    profile_xlim(ax)
    ax.set(ylabel='电子密度耗减 (%)',ylim=(0,5.8),yticks=[0,1,2,3,4,5])
    return [f'穿过 2.5% 泡面的三维长度为 {length:.2f} km。',f'对应地程 {x[0]:.2f}–{x[1]:.2f} km。']


def path_difference(ax, clear, bubble):
    a,b = [chart(d['geodetic_deg_km']) for d in (clear,bubble)]
    x = np.linspace(0.,min(a[-1,0],b[-1,0]),4801)
    assert np.min(np.diff(a[:,0]))>0. and np.min(np.diff(b[:,0]))>0.
    d = PchipInterpolator(b[:,0],b[:,1:])(x)-PchipInterpolator(a[:,0],a[:,1:])(x)
    cross,height = d.T
    hi = height.argmax()
    ax.axhline(0,c='#A6B8C5',lw=.8,zorder=1)
    ax.plot(x,height,c=RED,lw=1.95,label='高度')
    ax.plot(x,cross,c=VIOLET,lw=1.8,label='横向')
    ax.scatter(x[hi],height[hi],c=RED,s=29,lw=.75,edgecolors='white',zorder=4)
    label(ax,(x[hi],height[hi]),f'+{height[hi]:.3f} km',RED,(43,5),9.4,leader=True)
    profile_xlim(ax)
    ax.set(ylabel='B 减 A (km)',ylim=(-2.57,2.28),yticks=[-2,-1,0,1,2])
    ax.legend(loc='lower left',ncol=2,fontsize=9.2,handlelength=1.35)
    first,other=('B','A') if b[-1,0]<=a[-1,0] else ('A','B')
    return [f'高度差正峰在地程 {x[hi]:.1f} km。',f'{first} 回地时，{other} 在同地程高度约 {abs(height[-1]):.3f} km。']


def correction(ax):
    notes=[]
    widths=[]
    ax.axhline(0,c='#A6B8C5',lw=.8,zorder=1)
    for suffix,case,style,symbol in [('_A','A','--','s'),('','B','-','o')]:
        data=fetch(ROOT/'path'/f'energy{suffix}.npz')
        s=data['s_km']
        widths.append(data['delta_m'])
        for vec,col,dim in zip(data['delta_m'].T,(BLUE,TEAL),'uv'):
            ax.plot(s,vec,lw=1.9,c=col,ls=style,label=f'{case} {dim}')
            ax.scatter(s[-1],vec[-1],s=28,marker=symbol,ec='white',lw=.75,c=col,zorder=4)
        last=data['delta_m'][-1]
        notes.append(f'{case} 出窗 u、v 位移 {last[0]:+.3f}、{last[1]:+.3f} m。'.replace('-','−'))
    z=np.concatenate(widths)
    span=max(np.ptp(z),.01)
    ax.set(xlim=(s[0],s[-1]+.022*np.ptp(s)),xticks=np.linspace(s[0],s[-1],6),
           ylim=(z.min()-.07*span,z.max()+.30*span),
           xlabel='无泡 AH 参考弧长 Sₐ (km)',ylabel='相对同组 AH 的位移 (m)')
    ax.legend(loc='upper left',fontsize=9.2,ncol=2,handlelength=1.35)
    return notes


def integrated_faces(ax, tests):
    power=np.array([tests[tag]['differential_net_W'] for tag in FACE_TAGS])
    y=np.arange(len(FACE_TAGS))[::-1]
    colors=[RED if p>0 else BLUE for p in power]
    active=power!=0
    assert np.isfinite(power).all() and np.any(active)
    magnitude=abs(power[active])
    decade=min(-10,int(np.floor(np.log10(magnitude.min()))))
    low=10.**decade
    ax.hlines(y[active],low,magnitude,colors=np.array(colors)[active],lw=1.4,alpha=.48)
    ax.scatter(magnitude,y[active],c=np.array(colors)[active],s=27,zorder=4,ec='white',lw=.75)
    ax.set(xscale='log',xlim=(low,max(2,2*magnitude.max())),ylim=(-.56,6.10),
           yticks=y,yticklabels=[tag[1].replace('-','−')+tag[0] for tag in FACE_TAGS],
           xticks=10.**np.r_[np.arange(decade,-1,2),0],xlabel='差分场净功率绝对值 (W)')
    for i,(p,j,col) in enumerate(zip(power,y,colors)):
        value,unit = (1000*p,'mW') if i==0 else (1.e6*p,'μW') if i==1 else (1.e9*p,'nW')
        text=f'{value:+.{2 if i==0 else 3}f} {unit}'.replace('-','−') if p else '0 W'
        ax.text(max(abs(p)*(.76 if i==0 else 1.51),1.2*low),j+(.43 if i==0 else 0),text,
                ha='right' if i==0 else 'left',va='center',color=col,fontsize=9.35)
    return ['红为净向外、蓝为净向内，数值保留符号。','法向通量由同面复场差 ΔE、ΔH 构成。']


def colorbar(ax, im, unit, ticks):
    bar=ax.inset_axes([1.045,0,.048,1])
    cb=ax.figure.colorbar(im,cax=bar,ticks=ticks)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2,pad=3)
    bar.set_title(unit,fontsize=9.5,pad=6)


def outgoing_face(ax, maps):
    u,v = [maps['s+'+key] for key in ('_x_km','_y_km')]
    q=1.e9*maps['s+_delta_W_m2']
    peak=q.max()
    yi,xi=np.unravel_index(q.argmax(),q.shape)
    im=ax.pcolormesh(u,v,q,cmap='magma',vmin=0,vmax=peak,shading='nearest',rasterized=True)
    ax.contour(u,v,q,[.5*peak],colors='white',linewidths=.95)
    ax.plot(u[xi],v[yi],marker='+',c=INK,mew=1.5,ms=8)
    ax.set(xlim=(-10,10),ylim=(-9,9),xticks=[-10,-5,0,5,10],yticks=[-9,-4.5,0,4.5,9],
           xlabel='u (km)',ylabel='v (km)')
    colorbar(ax,im,'nW/m²',range(0,41,10))
    return [f'峰值 {peak:.2f} nW/m²，白线为半峰值。',f'峰坐标 (u, v) = ({u[xi]:.3f}, {v[yi]:.3f}) km。']


def output_directions(ax, d, info):
    ang=d['angle_deg']
    q=d['D']
    assert q.shape==(len(ang),len(ang)) and np.isfinite(q).all()
    assert q.min()>=-1.e-15*q.max()
    peak=info['peaks']['D'][0]
    power=peak['W_sr']
    components=info['components']
    intensity=q/power
    db=10*np.log10(np.maximum(intensity,1.e-80))
    im=ax.pcolormesh(ang,ang,db,cmap='viridis',vmin=-25,vmax=0,shading='nearest',rasterized=True)
    ax.contour(ang,ang,intensity,levels=[.50],colors='white',linewidths=.9)
    for point,col,marker in [(peak['angle_deg'],VIOLET,'o'),
                             (components['difference_connected']['port_angle_deg'],TEAL,'s')]:
        ax.scatter(*point,c=col,marker=marker,s=40,ec='white',lw=.8,zorder=4)
    ax.set(xlim=(-1.23,1.35),ylim=(-.91,.91),
           xticks=[-1,-.5,0,.5,1],yticks=[-.8,-.4,0,.4,.8],
           xlabel='朝 u 轴偏角 (°)',ylabel='朝 v 轴偏角 (°)')
    colorbar(ax,im,'dB',[-25,-20,-15,-10,-5,0])
    w=info['width_deg']
    return ['紫点 D₁ 为差分峰，绿方块 D_RX 到站。',f'峰值 {power:.2f} W/sr，半功率宽 {w[0]:.3f}°、{w[1]:.3f}°。']


def scan(ax, d, info):
    strongest=info['peaks']['D'][0]['W_sr']
    assert strongest>0 and np.all(d['rings_W_sr']>0)
    db=10*np.log10(d['rings_W_sr']/strongest)
    np.testing.assert_allclose(db[:,0],db[:,-1],rtol=0,atol=1e-9)
    np.testing.assert_allclose(np.ptp(db,axis=1),info['rings_span_dB'],atol=2.e-10)
    for z,col,lw,theta in zip(db,(BLUE,TEAL,RED),(1.65,1.7,2.),d['theta_deg']):
        ax.plot(d['phi_deg'],z,c=col,lw=lw,label=f'{theta:.2f}°')
    ax.legend(loc='upper center',ncol=3,fontsize=8.9,handlelength=1.25,columnspacing=.95,handletextpad=.4)
    ax.set(xlim=(0,360),ylim=(6*np.floor((db.min()-1)/6),14),yticks=[-40,-30,-20,-10,0],
           xticks=[0,90,180,270,360],xticklabels=['0°','90°','180°','270°','360°'],
           xlabel='绕 +s 的方位角 φ',ylabel='相对出窗峰值 (dB)')
    a,b,c=info['rings_span_dB']
    return [f'0.20°、0.30°、0.50° 圈峰谷差 {a:.2f}、{b:.2f}、{c:.2f} dB。','功率在实际下游出口 A 弧长 1050 km 处读出。']


def layout():
    clear,bubble,stats,data,widths=representative()
    rx=read_json(ROOT/'rx/metrics.json')
    exit_info=read_json(ROOT/'exit/metrics.json')
    tests=read_json(ROOT/'faces/pe.json')['tests']['sampling']['faces']
    maps=fetch(ROOT/'faces/pe.npz')
    ang=fetch(ROOT/'exit/angular.npz')
    assert not rx['local_body_enabled']
    fig=plt.figure(figsize=(19.8,15.5))
    fig.text(.026,.950,'10 MHz 场向泡自身的散射与传播',weight='bold',fontsize=21)
    fig.text(.972,.954,'O → O  /  单跳  /  1 W  /  真北  /  仰角 25°  /  链路 1217.893 km',
             ha='right',fontsize=12,weight='bold')
    fig.text(.027,.918,'同一时刻、同一发射束与固定接收站。A 组无泡，B 组加入平滑场向耗减泡。',fontsize=11.5,color=MUTED)
    rule(fig,.026,.974,.902,INK,1.25)
    group={}
    before=set(fig.get_children())
    overview(fig,clear,bubble,stats,data,widths)
    group['A']=set(fig.get_children())-before
    before=set(fig.get_children())
    reception(fig,clear,bubble,stats,rx,exit_info)
    group['B']=set(fig.get_children())-before
    rule(fig,.026,.974,.463)
    undisturbed_ray=fetch(OUTPUT/'rays/case1.npz')
    tasks=[('参考射线的碰撞吸收',absorption,(undisturbed_ray,)),('沿 B 主路径的泡体耗减',depletion_profile,(bubble,)),
           ('同地程路径差   /   B 减 A',path_difference,(clear,bubble)),('能流线相对参考线的位移',correction,()),
           ('六面差分场的净功率',integrated_faces,(tests,)),('实际 +s 面   /   空间通量',outgoing_face,(maps,)),
           ('下游面   /   差分出射角谱',output_directions,(ang,exit_info)),('差分角谱   /   360° 环扫',scan,(ang,exit_info))]
    xs=.026+.245*np.arange(4)
    axes=[]
    for i,(heading,func,args) in enumerate(tasks):
        tag='CDEFGHIJ'[i]
        x=xs[i%4]
        y=.339 if i<4 else .128
        before=set(fig.get_children())
        title(fig,x,.439 if i<4 else .235,tag,heading)
        ax=fig.add_axes([x+.026,y,.177,.091])
        axes.append(ax)
        if func is absorption:
            axes_style(ax,'y')
        notes=func(ax,*args)
        for j,note in enumerate(notes):
            fig.text(x,y-.039-.019*j,note,color=MUTED,fontsize=9.6)
        group[tag]=set(fig.get_children())-before
    rule(fig,.026,.974,.265)
    rule(fig,.026,.974,.047)
    fig.text(.026,.018,'AH3D 入射    →    三维弯曲截面 PE    →    AH3D 下行接续    →    固定 RX 复场积分',weight='bold',fontsize=10.9)
    fig.text(.974,.018,'实际出射角谱以 +s 为参考轴，角强度采用 W/sr。',ha='right',fontsize=10.,color=MUTED)
    return fig,group,axes


def export_atlas():
    fig,panels,axes=layout()
    dest=ART/NAME
    dest.mkdir(exist_ok=True)
    assert sorted(panels)==list('ABCDEFGHIJ')
    artists=[x for x in fig.get_children() if x is not fig.patch and x.get_visible()]
    for tag,group in sorted(panels.items()):
        for artist in artists:
            artist.set_visible(artist in group)
        opts=dict(bbox_inches='tight',pad_inches=.16,dpi=300 if tag=='A' else 500)
        fig.savefig(dest/f'{tag}.png',**opts)
        fig.savefig(QA/f'{NAME}_{tag}.pdf',**opts)
    for artist in artists:
        artist.set_visible(True)
    export(fig,NAME,axes=axes,row_groups=[list('abcd'),list('efgh')])
    shutil.copyfile(QA/f'{NAME}.pdf',ART/f'{NAME}.pdf')


if __name__ == '__main__':
    export_atlas()
