"""One reference point on the production 10 MHz path, in space and in angle."""
import itertools
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from utils import ecef_to_geodetic, enu_basis_wgs84

from .art import (OUTPUT, plt, mpl, export, panel, axes_style,
                  BLUE, TEAL, RED, GOLD, INK, MUTED)
from .diagnostics import face_data
from .scene import chart, fetch, latlon, xyz, RANGE

COL = (BLUE, TEAL, RED)
EX = np.eye(3)
ZOOM = 80
EYE = np.deg2rad([33., 25.])
AZ_EL = (-28., 21.)
AXIS_LENGTH = 165.
a, e = EYE
PROJ = np.array([[np.cos(a), np.sin(a), 0.],
                 [-np.sin(a)*np.sin(e), np.cos(a)*np.sin(e), np.cos(e)]])
LOOK = np.cross(*PROJ)


def sample():
    from .fig_angle import ANG, S0
    g = fetch(OUTPUT/'links/geometry.npz')
    p, b = g['origin_km'], g['basis']
    np.testing.assert_allclose(b@b.T, EX, atol=1e-12)
    np.testing.assert_allclose(np.cross(*b[:2]), b[2], atol=1e-12)
    axes = b@enu_basis_wgs84(*ecef_to_geodetic(p)[:2])
    c = g['body_uvs_m']*.001
    np.testing.assert_allclose([c, g['scales_m']*.001], [[2, 0, 0], [4, 1.2, .2]])
    case = fetch(OUTPUT/'paths/fine/case2.npz')
    uvw = (case['trajectory_ecef_km']-p)@b.T
    path = uvw[np.linalg.norm(uvw, axis=1)<2.2]
    assert np.all(np.diff(path[:,2])>0)
    assert np.min(np.linalg.norm(path, axis=1)) < 1e-5
    ft = {tag: (x*.001, y*.001, q, at*.001)
          for tag,x,y,_,q,at in face_data(OUTPUT/'wave/fine')}
    limits = np.array([[ft[d+sign][-1] for sign in '-+'] for d in 'uvs'])
    np.testing.assert_allclose(limits, [[-10,14],[-3.8,3.7],[-.9,.9]])
    x, y, q, h = ft['s+']
    j,i = np.unravel_index(q.argmax(), q.shape)
    peak = np.array([x[i],y[j],h])
    assert all(v[2].max()<1e-6*q.max() for k,v in ft.items() if k!='s+')
    rings = fetch(ANG/'rings.npz')
    sph = fetch(ANG/'sphere.npz')
    np.testing.assert_allclose(rings['dbsm'],10*np.log10(rings['W_sr']*4*np.pi/S0))
    np.testing.assert_allclose(rings['theta'],[.2,.3,.5])
    np.testing.assert_allclose(rings['az'],np.arange(721)*.5)
    np.testing.assert_allclose(rings['dbsm'][:,0],rings['dbsm'][:,-1],rtol=0,atol=1e-8)
    for t,w in zip(rings['theta'],rings['W_sr']):
        idx = np.flatnonzero(np.isclose(sph['theta'],t)).item()
        assert sph['resolved'][idx].all()
        np.testing.assert_allclose(sph['W_sr'][idx], w[::6], atol=1e-10)
    frame = enu_basis_wgs84(*ecef_to_geodetic(p)[:2])
    ground = xyz(latlon(*np.meshgrid(np.linspace(-28,RANGE+28,81),np.linspace(-200,200,13)),0.))
    whole = (case['trajectory_ecef_km']-p)@frame
    np.testing.assert_allclose(whole@axes.T,uvw,atol=2e-11)
    foot=case['geodetic_deg_km'][::25].copy()
    foot[:,2]=0.
    return dict(path=path, limits=limits, c=c, peak=peak, x=x, y=y, q=q*1e12, p=p, frame=frame,
                rings=rings, sphere=sph, axes=axes, llh=ecef_to_geodetic(p+np.array([np.zeros(3),c,peak])@b),
                loc=chart(ecef_to_geodetic(p)), full=chart(case['geodetic_deg_km']),
                whole=whole, ground=(ground-p)@frame, foot=(xyz(foot)-p)@frame,
                top=case['geodetic_deg_km'][:,2].argmax())


def sphere(t, f):
    t,f = np.broadcast_arrays(np.deg2rad(t),np.deg2rad(f))
    return np.stack((np.sin(t)*np.cos(f),np.sin(t)*np.sin(f),np.cos(t)),axis=-1)


def flat(ax, limx, limy):
    ax.set(xlim=limx,ylim=limy,aspect='equal')
    ax.set_axis_off()


def arrow(ax, p, q, color, width=1.6, head=13, z=7):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=head,color=color,
                 linewidth=width,shrinkA=0,shrinkB=0,zorder=z))


def label(ax, xy, s, color=INK, offset=(0,0), size=10, ha='center', bold=True, leader=False):
    ax.annotate(s, xy=xy, xytext=offset, textcoords='offset points',ha=ha,va='center',
                fontsize=size, weight='bold' if bold else 'normal',color=color,
                bbox=dict(fc='white',ec='none',alpha=.94,pad=1.3),zorder=16,
                arrowprops=dict(arrowstyle='-',lw=.8,color=color,shrinkB=3) if leader else None)


def path_frame(d):
    """Rigidly rotate every ECEF path and ground vertex. No vertical exaggeration."""
    from .fig_body import C, closeup
    a,e = np.deg2rad(AZ_EL)
    pr = np.array([[-np.sin(a),np.cos(a),0],
                   [-np.cos(a)*np.sin(e),-np.sin(a)*np.sin(e),np.cos(e)]]).T
    fig=plt.figure(figsize=(12.,5.95))
    ax=fig.add_axes([.008,.046,.984,.91])
    flat(ax,(-637,765),(-440,202))
    floor=d['ground']@pr
    rim=np.vstack([floor[0],floor[1:,-1],floor[-1,-2::-1],floor[-2:0:-1,0]])
    ax.fill(*rim.T,fc='#EDF4F7',ec='#91AEBF',lw=.85)
    for row in [*floor[::2],*floor[:,::8].transpose(1,0,2)]:
        ax.plot(*row.T,color='#B3C9D4',lw=.58,zorder=1)
    track=d['whole']@pr
    foot=d['foot']@pr
    ax.plot(*foot.T,color='#7396AA',lw=1.05,ls=(0,(4,3)),zorder=1)
    base=-230.*pr[2]
    ax.plot(*np.array([[0,0],base]).T,color='#818D9A',ls=(0,(4,3)),lw=1.1,zorder=2)
    ax.scatter(*base,marker='o',s=18,c='#6B8799',zorder=3)
    t=np.linspace(0.,2*np.pi,241)
    uv=94*np.stack([np.cos(t),np.sin(t)],axis=1)@d['axes'][:2]@pr
    ax.fill(*uv.T,color='#70B8BA',alpha=.21,zorder=2)
    ax.plot(*uv.T,color='#65A3A9',lw=1,ls='--',zorder=2)
    ax.plot(*track.T,color='white',lw=5.8,zorder=3)
    ax.plot(*track.T,color=INK,lw=2.75,zorder=4)
    for k in (15300,66500):
        arrow(ax,track[k-1000],track[k],INK,2,15)
    for j,pt in enumerate(AXIS_LENGTH*d['axes']@pr):
        arrow(ax,(0,0),pt,'white',4.4,20,z=6)
        arrow(ax,(0,0),pt,COL[j],2.65,18,z=7)
        label(ax,pt,('+u   横向磁场方向','+v   s × u','+s   入射能流切向')[j],COL[j],
              ((9,8),(-6,9),(6,9))[j],11.8,ha='right' if j==1 else 'left')
    ax.scatter(0,0,s=80,color=INK,edgecolors='white',lw=1.3,zorder=9)
    closeup(ax,[.769,.716,.188,.278],C@d['axes']@pr,compact=True)
    label(ax,(0,0),'P   上行 230 km',INK,(-98,0),11.2,leader=True)
    top=track[d['top']]
    ax.scatter(*top,s=33,color=GOLD,edgecolors='white',lw=.8,zorder=6)
    label(ax,top,'转折高度 251.51 km','#895109',(124,34),10.6,leader=True)
    k=np.argmin(np.linalg.norm(uv-[-51,28],axis=1))
    label(ax,uv[k],'u–v 横截面',TEAL,(-63,10),9.8,leader=True)
    ax.scatter(*track[[0,-1]].T,color=INK,edgecolors='white',marker='s',s=52,zorder=8)
    label(ax,track[0],'TX   25°',INK,(-37,58),11.4,leader=True)
    label(ax,track[-1],'首次回地',INK,(23,42),10.8,leader=True)
    origin=np.array([-467.,-8.])
    for p0,tag,off in zip(pr,'东北天',[(9,-4),(9,-1),(0,9)]):
        arrow(ax,origin,origin+91*p0,MUTED,1.3,10)
        label(ax,origin+91*p0,tag,MUTED,off,9.6)
    label(ax,origin,'P 点当地地理方向',MUTED,(-4,-41),9.3,bold=False)
    ax.text(506,-295,'WGS84 地表',ha='center',fontsize=10,color=MUTED)
    fig.text(.036,.933,'10 MHz O 波   /   上行路径上的局部坐标系',fontsize=13.6,weight='bold')
    fig.text(.036,.032,'三轴共用原点 P，等长箭头表示方向。橙色菱形定位局部体中心 C，插图显示实际的穿越位置。',color=MUTED,fontsize=10.3)
    export(fig,'10_uvs_3d',axes=[ax])


def locate(ax, d):
    from .fig_body import OCHRE, location
    full, (xp, yp, hp) = d['full'], d['loc']
    x,h = full[:,0],full[:,2]
    ax.fill_between(x,0,h,color='#EEF5F9')
    ax.plot(x,h,color=INK,lw=2.2)
    ax.plot([xp,xp],[76,hp],color=RED,lw=1,ls='--')
    loc=chart(d['llh'][1])
    location(ax,loc[[0,2]])
    ax.scatter([0,x[-1]],[0,0],s=33,color=INK,marker='s',zorder=5,clip_on=False)
    for k in [int(len(x)*.22),int(len(x)*.78)]:
        arrow(ax,(x[k-650],h[k-650]),(x[k],h[k]),INK,1.5,15)
    k = h.argmax()
    label(ax,(xp,hp),f'P   上行 {hp:.0f} km',RED,(-42,18),10.5,leader=True)
    label(ax,loc[[0,2]],'C   局部体中心',OCHRE,(74,-28),10.1,leader=True)
    label(ax,(x[k],h[k]),f'转折   {h[k]:.2f} km',INK,(55,20),10,leader=True)
    label(ax,(xp,0),f'地程 {xp:.2f} km',RED,(0,15),9.5)
    label(ax,(0,0),'TX   25°',INK,(2,18),10,ha='left')
    label(ax,(x[-1],0),'案例 2 回地',INK,(-2,28),10,ha='right')
    ax.set(xlim=(-12.,RANGE+14.),ylim=(0,339),xticks=np.arange(0,1201,200),
           yticks=[0,100,200,300],ylabel='大地高度 (km)',xlabel='沿收发方向的地程 (km)')
    ax.grid(False)
    panel(ax,'a','沿 10 MHz 上行路径取参考点 P',pad=8)


def physical(ax,d):
    # Orthographic projection of the actual cuboid; s is stretched for legibility.
    from .fig_body import RADII, body, crossing
    pr = lambda r: np.asarray(r)@np.diag([1,1,5])@PROJ.T
    limits = d['limits']
    flat(ax,(-13.3,16.75),(-10.3,10.3))
    for j in range(3):
        for k in (0,1):
            ring = np.array([np.insert(np.delete(limits,j,0)[[0,1],[m,n]],j,limits[j,k])
                             for m,n in [(0,0),(1,0),(1,1),(0,1)]])
            ax.fill(*pr(ring).T,fc=COL[j],ec='none',alpha=.075 if j!=2 or k==0 else .14)
        for m,n in itertools.product([0,1], repeat=2):
            pt = np.delete(limits,j,0)[[0,1],[m,n]]
            edge = np.array([np.insert(pt,j,w) for w in limits[j]])
            hidden = all((LOOK[i]>0) != bool(l) for i,l in zip(np.delete(np.arange(3),j),(m,n)))
            ax.plot(*pr(edge).T,color='#97ADBE' if hidden else '#567690',lw=.85,
                    ls=(0,(4,3)) if hidden else '-',zorder=2)
    center=pr(d['c'])
    t = np.linspace(0,2*np.pi,161)
    contour_axes=pr(EX*RADII)
    contour = np.linalg.cholesky(contour_axes.T@contour_axes)
    rim = np.column_stack([np.cos(t),np.sin(t)])@contour.T+center
    ax.fill(*rim.T,color=GOLD,alpha=.54,zorder=3)
    ax.plot(*rim.T,color='#B36C0B',lw=1,zorder=4)
    for section in body()[[8,16,24]]:
        ax.plot(*pr(section).T,color='#B36C0B',alpha=.68,lw=.6,zorder=4)
    for j, (offminus,offplus) in enumerate([((-43,9),(44,-4)),((-117,-4),(24,17))]):
        end = pr(limits[j,:,None]*EX[j])
        ax.plot(*np.stack([end[0],np.zeros(2)]).T,color=COL[j],ls='--',lw=1.25,zorder=5)
        arrow(ax,(0,0),end[1],COL[j],1.6,13)
        for k,off in enumerate((offminus,offplus)):
            ax.scatter(*end[k],color=COL[j],s=17,zorder=8)
            value=f'{limits[j,k]:+g}'.replace('-','−')
            label(ax,end[k],('−+'[k]+'uv'[j])+'  '+value,COL[j],off,9.6,leader=True)
    path,edges,_,_=crossing()
    ax.plot(*pr(path).T,lw=2.3,color=RED,zorder=7)
    arrow(ax,pr(path[-1]),pr(path[-1]+[0,0,.40]),RED,2.1,15)
    ax.plot(*pr(edges).T,'o',ms=3.9,mfc='white',mec=RED,mew=1,zorder=11)
    for k in (0,1):
        side='−+'[k]
        loc=pr(EX[2]*limits[2,k])
        ax.scatter(*loc,s=29,color=RED,edgecolors='white',lw=.7,zorder=10)
        label(ax,loc,side+'s  '+side+'0.90',RED,(-31,5 if not k else 1),9.7,leader=True)
        loc=pr(EX[2]*(2*k-1)*1.2)
        ax.scatter(*loc,s=28,color=INK,marker='s',edgecolors='white',lw=.7,zorder=10)
        label(ax,loc,('出窗' if k else '入窗')+'  '+side+'1.20',INK,(40,13 if k else -42),9.35,leader=True)
    ax.scatter(0,0,color=INK,s=35,edgecolors='white',zorder=12)
    label(ax,(0,0),'P',INK,(-16,17),11)
    ax.scatter(*center,color='#944B00',marker='D',edgecolors='white',s=38,zorder=12)
    label(ax,center,'C   体心','#874600',(7,-39),9.5,leader=True)


def cap(ax,d):
    from .fig_angle import P0
    flat(ax,(-1.36,1.36),(-.98,1.47))
    a=d['sphere']
    t,f=np.meshgrid(a['theta'][a['theta']<=1.],a['az'],indexing='ij')
    q=sphere(t*ZOOM,f)
    v=q@PROJ.T
    weights=10*np.log10(np.maximum(a['W_sr'][:len(t)]/P0,1.e-40))
    assert np.all(a['resolved'][:len(t)])
    faces=np.stack([v[:-1,:-1],v[1:,:-1],v[1:,1:],v[:-1,1:]],axis=2)
    order=np.argsort((q[:-1,:-1]@LOOK).ravel())
    cmap=mpl.colormaps['viridis']
    colors=cmap(np.clip((weights[:-1,:-1]+30)/30,0,1)).reshape(-1,4)
    ax.add_collection(PolyCollection(faces.reshape(-1,4,2)[order],facecolors=colors[order],
                       edgecolors='face',linewidths=.2,rasterized=True,zorder=3))
    f=np.arange(361)
    for t0 in [20,40,60,80]:
        q=sphere(t0,f)
        q[(q@LOOK)<0]=np.nan
        ax.plot(*(q@PROJ.T).T,color='white',lw=1.9 if t0==40 else .5,alpha=1 if t0==40 else .5,zorder=4)
    for f0 in range(0,360,45):
        q=sphere(np.linspace(0,80,121),f0)
        q[(q@LOOK)<0]=np.nan
        ax.plot(*(q@PROJ.T).T,color='white',lw=.6,alpha=.55,zorder=4)
    for j,k in enumerate('uvs'):
        color=COL[j]
        xy=PROJ[:,j]
        arrow(ax,(0,0),xy*1.20,color,1.85,14)
        label(ax,xy*1.32,'+'+k,color,size=10.5)
    ax.scatter(0,0,s=27,color=INK,edgecolors='white',lw=.7,zorder=11)
    label(ax,(0,0),'P',INK,(-12,0),10)
    a=sphere(.5*ZOOM,270)@PROJ.T
    arrow(ax,(0,0),a,'#F9BD41',2.1,13,z=8)
    ax.scatter(*a,s=44,c='#F9BD41',edgecolors='white',lw=1.,zorder=9)
    label(ax,a,'φ = 270°',INK,(-85,9),9.5,leader=True)
    q=sphere(.5*ZOOM,342)@PROJ.T
    label(ax,q,'θ = 0.50°',INK,(56,57),9.5,leader=True)
    cbax=inset_axes(ax,width='65%',height='3.5%',loc='lower center',borderpad=.96)
    cb=ax.figure.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-30,0),cmap=cmap),
                  cax=cbax,orientation='horizontal',ticks=[-30,-20,-10,0])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.8,length=2,pad=3)
    cb.ax.set_title('相对前向峰值 (dB)',fontsize=9,pad=4)


def overview(d):
    fig=plt.figure(figsize=(11.4,6.98))
    top=fig.add_axes([.082,.695,.868,.228])
    left=fig.add_axes([.017,.075,.542,.45])
    right=fig.add_axes([.565,.075,.425,.45])
    locate(top,d)
    physical(left,d)
    cap(right,d)
    fig.text(.047,.55,'b   从 P 看六个观测面与入、出窗位置',weight='bold',fontsize=11.4)
    fig.text(.583,.55,'c   同一组轴上的前向散射方向',weight='bold',fontsize=11.4)
    fig.text(.047,.028,'面坐标单位为 km。沿 s 的绘图长度放大 5 倍。',fontsize=9.6,color=MUTED)
    fig.text(.583,.028,'离轴角 0–1° 放大 80 倍，粗白圈绕 +s 轴一周。',fontsize=9.6,color=MUTED)
    export(fig,'11_uvs_path',axes=[top])


def readings(d):
    from .fig_body import C, projection
    fig=plt.figure(figsize=(11.4,4.13))
    ax=fig.add_axes([.074,.18,.353,.66])
    r=fig.add_axes([.58,.18,.375,.66])
    im=ax.pcolormesh(d['x'],d['y'],d['q'],cmap='magma',vmin=0,vmax=110,shading='nearest',rasterized=True)
    ax.contour(d['x'],d['y'],d['q'],levels=[d['q'].max()/2],colors=['white'],linewidths=1)
    ax.set(xlim=(-3,7),ylim=(-2.45,2.45),xticks=[-2,0,2,4,6],yticks=range(-2,3),xlabel='u (km)',ylabel='v (km)')
    projection(ax)
    x,y,_=d['peak']
    ax.plot(x,y,marker='+',color=INK,ms=10,mew=1.6)
    for q,text,offset in [((x,y),'通量峰 Q   0.20 km',(-27,55)),(C[:2],'C 的投影   2.00 km',(31,-72))]:
        ax.annotate(text,xy=q,xytext=offset,textcoords='offset points',ha='center',color='white',fontsize=9.6,
                    arrowprops=dict(arrowstyle='-',color='white',lw=1,shrinkB=6))
    bar=fig.add_axes([.437,.18,.012,.66])
    cb=fig.colorbar(im,cax=bar,ticks=range(0,101,20))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2,pad=3)
    cb.ax.set_title('pW/m²',fontsize=9,pad=7)
    panel(ax,'a','在 +s 面的哪一处最强',pad=13)
    panel(r,'b','沿同一离轴角绕 +s 一周，强度怎样变化',pad=13)
    for angle,color,db in zip(d['rings']['theta'],[BLUE,TEAL,RED],d['rings']['dbsm']):
        r.plot(d['rings']['az'],db,color=color,lw=2.25 if angle==.5 else 1.5,label=f'θ = {angle:.2f}°')
    r.set(xlim=(0,360),ylim=(76,102.2),xticks=np.arange(0,361,90),
          xticklabels=['0°\n+u','90°\n+v','180°\n−u','270°\n−v','360°\n+u'],
          yticks=[80,85,90,95,100],ylabel='等效双站散射截面 (dBsm)')
    r.grid(False)
    r.legend(ncol=3,loc='upper center',fontsize=9,columnspacing=1.1,handletextpad=.48,handlelength=1.5,
             bbox_to_anchor=(.5,1.033))
    for i,db in enumerate(d['rings']['dbsm'][2,::180]):
        r.scatter(i*90,db,c=RED,s=25,edgecolors='white',lw=.8,zorder=4,clip_on=False)
        label(r,(i*90,db),f'{db:.2f}',RED,((1-i//4*2)*16 if i%4==0 else 0,-13 if i%2 else -10),9.1)
    fig.text(.768,.038,'绕轴方位角 φ',ha='center',fontsize=10)
    export(fig,'12_uvs_readings',axes=[ax,r],row_groups=[['a','b']])


if __name__ == '__main__':
    data=sample()
    path_frame(data)
    overview(data)
    readings(data)
