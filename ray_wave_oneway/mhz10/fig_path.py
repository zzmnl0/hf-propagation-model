"""Full-link geometry, absorption, and the two scales of the displacement."""
import sys
import numpy as np
from matplotlib import patches
from scipy.spatial import ConvexHull
from .art import (plt, mpl, Line2D, BLUE, RED, TEAL, INK, MUTED, GOLD, VIOLET, GRID,
                  OUTPUT, panel, axes_style, export, pair_legend, read_json)
from .scene import (RANGE, META, fetch, tracks, chart, along, environmental_points, ecef_to_geodetic,
                    bubble_surface, env_slice)
from .diagnostics import csv_write


def overview():
    from .fig_body import C, ecef, closeup
    p = tracks()
    fig = plt.figure(figsize=(10.45, 5.05))
    a = fig.add_axes([.032, .135, .872, .753])
    def proj(q):
        x, y, h = np.moveaxis(q, -1, 0)
        return x+.88*y, h-.53*y
    x, h = np.linspace(0, RANGE, 402), np.linspace(0, 345, 346)
    ne = env_slice(x, h)
    assert 11.15 < ne.max() < 11.25
    a.fill(*proj(np.array([[0.,-80,0],[RANGE,-80,0],[RANGE,80,0],[0,80,0]])), color='#EFF4F7')
    for y in (-80., 0., 40., 80.):
        a.plot(*proj(np.array([[0,y,0],[RANGE,y,0]])), lw=.75, color=MUTED if y==0 else '#ACBECB')
    for z in np.arange(0, 1201, 200):
        a.plot(*proj(np.array([[z,-80,0],[z,80,0]])), lw=.7, color='#B2C6D2')
        a.text(z+70, -50, f"{z}", fontsize=9, color=MUTED, va='top', ha='center')
    for z in [0,100,200,300]:
        a.text(-15,z,f"{z}",ha='right',va='center',color=MUTED,fontsize=9)
        if z:
            a.plot([0,RANGE],[z,z],lw=.5,ls='--',color='#C3D0D8')
    a.plot([0,0],[0,345],color=MUTED,lw=.9)
    a.text(-84,173,'高度 (km)',ha='center',va='center',rotation=90,color=INK)
    a.text(RANGE*.5+70,-92,'沿 TX–RX 方向的地表距离 (km)',ha='center',va='center')
    im = a.pcolormesh(x,h,np.ma.masked_less(ne,.001),cmap='rainbow', alpha=.50, vmax=11.2,
                     vmin=0.,shading='nearest',rasterized=True,zorder=1)
    a.text(1080,315,'F2 层',va='center',color='#77203B',weight='bold')
    a.text(68,112,'E 层',va='center',color='#212965',weight='bold')
    shell = bubble_surface()
    sx, sy = proj(shell)
    q = np.c_[sx.ravel(), sy.ravel()]
    hull = q[ConvexHull(q).vertices]
    a.fill(*hull.T, facecolor=TEAL, alpha=.14, zorder=2)
    a.plot(*np.vstack((hull, hull[0])).T, lw=1., color=TEAL, zorder=3)
    for v in (shell[4::5], shell.transpose(1,0,2)[::6]):
        for r in v:
            a.plot(*proj(r), color=TEAL, alpha=.47, lw=.53, zorder=2)
    for k, color, style, lw in (('A',BLUE,'-',3.85),('C',RED,(0,(5,3.3)),2.1)):
        pts = p[k]
        a.plot(*proj(pts),color=color,lw=lw,ls=style,zorder=4)
        csv_write(f'path_case{1 if k=="A" else 2}.csv',['along_km','cross_km','height_km','lat_deg','lon_deg'],
                  sampled_path(k, pts))
    a.scatter([0,RANGE],[0,0],c=INK,marker='s',s=35,edgecolors='white',zorder=5)
    a.text(-3,-10,'TX',color=INK,weight='bold',ha='right',va='top')
    a.text(RANGE+12,6,'RX',weight='bold',ha='left',va='bottom')
    a.add_patch(patches.Arc((0,0),141,141,theta1=0,theta2=25,color=INK,lw=1.2))
    a.text(83,15,'25°',weight='bold',ha='left',va='center')
    closeup(a,[.088,.597,.255,.402],proj(chart(ecef_to_geodetic(ecef(C)))),compact=True)
    i = np.unravel_index(sx.argmax(), sx.shape)
    for xy, label, pos, color in [
        (proj(p['window']),'P   上行 230 km',(557,147),INK),
        ((sx[i],sy[i]),'场向泡  ·  耗减 2.5% 等值面',(920,277),TEAL),
        (proj(p['C'][np.argmax(p['C'][:,2])]),'转折高度  250.80 / 251.51 km',(970,227),INK)]:
        a.annotate(label, xy=xy, xytext=pos, color=color, va='center',ha='center',fontsize=9.6,
                   bbox=dict(boxstyle='round,pad=.28',fc='white',ec='none',alpha=.92),
                   arrowprops=dict(arrowstyle='-',color=color,lw=.95,shrinkB=5),zorder=6)
    a.text(944,58,'TX–RX   1217.89 km',weight='bold',color=INK,ha='center')
    a.set(xlim=(-120,1320),ylim=(-116,354))
    a.set_axis_off()
    cbax = fig.add_axes([.928,.328,.013,.54])
    cb = fig.colorbar(im,cax=cbax,ticks=[0,2,4,6,8,10,11.2])
    cb.outline.set_visible(False)
    fig.text(.925,.257,'电子密度',ha='center',fontsize=9.2)
    fig.text(.925,.210,r'($10^{11}$ m$^{-3}$)',ha='center',fontsize=9.2)
    fig.text(.052,.945,'10 MHz   /   O 模单跳',weight='bold',color=INK,fontsize=12,va='center')
    fig.legend(handles=pair_legend([Line2D([],[],ls='',marker='D',c=GOLD,mec=INK,label='C  局部体中心')]),
               loc='center right',bbox_to_anchor=(.925,.946),ncol=3,columnspacing=1.35,handlelength=2.7)
    fig.text(.053,.042,'地表展平，斜向为横向距离。插图中橙色椭球表示局部电子密度增强区，空心点标出案例 2 穿越其 1/e 面的位置。',fontsize=9.2,color=MUTED)
    export(fig,'01_link',axes=[a])


def sampled_path(key, coords):
    raw = fetch(OUTPUT/('rays/case1.npz' if key=='A' else 'paths/fine/case2.npz'))
    idx = np.unique(np.r_[np.arange(0,len(coords),16), np.argmax(coords[:,2]), len(coords)-1,
                         np.where(raw.get('segment',np.zeros(len(coords)))==1)[0]])
    return np.c_[coords[idx],raw['geodetic_deg_km'][idx,:2]]


def environment(absorption_data=None):
    e = environmental_points()
    q = absorption_data if absorption_data is not None else read_json(OUTPUT/'diagnostics.json')['absorption']
    f, axes = plt.subplots(2,2,figsize=(10.4,6.75))
    f.subplots_adjust(left=.095,right=.97,bottom=.1,top=.91,wspace=.255,hspace=.50)
    a,b,c,d=axes.flat
    top = e['h'].argmax()
    x = e['x']
    for ax in (a,b,c,d):
        axes_style(ax)
    panel(a,'a','射线上采样的电子密度')
    a.plot(x,e['ne']*1.e-11,color=BLUE,lw=2)
    a.set(ylabel=r'$N_e$ ($10^{11}$ m$^{-3}$)', ylim=(0,3.55))
    panel(b,'b','IGRF-14 磁场强度')
    b.plot(x,np.linalg.norm(e['B'],axis=1),lw=2,color=TEAL)
    b.set(ylabel=r'$|\mathbf{B}|$ (μT)',ylim=(27.75,34.))
    for ax in (a,b,c):
        ax.set(xlim=(0,1220), xticks=np.arange(0,1201,200),xlabel='沿程地表距离 (km)')
        if ax != c:
            ax.axvline(x[top],ls='--',lw=.9,c=MUTED,zorder=0)
    a.text(160,3.05,'上行',ha='center',c=MUTED)
    a.text(1030,3.05,'下行',ha='center',c=MUTED)
    b.text(635,33.32,'转折点',color=MUTED,fontsize=9.5)
    panel(c,'c','电子碰撞频率的两项来源')
    for key,label,color in [('en','电子–中性粒子',BLUE),('ei','电子–离子',RED)]:
        c.semilogy(x,np.where(e['h']>=68,e[key],np.nan),lw=1.85,c=color,label=label)
    c.set(ylim=(1,5.e8),yticks=[1,1.e2,1.e4,1.e6,1.e8],ylabel='碰撞频率 (s⁻¹)')
    c.grid(False)
    c.legend(loc='upper center',handlelength=1.6,ncol=1,fontsize=9.)
    panel(d,'d','上行与下行的碰撞吸收')
    lo,hi=np.asarray(q['up_dB']),np.asarray(q['down_dB'])
    z=np.arange(4)
    d.grid(False)
    d.barh(z,lo,.51,color=BLUE,label='上行')
    d.barh(z,hi,.51,left=lo,color='#77AEC9',label='下行')
    d.set(xlim=(0,8.2),ylim=(-.6,3.65),yticks=z, yticklabels=['0–90','90–150','150–200','> 200'],
          xlabel='吸收损耗 (dB)',ylabel='高度区间 (km)')
    for j,v in enumerate(lo+hi):
        d.text(v+.13,j,f'{v:.3f}',ha='left',va='center',fontsize=9.3)
    d.legend(loc='upper right',ncol=2,columnspacing=1.,handlelength=1.1)
    d.text(7.85,2.4,f'合计  {sum(lo+hi):.3f} dB',ha='right',weight='bold')
    export(f,'02_environment')


def displacements():
    from .fig_body import OCHRE, crossing
    p = tracks()
    q = read_json(OUTPUT/'paths/fine/actual.json')
    x = np.linspace(0,min(p[k][-1,0] for k in 'ABC'),5001)
    dx = 1.e3*(along(p['C'],x)-along(p['A'],x))
    case = fetch(OUTPUT/'paths/fine/case2.npz')
    io = case['segment']==1
    s = fetch(OUTPUT/'wave/fine/fields.npz')['s']
    w = fetch(OUTPUT/'wave/fine/fields.npz')
    off = 1.e3*(w['on_line'] - w['off_line'])
    assert abs(dx[-1,1]+2282.93) < 1. and s.size == sum(io)
    csv_write('path_difference.csv',['along_km','rightward_difference_m','height_difference_m'],np.c_[x,dx])
    csv_write('window_offset.csv',['s_m','du_mm','dv_mm'],np.c_[s,off[:,:2]])
    f,axes=plt.subplots(2,2,figsize=(10.4,6.8))
    f.subplots_adjust(left=.098,right=.971,bottom=.105,top=.913,wspace=.29,hspace=.52)
    a,b,c,d=axes.flat
    for ax in axes.flat:
        axes_style(ax)
    _,edges,ground,length_m=crossing()
    for ax,i,title,unit in [(a,1,'同地程高度差','km'),(b,0,'同地程横向差','m')]:
        panel(ax,'a' if i else 'b',title+'   ·   案例 2 减案例 1')
        ax.set(xlim=(0,1220), xticks=np.arange(0,1201,200),xlabel='沿程地表距离 (km)',
               ylabel=('高度差' if i else '向右为正')+f' ({unit})')
        ax.axhline(0,lw=.75,color='#778898',zorder=1)
        ax.axvline(ground.mean(),lw=1,c=GOLD,ls='--')
        ax.plot(x,dx[:,i]*(.001 if i else 1.),lw=2.1,c=RED)
    a.set(ylim=(-2.6,2.25))
    a.text(475,1.63,'穿过局部体',ha='right',color=OCHRE,fontsize=9.2)
    a.text(785,1.53,f'+{dx[:,1].max()*.001:.3f} km',color=RED)
    b.set(ylim=(-505,100))
    b.text(476,-146,'穿过局部体',ha='right',color=OCHRE,fontsize=9.2)
    b.text(1130,-464,f'{dx[-1,0]:.1f} m',ha='right',color=RED)
    panel(c,'c','局部体引起的窗内能流线偏移')
    c.axvspan(*edges[:,2],color=GOLD,alpha=.2)
    c.annotate(f'1/e 面内  {length_m:.2f} m',xy=(.13,.6),xytext=(.65,1.85),
               ha='center',color=OCHRE,fontsize=9.2,arrowprops=dict(arrowstyle='-',color=OCHRE))
    for y,color,lab in zip(off.T[:2],(BLUE,TEAL),('沿 u 轴','沿 v 轴')):
        c.plot(s*.001,y,c=color,lw=2,label=lab)
        c.text(1.14,y[-1]-1.6,f'{y[-1]:.2f}',color=color,va='top',ha='right',fontsize=9.3)
    c.set(xlim=(-1.2,1.2),ylim=(-35,5),xticks=[-1.2,-.6,0,.6,1.2],xlabel='沿能流方向的窗内坐标 s (km)',ylabel='案例 2 减带泡对照 (mm)')
    c.legend(loc='lower left',handlelength=1.6)
    panel(d,'d','局部体引起的落点移动')
    ref=q['local_shift']
    d.axvline(0,c='#8D9AA7',lw=.75,zorder=0)
    d.axhline(0,c='#8D9AA7',lw=.75,zorder=0)
    point=(ref['east_m'],ref['north_m'])
    d.annotate('',xy=point,xytext=(0,0),arrowprops=dict(arrowstyle='-|>',lw=2,color=RED,shrinkA=3,shrinkB=3))
    d.scatter([0,point[0]],[0,point[1]],s=39,c=[TEAL,RED],zorder=3)
    d.text(-1.5,2,'带泡对照 B',ha='right',color=TEAL)
    d.text(point[0]+1.3,point[1]+1,'案例 2',color=RED)
    d.text(10,-16,f"{ref['separation_m']:.2f} m",color=RED,weight='bold')
    d.text(-21,-24,'出窗方向变化',fontsize=9.2,color=MUTED)
    d.text(-21,-34,f"{q['energy_angle_deg']:.6f}°",weight='bold')
    d.set(xlim=(-25,35),ylim=(-43,10),xlabel='相对 B 落点的东向位移 (m)',ylabel='北向位移 (m)')
    export(f,'03_differences')


if __name__ == '__main__':
    for item in (sys.argv[1:] or ['overview','environment','displacements']):
        {'overview':overview, 'environment':environment, 'displacements':displacements}[item]()
