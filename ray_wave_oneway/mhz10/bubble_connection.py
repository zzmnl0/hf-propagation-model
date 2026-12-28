"""Connect the 10 MHz bubble's exit spectrum to a common fixed ground station."""
from __future__ import annotations

import argparse

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.spatial import ConvexHull

from utils import enu_basis_wgs84
from .art import (BLUE, GOLD, INK, MUTED, OUTPUT, RED, TEAL, VIOLET,
                  export, panel, plt, read_json)
from .scene import PLANET, RANGE, RX, bubble_surface, ecef_to_geodetic, env_slice, fetch, latlon, xyz
from .uvs_atlas import curtain
from .uvs_example import flat

ROOT = OUTPUT/'bubble'
NAME = 'bubble_connection'
PEAK, CONNECTED, TOTAL = 'difference_peak', 'difference_connected', 'total_peak'
TOTAL_RX = 'total_connected'


def load_case(preview):
    path, exits = ROOT/'path', ROOT/'exit'
    clear_file = path/'hybrid_A.npz'
    clear = fetch(OUTPUT/'rays/case1.npz' if preview and not clear_file.is_file() else clear_file)
    bubble = fetch(path/'hybrid.npz')
    d = fetch(ROOT/'beams/main.npz')
    info = read_json(exits/'metrics.json')
    angles = fetch(exits/'angular.npz')
    tracks = {tag: fetch(exits/f'{tag}.npz') for tag in (PEAK, CONNECTED, TOTAL, TOTAL_RX)}
    np.testing.assert_allclose(d['origin_km'][-1],info['port_position_km'],rtol=0,atol=1.e-8)
    assert d['s_km'][-1] == 1050.
    assert d['s_km'][0] == 300.
    assert all(info['components'][k]['separation_m'] < .005 for k in (CONNECTED,TOTAL_RX))
    out_plane = d['origin_km'][-1]
    normal = d['basis'][-1,2]
    for tag,ray in tracks.items():
        q = ray['trajectory_ecef_km']
        assert abs((q[0]-out_plane)@normal)<1.e-8
        np.testing.assert_allclose(q[-1],info['components'][tag]['end_ecef_km'],rtol=0,atol=1.e-8)
    if not preview:
        for suffix,track in (('_A',clear),('',bubble)):
            np.testing.assert_array_equal(np.unique(track['segment']),[0,1,2])
            q = track['trajectory_ecef_km']
            assert abs((q[track['segment']==1][-1]-out_plane)@normal)<1.e-8
            end = read_json(path/f'summary{suffix}.json')['end']['end_ecef_km']
            np.testing.assert_allclose(q[-1],end,rtol=0,atol=1.e-8)
    faces = read_json(ROOT/'faces/pe.json')
    assert not faces['local_body'] and faces['bubble_only']
    return clear, bubble, d, info, angles, tracks, np.asarray(faces['width_km'])


def local_xy(geo):
    """North and east offsets from RX from inverse WGS84 geodesics, in kilometres."""
    geo = np.asarray(geo)
    lon0,lat0 = (np.full(geo.shape[:-1],j) for j in RX[[1,0]])
    az,_,d = PLANET.inv(lon0,lat0,geo[...,1],geo[...,0])
    az = np.deg2rad(az)
    return np.stack((np.cos(az),np.sin(az)),axis=-1)*(.001*np.asarray(d)[...,None])


def text_aside(ax, xy, text, offset, color, box='white', fontsize=9.6):
    ax.annotate(text,xy=xy,xytext=offset,textcoords='offset points',
                va='center',ha='right' if offset[0]<0 else 'left',
                color=color,fontsize=fontsize,weight='bold',zorder=20,
                arrowprops=dict(arrowstyle='-',lw=.85,color=color,shrinkA=2,shrinkB=4),
                bbox=dict(boxstyle='square,pad=.20',fc=box,ec='none',alpha=.91))


def full_link(ax, clear, bubble, d, widths):
    origin=d['origin_km']
    m=len(origin)//2
    enu=enu_basis_wgs84(*ecef_to_geodetic(origin[m])[:2])
    a,e=np.deg2rad([-20.,19.])
    rotation=enu@np.array([[-np.sin(a),np.cos(a),0.],
                           [-np.cos(a)*np.sin(e),-np.sin(a)*np.sin(e),np.cos(e)]]).T
    project=lambda q: (q-origin[m])@rotation
    flat(ax,(-765.,690.),(-400.,205.))

    x=np.linspace(-15.,RANGE+55.,137)
    ground=project(xyz(latlon(*np.meshgrid(x,np.linspace(-140.,140.,11)),0.)))
    rim=np.vstack((ground[0],ground[1:,-1],ground[-1,-2::-1],ground[-2:0:-1,0]))
    ax.fill(*rim.T,fc='#EDF4F7',ec='#96B1C3',lw=.65,zorder=0)
    for row in [*ground[::2],*ground[:,::12].transpose(1,0,2)]:
        ax.plot(*row.T,c='#AAC2D0',lw=.55,zorder=1)
    ax.plot(*project(xyz(latlon(x,0.,0.))).T,c='#64869C',lw=.9,ls='--',zorder=1)

    x,h=np.linspace(0.,RANGE+12.,401),np.linspace(58.,343.,287)
    ll=latlon(*np.meshgrid(x,0.,h,indexing='ij'))
    density=curtain(ax,project(xyz(ll[:,0])).transpose(1,0,2),env_slice(x,h))
    height=xyz(latlon(0.,0.,np.array([0.,343.])))
    ax.plot(*project(height).T,c=MUTED,lw=.76,zorder=3)
    for ht in (100.,200.,300.):
        base=project(xyz(latlon(0.,0.,ht)))
        ax.plot(*project(xyz(latlon(x,0.,ht))).T,c='white',lw=.65,ls=(0,(4,4)),alpha=.8,zorder=3)
        ax.text(*(base+[-58.,1.]),f'{ht:g}',ha='right',va='center',color=MUTED,fontsize=9.4)
    upper=project(height[-1])
    ax.text(*(upper+[-35.,16.]),'高度 (km)',ha='right',va='center',color=MUTED,fontsize=9.3)

    sphere=project(xyz(latlon(*np.moveaxis(bubble_surface(),-1,0))))
    rim=sphere.reshape(-1,2)
    rim=rim[ConvexHull(rim).vertices]
    ax.fill(*rim.T,fc=TEAL,ec='none',alpha=.15,zorder=4)
    ax.plot(*np.vstack([rim,rim[0]]).T,c=TEAL,lw=1.3,zorder=4)
    for row in [*sphere[4::6],*sphere.transpose(1,0,2)[::8]]:
        ax.plot(*row.T,c=TEAL,lw=.6,alpha=.76,zorder=4)
    text_aside(ax,rim[rim[:,1].argmax()],'场向泡  ·  耗减 2.5%',(-15,25),TEAL)

    for ray,col,style,w in [(clear,BLUE,'-',3.15),(bubble,RED,(0,(4.8,2.6)),2.15)]:
        q=project(ray['trajectory_ecef_km'][::5])
        ax.plot(*q.T,c=col,lw=w,ls=style,zorder=6)
    corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])*widths
    rend=project(origin[-1]+corners@d['basis'][-1,:2])
    ax.fill(*rend[:-1].T,fc=VIOLET,ec='none',alpha=.19,zorder=8)
    ax.plot(*rend.T,c=VIOLET,lw=1.25,zorder=8)
    p=project(origin[-1])
    ax.scatter(*p,c=VIOLET,s=32,marker='D',edgecolors='white',linewidth=.85,zorder=9)
    text_aside(ax,p,'实际出射截面   Sₐ = 1050 km',(14,61),VIOLET)
    tx,rx=project(np.vstack([clear['trajectory_ecef_km'][0],xyz(RX)]))
    ax.scatter(*tx,c=INK,s=37,marker='s',edgecolors='white',linewidth=.75,zorder=9)
    ax.scatter(*rx,c=INK,s=105,marker='*',edgecolors='white',linewidth=.8,zorder=10)
    text_aside(ax,tx,'TX  25°',(-31,-19),INK)
    text_aside(ax,rx,'固定 RX',(52,-41),INK)
    ax.text(*(project(xyz(latlon(1050.,145.,0.)))+[47.,-16.]),'WGS84 地面',ha='center',
            color=MUTED,fontsize=9.5)
    return density


def dbm(relative):
    return 10.*np.log10(np.maximum(relative,1.e-12))


def angle_plot(fig,ax,angles,info):
    grid=angles['angle_deg']
    d=angles['D']
    peaks=info['peaks']['D']
    assert len(peaks)>=2
    zd=dbm(d/peaks[0]['W_sr'])
    field=ax.pcolormesh(grid,grid,zd,vmin=-25.,vmax=0.,cmap='YlGnBu_r',shading='nearest',rasterized=True)
    ax.contour(grid,grid,zd,levels=[-3.],colors='white',linewidths=.95)
    order=['D₁  差分峰',f"D₂  {dbm(peaks[1]['W_sr']/peaks[0]['W_sr']):+.2f} dB"]
    for i,(p,marker,shift) in enumerate(zip(peaks[:2],('o','P'),((17,57),(18,-35)))):
        ang=p['angle_deg']
        ax.scatter(*ang,marker=marker,c=VIOLET,s=54,ec='white',lw=1.15,zorder=9)
        text_aside(ax,ang,order[i],shift,INK,fontsize=9.7)
    comp=info['components']
    choices=[(CONNECTED,TEAL,'s',(-26,-42),'D_RX'),
             (TOTAL_RX,BLUE,'o',(8,-68),'B_RX'),
             (TOTAL,GOLD,'D',(7,47),'B₁  总场峰')]
    for name,col,marker,shift,label in choices:
        ang=comp[name]['port_angle_deg']
        if name in (CONNECTED,TOTAL_RX):
            label+=f"  {comp[name]['peak_ratio_dB']:+.2f} dB"
        ax.scatter(*ang,marker=marker,c=col,s=59,ec='white',lw=1.1,zorder=10)
        text_aside(ax,ang,label,shift,INK,fontsize=9.7)
    ang=np.array([p['angle_deg'] for p in peaks]+[comp[k]['port_angle_deg'] for k in (CONNECTED,TOTAL,TOTAL_RX)])
    ax.set(xlim=(min(-.55,ang[:,0].min()-.35),max(1.19,ang[:,0].max()+.38)),
           ylim=(min(-.55,ang[:,1].min()-.32),max(.57,ang[:,1].max()+.39)),
           xlabel='出射能流在 u 向的偏角 (°)',ylabel='出射能流在 v 向的偏角 (°)')
    ax.tick_params(direction='out')
    cbax=fig.add_axes([.452,.149,.010,.292])
    cb=fig.colorbar(field,cax=cbax,ticks=[-25,-20,-15,-10,-5,0])
    cb.outline.set_visible(False)
    cbax.set_title('相对 D₁\n(dB)',fontsize=8.9,pad=5)


def ground_plot(ax,clear,bubble,tracks,info):
    styles=[('A',clear,INK,'-', 'o'),
            ('B',bubble,RED,'-', 'o'),
            (PEAK,tracks[PEAK],VIOLET,'-', 'o'),
            (TOTAL_RX,tracks[TOTAL_RX],BLUE,'-', 'o'),
            (CONNECTED,tracks[CONNECTED],TEAL,(0,(4,2)), 's'),
            (TOTAL,tracks[TOTAL],GOLD,(0,(4,2)), 'D')]
    points={}
    ax.tick_params(direction='out')
    for tag,ray,c,ls,mark in styles:
        near=ray['geodetic_deg_km']
        last_high=np.flatnonzero(near[:,2]>=10.)[-1]
        q=local_xy(near[last_high+1:])
        points[tag]=q[-1]
        ax.plot(*q.T,c=c,ls=ls,lw=1.8,zorder=4 if tag=='A' else 5)
        if tag=='B':
            ax.scatter(*q[-1],facecolors='none',edgecolors=c,marker=mark,s=137,lw=1.35,zorder=8)
        else:
            ax.scatter(*q[-1],c=c,marker=mark,s=47 if tag==TOTAL else 58,lw=.9,ec='white',zorder=7)
    ax.scatter(0,0,c=INK,s=120,marker='*',edgecolors='white',linewidth=.75,zorder=10)
    da=1.e3*np.linalg.norm(points['A'])
    peak=info['components'][PEAK]['separation_m']*.001
    dist_b=np.linalg.norm(points['B'])
    text_aside(ax,points[PEAK],f'D₁  距 RX {peak:.3f} km',(-4,-31),VIOLET)
    text_aside(ax,points[CONNECTED],'固定 RX  ·  B_RX 与 D_RX',(13,32),INK)
    text_aside(ax,points['A'],'A 落点',(-19,17),INK)
    text_aside(ax,points['B'],f'B 落点距 RX {dist_b:.3f} km',(11,-26),RED,fontsize=9.4)
    ax.set(xlim=(-7.4,max(5.8,points[PEAK][0]+1.25)),
           ylim=(min(-.7,*[q[1]-.19 for q in points.values()]),.2),
           xlabel='相对固定 RX 的北向距离 (km)',ylabel='东向距离 (km)')
    ax.xaxis.set_major_locator(MaxNLocator(7))

    inset=ax.inset_axes([.56,.19,.37,.34])
    lat_b,lon_b,_=bubble['geodetic_deg_km'][-1]
    lat_p,lon_p,_=tracks[TOTAL]['geodetic_deg_km'][-1]
    bearing,_,ground_distance_m=PLANET.inv(lon_b,lat_b,lon_p,lat_p)
    bearing=np.deg2rad(bearing)
    p=ground_distance_m*np.array([np.cos(bearing),np.sin(bearing)])
    lat_h,lon_h,_=fetch(OUTPUT/'rays/bubble_only.npz')['geodetic_deg_km'][-1]
    az_h,_,length=PLANET.inv(lon_b,lat_b,lon_h,lat_h)
    t=np.deg2rad(az_h)
    ref=length*np.array([np.cos(t),np.sin(t)])
    inset.plot([0,ref[0]],[0,ref[1]],c=MUTED,lw=.9,ls=':',zorder=2)
    inset.scatter(*ref,c=MUTED,marker='s',s=32,zorder=4)
    inset.annotate('AH',ref,(5,0),textcoords='offset points',va='center',color=MUTED,fontsize=8.2)
    inset.plot([0,p[0]],[0,p[1]],c='#8499A8',lw=.95,zorder=2)
    inset.scatter(0,0,facecolors='white',edgecolors=RED,s=54,marker='o',lw=1.35,zorder=4)
    inset.scatter(*p,c=GOLD,ec='white',s=46,marker='D',lw=.75,zorder=4)
    side=1 if p[0]<0 else -1
    inset.annotate('B',(0,0),(side*5,2),textcoords='offset points',color=RED,
                   ha='left' if side>0 else 'right',va='bottom',weight='bold',fontsize=8.6)
    inset.annotate('B₁',p,(-side*4,7),textcoords='offset points',color='#A2640B',weight='bold',
                   fontsize=8.6,ha='center',va='bottom')
    xl=min(-7.,p[0]-8),max(8.,p[0]+8)
    yl=min(-6.,p[1]-6),max(7.,p[1]+7)
    xticks=np.sort([p[0],0.]) if abs(p[0])>.08*(xl[1]-xl[0]) else [0.]
    yticks=np.sort([p[1],0.]) if abs(p[1])>.08*(yl[1]-yl[0]) else [0.]
    inset.set(xlim=xl,ylim=yl,yticks=yticks,xticks=xticks,xlabel='北 (m)',ylabel='东 (m)')
    for axis in (inset.xaxis,inset.yaxis):
        axis.set_major_formatter(lambda x,_: f'{x:.1f}'.replace('-','−'))
        axis.label.set_size(7.9)
    inset.tick_params(labelsize=7.9,pad=1,length=2)
    for side in inset.spines:
        inset.spines[side].set_visible(True)
        inset.spines[side].set_color('#AEBFCE')
    return da, float(ground_distance_m), float(length)


def draw(preview=False):
    clear,bubble,d,info,angles,tracks,widths=load_case(preview)
    fig=plt.figure(figsize=(12.8,9.45))
    top=fig.add_axes([.038,.524,.895,.435])
    im=full_link(top,clear,bubble,d,widths)
    cbax=fig.add_axes([.933,.618,.011,.253])
    cb=fig.colorbar(im,cax=cbax,ticks=[0,2,4,6,8,10,11.2])
    cb.outline.set_visible(False)
    cbax.set_title('背景电子密度\n'+r'$10^{11}$ m$^{-3}$',fontsize=9.4,pad=9)
    fig.text(.051,.956,'a   全程三维路径与实际出射界面',fontsize=12.1,weight='bold')
    fig.legend(handles=[Line2D([],[],c=BLUE,lw=2.5,label='A   无泡背景主路径'),
                         Line2D([],[],c=RED,lw=2.5,ls='--',label='B   含泡混合主路径')],
               bbox_to_anchor=(.5,.553),loc='center',ncol=2,columnspacing=2.4,handlelength=2.2)
    fig.text(.052,.511,'背景按 A 的电子密度以 50% 透明度显示。下图从紫色截面提取总场与差分场的峰向及到站分量。',
             fontsize=9.9,color=MUTED)
    angles_ax=fig.add_axes([.074,.149,.365,.292])
    panel(angles_ax,'b','差分角谱上的峰向与到站方向',pad=10)
    angle_plot(fig,angles_ax,angles,info)
    ground_ax=fig.add_axes([.565,.149,.403,.292])
    panel(ground_ax,'c','接收站附近的落点放大',pad=10)
    a,g,h=ground_plot(ground_ax,clear,bubble,tracks,info)
    dcount=len(info['peaks']['D'])
    labels=[f'差分谱有 {dcount} 个高于峰值 −20 dB 的峰，白线是差分谱 −3 dB 轮廓。',
            f'A 距 RX {a:.2f} m。插图以 B 为原点，B₁ 距 B {g:.2f} m。']
    fig.text(.074,.064,labels[0],color=MUTED,fontsize=9.4)
    fig.text(.074,.041,'B_RX 相对总场峰 B₁，D_RX 相对差分峰 D₁。',color=MUTED,fontsize=9.4)
    fig.text(.555,.064,labels[1],color=MUTED,fontsize=9.4)
    fig.text(.555,.041,f'灰方块 AH 为含泡几何参考线的落点，距 B {h:.2f} m。',color=MUTED,fontsize=9.4)
    if preview:
        dest=ROOT/'connection'
        dest.mkdir(exist_ok=True)
        fig.savefig(dest/'preview.png',dpi=150)
        plt.close(fig)
    else:
        export(fig,NAME,axes=[top,angles_ax,ground_ax],panel_ids=('a','b','c'),row_groups=[['b','c']])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    draw(parser.parse_args().preview)

