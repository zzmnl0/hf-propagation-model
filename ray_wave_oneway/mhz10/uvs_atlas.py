"""The 10 MHz O-mode atlas and its ten individual panels, drawn from the same artists."""
import csv
import shutil

import numpy as np
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
from .art import (plt, mpl, BLUE, TEAL, GOLD, VIOLET, RED, INK, MUTED, GRID, QA, DATA, ART, OUTPUT, export)
from .scene import RANGE, env_slice, xyz, latlon, bubble_surface, fetch, chart, BUBBLE
from .uvs_example import sample, physical, cap, label, arrow, flat, COL, AXIS_LENGTH

NAME='13_uvs_atlas'


def landscape(d, n=401, m=290):
    x,h = np.linspace(0.,RANGE,n),np.linspace(56.,345.,m)
    ll = latlon(*np.meshgrid(x,0.,h,indexing='ij'))
    bg = (xyz(ll[:,0]).transpose(1,0,2)-d['p'])@d['frame']
    ne=env_slice(x,h)
    assert ne.shape==bg.shape[:2] and 11.15 < ne.max() < 11.25
    a=fetch(OUTPUT/'rays/case1.npz')
    b=bubble_surface()
    bubble=(xyz(latlon(*np.moveaxis(b,-1,0)))-d['p'])@d['frame']
    clear=(a['trajectory_ecef_km']-d['p'])@d['frame']
    return bg,ne,bubble,clear


def bubble_profile():
    raw=fetch(OUTPUT/'rays/bubble_only.npz')
    v=raw['trajectory_ecef_km']-BUBBLE['center_ecef_km']
    ll=chart(raw['geodetic_deg_km'])
    par=v@BUBBLE['axis_ecef']
    perp2=np.sum(v*v,axis=1)-par**2
    dep=100*BUBBLE['amplitude']*.5*(1.+np.tanh((ll[:,2]-200.)/20.))*np.exp(
        -.5*((par/BUBBLE['sigma_parallel_km'])**2+perp2/BUBBLE['sigma_perpendicular_km']**2))
    assert abs(dep.max()-4.847)<.001
    return ll,dep


def table(csv_name,key):
    with (DATA/csv_name).open(encoding='utf-8-sig',newline='') as f:
        return {row[key]:row for row in csv.DictReader(f)}


def title(fig,x,y,tag,s):
    return [fig.text(x,y,tag,fontsize=13.6,color=TEAL,weight='bold',va='center'),
            fig.text(x+.017,y,s,fontsize=12.7,weight='bold',va='center')]


def rule(fig,x1,x2,y,col=GRID,lw=.8):
    fig.add_artist(Line2D([x1,x2],[y,y],transform=fig.transFigure,lw=lw,color=col))


def curtain(ax,coords,ne):
    """Resample the projected WGS84 slice before alpha blending to keep cell seams invisible."""
    x,y=np.moveaxis(coords,-1,0)
    assert np.all(np.diff(x,axis=1)>0)
    xx,yy=np.linspace(x.min(),x.max(),2750),np.linspace(y.min(),y.max(),1150)
    z=np.array([np.interp(xx,a,b) for a,b in zip(x,y)])
    val=np.array([np.interp(xx,a,b) for a,b in zip(x,ne)])
    assert np.all(np.diff(z,axis=0)>0)
    raster=np.array([np.interp(yy,a,b,left=np.nan,right=np.nan) for a,b in zip(z.T,val.T)]).T
    for k,sgn in ((0,1),(-1,-1)):
        raster[(xx[None,:]-np.interp(yy,y[:,k],x[:,k])[:,None])*sgn<0]=np.nan
    return ax.imshow(np.ma.masked_less(raster,.001),extent=[xx[0],xx[-1],yy[0],yy[-1]],
                     origin='lower',cmap='rainbow',vmin=0,vmax=11.2,alpha=.50,
                     interpolation='bilinear',zorder=2)


def background(ax,d):
    # Orthographic view of the same 3-D Earth-fixed coordinates as the interactive plot.
    from .fig_body import C, closeup
    a,e=np.deg2rad([-24.,17.])
    pr=np.array([[-np.sin(a),np.cos(a),0.],
                 [-np.cos(a)*np.sin(e),-np.sin(a)*np.sin(e),np.cos(e)]]).T
    flat(ax,(-645,775),(-405,206))
    bg,ne,bubble,clear=landscape(d)
    ground=d['ground']@pr
    rim=np.vstack([ground[0],ground[1:,-1],ground[-1,-2::-1],ground[-2:0:-1,0]])
    ax.fill(*rim.T,fc='#E9F2F6',ec='#94AFC0',lw=.68)
    for row in [*ground[::2],*ground[:,::8].transpose(1,0,2)]:
        ax.plot(*row.T,color='#AEC7D4',lw=.63,zorder=1)
    ax.plot(*(d['foot']@pr).T,color='#58778F',ls=(0,(4,4)),lw=1.02)
    def enu(x,y,h):
        return ((xyz(latlon(x,y,h))-d['p'])@d['frame'])@pr
    for x in range(0,1201,200):
        tick=enu(x,200.,0.)+[0,-23]
        ax.text(*tick,str(x),fontsize=9.4,va='top',ha='left',color=MUTED)
    im=curtain(ax,bg@pr,ne)
    ax.plot(*enu(0.,0.,np.array([0,345.])).T,color=MUTED,lw=.86)
    for h in [100,200,300]:
        xy=enu(0.,0.,h)
        curve=enu(np.linspace(0,RANGE,161),0.,float(h))
        if h==100:
            curve[abs(curve[:,0]-65)<38]=np.nan
        ax.plot(*curve.T,lw=.62,ls=(0,(4,4)),color='white',alpha=.88,zorder=3)
        ax.text(*(xy+[-34,5]),str(h),color=MUTED,ha='right',va='center',fontsize=9.8)
    ax.text(*(enu(0.,0.,374.)+[-51,23]),'高度 (km)',fontsize=10,ha='center',color=MUTED)
    ax.text(322,-342,'沿收发方向的地程 (km)',fontsize=10,color=MUTED,ha='center')
    for tag,x,h,c in [('E 层',84.,118.,'#283559'),('F2 层',988.,317.,'#7E2346')]:
        ax.text(*enu(x,0.,h),tag,fontsize=10.8,color=c,weight='bold',va='center',ha='center',zorder=6)
    q=bubble@pr
    hull=q.reshape(-1,2)
    rim=hull[ConvexHull(hull).vertices]
    ax.fill(*rim.T,facecolor=TEAL,alpha=.18,zorder=4)
    ax.plot(*np.vstack([rim,rim[0]]).T,color=TEAL,lw=1.28,zorder=4)
    for arc in [*q[3::6],*q.transpose(1,0,2)[::6]]:
        ax.plot(*arc.T,color=TEAL,lw=.59,alpha=.72,zorder=4)
    track=d['whole']@pr
    for line,col,lw,ls in [(clear@pr,'white',6,'-'),(clear@pr,INK,4.2,'-'),(track,RED,2.25,(0,(5,3)))]:
        ax.plot(*line.T,lw=lw,ls=ls,color=col,zorder=6)
    for i in [13500,65900]:
        arrow(ax,track[i-1200],track[i],INK,2.4,15)
    p0=np.array([0.,0.])
    ax.plot(*np.stack([p0,-230*pr[2]]).T,ls=(0,(4,3)),color=INK,lw=.94,zorder=4)
    ax.scatter(*(-230*pr[2]),color=INK,s=14,zorder=7)
    for j,k in enumerate('uvs'):
        ep=AXIS_LENGTH*d['axes'][j]@pr
        arrow(ax,p0,ep,'white',4.4,21,z=7)
        arrow(ax,p0,ep,COL[j],2.93,18,z=8)
        label(ax,ep,'+'+k,COL[j],[(16,1),(-18,21),(16,6)][j],13.5)
    closeup(ax,[.126,.690,.218,.365],C@d['axes']@pr)
    label(ax,p0,'P    230.00 km',INK,(-45,-63),10.6,leader=True)
    label(ax,rim[rim[:,1].argmax()],'场向泡   耗减 2.5% 等值面',TEAL,(38,55),10.4,leader=True)
    label(ax,track[d['top']],'转折   251.51 km',INK,(108,19),10.8,leader=True)
    ax.scatter(*(clear[[0,-1]]@pr).T,c=INK,s=53,marker='s',edgecolors='white',lw=1,zorder=7)
    label(ax,track[0],'TX   25°',INK,(-39,48),10.6,leader=True)
    label(ax,clear[-1]@pr,'固定 RX',INK,(51,43),10.6,leader=True)
    label(ax,-230*pr[2],'P 的地面投影   543.86 km',INK,(-47,-78),9.7,leader=True)
    ax.text(609,-287,'WGS84 地表',ha='center',color=MUTED,fontsize=9.6)
    origin=np.array([-582.,124.])
    for k,p0,off in zip('东北天',pr,[(12,-3),(10,0),(0,8)]):
        arrow(ax,origin,origin+65*p0,MUTED,1.18,9)
        label(ax,origin+65*p0,k,MUTED,off,9.3)
    return im


def reception(fig):
    from .fig_body import OCHRE
    m=table('metrics.csv','metric')
    p=table('branches.csv','component')
    row0=.849
    for j,(tag,col) in enumerate([('物理量',MUTED),('案例 1',INK),('案例 2',RED),('差值',MUTED)]):
        fig.text([.710,.843,.906,.971][j],row0,tag,ha='left' if j==0 else 'right',fontsize=10.5,weight='bold',color=col)
    rule(fig,.710,.972,row0-.009)
    rows=[('turning_height_km','转折高度  km',1,3),
          ('surface_to_landing_km','回地地程  km',1,3),
          ('fixed_RX_group_delay_ms','RX 群时延  ms',1,6),
          ('RX_el_deg','RX 到达仰角  °',1,4),
          ('RX_az_deg','RX 来向方位  °',1,4),
          ('RX_fixed_W','RX 功率  mW',1000,3),
          ('RX_loss_dB','模式损耗  dB',1,3)]
    for j,(key,name,mult,nd) in enumerate(rows):
        y=row0-.032*(j+1)
        fig.text(.710,y,name,fontsize=10.5)
        for x,k,c in zip([.843,.906,.971],('case1','case2','case2_minus_case1'),(INK,RED,MUTED)):
            num=mult*float(m[key][k])
            text=f'{num:+.{nd}f}' if k=='case2_minus_case1' else f'{num:.{nd}f}'
            fig.text(x,y,text.replace('-','−'),color=c,ha='right',fontsize=10.6)
    rule(fig,.710,.972,y-.013)
    fig.text(.710,y-.041,'落点放大   /   案例 2 距固定 RX 4.995 km',fontsize=11.2,weight='bold')
    ax=fig.add_axes([.749,y-.14,.212,.08])
    branches=[('paths/fine/case2.npz',RED,'案例 2'),('paths/fine/scatter_O.npz',VIOLET,'差分谱峰'),
              ('paths/fine/connected_O_difference.npz',TEAL,'连通分量')]
    from .fig_rx import relative
    for fn,c,lab in branches:
        q=relative(fn)*.001
        n,e=q[:,1],q[:,0]
        ax.plot(n[n>=-6],e[n>=-6],color=c,lw=1.9,zorder=2)
        ax.scatter(n[-1],e[-1],c=c,s=40,edgecolors='white',lw=.8,zorder=5,
                   marker='s' if c==TEAL else 'o')
        if c==RED:
            label(ax,(n[-1],e[-1]),lab,c,(-8,16),9.2,leader=True)
        elif c==VIOLET:
            label(ax,(n[-1],e[-1]),lab,c,(27,7),9.2,leader=True)
        else:
            label(ax,(n[-1],e[-1]),'连通至 RX',c,(-31,-17),9.2,leader=True)
    ax.set(xlim=(-5.85,.55),ylim=(-.69,.095),xticks=[-5,-4,-3,-2,-1,0],yticks=[-.6,-.3,0.],
           ylabel='东 (km)',xlabel='北 (km)')
    ax.tick_params(axis='y',pad=6)
    ax.xaxis.labelpad=1.5
    delta=float(p['connected_O_difference']['relative_to_own_peak_dB'])
    local=1e6*float(m['RX_fixed_W']['case2_minus_B'])
    fig.text(.71,.410,f'保持场向泡不变，开启局部体后 RX 功率降低 {abs(local):.2f} μW。',
             fontsize=9.45,color=OCHRE)
    return delta


def near(ax,d):
    from .fig_body import C, projection
    im=ax.pcolormesh(d['x'],d['y'],d['q'],cmap='magma',vmin=0.,vmax=110.,shading='nearest',rasterized=True)
    ax.contour(d['x'],d['y'],d['q'],levels=[d['q'].max()/2],colors='white',linewidths=1)
    ax.set(xlim=(-3.,7.),ylim=(-3.2,3.2),xticks=[-2,0,2,4,6],yticks=[-3,-2,-1,0,1,2,3],
           xlabel='u (km)',ylabel='v (km)')
    projection(ax)
    ax.plot(*d['peak'][:2],marker='+',color=INK,ms=10,mew=1.55)
    for point,text,offset in [
            (d['peak'][:2],'Q    0.20 km',(-7,52)),(C[:2],'C 的投影    2.00 km',(24,-48))]:
        ax.annotate(text,xy=point,xytext=offset,textcoords='offset points',ha='center',fontsize=10,
                    color='white',arrowprops=dict(arrowstyle='-',color='white',lw=1,shrinkB=6))
    return im


def angles(ax,d):
    for angle,col,db in zip(d['rings']['theta'],[BLUE,TEAL,RED],d['rings']['dbsm']):
        ax.plot(d['rings']['az'],db,lw=2.25 if angle==.5 else 1.7,color=col,label=f'{angle:.2f}°')
    ax.set(xlim=(0,360),ylim=(75,103.5),xticks=np.arange(0,361,90),
           xticklabels=['0°\n+u','90°\n+v','180°\n−u','270°\n−v','360°\n+u'],
           yticks=[80,85,90,95,100],ylabel='等效双站截面 (dBsm)')
    ax.legend(loc='upper center',ncol=3,fontsize=9.3,columnspacing=.95,handlelength=1.3,handletextpad=.45)
    for i,db in enumerate(d['rings']['dbsm'][-1,::180]):
        ax.scatter(i*90,db,c=RED,s=26,edgecolors='white',lw=.8,zorder=4,clip_on=False)
        label(ax,(i*90,db),f'{db:.2f}',RED,((1-i//4*2)*15 if i%4==0 else 0,-13 if i%2 else -11),9.3)


def profiles(fig,d,panels):
    from .fig_body import C, RADII, OCHRE, crossing
    from .window import taper
    xcols=.026+.247*np.arange(4)
    for tag,name,x in zip('CDEF',[
            '背景射线的累计碰撞吸收','场向泡耗减与局部体位置',
            '同地程的路径差   /   案例 2 减 1','局部体纵切面   /   v = 0'], xcols):
        panels[tag]=title(fig,x,.483,tag,name)
    a,b,c,f=[fig.add_axes([x+.026,.367,.177,.096]) for x in xcols]
    for ax in [a,b,c]:
        ax.set(xlim=(0,1220),xticks=[0,300,600,900,1200],xlabel='地程 (km)')
        ax.axvline(d['loc'][0],color=GOLD,ls='--',lw=1.,zorder=1)
    clear=fetch(OUTPUT/'rays/case1.npz')
    h=chart(clear['geodetic_deg_km'])
    att=clear['absorption_dB']
    a.plot(h[:,0],att,c=BLUE,lw=2)
    a.set(ylabel='吸收 (dB)',ylim=(-.4,10),yticks=[0,2,4,6,8,10])
    a.text(825,6.3,f'{att[-1]:.3f} dB',color=BLUE,ha='center',weight='bold')
    a.text(d['loc'][0]-34,8.1,'P',ha='right',color='#99580B',weight='bold')
    ll,dep=bubble_profile()
    b.fill_between(ll[:,0],0,dep,where=dep>=2.5,color=TEAL,alpha=.13)
    b.plot(ll[:,0],dep,c=TEAL,lw=2.)
    b.axhline(2.5,lw=.9,ls=':',color=MUTED)
    b.set(ylim=(-.24,5.6),yticks=[0,1,2,3,4,5],ylabel='耗减 (%)')
    b.text(775,4.42,f'{dep.max():.3f}%',weight='bold',color=TEAL)
    b.text(1190,2.69,'2.5%',ha='right',color=MUTED,fontsize=9.2)
    x,y,z=np.loadtxt(DATA/'path_difference.csv',skiprows=1,delimiter=',',unpack=True)
    c.axhline(0,color='#A1B2BF',lw=.8)
    actual,edges,ground,_=crossing()
    # The green curve is control B. Show the case-2 body in its own local section.
    b.annotate('',xy=(ground.mean(),3.96),xytext=(414,4.68),
               arrowprops=dict(arrowstyle='-',color=OCHRE,shrinkB=4))
    local=b.inset_axes([.022,.525,.323,.45],zorder=5)
    local.set(xlim=(-.36,.36),ylim=(-3.6,10),xticks=[],yticks=[])
    for spine in local.spines.values():
        spine.set_color(GOLD)
    phase=np.linspace(0,2*np.pi,101)
    local.fill(C[2]+RADII[2]*np.cos(phase),C[0]+RADII[0]*np.sin(phase),
               color='#FFCE80',ec=OCHRE,lw=.92)
    cut=actual[np.abs(actual[:,2])<=.36+1e-8]
    local.plot(cut[:,2],cut[:,0],lw=1.45,color=BLUE)
    local.plot(edges[:,2],edges[:,0],'o',mfc='white',mec=BLUE,ms=3.3)
    local.text(0,8,'案例 2 局部体',fontsize=8.8,va='center',color=OCHRE,ha='center')
    c.axvspan(*ground,color=GOLD,alpha=.65)
    c.annotate('穿过局部体',xy=(ground.mean(),.19),xytext=(344,.42),color=OCHRE,ha='center',
               fontsize=9.1,arrowprops=dict(arrowstyle='-',color=OCHRE,shrinkB=4))
    c.plot(x,z*.001,c=RED,lw=2.)
    c.plot(x,y*.001,c=VIOLET,lw=1.9)
    c.set(ylim=(-2.52,2.25),yticks=[-2,-1,0,1,2],ylabel='差值 (km)')
    c.text(40,1.37,f'高度  +{z.max()*.001:.3f}',weight='bold',color=RED,fontsize=9.5)
    c.text(30,-1.6,'横向  右为正',color=VIOLET,fontsize=9.6)
    w=fetch(OUTPUT/'wave/fine/fields.npz')
    s,u=np.meshgrid(w['s']*.001,w['u']*.001)
    du=(u-d['c'][0])/(w['scales_m'][0]*.001)
    ds=s/(w['scales_m'][2]*.001)
    val=100*w['amplitude']*np.exp(-du*du-ds*ds)*taper(du,2.6,3.)*taper(ds,3.5,4.)
    im=f.pcolormesh(s,u,val,vmin=0,vmax=5,cmap='YlOrRd',shading='nearest',rasterized=True)
    f.contour(s,u,val,[5/np.e],colors=RED,linewidths=1.2)
    f.set(xlim=(-1.2,1.2),ylim=(-6,10),xticks=[-1.2,-.9,0,.9,1.2],yticks=[-6,-2,2,6,10],
          xlabel='纵向 s (km)',ylabel='横向 u (km)')
    for xi in (-.9,.9):
        f.axvline(xi,ls='--',lw=1.2,c=TEAL)
    f.plot(actual[:,2],actual[:,0],lw=1.9,color=BLUE)
    f.plot(edges[:,2],edges[:,0],'o',mec=BLUE,mfc='white',ms=4.1,zorder=5)
    f.scatter([0,0],[0,2],s=26,c=[BLUE,RED],edgecolors='white',lw=.8,zorder=6)
    f.annotate('C',(.0,2.),(.45,3.65),color=RED,weight='bold',
               arrowprops=dict(arrowstyle='-',color=RED,shrinkB=5))
    f.annotate('P',(.0,0.),(.42,-2.45),color=BLUE,weight='bold',
               arrowprops=dict(arrowstyle='-',color=BLUE,shrinkB=5))
    bar=fig.add_axes([.975,.367,.005,.096])
    cb=fig.colorbar(im,cax=bar,ticks=[0,1,2,3,4,5])
    cb.outline.set_visible(False)
    bar.set_title('%',fontsize=9.5,pad=4)
    panels['F'].append(bar)
    for tag,x,ax,text in zip('CDEF',xcols,[a,b,c,f],['金色竖线为 P 所在地程。主吸收段靠近两端。','绿线是带泡对照 B。插图放大案例 2 的纵切面。',
                             f'高度差的正峰值在 P 之后约 {x[z.argmax()]-d["loc"][0]:.0f} km 处。','颜色为增量占同点 Chapman 密度的百分比。']):
        panels[tag].extend([ax,fig.text(x,.328,text,fontsize=9.95,color=MUTED)])
    return [a,b,c,f]


def draw_atlas():
    from .fig_angle import P0, WID
    d=sample()
    fig=plt.figure(figsize=(19.8,15.50))
    fig.text(.026,.952,'10 MHz 单程反射与散射',fontsize=21.,weight='bold',color=INK)
    fig.text(.260,.954,'三维路径、局部波动场与固定接收站',fontsize=15.6,color=MUTED)
    fig.text(.975,.959,'O → O   /   单跳   /   1 W   /   方位 0°   /   仰角 25°   /   收发距离 1217.893 km',
             ha='right',fontsize=11.8,weight='bold',color=INK)
    rule(fig,.026,.974,.928,INK,1.25)
    panels={}
    header=set(fig.get_children())
    title(fig,.026,.896,'A','三维传播路径与电离层')
    fig.legend(handles=[Line2D([],[],color=INK,lw=2.8,label='案例 1   分层背景'),
                        Line2D([],[],color=RED,lw=2.3,ls='--',label='案例 2   背景＋场向泡＋局部体'),
                        Line2D([],[],marker='D',c=GOLD,lw=0,label='C   局部体中心')],
               loc='center right',bbox_to_anchor=(.694,.897),ncol=3,columnspacing=1.8,fontsize=10.45)
    a=fig.add_axes([.010,.422,.64,.454])
    ne=background(a,d)
    cbax=fig.add_axes([.653,.581,.009,.240])
    cb=fig.colorbar(ne,cax=cbax,ticks=[0,2,4,6,8,10,11.2])
    cb.outline.set_visible(False)
    cbax.set_title('电子密度\n' + r'$10^{11}$ m$^{-3}$',fontsize=10,pad=10)
    fig.text(.028,.41,'2020-06-01  12:00 UTC     IRI-2016 ＋ Chapman F2 层     IGRF-14     电子–中性粒子与电子–离子碰撞',
             fontsize=10.4,color=MUTED)
    fig.text(.681,.41,'彩虹剖面为案例 1 的电子密度，透明度 50%。',ha='right',fontsize=10.3,color=MUTED)
    panels['A']=set(fig.get_children())-header
    before_table=set(fig.get_children())
    title(fig,.71,.896,'B','两例的路径与固定 RX 响应')
    delta=reception(fig)
    panels['B']=set(fig.get_children())-before_table
    rule(fig,.026,.974,.390)
    panels['G']=title(fig,.026,.359,'G','P 点放大   /   局部体与六个观测面')
    panels['H']=title(fig,.305,.359,'H','+s 面   /   通量与局部体投影')
    panels['I']=title(fig,.542,.359,'I','局部体前向散射   /   离轴角 θ')
    panels['J']=title(fig,.778,.359,'J','局部体散射   /   绕 +s 扫描 360°')
    box=fig.add_axes([.010,.119,.266,.216])
    physical(box,d)
    field=fig.add_axes([.316,.156,.161,.164])
    im=near(field,d)
    bar=fig.add_axes([.486,.156,.008,.164])
    cb=fig.colorbar(im,cax=bar,ticks=range(0,101,20))
    cb.outline.set_visible(False)
    bar.set_title('pW/m²',fontsize=9.5,pad=6)
    panels['G'].append(box)
    panels['H'].extend([field,bar])
    before_cap=set(fig.axes)
    globe=fig.add_axes([.520,.114,.215,.225])
    cap(globe,d)
    panels['I'].extend(set(fig.axes)-before_cap)  # Include the inset colour scale.
    rings=fig.add_axes([.787,.156,.184,.164])
    angles(rings,d)
    panels['J'].append(rings)
    for tag,(x,lines) in zip('GHIJ',[
        (.026,['面坐标为 km，沿 s 的图示长度放大 5 倍。','橙色为局部体 1/e 面，C 沿 +u 偏离 P 2 km。']),
        (.297,['金色虚线为局部体投影，白线为半峰轮廓。',f'峰值 {d["q"].max():.2f} pW/m²，积分功率 0.27665 mW。']),
        (.536,[f'离轴角 0–1° 放大 80 倍，峰值 {P0:.3f} W/sr。','白圈取 θ = 0.50°，黄点取 φ = 270°。']),
        (.771,[f'半功率全宽   u 向 {WID[0]:.3f}°，v 向 {WID[1]:.3f}°。',
               f'θ = 0.50° 时，整周峰谷差 {np.ptp(d["rings"]["dbsm"][-1]):.2f} dB。'])]):
        for k,line in enumerate(lines):
            panels[tag].append(fig.text(x,.088-.0225*k,line,color=MUTED,fontsize=10.25))
    rule(fig,.026,.974,.049)
    fig.text(.026,.021,'AH3D 上行射线束   →   三维 Maxwell 波动窗   →   AH3D 出射、转折与下行   →   固定 RX 相干积分',weight='bold',fontsize=11.)
    fig.text(.974,.021,f'差分谱峰落点距 RX 4.207 km，连通 RX 的分量相对谱峰 {delta:.3f} dB。'.replace('-','−'),ha='right',fontsize=10.65,color=TEAL)
    # Keep the original panel scale when inserting the four diagnostic profiles.
    scale=12.55/15.50
    def yloc(y):
        return scale*y+(1-scale if y>=.39 else 0.)
    for ax in fig.axes:
        x,y,w,h=ax.get_position(original=True).bounds
        ax.set_position([x,yloc(y),w,scale*h])
    for txt in fig.texts:
        x,y=txt.get_position()
        txt.set_position((x,yloc(y)))
    for rule_line in fig.artists:
        rule_line.set_ydata([yloc(y) for y in rule_line.get_ydata()])
    fig.legends[0].set_bbox_to_anchor((.694,yloc(.897)),transform=fig.transFigure)
    prof=profiles(fig,d,panels)
    rule(fig,.026,.974,.315)
    return fig,panels,[*prof,field,rings]


def save_panels(fig,panels):
    """Re-render each complete panel, including figure-level annotations, at native resolution."""
    dest=ART/NAME
    dest.mkdir(exist_ok=True)
    assert sorted(panels)==list('ABCDEFGHIJ')
    assert all(sum(ax in group for group in panels.values())==1 for ax in fig.axes)
    artists=[a for a in fig.get_children() if a is not fig.patch and a.get_visible()]
    fig.canvas.draw()
    # Freeze the inset colour bar so its locator cannot reset the raster DPI during PDF export.
    locators={ax:ax.get_axes_locator() for ax in fig.axes if ax.get_axes_locator() is not None}
    try:
        for ax in locators:
            pos=ax.get_position().frozen()
            ax.set_axes_locator(None)
            ax.set_position(pos)
        for tag,group in sorted(panels.items()):
            for artist in artists:
                artist.set_visible(artist in group)
            opts=dict(bbox_inches='tight',pad_inches=.15,dpi=300 if tag=='A' else 500)
            fig.savefig(dest/f'{tag}.png',**opts)
            fig.savefig(QA/f'{NAME}_{tag}.pdf',**opts)
    finally:
        for ax,locator in locators.items():
            ax.set_axes_locator(locator)
        for artist in artists:
            artist.set_visible(True)


def atlas():
    fig,panels,axes=draw_atlas()
    save_panels(fig,panels)
    export(fig,NAME,axes=axes,row_groups=[list('abcd'),['e','f']])
    shutil.copyfile(QA/f'{NAME}.pdf',ART/f'{NAME}.pdf')


if __name__=='__main__':
    atlas()
