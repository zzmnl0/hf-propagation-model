"""Show the illuminated portion of the electron-density perturbation and six faces."""
import sys
import numpy as np
from matplotlib import patches
from .art import (plt, mpl, INK, MUTED, BLUE, RED, GOLD, TEAL, GRID, OUTPUT,
                  Line2D, panel, axes_style, export, read_json)
from .link import fetch
from .window import WAVE, taper
from .maxwell import flux
from .diagnostics import face_data
from .fig_body import C, OCHRE, crossing, projection


def local():
    w = fetch(WAVE/'fine/fields.npz')
    x, y, z = [w[k]*.001 for k in 'uvs']
    u0 = w['body_uvs_m'][0]/1000.
    a, b, l = w['scales_m']*.001
    fig, (left,right) = plt.subplots(1,2,figsize=(10.45,4.15))
    fig.subplots_adjust(left=.075,right=.976,top=.84,bottom=.29,wspace=.235)
    panel(left,'a','局部体纵切面  ·  v = 0')
    panel(right,'b','入射束与局部体横截面  ·  s = 0')
    S,U = np.meshgrid(z,x)
    X,Y = np.meshgrid(x,y)
    v = (U-u0)/a
    density = w['amplitude']*100.*np.exp(-v*v-(S/l)**2)*taper(v,2.6,3.)*taper(S/l,3.5,4.)
    im = left.pcolormesh(S,U,density,cmap='YlOrRd',shading='nearest',vmin=0,vmax=5,rasterized=True)
    left.set(xlim=(-1.23,1.23),ylim=(-6,10),xlabel='纵向坐标 s (km)',ylabel='横向坐标 u (km)',
             xticks=[-1.2,-.9,-.4,0,.4,.9,1.2],yticks=[-6,-2,2,6,10])
    left.contour(S,U,density,[5/np.e],colors=[RED],linewidths=1.1)
    for sd in [-1.,1.]:
        left.axvline(sd*1.2,color=BLUE,lw=2.)
        left.axvline(sd*.9,color=TEAL,lw=1.3,ls='--')
    path,edges,_,_=crossing()
    left.plot(path[:,2],path[:,0],lw=2.1,c=BLUE)
    left.plot(edges[:,2],edges[:,0],'o',mfc='white',mec=BLUE,ms=4.3,zorder=5)
    left.annotate('',xy=(.76,0),xytext=(.45,0),arrowprops=dict(arrowstyle='-|>',lw=2,color=BLUE))
    left.scatter(0,u0,s=34,c=GOLD,edgecolors='white',marker='D')
    left.annotate('C',xy=(C[2],C[0]),xytext=(.26,4.9),color=OCHRE,weight='bold',
                  arrowprops=dict(arrowstyle='-',color=OCHRE,lw=.88,shrinkB=4))
    left.text(-.94,7.83,'入窗',ha='right',fontsize=9.3,color=BLUE)
    left.text(.94,7.83,'出窗',ha='left',fontsize=9.3,color=BLUE)
    left.text(-.83,7.83,'−s 面',color=TEAL,fontsize=9.)
    left.text(.83,7.83,'+s 面',color=TEAL,ha='right',fontsize=9.)
    left.text(.8,-1.65,'能流方向',color=BLUE,ha='right',fontsize=9.4)
    left.text(-.81,-4.7,'窗口全长 2.4 km',fontsize=9.3,color=INK)
    c = fig.add_axes([.09,.114,.37,.026])
    cb = fig.colorbar(im,cax=c,orientation='horizontal',ticks=[0,1,2,3,4,5])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2,pad=2)
    c.set_xlabel('局部增量占同点 Chapman 密度的比例 (%)',fontsize=9.1,labelpad=1)
    Q = flux(w['off_center_EH'])[...,2].T.copy()
    assert Q.max()>0
    im2 = right.pcolormesh(X,Y,100.*np.maximum(Q,0)/Q.max(),shading='nearest',
                          vmin=0,vmax=100,cmap='Blues',rasterized=True)
    right.add_patch(patches.Ellipse((u0,0),2*a,2*b,fill=False,color=RED,lw=1.7))
    right.set(xlim=(-5,7),ylim=(-3,3),xticks=[-4,-2,0,2,4,6],xlabel='横向坐标 u (km)',ylabel='横向坐标 v (km)')
    right.scatter([u0],[0],marker='D',s=41,c=RED,edgecolors='white',lw=1.)
    right.scatter([0],[0],marker='o',s=42,c=BLUE,edgecolors='white',lw=1.)
    for xy,txt,xytext,color in [((0,0),'P  波束轴',(-3.25,1.97),BLUE),
                                ((u0,0),'C  局部体中心',(4.55,1.97),RED),
                                ((4,-1.04),'1/e 轮廓',(4.7,-2.17),RED)]:
        right.annotate(txt,xy=xy,xytext=xytext,color=color,ha='center',va='center',fontsize=9.5,
                       arrowprops=dict(arrowstyle='-',lw=.9,color=color,shrinkB=5))
    c2=fig.add_axes([.59,.114,.37,.026])
    cb2 = fig.colorbar(im2,cax=c2,orientation='horizontal',ticks=np.arange(0,101,20))
    cb2.outline.set_visible(False)
    cb2.ax.tick_params(length=2,pad=2)
    c2.set_xlabel('带泡入射束的前向能流密度 / 峰值 (%)',fontsize=9.1,labelpad=1)
    export(fig,'04_window',axes=[left,right])


def six():
    f = plt.figure(figsize=(10.65,6.25))
    d = list(face_data(WAVE/'fine'))
    field0,q0 = [a.max() for a in d[0][3:5]]
    assert d[0][0]=='s+'
    cmap = mpl.colormaps['inferno'].copy()
    cmap.set_under('#E6EEF5')
    coords = {'s':('u','v'), 'u':('v','s'), 'v':('u','s')}
    panels = []
    for i,(tag,x,y,field,q,pos) in enumerate(d):
        x,y=x*.001,y*.001
        dbE = 20*np.log10(np.maximum(field/field0,1.e-30))
        dbP = 10*np.log10(np.maximum(q/q0,1.e-60))
        for j,db in enumerate((dbE,dbP)):
            if i==0:
                a=f.add_axes([.075+j*.471,.568,.414,.291])
                panel(a,'ab'[j],('+s 面  ·  散射电场幅值' if j==0 else '+s 面  ·  向外散射通量密度'))
                a.set(xlabel='u (km)',ylabel='v (km)',xticks=[-10,-6,-2,2,6,10,14],yticks=[-3,0,3])
            else:
                a=f.add_axes([.112+(i-1)*.18,.274-.158*j,.152,.103])
                if j==0:
                    a.set_title(f'{tag[1]}{tag[0]} 面',fontsize=10,weight='bold',pad=6)
                a.set_xticks([])
                a.set_yticks([])
                a.text(.5,.80,'< −60 dB',ha='center',va='center',color=MUTED,fontsize=9.,transform=a.transAxes)
                if j==1:
                    u,v=coords[tag[0]]
                    a.set_xlabel(f'{u}–{v} 平面',fontsize=9.1,labelpad=3)
                assert db.max() < -60.
            panels.append(a)
            im=a.pcolormesh(x,y,db,cmap=cmap,vmin=-60,vmax=0,shading='nearest',rasterized=True)
            projection(a,''.join(coords[tag[0]]),dark=i==0,center=i==0)
            if i==0:
                a.contour(x,y,db,levels=[-20,-3.0103],colors=['#B5DEEF',INK],linewidths=[.9,.92])
                a.text(8.8,1.4,'峰值',color=INK,fontsize=9.,ha='center')
                val = f'{field0*1e3:.4f} mV/m' if j==0 else f'{q0*1e12:.1f} pW/m²'
                a.text(8.8,-.3,val,color=INK,fontsize=9.35,weight='bold',ha='center')
            for sp in a.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor('#B6C9D8')
                sp.set_linewidth(.6)
    f.text(.046,.326,'电场',ha='left',va='center',fontsize=10,weight='bold')
    f.text(.046,.169,'通量',ha='left',va='center',fontsize=10,weight='bold')
    cbar=f.add_axes([.335,.944,.553,.018])
    cb=f.colorbar(im,cax=cbar,orientation='horizontal',extend='min',ticks=[-60,-50,-40,-30,-20,-10,0])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2,pad=2)
    f.text(.029,.954,'以各物理量的六面共同峰值为 0 dB',va='center',fontsize=9.7)
    f.text(.53,.022,'金色虚线为局部体 1/e 面的正交投影。前向亮斑内、外等值线对应 −3 dB 与 −20 dB。',ha='center',fontsize=9.2,color=MUTED)
    export(f,'05_faces',axes=panels,row_groups=[['a','b'],list('cegik'),list('dfhjl')],
           column_groups=[['c','d'],['e','f'],['g','h'],['i','j'],['k','l']])


if __name__ == '__main__':
    for name in (sys.argv[1:] or ['local','six']):
        {'local':local,'six':six}[name]()
