"""Perspective of the full WGS84 link and the illuminated angular spectrum."""
import numpy as np
from mpl_toolkits.mplot3d.proj3d import proj_transform
from .art import (plt, mpl, BLUE, RED, TEAL, VIOLET, INK, MUTED, OUTPUT,
                  export, pair_legend, read_json)
from .fig_body import C, closeup, ecef
from .link import fetch
from .scene import RANGE, latlon, xyz, env_slice, bubble_surface
from utils import enu_basis_wgs84


def exit_spectrum():
    info=read_json(OUTPUT/'paths/fine/exit_lobe.json')
    w=fetch(OUTPUT/'wave/fine/fields.npz')
    field=(w['on_field']-w['off_field'])[...,0]
    p0=np.array(info['start_p_rad_m'])
    t=np.linspace(-2.1,2.1,267)
    a,b=p0-w['carrier'][:2]
    Fu=np.exp(-1j*np.outer(a+t*.001,w['u']))
    Fv=np.exp(-1j*np.outer(b+t*.001,w['v']))
    z=abs(Fu@field@Fv.T).T**2
    assert np.isclose(z.max(),z[len(t)//2,len(t)//2],rtol=1.e-6)
    u,v=(np.array(info['connected_O_difference']['tangent_rad_m'])-p0)*1000.
    return t,10*np.log10(z/z.max()),u,v,info


def draw():
    fig=plt.figure(figsize=(10.8,4.8))
    ax=fig.add_axes([.005,.202,.538,.69],projection='3d',computed_zorder=False)
    ax.set_axis_off()
    fig.text(.025,.927,'a   WGS84 地球曲面上的两条全程路径',fontsize=11.2,weight='bold')
    center=latlon(RANGE*.5,0.,0.)
    basis=enu_basis_wgs84(*center[:2])
    def pos(q):
        return np.moveaxis(((q-xyz(center))@basis)[...,[1,0,2]],-1,0)
    x=np.linspace(0,RANGE,127)
    z=np.linspace(66,345,142)
    X,H=np.meshgrid(x,z)
    loc=xyz(latlon(X,0.,H))
    colors=mpl.colormaps['rainbow'](np.clip(env_slice(x,z)/11.2,0.,1.))
    # Composite once on white so adjacent mesh cells cannot darken their shared edges.
    colors[...,:3]=.5+.5*colors[...,:3]
    curtain=ax.plot_surface(*pos(loc),facecolors=colors,shade=False,rstride=1,cstride=1,
                            linewidth=0,antialiased=False,zorder=1,rasterized=True)
    curtain.set_edgecolor('none')
    X,Y=np.meshgrid(x,np.linspace(-120.,120.,11))
    globe=xyz(latlon(X,Y,0.))
    ax.plot_surface(*pos(globe),color='#EBF1F5',alpha=.93,shade=False,linewidth=0,zorder=0,rasterized=True)
    ax.plot_wireframe(*pos(globe),color='#A2B9C6',rstride=2,cstride=14,lw=.44,zorder=1)
    sh=bubble_surface(37,19)
    shxyz=xyz(latlon(*np.moveaxis(sh,-1,0)))
    ax.plot_wireframe(*pos(shxyz),color=TEAL,rstride=3,cstride=3,lw=.5,zorder=2,alpha=.85)
    for path,col,lw,style in [('rays/case1',BLUE,3.6,'-'),('paths/fine/case2',RED,2.1,(0,(4,2.8)))]:
        q=fetch(OUTPUT/(path+'.npz'))['trajectory_ecef_km']
        ax.plot(*pos(np.vstack([q[:-1:8],q[-1]])),lw=lw,c=col,ls=style,zorder=4)
    g=fetch(OUTPUT/'links/geometry.npz')
    for q,name,dx in [(g['tx'],'TX',-182.),(g['rx'],'RX',187.)]:
        lo=pos(q)
        ax.scatter(*lo,marker='s',s=32,c=INK,zorder=5,edgecolors='white',linewidth=.7)
        ax.text(lo[0]+dx,lo[1],lo[2]+62,
                name,ha='center',va='center',fontsize=9.6,weight='bold',color=INK,zorder=6)
    ax.set(xlim=(-720,720),ylim=(-135,135),zlim=(-65,360))
    ax.view_init(19,-63)
    ax.set_box_aspect((2.12,.68,.77),zoom=1.16)
    ax.set_proj_type('ortho')
    fig.canvas.draw()
    overlay=fig.add_axes([0,0,1,1],zorder=10,frameon=False)
    overlay.set_axis_off()
    overlay.set(xlim=(0,1),ylim=(0,1))
    def projected(q):
        x,y,_=proj_transform(*pos(q),ax.get_proj())
        return fig.transFigure.inverted().transform(ax.transData.transform((x,y)))
    closeup(overlay,[.012,.650,.143,.245],projected(ecef(C)),compact=True)
    x,y=projected(shxyz[np.unravel_index(pos(shxyz)[2].argmax(),sh.shape[:2])])
    overlay.annotate('场向泡',xy=(x,y),xytext=(.38,.67),color=TEAL,ha='center',
                     fontsize=9.1,weight='bold',arrowprops=dict(arrowstyle='-',lw=.85,color=TEAL,shrinkB=3))
    fig.legend(handles=pair_legend(),loc='center',bbox_to_anchor=(.27,.141),ncol=2,
               handlelength=2.3,columnspacing=1.6)
    fig.text(.269,.052,'绿网为耗减 2.5% 的泡面，橙色菱形定位局部体中心 C。',ha='center',color=MUTED,fontsize=9.)
    b=fig.add_axes([.604,.202,.307,.69])
    t,z,u,v,info=exit_spectrum()
    fig.text(.567,.927,'b   局部体散射主瓣中连至固定 RX 的分量',fontsize=11.2,weight='bold')
    im=b.pcolormesh(t,t,z,vmin=-15,vmax=0,cmap='YlGnBu_r',rasterized=True,shading='nearest')
    b.contour(t,t,z,[-3.01029996],colors=[INK],linewidths=[1.3],linestyles='solid')
    b.plot([0,u],[0,v],c=TEAL,lw=1.4)
    b.scatter(0,0,c=VIOLET,marker='D',edgecolors='white',s=54,zorder=3)
    b.scatter(u,v,c=TEAL,marker='o',s=55,edgecolors='white',zorder=3)
    b.annotate('谱峰',xy=(0,0),xytext=(-.12,.45),ha='center',color=INK,weight='bold',
               arrowprops=dict(arrowstyle='-',color=INK,shrinkB=6))
    b.annotate('连至 RX',xy=(u,v),xytext=(1.36,-.71),ha='center',color='white',weight='bold',
               arrowprops=dict(arrowstyle='-',color=TEAL,lw=1.6,shrinkB=6))
    b.text(1.33,-1.03,f"{info['connected_O_difference']['relative_to_peak_dB']:.2f} dB",
           ha='center',color='white',fontsize=9.2)
    b.set(xlim=(-2.,2.),ylim=(-2.,2.),xticks=np.arange(-2,3),yticks=np.arange(-2,3),
          xlabel=r'$\Delta k_u$ (mrad/m)',ylabel=r'$\Delta k_v$ (mrad/m)')
    c=fig.add_axes([.922,.202,.012,.69])
    cb=fig.colorbar(im,cax=c,ticks=[-15,-12,-9,-6,-3,0])
    cb.outline.set_visible(False)
    c.set_title('dB',fontsize=9.1,pad=5)
    fig.text(.76,.052,'波数以出窗差分谱峰为原点，深色椭圆围出半功率范围。',ha='center',color=MUTED,fontsize=9.)
    export(fig,'07b_connection',axes=[ax,b],row_groups=[['a','b']])


if __name__=='__main__':
    draw()
