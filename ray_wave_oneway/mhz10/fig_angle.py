"""Direction-resolved radiation and finite-illumination equivalent cross section."""
import sys
import numpy as np
from matplotlib import ticker
from .art import (plt, mpl, BLUE, RED, TEAL, INK, MUTED, GRID, GOLD, VIOLET,
                  OUTPUT, QA, panel, axes_style, export, read_json)
from .link import fetch
from .diagnostics import csv_write, face_data
from .fig_body import C, OCHRE, body

ANG = OUTPUT/'angular'
PEAK = read_json(ANG/'fine_peaks.json')['total']
P0 = PEAK['power_W_sr']
META = read_json(ANG/'fine.json')
WID = META['peak']['half_power_widths_deg']
S0 = META['reference_incident_irradiance_W_m2']
RCS0 = 10*np.log10(4*np.pi*P0/S0)


def profile():
    a = fetch(ANG/'fine.npz')
    g = a['peak_direction_uvs']
    x,y = np.rad2deg(np.arctan2(g[...,:2],g[...,2:])).transpose(2,0,1)
    P = a['peak_power_W_sr'].sum(axis=-1)
    assert a['peak_resolved_band'].all()
    return x,y,P


def export_angular(a, rings):
    check=fetch(ANG/'physical_source.npz')
    c = a['circle_angle_deg']
    P = a['circle_power_W_sr'].sum(axis=-1)
    direct=check['fine5_circle'].sum(axis=-1)
    assert direct.shape==P.shape and np.all(direct>=0)
    mask = np.all(a['circle_resolved_band'], axis=-1)
    csv_write('great_circles.csv',['angle_deg','u_W_sr_resolved','v_W_sr_resolved',
              'u_dBsm_resolved','v_dBsm_resolved','u_W_sr_profile_model','v_W_sr_profile_model'],
              zip(c,*np.where(mask,P,''),*np.where(mask,10*np.log10(np.maximum(4*np.pi*P/S0,1.e-80)),''),*direct))
    csv_write('azimuth_360.csv',['azimuth_from_u_deg','RCS_0.20deg_dBsm','RCS_0.30deg_dBsm',
              'RCS_0.50deg_dBsm'],zip(rings['az'],*rings['dbsm']))
    dirs=a['global_direction_uvs'].reshape(-1,3)
    az,el=np.meshgrid(a['azimuth_deg'],a['elevation_deg'])
    p=a['global_power_W_sr'].sum(axis=-1)
    mask=a['global_resolved_band'].all(axis=-1)
    assert np.isclose(p[0].max(),p[0].min()) and np.allclose(p[:,0],p[:,-1])
    profile_model=check['fine5_global'].sum(axis=-1)
    assert profile_model.shape==p.shape and np.all(profile_model>=0)
    csv_write('sphere.csv',['azimuth_from_u_deg','elevation_from_uv_deg','u','v','s',
              'W_sr_resolved','W_sr_continuous_source_model','resolved','W_sr_profile_model'],
              zip(az.ravel(),el.ravel(),*dirs.T,np.where(mask,p,'').ravel(),p.ravel(),mask.ravel(),profile_model.ravel()))
    x,y,p=profile()
    csv_write('forward_lobe.csv',['u_deg','v_deg','W_sr','relative_dB','RCS_dBsm'],
              zip(x.ravel(),y.ravel(),p.ravel(),10*np.log10(p.ravel()/P0),10*np.log10(4*np.pi*p.ravel()/S0)))


def angles():
    a = fetch(ANG/'fine.npz')
    rings = fetch(ANG/'rings.npz')
    export_angular(a,rings)
    fig = plt.figure(figsize=(10.55,7.85))
    gs = fig.add_gridspec(2,2,left=.088,bottom=.085,right=.946,top=.907,wspace=.298,hspace=.588)
    top = fig.add_subplot(gs[0,0],projection='polar')
    r = fig.add_subplot(gs[0,1],projection='polar')
    p = fig.add_subplot(gs[1,0])
    cross = fig.add_subplot(gs[1,1])
    c = a['circle_angle_deg']
    db = 10*np.log10(np.maximum(a['circle_power_W_sr'].sum(axis=-1)/P0,1.e-36))
    # Full great-circle scan: plot the physical samples above the reporting floor.
    for ax in (top,r):
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.spines['polar'].set_color('#9FB5C6')
        ax.grid(color='#C3D1DD',lw=.6)
        ax.tick_params(axis='x',pad=3)
        ax.set_rlabel_position(46)
    top.set_ylim(-60,0)
    top.set_yticks([-45,-30,-15,0],['−45','−30','−15','0 dB'])
    top.set_xticks(np.arange(4)*np.pi/2,['+s   0°','90°','−s   180°','270°'])
    for i,color in enumerate((BLUE,RED)):
        valid = a['circle_resolved_band'][i].all(axis=-1)
        assert np.all(db[i,~valid] < -60)
        top.plot(np.deg2rad(c),np.maximum(-60,db[i]),color=color,lw=2.8-i,ls='-' if i==0 else '--')
    top.set_facecolor('#F1F6FA')
    top.annotate('前向',xy=(0.,-2.),xycoords='data',xytext=(-.26,.9),textcoords='axes fraction',
                 ha='left',color=BLUE,fontsize=9.5,arrowprops=dict(arrowstyle='->',color=BLUE,lw=.9))
    top.text(-.46,.08,'显示下限\n−60 dB',ha='left',va='center',color=MUTED,fontsize=9.,transform=top.transAxes)
    r.set_ylim(75,100)
    r.set_yticks([80,90,100],['80','90','100'])
    r.set_xticks(np.arange(4)*np.pi/2,['+u   0°','+v   90°','−u   180°','−v   270°'])
    r.get_xticklabels()[1].set_horizontalalignment('left')
    r.get_xticklabels()[3].set_horizontalalignment('right')
    for th,rcs,color,style in zip(rings['theta'],rings['dbsm'],(BLUE,TEAL,RED),('-','--','-.')):
        r.plot(np.deg2rad(rings['az']),rcs,color=color,lw=1.8,ls=style,label=f'{th:.2f}°')
    r.set_yticklabels([])
    r.legend(bbox_to_anchor=(1.47,1.01),loc='upper right',fontsize=9,title='离轴角',title_fontsize=9,handlelength=1.7)
    r.text(1.08,.11,'外圈  100\n中圈    90\n内圈    80',color=MUTED,fontsize=9.,linespacing=1.42,
           transform=r.transAxes,ha='left',va='center')
    fig.text(.088,.961,'a   局部体散射的 360° 大圆剖面',weight='bold',fontsize=11.2)
    fig.text(.573,.961,'b   绕 +s 轴的等效双站截面 (dBsm)',weight='bold',fontsize=11.2)
    x,y,P=profile()
    power=10*np.log10(P/P0)
    im=p.pcolormesh(x,y,power,vmin=-30,vmax=0,cmap='magma',shading='nearest',rasterized=True)
    p.contour(x,y,power,levels=[-20.,-10.,-3.0103],colors=['#95BBD7','white',INK],linewidths=[.85,.95,1.22])
    p.scatter(0,0,marker='+',color=INK,s=67,lw=1.35)
    p.set(xlim=(-.86,.86),ylim=(-.86,.86),xticks=[-.8,-.4,0,.4,.8],yticks=[-.8,-.4,0,.4,.8],
          xlabel='朝 u 轴的偏角 (°)',ylabel='朝 v 轴的偏角 (°)')
    p.set_aspect('equal',adjustable='box')
    panel(p,'c','前向主瓣的二维角分布')
    x0,y0,w0,h0=p.get_position().bounds
    cbar=fig.add_axes([x0+w0+.008,y0,.011,h0])
    cb=fig.colorbar(im,cax=cbar,ticks=[-30,-20,-10,0])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2,pad=1,labelsize=8.7)
    cb.ax.set_title('dB',fontsize=9,pad=5)
    panel(cross,'d','两条剖面的半功率全宽')
    for j,col in enumerate((BLUE,RED)):
        cross.plot(c,db[j],color=col,lw=2.,ls='-' if j==0 else '--',
                   label=('u' if j==0 else 'v')+f' 向  {WID[j]:.3f}°')
    cross.axhline(-10*np.log10(2),color=MUTED,lw=.9,ls=':')
    cross.text(-.856,-2.1,'半功率',fontsize=9.,ha='left',color=INK)
    cross.set(xlim=(-.9,.9),ylim=(-30.,1.),xticks=[-.8,-.4,0,.4,.8],
              xlabel='相对于峰向的角度 (°)',ylabel='相对强度 (dB)')
    cross.legend(loc='lower center',fontsize=9.1,handlelength=1.8,borderaxespad=.6)
    cross.yaxis.set_major_locator(ticker.MultipleLocator(5))
    export(fig,'06_angles',axes=[top,r,p,cross],row_groups=[['a','b'],['c','d']],
           exemptions=[dict(panels=['a','b'],checks=['column'],
                     reason='Equal-radius polar axes are centered on the wider Cartesian plots below.')])


def space():
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig=plt.figure(figsize=(10.55,4.5))
    l=fig.add_axes([.012,.097,.47,.78],projection='3d',computed_zorder=False)
    r=fig.add_axes([.504,.097,.47,.78],projection='3d',computed_zorder=False)
    fig.text(.032,.925,'a   六面观测盒  ·  向外散射通量密度',weight='bold',fontsize=11.3)
    fig.text(.53,.925,'b   前向角分布  ·  单位立体角散射功率',weight='bold',fontsize=11.3)
    v = list(face_data(OUTPUT/'wave/fine'))
    peak = v[0][4].max()
    cmap = mpl.colormaps['inferno'].copy()
    cmap.set_under('#DBE6EF')
    norm=mpl.colors.Normalize(-60,0)
    for i,(tag,x0,y0,field,q,const) in enumerate(v):
        x,y=np.meshgrid(x0*.001,y0*.001)
        z=np.full_like(x,const*.001)
        X,Y,Z={'s':(x,y,z),'u':(z,x,y),'v':(x,z,y)}[tag[0]]
        colors=cmap(norm(10*np.log10(np.maximum(q/peak,1.e-60))))
        if i:
            idx=[(0,0),(0,-1),(-1,-1),(-1,0)]
            vertices=[(X[j],Y[j],Z[j]) for j in idx]
            assert np.all(q < peak*1.e-6)
            l.add_collection3d(Poly3DCollection([vertices],facecolors='#A6C1D5',edgecolors=MUTED,
                                               alpha=.17,linewidths=.65,zorder=1))
        else:
            l.plot_surface(X,Y,Z,facecolors=colors,shade=False,rstride=1,cstride=1,linewidth=0,
                           alpha=.62,antialiased=False,rasterized=True,zorder=3)
            for dim in (0,-1):
                for args in [(X[dim],Y[dim],Z[dim]),(X[:,dim],Y[:,dim],Z[:,dim])]:
                    l.plot(*args,c=MUTED,lw=.75,zorder=4)
    mesh=np.moveaxis(body(),-1,0)
    l.plot_wireframe(*mesh,rstride=5,cstride=7,color=OCHRE,lw=.77,zorder=5)
    l.scatter(*C,marker='D',s=35,c=GOLD,edgecolors='white',linewidths=.85,zorder=6)
    l.quiver([0.],[0.],[.92],[0],[0],[1.08],color=RED,linewidth=2.2,arrow_length_ratio=.25,zorder=5)
    l.text(0,0,2.68,'+s',color=RED,ha='center',weight='bold',zorder=6)
    for label,x,y in [('+u',1.051,.423),('−u',-.035,.6),('−v',.51,.135),('+v',.83,.73),('−s',.27,.105)]:
        l.text2D(x,y,label,ha='center',va='center',color=INK,weight='bold',transform=l.transAxes,zorder=6)
    l.set_axis_off()
    l.set(xlim=(-11,15),ylim=(-4,4),zlim=(-1.35,2.0))
    l.set_box_aspect((2.32,1.17,.93),zoom=1.055)
    l.view_init(34,-61)
    l.set_proj_type('ortho')
    cbax = fig.add_axes([.074,.125,.349,.024])
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm,cmap),cax=cbax,orientation='horizontal',extend='min',
                    ticks=[-60,-45,-30,-15,0])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2,pad=2)
    cb.ax.set_xlabel('相对前向面峰值 (dB)',fontsize=9,labelpad=1)
    fig.text(.25,.023,'橙色网面为局部体 1/e 轮廓，菱形定位体心 C。',ha='center',fontsize=9.2,color=MUTED)
    u,v,P=profile()
    r.plot_surface(u,v,np.where(P>=.001*P0,P,np.nan),cmap='viridis',vmin=0,vmax=P0,rstride=1,cstride=1,linewidth=0,
                         antialiased=False,rasterized=True,zorder=1)
    r.contour(u,v,P,levels=[.5*P0],colors=[RED],linewidths=[1.5],zorder=3)
    r.set(xticks=[-.8,-.4,0.,.4,.8],yticks=[-.8,-.4,0.,.4,.8],zticks=[0,1,2,3],
          xlim=(-1.,1.),ylim=(-1.,1.),zlim=(-.2,3.23))
    r.set_xlabel('u (°)',labelpad=7)
    r.set_ylabel('v (°)',labelpad=7)
    r.set_zlabel('W/sr',labelpad=-1)
    r.tick_params(pad=1.2,labelsize=8.6)
    r.set_box_aspect((1.25,1.25,.97),zoom=.98)
    r.view_init(27,-52)
    r.set_proj_type('ortho')
    r.grid(False)
    for ax in [r.xaxis,r.yaxis,r.zaxis]:
        ax.pane.set_visible(False)
    fig.text(.743,.039,'红线标出峰值一半处的角宽，横轴和纵轴均为偏角。',fontsize=9.2,color=MUTED,ha='center')
    export(fig,'07_space',axes=[l,r],row_groups=[['a','b']])


if __name__ == '__main__':
    for name in (sys.argv[1:] or ['angles','space']):
        {'angles':angles,'space':space}[name]()
