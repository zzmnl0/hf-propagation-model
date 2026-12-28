"""Plot the paired +s fields and their local interference, using the stored face grid."""
import numpy as np
from scipy.integrate import simpson

from .art import BLUE, RED, VIOLET, TEAL, MUTED, INK, axes_style, export, panel, plt, read_json
from .bubble_pe import ROOT
from .diagnostics import csv_write
from .link import fetch


def main():
    data=fetch(ROOT/'faces/pe.npz')
    info=read_json(ROOT/'faces/pe.json')['tests']['sampling']['faces']['s+']
    u,v=[data['s+_'+key+'_km'] for key in 'xy']
    A,B,D,X=[1e9*data['s+_'+key+'_W_m2'] for key in ('A','B','delta','cross')]
    net=B-A
    np.testing.assert_allclose(net,D+X,atol=2.e-12)
    peak=max(abs(net.min()),net.max())
    bound=np.ceil(peak)
    def integral(f):
        return simpson(simpson(f,x=u,axis=-1),x=v)
    vals=np.array([integral(q) for q in [A,B,net,D,X]])
    np.testing.assert_allclose(vals[[0,1,3,4]],np.array([info[k] for k in
        ('A_net_W','B_net_W','differential_net_W','cross_net_W')])*1000,atol=1.e-10)
    fig,ax=plt.subplots(2,3,figsize=(13.0,7.65))
    fig.subplots_adjust(left=.063,right=.95,bottom=.139,top=.882,wspace=.48,hspace=.52)
    names=['无泡 A','带泡 B','净变化  B 减 A','差分场自身','相干交叉项']
    for i,(q,lim) in enumerate(zip((A,B,net,D,X),(24,24,bound,50,50))):
        b=ax.flat[i]
        signed=i in (2,4)
        lo=-lim if signed else 0.
        im=b.pcolormesh(u,v,q,cmap='RdBu_r' if signed else 'viridis',
                        vmin=lo,vmax=lim,shading='nearest',rasterized=True)
        b.set(xlim=(-10,10),ylim=(-9,9),xticks=[-10,-5,0,5,10],yticks=[-8,-4,0,4,8],
              xlabel='u (km)',ylabel='v (km)')
        panel(b,'abcde'[i],names[i]+f'    {vals[i]:+.3f} mW'.replace('-','−'))
        bar=fig.colorbar(im,cax=b.inset_axes([1.035,0,.047,1]),ticks=np.linspace(lo,lim,5))
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8.5,pad=3,length=2.5)
        if i!=2:
            b.contour(u,v,q,[q.min()*.5 if signed else q.max()*.5],colors='white',linewidths=.9)
    b=ax[1,2]
    panel(b,'f','通过差分场峰值的横切线')
    j,k=np.unravel_index(np.argmax(D),D.shape)
    for q,name,c in [(D,'差分场自身',VIOLET),(X,'交叉项',RED),(net,'净变化',TEAL)]:
        b.plot(u,q[j],lw=2.05,c=c,label=name)
    axes_style(b,'y')
    b.axvline(u[k],ymax=.82,ls=':',lw=1.2,c=INK)
    b.set(xlim=(-10,10),xticks=[-10,-5,0,5,10],ylim=(-53,70),yticks=[-40,-20,0,20,40],
          xlabel='u (km)',ylabel='法向通量 (nW/m²)')
    b.legend(loc='upper center',ncol=3,fontsize=8.4,handlelength=1.,columnspacing=.82)
    fig.text(.063,.952,'下游截面上的能量重分布',fontsize=15,weight='bold')
    fig.text(.95,.952,'色条单位  nW/m²      /      标题列出截面积分功率',ha='right',fontsize=10.6,color=MUTED)
    fig.text(.063,.035,'a、b、d、e 的白线为各自主峰幅值的 50%，c 中红色为增强、蓝色为减弱。',fontsize=10,color=MUTED)
    fig.text(.95,.035,f'f 取 v = {v[j]:+.3f} km，虚线位于 u = {u[k]:+.3f} km。'.replace('-','−'),ha='right',fontsize=10,color=MUTED)
    print('integrals mW',vals,'at peak',u[k],v[j],D[j,k],X[j,k],net[j,k],
          'net extremes',net.min(),net.max(),'gain loss',integral(net.clip(min=0)),integral(net.clip(max=0)))
    csv_write('bubble_front.csv',['u_km','v_km','A_nW_m2','B_nW_m2','difference_nW_m2','cross_nW_m2','net_nW_m2'],
              zip(*(q.ravel() for q in (*np.meshgrid(u,v),A,B,D,X,net))))
    export(fig,'bubble_balance',axes=ax.ravel(),row_groups=[list('abc'),list('def')])


if __name__=='__main__':
    main()
