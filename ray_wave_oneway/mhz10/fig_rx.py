"""Ground footprints, receiving directions and phase-sensitive power and delay."""
import sys
import numpy as np
from scipy.interpolate import RectBivariateSpline
from .art import (plt, BLUE, TEAL, RED, INK, VIOLET, GOLD, MUTED, OUTPUT, GRID,
                  pair_legend, panel, axes_style, export, read_json)
from .diagnostics import csv_write
from .scene import PLANET, RX, META, fetch

D = OUTPUT/'receive/fine'
P = read_json(D/'power.json')
M = P['modes']
G = read_json(OUTPUT/'paths/fine/actual.json')
EXIT = read_json(OUTPUT/'paths/fine/exit_lobe.json')


def relative(path):
    llh=fetch(OUTPUT/path)['geodetic_deg_km']
    take=llh[:,2]<20.
    L=llh[take]
    az,_,rad=PLANET.inv(np.full(len(L),RX[1]),np.full(len(L),RX[0]),L[:,1],L[:,0])
    return np.column_stack((rad*np.sin(np.radians(az)),rad*np.cos(np.radians(az)),1000.*L[:,2]))


def ground():
    f,axs=plt.subplots(2,2,figsize=(10.65,7.35))
    f.subplots_adjust(left=.085,right=.973,top=.916,bottom=.095,wspace=.288,hspace=.508)
    a,b,c,d=axs.flat
    panel(a,'a','末段下行路径与固定 RX')
    panel(b,'b','以固定 RX 为中心的地面落点')
    panel(c,'c','固定 RX 处的到达角谱')
    panel(d,'d','沿两主峰连线的接收功率')
    for ax in (a,b,c,d):
        ax.tick_params(direction='out')
    rays=[('rays/case1.npz',BLUE,'-',3.2,'案例 1  分层背景'),('paths/fine/case2.npz',RED,'-',3.2,'案例 2  泡与局部体'),
          ('paths/fine/scatter_O.npz',VIOLET,'--',1.8,'局部体差分谱峰'),
          ('paths/fine/connected_O_difference.npz',TEAL,'--',1.8,'局部体散射连至 RX')]
    for path,col,style,lw,label in rays:
        q=relative(path)
        ok=q[:,1]>-30.e3
        a.plot(q[ok,1]/1.e3,q[ok,2]/1.e3,color=col,ls=style,lw=lw,label=label)
    a.set(xlim=(-24.,2.),ylim=(-.25,12.),xlabel='相对 RX 的北向位置 (km)',ylabel='高度 (km)',
          xticks=[-20,-15,-10,-5,0])
    a.scatter([0],[0],marker='s',c=INK,s=32,clip_on=False,zorder=5)
    a.text(.75,1.18,'RX',weight='bold',ha='center',fontsize=9.1)
    a.legend(loc='upper right',ncol=1,fontsize=8.9,columnspacing=.7,labelspacing=.35,handlelength=2.)
    a.text(-21,1.35,f"案例 2 落点距 RX  {G['case2_tail']['separation_m']/1000:.3f} km",color=RED,fontsize=9.15)
    x,y=np.meshgrid(np.linspace(-6.3,6.3,361),np.linspace(-6.1,1.23,211))
    b.pcolormesh(x,y,np.exp(-(x*x+y*y)/25.),cmap='Blues',vmin=0,vmax=1.,alpha=.22,
                 shading='nearest',rasterized=True)
    b.contour(x,y,x*x+y*y,levels=[25.],colors=[BLUE],linewidths=[.93],linestyles='--')
    b.scatter(0,0,c=INK,marker='s',s=42)
    b.text(.42,-.16,'固定 RX',color=INK,weight='bold')
    b.text(-3.91,-1.9,'接收场幅',color=BLUE,fontsize=9.3)
    b.text(-3.91,-2.49,'1/e 半径  5 km',color=BLUE,fontsize=9.3)
    for q,col,lab,pos in [(EXIT['ground'],VIOLET,'出窗差分谱峰',(-.24,-2.51)),
                          (G['case2_tail'],RED,'案例 2 代表路径',(.24,-5.68))]:
        uv=np.array([q['east_m'],q['north_m']])*.001
        b.scatter(*uv,s=46,marker='D' if col==VIOLET else 'o',c=col,edgecolors='white',zorder=4)
        b.annotate(lab+f"  {q['separation_m']*.001:.3f} km",xy=uv,xytext=pos,ha='left',
                   va='center',color=col,fontsize=9.2,arrowprops=dict(arrowstyle='-',lw=.9,color=col,shrinkB=5))
    b.set(xlim=(-6.3,6.3),ylim=(-6.1,1.23),xlabel='东向距离 (km)',ylabel='北向距离 (km)',
          xticks=np.arange(-6,7,2),yticks=[-6,-4,-2,0])
    L=fetch(D/'look.npz')
    az,el=L['az'],L['el']
    peaks=np.array([[M[k]['az_deg'],M[k]['el_deg']] for k in ['case1','case2']])
    slope=(peaks[1,0]-peaks[0,0])/(peaks[1,1]-peaks[0,1])
    t=np.linspace(24.26,25.12,501)
    q1=peaks[0,0]+(t-peaks[0,1])*slope
    cuts=[]
    for j,(key,col,sty) in enumerate((('case1',BLUE,'-'),('case2',RED,'--'))):
        z=L[key]/M[key]['peak_W']
        c.contour(az,el,z,levels=[.1,.5],colors=[col],linewidths=[.8,2.1],linestyles=sty)
        c.scatter(*peaks[j],color=col,marker='o' if j==0 else 'D',s=35,zorder=4)
        ans=RectBivariateSpline(el,az,L[key],kx=5,ky=5)
        curve=1.e3*ans.ev(t,q1)
        assert abs(curve.max()/1.e3-M[key]['peak_W'])<1.e-6
        cuts.append(curve)
        d.plot(t,curve,c=col,lw=2.15,ls=sty,label='案例 '+str(1+j))
        d.scatter(peaks[j,1],1.e3*M[key]['peak_W'],s=37,c=col,zorder=5)
    sel=(t>24.295)&(t<25.09)
    c.plot(q1[sel],t[sel],c=INK,lw=.87,ls=':',zorder=1)
    c.set(xlim=(179.75,180.57),ylim=(24.275,25.125),xticks=[179.9,180.1,180.3,180.5],
          yticks=[24.4,24.6,24.8,25.],xlabel='来波方位角 (°)',ylabel='来波仰角 (°)')
    c.text(179.813,25.01,'案例 2',color=RED,fontsize=9.4)
    c.text(180.506,24.34,'案例 1',color=BLUE,fontsize=9.4,ha='right')
    c.ticklabel_format(axis='both',style='plain',useOffset=False)
    d.set(xlim=(24.26,25.12),ylim=(0.,52.),xlabel='沿剖面的来波仰角 (°)',ylabel='接收功率 (mW)',
          xticks=[24.3,24.5,24.7,24.9,25.1])
    d.legend(loc='upper right',fontsize=9.)
    d.plot([peaks[0,1]]*2,[0,M['case1']['peak_W']*1.e3],lw=.9,color=MUTED,ls=':')
    d.scatter(peaks[0,1],1.e3*M['case2']['fixed_W'],s=54,c='white',marker='s',edgecolors=RED,lw=1.55,zorder=6)
    d.annotate(f"固定方向\n{1.e3*M['case2']['fixed_W']:.2f} mW",xy=(peaks[0,1],1.e3*M['case2']['fixed_W']),
               xytext=(24.37,32.5),ha='center',va='center',color=INK,fontsize=9.,
               arrowprops=dict(arrowstyle='-',color=INK,lw=.9,shrinkB=4))
    d.text(24.774,42.,f"{M['case2']['peak_W']*1000:.2f}",color=RED,fontsize=9.2)
    d.text(24.60,47.6,f"{M['case1']['peak_W']*1000:.2f}",color=BLUE,ha='right',fontsize=9.2)
    csv_write('RX_angle_cut.csv',['az_deg','el_deg','case1_mW','case2_mW'],zip(q1,t,*cuts))
    csv_write('RX_angular_response.csv',['az_deg','el_deg','case1_W','B_W','case2_W'],
        zip(*(x.ravel() for x in (*np.meshgrid(az,el),L['case1'],L['B'],L['case2']))))
    export(f,'08_receiver')


def effects():
    R=read_json(D/'delay.json')
    X=fetch(D/'transfer.npz')
    q=R['channels']
    f,axs=plt.subplots(2,2,figsize=(10.65,7.1))
    f.subplots_adjust(left=.097,right=.966,top=.914,bottom=.105,wspace=.318,hspace=.535)
    a,b,c,d=axs.flat
    panel(a,'a','端到端损耗与接收方向')
    panel(b,'b','泡内局部体对接收功率的贡献')
    panel(c,'c','同一发射方向下的时间变化')
    panel(d,'d','固定 RX 合成信号的扫频相位')
    losses=[M['case1']['loss_dB'],-10*np.log10(M['case2']['peak_W']),M['case2']['loss_dB']]
    a.bar([0,1,2],losses,
          color=(BLUE,TEAL,RED),width=.55)
    a.set(xticks=[0,1,2],xticklabels=['案例 1\n固定','案例 2\n峰向诊断','案例 2\n固定'],
          ylabel='模式损耗 (dB)',ylim=(0,18.8),yticks=[0,4,8,12,16],xlim=(-.6,2.6))
    for i,v in enumerate(losses):
        a.text(i,v+.58,f'{v:.3f}',ha='center',weight='bold',fontsize=9.7)
    vals=1.e6*np.array([P['local'][k] for k in ('scatter_difference_W','cross_W','total_change_W')])
    b.bar([0,1,2],vals,color=(TEAL,VIOLET,RED),width=.56)
    b.axhline(0,color=MUTED,lw=.8)
    b.set(xticks=[0,1,2],xticklabels=['差分场功率','交叉项','净变化'],
          ylabel='接收功率变化 (μW)',ylim=(-99,33),yticks=[-80,-60,-40,-20,0,20],xlim=(-.6,2.6))
    for i,v in enumerate(vals):
        b.text(i,v+3*np.sign(v),f'{v:+.2f}',ha='center',va='bottom' if v>0 else 'top',weight='bold',fontsize=9.7)
    times=np.array([R['representative_case2_s']-R['representative_case1_s'],q['integrated_change']['fit_s']])*1.e6
    c.barh([1,0],times,height=.46,color=(BLUE,RED))
    c.axvline(0,color=MUTED,lw=.8)
    c.set(yticks=[1,0],yticklabels=['各自落点','固定 RX'],xlim=(-19.4,8.25),ylim=(-.57,1.64),
          xticks=[-15,-10,-5,0,5],xlabel='案例 2 减案例 1 (μs)')
    for y,v in enumerate(times[::-1]):
        c.text(v+np.sign(v)*.38,y,f'{v:+.3f}',color=INK,weight='bold',fontsize=9.45,
               ha='left' if v>0 else 'right',va='center')
    de=X['offset_Hz']
    ratio=X['C']/X['A']
    phase=np.angle(ratio/ratio[de==0][0])*1.e3
    rate=2*np.pi*q['integrated_change']['fit_s']
    d.plot(de*.001,rate*de*1.e3,color=RED,lw=1.9,label='相位斜率')
    d.scatter(de*.001,phase,s=29,edgecolor='white',facecolor=RED,lw=.7,zorder=4,label='复传函差相位')
    d.set(xlim=(-2.2,2.2),ylim=(-48,48),xticks=[-2,-1,0,1,2],
          xlabel='相对 10 MHz 的频偏 (kHz)',ylabel='去中心相位后的差相位 (mrad)')
    d.legend(loc='upper left',fontsize=8.95)
    d.text(2.,-34.,f'斜率对应  {times[1]:+.3f} μs',color=RED,ha='right',fontsize=9.65,weight='bold')
    csv_write('frequency_response.csv',['frequency_Hz','A_real','A_imag','B_real','B_imag','C_real','C_imag',
              'window_ratio_real','window_ratio_imag','relative_phase_C_to_A_mrad'],
              zip(de+10000000,*[y for z in [X['A'],X['B'],X['C'],X['window_ratio']] for y in (z.real,z.imag)],phase))
    export(f,'09_power_delay')


if __name__ == '__main__':
    for name in (sys.argv[1:] or ['ground','effects']):
        {'ground':ground,'effects':effects}[name]()
