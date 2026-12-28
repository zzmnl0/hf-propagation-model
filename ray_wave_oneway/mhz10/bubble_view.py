"""Offline Plotly views of the paired 10 MHz field-aligned bubble experiment."""
import argparse
import json

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.utils import PlotlyJSONEncoder

from utils import enu_basis_wgs84
from .art import REPORT, OUTPUT, INK, MUTED, RED, BLUE, TEAL, GOLD, VIOLET, mpl
from .scene import (BUBBLE, PLANET, RANGE, bubble_surface, ecef_to_geodetic, env_slice, fetch,
                    latlon, xyz)
from .view3d import CB, COLOR, axes_glyph, line, mark, scene, shell, wireframe

ROOT = OUTPUT/'bubble'
FACES = {'s+': '+s 下游面', 's-': '−s 上游面', 'u-': '−u 侧面',
         'u+': '+u 侧面', 'v-': '−v 侧面', 'v+': '+v 侧面'}
PAIRED = 'A 组无泡，B 组加入平滑场向耗减泡。'
MAIN_LINES = {'A': 'A · 无泡背景主路径', 'B': 'B · 含泡混合主路径'}
# Symbols and colours match the panels of bubble_connection.
BRANCHES = {
    'total_peak': ('B', 'B₁ · 总场最强出射', GOLD, 'dash', 'diamond'),
    'total_connected': ('B', 'B_RX · 总场到站', BLUE, 'solid', 'circle'),
    'difference_peak': ('D', 'D₁ · 差分场主路径', VIOLET, 'solid', 'circle'),
    'difference_connected': ('D', 'D_RX · 差分场到站', TEAL, 'dash', 'square'),
}


def section_points(center, basis, u, v):
    return center + np.asarray(u)[..., None]*basis[..., 0, :] + np.asarray(v)[..., None]*basis[..., 1, :]


def even_indices(n, stride):
    return np.unique(np.r_[np.arange(0, n, stride), n-1])


def read_paths(data):
    paths = {}
    for case,suffix in [('A','_A'),('B','')]:
        path = fetch(ROOT/f'path/hybrid{suffix}.npz')
        energy = fetch(ROOT/f'path/energy{suffix}.npz')
        stats = json.loads((ROOT/f'path/summary{suffix}.json').read_text(encoding='utf-8'))
        np.testing.assert_array_equal(np.unique(path['segment']),[0,1,2])
        np.testing.assert_allclose(energy['s_km'],data['s_km'],rtol=0.,atol=2.e-10)
        np.testing.assert_allclose(path['trajectory_ecef_km'][path['segment']==1],energy['corrected_km'],rtol=0.,atol=2.e-10)
        np.testing.assert_allclose(path['trajectory_ecef_km'][-1],stats['end']['end_ecef_km'],rtol=0.,atol=2.e-10)
        paths[case]=(path,stats)
    return paths


def distance_label(metres):
    if metres>=1000.:
        return f'{metres*.001:.3f} km'
    if metres<.01:
        return f'{metres*1000.:.4g} mm'
    return f'{metres:.4g} m'


def landing_separation(paths):
    a,b=(paths[case][0]['geodetic_deg_km'][-1] for case in 'AB')
    return float(PLANET.inv(a[1],a[0],b[1],b[0])[2])


def power_label(watts, *, signed=False):
    if watts==0.:
        return '0 W'
    for scale,unit in ((1.,'W'),(1.e3,'mW'),(1.e6,'μW'),(1.e9,'nW'),(1.e12,'pW'),(1.e15,'fW')):
        if abs(watts)*scale>=1. or unit=='fW':
            value=f'{watts*scale:+.5g}' if signed else f'{watts*scale:.5g}'
            return f'{value.replace("-","−")} {unit}'


def geometry(data):
    center = data['origin_km']
    bubble = np.asarray(BUBBLE['center_ecef_km'])
    p = int(np.linalg.norm(center-bubble, axis=1).argmin())
    frame = enu_basis_wgs84(*ecef_to_geodetic(center[p])[:2])
    transform = lambda x: (x-center[p])@frame
    span = [[-215.,215.],[-690.,780.],[-325.,235.]]
    s = scene(['东 (km)','北 (km)','天 (km)'],span,np.ptp(span,axis=1)*.00191,(1.71,-.73,.57))
    return transform, frame, p, s


def bubble_layers(transform, *, opacity=.23, line_opacity=.72):
    foam=transform(xyz(latlon(*np.moveaxis(bubble_surface(),-1,0))))
    surface=shell(foam,'场向泡 · 2.5% 耗减面',TEAL)
    surface.update(opacity=opacity,legendgroup='bubble',
                   hovertemplate='相对无泡背景的电子密度耗减 2.5%<extra></extra>')
    grid=wireframe(foam,'场向泡网格',TEAL,6)
    grid.update(opacity=line_opacity,legendgroup='bubble')
    return [surface,grid]


def medium(transform, *, ground=False):
    r = np.linspace(0.,RANGE,157)
    h = np.linspace(56.,345.,135)
    x, z = np.meshgrid(r,h)
    q = transform(xyz(latlon(x,0.,z)))
    colors = [[i/24,mpl.colors.to_hex(mpl.colormaps['rainbow'](i/24))] for i in range(25)]
    traces = [go.Surface(x=q[...,0],y=q[...,1],z=q[...,2],surfacecolor=env_slice(r,h),
        colorscale=colors,cmin=0,cmax=11.2,lighting=COLOR,opacity=.50,
        colorbar=dict(**CB,title='Nₑ<br>10¹¹ m⁻³'),showlegend=True,name='无泡电子密度剖面',
        hovertemplate='背景电子密度 %{surfacecolor:.3f} × 10¹¹ m⁻³<extra></extra>')]
    if ground:
        x,y = np.meshgrid(np.linspace(0.,RANGE,103),np.linspace(-145.,145.,15))
        q = transform(xyz(latlon(x,y,0.)))
        floor = shell(q,'WGS84 地表','#C2DAE7')
        floor.update(opacity=.46,hoverinfo='skip',hovertemplate=None)
        traces.insert(0,floor)
    return [*traces,*bubble_layers(transform)]


def cube_wire(data, widths, transform, p):
    u,v = widths
    center, basis = data['origin_km'], data['basis']
    j = even_indices(len(center),16)
    corners = [(-u,-v),(u,-v),(u,v),(-u,v),(-u,-v)]
    curves = [section_points(center[j],basis[j],a,b) for a,b in corners[:4]]
    slices = np.unique(np.r_[0,p,len(center)-1])
    for k in slices:
        curves.append(np.array([section_points(center[k],basis[k],a,b) for a,b in corners]))
    curve = np.vstack([np.vstack([transform(r),[np.nan]*3]) for r in curves])
    start,stop=data['s_km'][[0,-1]]
    tr = line(curve,f'共同截面管 · A 射线弧长 {start:g}–{stop:g} km',VIOLET,3.5)
    tr.update(legendgroup='common-tube',hovertemplate=f'共同截面<br>−{u:g} ≤ u ≤ {u:g} km，−{v:g} ≤ v ≤ {v:g} km<extra></extra>')
    return tr


def gaussian_tube(data, transform):
    j = even_indices(len(data['s_km']),24)
    cov = data['A_curvature_rad_m2'][j].imag
    values, rotation = np.linalg.eigh(cov)
    assert values.min()>0.
    t = np.linspace(0.,2*np.pi,51)
    circ = np.stack([np.cos(t),np.sin(t)],-1)
    offset = np.einsum('nai,ni,qi->nqa',rotation,np.sqrt(2./values),circ)
    test = np.einsum('nqi,nij,nqj->nq',offset,cov,offset)
    np.testing.assert_allclose(test,2.,atol=1e-12)
    uv = (data['A_center_m'][j,None,:]+offset)*.001
    q = section_points(data['origin_km'][j,None,:],data['basis'][j,None,:,:],uv[...,0],uv[...,1])
    beam = shell(transform(q),'A 参考照明束 · 场幅 1/e',GOLD)
    beam.update(opacity=.57,hovertemplate='无泡参考束的场幅 1/e 包络<extra></extra>')
    return beam


def annotate(q,text,ax=44,ay=-25,color=INK):
    return dict(x=q[0],y=q[1],z=q[2],text=text,showarrow=True,ax=ax,ay=ay,arrowhead=0,
                arrowwidth=1.2,arrowcolor=color,bgcolor='rgba(255,255,255,.9)',borderpad=2,
                font=dict(size=12,color=color))


def geodetic_hover(i=0):
    return (f'大地纬度 %{{customdata[{i}]:.6f}}°，大地经度 %{{customdata[{i+1}]:.6f}}°'
            f'<br>大地高 %{{customdata[{i+2}]:.3f}} km')


def path_view(data,widths,paths,reference):
    transform, enu, p, s = geometry(data)
    traces = medium(transform,ground=True)
    distances={}
    for case,medium_name,c,w,dash in [('A','无泡',INK,8,'solid'),('B','含泡',RED,6,'dash')]:
        path,stats=paths[case]
        q=transform(path['trajectory_ecef_km'])
        interfaces=np.flatnonzero(np.diff(path['segment']))
        ix=np.unique(np.r_[even_indices(len(q),21),interfaces,interfaces+1])
        stages=np.array(['AH3D 入射段',f'{medium_name}总场能流线 · 前向 O 模 PE','按出射位置与相位梯度接续 AH3D'])
        lab=MAIN_LINES[case]
        tr=line(q[ix],lab,c,w,dash)
        tr.update(legendgroup=case,text=stages[path['segment'][ix]],
                  customdata=np.c_[path['path_km'][ix],path['geodetic_deg_km'][ix]],
                  hovertemplate=('<b>%{fullData.name}</b><br>%{text}<br>三维弧长 %{customdata[0]:.3f} km<br>'
                                 +geodetic_hover(1)+'<extra></extra>'))
        distances[case]=distance_label(stats['end']['separation_m'])
        endpoint=mark(q[-1],f'{case} 主路径回地',c,'circle-open',text=False)
        endpoint.update(legendgroup=case,customdata=path['geodetic_deg_km'][-1:],
                        hovertemplate=f'{case} 主路径回地<br>距固定 RX {distances[case]}<br>'
                        +geodetic_hover()+'<extra></extra>')
        traces.extend([tr,endpoint])
    for ray,name,color in [(reference,'无泡 AH · 定义 RX',MUTED),
                           (fetch(OUTPUT/'rays/bubble_only.npz'),'含泡 AH · 几何参考',VIOLET)]:
        j=even_indices(len(ray['path_km']),32)
        tr=line(transform(ray['trajectory_ecef_km'][j]),name,color,4,'dot','legendonly')
        tr.update(customdata=ray['geodetic_deg_km'][j],
                  hovertemplate=f'<b>{name}</b><br>全程 AH3D 几何射线<br>'+geodetic_hover()+'<extra></extra>')
        traces.append(tr)
    traces.extend([cube_wire(data,widths,transform,p),gaussian_tube(data,transform)])
    pa = transform(data['origin_km'][p])
    directions = data['basis'][p]@enu
    span = [s[k+'axis']['range'] for k in 'xyz']
    ratio = [s['aspectratio'][k] for k in 'xyz']
    desc = ['+u · 平行输运的横轴','+v · s × u','+s · A 的能流切向']
    traces+=axes_glyph(pa,95.*directions,desc,ratio,span,group='Pₐ 处局部三轴')
    end = transform(data['origin_km'][[0,-1]])
    b,b_stats=paths['B']
    azel = b['geodetic_deg_km'][:,2]
    turn = transform(b['trajectory_ecef_km'][int(azel.argmax())])
    tx, rx = transform(reference['trajectory_ecef_km'][[0,-1]])
    start,stop = data['s_km'][[0,-1]]
    points = [tx,rx,*end,pa,turn]
    label = ['TX 25°','固定 RX',f'入射截面 {start:g} km',f'出射截面 {stop:g} km',
             f'Pₐ · {data["s_km"][p]:.2f} km',f'B 转折 · {b_stats["turning_km"]:.3f} km']
    geo=np.vstack((reference['geodetic_deg_km'][[0,-1]],ecef_to_geodetic(data['origin_km'][[0,-1,p]]),
                   b['geodetic_deg_km'][int(azel.argmax())]))
    for q,tag,clr,g in zip(points,label,(INK,INK,VIOLET,VIOLET,GOLD,RED),geo):
        point=mark(q,tag,clr,'square' if clr in [INK,VIOLET] else 'circle',text=False)
        point.update(customdata=g[None,:],hovertemplate=f'{tag}<br>'+geodetic_hover()+'<extra></extra>')
        traces.append(point)
    offsets = [(-30,-18),(30,-17),(-55,33),(47,31),(-68,-47),(58,-43)]
    s['annotations'] = [annotate(q,t,*xy,color) for q,t,xy,color
                        in zip(points,label,offsets,(INK,INK,VIOLET,VIOLET,INK,RED))]
    separation=distance_label(landing_separation(paths))
    caption = ('深蓝实线 A 和橙红虚线 B 分别是无泡与含泡的全程主路径。'
               '两条线从 TX 出发，在紫色截面管内跟随各自的总场能流，出窗后由位置和相位梯度接续 AH3D。'
               'B 包含泡体对前向 O 模的折射和散射影响。图例可另开两条 AH 几何参考射线。'
               f'固定 RX 设在无泡 AH 的落点。A、B 分别在距 RX {distances["A"]} 和 {distances["B"]} 处回地。'
               f'A、B 两个落点的 WGS84 地表测地线距离为 {separation}。'
               '彩虹剖面为透明度 50% 的无泡电子密度，绿色网面为泡体 2.5% 耗减面。金色面为无泡参考束的场幅 1/e 包络。'
               '东、北、天坐标以 Pₐ 为原点。天向坐标为相对 Pₐ 的位移，WGS84 椭球高见轨迹悬停读数。')
    return traces,s,caption


def signed_flux(q, peak):
    return np.sign(q)*np.log10(1.+abs(q)/(peak*1.e-6))


def max_map(data, key, peak):
    x,y = [data[key+k] for k in ('_x_km','_y_km')]
    q = data[key+'_delta_W_m2']
    e = data[key+'_electric_V_m']
    assert q.shape==e.shape==(len(y),len(x)) and np.max(abs(q))<=peak*(1+1.e-12)
    return x,y,q,e


def face_grid(key,x,y,data,widths):
    X,Y = np.meshgrid(x,y)
    if key[0]=='s':
        j = -1 if key[1]=='+' else 0
        s = np.full_like(X,data['s_km'][j])
        uv = X,Y
        q = section_points(data['origin_km'][j],data['basis'][j],*uv)
    else:
        i = 'uv'.index(key[0])
        coord = np.full_like(X,(1 if key[1]=='+' else -1)*widths[i])
        uv = [coord,Y] if i==0 else [Y,coord]
        s = X
        j = np.searchsorted(data['s_km'],x)
        np.testing.assert_allclose(data['s_km'][j],x,atol=1.e-11,rtol=0)
        q = section_points(data['origin_km'][j][None,:,:],data['basis'][j][None,:,:,:],*uv)
    return q,np.stack([s,*uv],axis=-1)


def face_view(data,widths,report,maps):
    transform, _, p, s = geometry(data)
    traces = [*bubble_layers(transform,opacity=.10,line_opacity=.52),cube_wire(data,widths,transform,p)]
    test = report['tests']['sampling']['faces']
    peak = max(max(m['flux_peak_in_W_m2'],m['flux_peak_out_W_m2']) for m in test.values())
    edge = float(signed_flux(peak,peak))
    v = peak*np.r_[-1.,-1.e-2,-1.e-4,0.,1.e-4,1.e-2,1.]
    cb = dict(**CB,title='法向差分通量<br>nW/m²',tickvals=signed_flux(v,peak),ticktext=[f'{t:.3g}' for t in v*1e9])
    for key,name in FACES.items():
        x,y,q,e = max_map(maps,key,peak)
        iy,ix = np.unravel_index(abs(q).argmax(),q.shape)
        j = np.unique(np.r_[even_indices(len(x),2),ix])
        i = np.unique(np.r_[even_indices(len(y),2),iy])
        x,y,q,e = x[j],y[i],q[np.ix_(i,j)],e[np.ix_(i,j)]
        pos,coords = face_grid(key,x,y,data,widths)
        a,b,c = np.moveaxis(transform(pos),-1,0).astype(np.float32)
        custom = np.concatenate([coords,np.stack([q*1e9,e*1e3],-1)],-1).astype(np.float32)
        net = test[key]['differential_net_W']
        traces.append(go.Surface(x=a,y=b,z=c,surfacecolor=signed_flux(q,peak).astype(np.float32),
                      colorscale='RdBu_r',cmin=-edge,cmax=edge,lighting=COLOR,
                      colorbar=cb,showscale=key=='s+',showlegend=True,opacity=.85 if key[0]=='s' else .54,
                      name=f'{name} · 净 {power_label(net,signed=True)}',customdata=custom,
                      hovertemplate='<b>%{fullData.name}</b><br>sₐ %{customdata[0]:.2f} km'
                      '<br>u %{customdata[1]:.2f} km，v %{customdata[2]:.2f} km'
                      '<br>法向差分通量 %{customdata[3]:+.5g} nW/m²'
                      '<br>差分电场幅值 %{customdata[4]:.5g} mV/m<extra></extra>'))
    s['camera']['eye']=dict(x=1.59,y=-.48,z=.83)
    s['annotations']=[annotate(transform(data['origin_km'][k]),t,*offset,VIOLET)
                      for k,t,offset in ((0,'−s 上游',(-48,20)),(-1,'+s 下游',(56,18)))]
    s['xaxis']['range']=[-75.,75.]
    s['yaxis']['range']=[-410.,465.]
    s['zaxis']['range']=[-175.,94.]
    s['aspectratio']=dict(zip('xyz',np.ptp([s[k+'axis']['range'] for k in 'xyz'],axis=1)*.0022))
    biggest=power_label(test['s+']['differential_out_W'])
    caption=('六个面沿共同截面管的实际三维几何布置。绿色网面为场向泡 2.5% 耗减面，图例可联动隐藏网线和浅色半透明面。'
             '东、北、天坐标仍以 Pₐ 为原点，天向为相对位移，射线的 WGS84 椭球高见全程视图的轨迹悬停。'
             '以两臂的前向 O 模全势 PE 复场重建电磁场差 ΔE、ΔH，再求差分功率通量在各面外法向上的投影。'
             f'颜色以 nW/m² 读数，红为向外，蓝为向内，按符号对数着色。+s 面向外积分 {biggest}。'
             '主束相位和方向改变可使差分通量大于任一主束，合成功率变化还包括相干交叉项。'
             '图例可逐面切换，面内读数可通过悬停查看。'
             '进入“下游面”可在物理 u–v 坐标中检视该面的亮区。')
    return traces,s,caption


def front_view(report,maps):
    summary=report['tests']['sampling']['faces']['s+']
    peak=summary['flux_peak_out_W_m2']
    x,y,q,e = max_map(maps,'s+',max(peak,summary['flux_peak_in_W_m2']))
    X,Y = np.meshgrid(x,y)
    data=[go.Surface(x=X,y=Y,z=q*1e9,surfacecolor=e*1e3,lighting=COLOR,colorscale='Inferno',
                    colorbar=dict(**CB,title='差分场幅值<br>mV/m'),
                    name='+s 面',showlegend=False,
                    hovertemplate='u %{x:.3f} km，v %{y:.3f} km<br>法向差分通量 %{z:.5f} nW/m²'
                    '<br>差分电场幅值 %{surfacecolor:.5f} mV/m<extra></extra>')]
    s=scene(['u (km)','v (km)','通量 (nW/m²)'],[[x[0],x[-1]],[y[0],y[-1]],[min(0.,q.min())*1.06e9,peak*1.06e9]],
            (1.16,1.12,.76),(1.41,-1.46,.83))
    im = np.unravel_index(q.argmax(),q.shape)
    s['annotations'] = [annotate([x[im[1]],y[im[0]],q[im]*1e9],
                                f'峰值 {q[im]*1e9:.4f} nW/m²',55,-23)]
    caption=(f'共同截面 sₐ = {report["section_km"][-1]:g} km 处的 +s 面。水平轴为面内空间坐标，'
             '竖轴为法向差分通量（nW/m²），颜色给出同点差分电场幅值。两组场均来自各自的前向 O 模全势 PE 计算。')
    return data,s,caption


def uv_direction(az,el):
    a,e = np.deg2rad(az),np.deg2rad(el)
    return np.stack([np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)],-1)


def relative_db(power, reference):
    return 10.*np.log10(np.maximum(power/reference,1.e-300))


def angles_view(d,report):
    p = float(d['peak'])
    a,e = np.meshgrid(d['map_az'],d['map_el'])
    q = uv_direction(a,e)
    power = d['globe'].sum(-1)
    values = np.maximum(relative_db(power,p),-60.)
    support = np.stack([a,e,power],-1)
    traces = [go.Surface(x=q[...,0],y=q[...,1],z=q[...,2],surfacecolor=values,customdata=support,
        cmin=-60.,cmax=0.,colorscale='Viridis',opacity=.36,lighting=COLOR,
        showscale=True,showlegend=True,name='5° 全天球采样',colorbar=dict(**CB,title='相对峰值<br>dB'),
        hovertemplate='经向角 %{customdata[0]:+.1f}°、纬向角 %{customdata[1]:+.1f}°'
        '<br>角强度 %{customdata[2]:.4g} W/sr<extra></extra>')]
    # The guide set contains the narrow-lobe directions missed by the 5-degree overview grid.
    guides = d['path_power'].sum(-1)
    guide_db=relative_db(guides,p)
    keep = guide_db>=-60.
    off_axis=uv_direction(*d['path_dir'].T)[:,2]<np.cos(np.deg2rad(30.))
    distant=np.flatnonzero(keep&off_axis)
    side_note=''
    if len(distant):
        idx=distant[np.argmax(guide_db[distant])]
        a1,e1=d['path_dir'][idx]
        side_note=f'离轴自适应样点中，({a1:+.2f}°, {e1:+.2f}°) 处的受照强度为相对主峰 {guide_db[idx]:+.2f} dB。'
    if keep.any():
        a0,e0 = d['path_dir'][keep].T
        q = uv_direction(a0,e0)*1.015
        traces.append(go.Scatter3d(x=q[:,0],y=q[:,1],z=q[:,2],customdata=np.c_[a0,e0,guides[keep]],
            mode='markers',showlegend=True,name='沿波束的自适应方向',marker=dict(color='#489D6B',size=4),
            hovertemplate='经向角 %{customdata[0]:+.3f}°、纬向角 %{customdata[1]:+.3f}°'
            '<br>角强度 %{customdata[2]:.4g} W/sr<extra></extra>'))
    az,el = d['peak_coords']
    apex = uv_direction(az,el)*1.028
    traces += [line(np.stack([np.zeros(3),apex]),'搜索峰方向',GOLD,5),
               mark(apex,'搜索峰',GOLD,'diamond',text=False)]
    signs = [f'{sgn}{k}' for sgn in ['+','−'] for k in 'uvs']
    for q,tag in zip(np.vstack([np.eye(3),-np.eye(3)]),signs):
        traces.append(mark(1.11*q,tag,INK,text=True))
    s=scene(['u 方向','v 方向','s 方向'],[[-1.23,1.23]]*3,(.92,.92,.92),(1.60,-1.59,.75))
    s['annotations']=[annotate(apex,f'搜索峰向 · ({az:+.3f}°, {el:+.3f}°)',45,-21)]
    pk=float(report['peak_W_sr'])
    np.testing.assert_allclose(pk,p)
    caption = ('将含泡与无泡的介电张量差乘以含泡 PE 总场，得到等效极化源，在泡心冻结、无耗的参考介质中计算方向图。'
               f'全天球 5° 网格用于标出方向范围。峰值 {p:.4g} W/sr 为已搜索并局部优化的方向中的最大值。'
               '单位球的半径用于排布方向，颜色对应 O 与 X 模角强度之和。极弱和数值截断的方向均使用 −60 dB 下限色，'
               '该颜色无法判定场强是否严格为零。窄主瓣的实际角宽可在“等效源主瓣”查看。'
             +side_note+
               '侧后向读数采用冻结介质模型，其适用对象是泡区等效源。')
    return traces,s,caption


def peak_view(d,report):
    p = float(d['peak'])
    u,v = np.meshgrid(d['hu'],d['hv'])
    power = d['peak_grid'].sum(-1)
    db = relative_db(power,p)
    shown = np.maximum(db,-30.)
    assert abs(power[len(d['hv'])//2,len(d['hu'])//2]/p-1.)<1.e-5
    tr = go.Surface(x=u,y=v,z=shown,surfacecolor=shown,customdata=np.stack([power,*np.moveaxis(d['peak_grid'],-1,0)],-1),
        cmin=-30.,cmax=0.,colorscale='Viridis',lighting=COLOR,colorbar=dict(**CB,title='相对峰值<br>dB'),
        contours=dict(z=dict(show=True,usecolormap=False,color=RED,start=-3.0103,end=-3.009,size=.005,width=3)),
        name='主瓣',hovertemplate="u′ %{x:+.4f}°，v′ %{y:+.4f}°"
        '<br>总角强度 %{customdata[0]:.5g} W/sr<br>O 模 %{customdata[1]:.5g} W/sr'
        '<br>X 模 %{customdata[2]:.5g} W/sr<extra></extra>')
    span = [[d['hu'][0],d['hu'][-1]],[d['hv'][0],d['hv'][-1]],[-30.,1.]]
    s=scene(['峰向 u′ (°)','峰向 v′ (°)','相对峰值 (dB)'],span,(1.20,1.05,.75),(1.20,-1.44,.86))
    s['annotations']=[annotate([0.,0.,0.],f'搜索峰值 {p:.4g} W/sr',56,-28)]
    widths=report['peak_normal_half_power_widths_deg']
    w=f'两个正交剖面的半功率全宽分别为 {widths[0]:.4f}° 和 {widths[1]:.4f}°。' if None not in widths else ''
    caption=('水平坐标是等效源搜索峰向的切平面偏角。竖轴与颜色表示相对搜索峰值的角强度，'
             '红线为半功率水平。悬停可读 O/X 两模及其总值。'+w)
    return [tr],s,caption


def scan_view(d,report):
    query=d['scan_phi']
    phi=np.deg2rad(query)
    scale=float(d['rcs_scale'])
    pmax=float(d['peak'])
    max_rcs=10.*np.log10(pmax*scale)
    cuts_floor=max_rcs-115.
    usual_range=np.r_[relative_db(d['ring_peak'].sum(-1),pmax).ravel(),
                      relative_db(d['ring_ref'].sum(-1),pmax).ravel()]+max_rcs
    extent=np.clip(usual_range,cuts_floor,None)
    display_floor=float(5*np.floor(extent.min()/5))
    display_top=float(5*np.ceil(extent.max()/5))
    traces=[]
    cases=(('ring_peak','绕峰向','solid',True),('ring_ref','绕 +s','dash','legendonly'))
    for key,lab,dash,visibility in cases:
        power=d[key].sum(-1)*scale
        np.testing.assert_allclose(power[:,0],power[:,-1],rtol=1.e-7,atol=pmax*scale*1.e-12)
        cuts=max_rcs+relative_db(power,pmax*scale)
        for theta,v,clr in zip(d['scan_radii'],cuts,(BLUE,TEAL,RED)):
            coords=np.stack([theta*np.cos(phi),theta*np.sin(phi),np.maximum(v,display_floor)],-1)
            tr=line(coords,f'{lab} {theta:.2f}°',clr,6,dash,visibility)
            tr.update(customdata=np.c_[query,v],hovertemplate='<b>%{fullData.name}</b>'
                      '<br>方位 %{customdata[0]:.1f}°<br>等效双站截面 %{customdata[1]:.3f} dBsm<extra></extra>')
            traces.append(tr)
    s=scene(['朝 u 的偏角 (°)','朝 v 的偏角 (°)','等效截面 (dBsm)'],
            [[-.55,.55],[-.55,.55],[display_floor,display_top]],(1.13,1.13,.85),(1.42,-1.50,.80))
    inc=report['incident_center_W_m2']
    caption=('每条线按一个固定离轴角旋转 360°。实线绕等效源搜索峰向，虚线绕参考入射轴 +s，点图例可打开。'
             f'以泡心无泡场辐照度 {inc:.4g} W/m² 归一化，等效双站截面为 4π 倍角强度除以该辐照度。'
             f'竖轴展示 {display_floor:.0f}–{display_top:.0f} dBsm。')
    return traces,s,caption


def exit_view(data,metrics,section_end):
    angle=data['angle_deg']
    X,Y = np.meshgrid(angle,angle)
    key_names=(('A','无泡总场 A','Blues'),('B','含泡总场 B','Oranges'),('D','差分复场 B−A','Viridis'))
    reference=max(metrics['peaks'][k][0]['W_sr'] for k,_,_ in key_names)
    traces=[]
    for key,name,colors in key_names:
        power=data[key]
        z=np.maximum(-40.,relative_db(power,reference))
        traces.append(go.Surface(x=X.astype(np.float32),y=Y.astype(np.float32),z=z.astype(np.float32),
            customdata=power.astype(np.float32),surfacecolor=z.astype(np.float32),colorscale=colors,
            cmin=-40.,cmax=0.,showscale=key=='D',lighting=COLOR,colorbar=dict(**CB,title='相对共同峰值<br>dB'),
            legendgroup='outlet-'+key,showlegend=True,visible=True if key=='D' else 'legendonly',name=name,
            hovertemplate='<b>%{fullData.name}</b><br>θu %{x:+.3f}°，θv %{y:+.3f}°<br>'
            '角强度 %{customdata:.5g} W/sr<extra></extra>'))
    span=[[angle[0],angle[-1]],[angle[0],angle[-1]],[-40.,1.]]
    s=scene(['θu (°)','θv (°)','相对共同峰值 (dB)'],span,(1.15,1.15,.85),(1.36,-1.44,.89))
    components=metrics['components']
    for name,(key,label,color,_,symbol) in BRANCHES.items():
        component=components[name]
        direction=component['port_angle_deg']
        ratio=0. if name.endswith('_peak') else component['peak_ratio_dB']
        peak=metrics['peaks'][key][0]
        if name.endswith('_peak'):
            np.testing.assert_allclose(direction,peak['angle_deg'],rtol=0.,atol=1.e-9)
        power=peak['W_sr']*10**(.1*ratio)
        height=float(relative_db(power,reference))
        marker=mark([*direction,height],label,color,symbol)
        # Offset text, while keeping the marker at the computed direction and level.
        pos='top left' if name in ('difference_peak','total_connected') else 'middle right'
        marker.update(legendgroup='outlet-'+key,visible=True if key=='D' else 'legendonly',
                      text=[label.split(' · ')[0]],textposition=pos,marker_size=7,
                      hovertemplate=f'<b>{label}</b><br>θu {direction[0]:+.4f}°，θv {direction[1]:+.4f}°'
                      f'<br>角强度 {power:.2f} W/sr<br>相对本谱峰值 {ratio:.3f} dB<extra></extra>')
        traces.append(marker)
    br,dr=(components[k+'_connected']['peak_ratio_dB'] for k in ('total','difference'))
    caption=(f'共同下行出射面位于无泡参考弧长 {section_end:g} km 处。θu、θv 为能流相对截面法轴的两个方向偏角。'
             f'两轴均在 ±{angle[-1]:.2f}° 内搜索并对候选峰作局部优化。'
             '默认显示差分场 D = B−A。紫色 D₁ 是差分峰，绿色 D_RX 是搜索到的较强到站分量。'
             '从图例关闭差分场、打开含泡总场 B，金色 B₁ 标出总场峰，蓝色 B_RX 标出总场到站方向。'
             f'B_RX 和 D_RX 的角强度分别为各自谱峰的 {10**(.1*br):.2%} 和 {10**(.1*dr):.2%}。'
             f'纵轴统一以 {reference:.1f} W/sr 为 0 dB。出射谱用于接续地面路径，全天球图用于分析冻结介质下的等效源。')
    return traces,s,caption


def landing_view(metrics,paths,rx):
    lat,lon,_ = ecef_to_geodetic(rx)
    frame = enu_basis_wgs84(lat,lon)
    traces=[]
    choices = metrics['components']
    notes=[]
    domain=[np.zeros((1,3))]
    def approach(path):
        q=(path['trajectory_ecef_km']-rx)@frame
        keep=(path['path_km']>=path['path_km'][-1]-25.)&(q[:,2]<=11.4)
        out=q[keep]
        domain.append(out)
        return out,path['geodetic_deg_km'][keep]
    for key,(_,label,col,dash,symbol) in BRANCHES.items():
        q,g = approach(fetch(ROOT/f'exit/{key}.npz'))
        a = choices[key]
        vis='legendonly' if key=='difference_connected' else True
        j=even_indices(len(q),4)
        tr = line(q[j],label,col,6,dash,vis)
        gap=distance_label(a['separation_m']) if key.endswith('_peak') else '约 0 m'
        tr.update(legendgroup=key,customdata=g[j],hovertemplate=f'<b>{label}</b><br>相对 RX 东 %{{x:.4f}} km、北 %{{y:.4f}} km<br>'
                  +geodetic_hover()+f'<br>落点距固定 RX {gap}<br>回地来波仰角 {a["arrival_el_deg"]:.5f}°<extra></extra>')
        pt=mark(q[-1],label,col,symbol,text=False)
        pt.update(legendgroup=key,visible=vis,customdata=g[-1:],hovertemplate=tr.hovertemplate)
        traces.extend([tr,pt])
        if key.endswith('_peak'):
            xy=(-55,33) if key=='total_peak' else (61,29)
            notes.append(dict(annotate(q[-1],label.split(' · ')[0]+'  '+gap,*xy,INK),name=key))
    distances={}
    for case,clr,style in [('A',INK,'dot'),('B',RED,'dot')]:
        path,stats=paths[case]
        q,g=approach(path)
        label=MAIN_LINES[case]
        distances[case]=distance_label(stats['end']['separation_m'])
        j=even_indices(len(q),4)
        tr=line(q[j],label,clr,5,style)
        tr.update(legendgroup=case,customdata=g[j],hovertemplate=f'{label}<br>相对 RX 东 %{{x:.4f}} km、北 %{{y:.4f}} km<br>'
                  +geodetic_hover()+f'<br>落点距固定 RX {distances[case]}<br>回地来波仰角 {stats["end"]["arrival_el_deg"]:.5f}°<extra></extra>')
        pt=mark(q[-1],f'{case} 主路径落点',clr,'circle-open',text=False)
        pt.update(legendgroup=case,customdata=g[-1:],hovertemplate=tr.hovertemplate,marker_size=8)
        xy=(-63,31) if case=='A' else (-14,-54)
        notes.append(dict(annotate(q[-1],f'{case}  {distances[case]}',*xy,clr),name=case))
        traces.extend([tr,pt])
    traces.append(mark([0.,0.,0.],'固定 RX',INK,'square',text=False))
    pts=np.vstack(domain)
    pad=np.maximum(np.ptp(pts,axis=0)*.07,[.035,.25,.25])
    limits=np.stack([pts.min(axis=0)-pad,pts.max(axis=0)+pad],axis=-1)
    s=scene(['东 (km)','北 (km)','天 (km)'],limits,(1.05,1.98,.92),(1.59,-1.11,.86))
    s['annotations']=[*notes,annotate([0.,0.,0.],'固定 RX',24,-43)]
    separation=distance_label(landing_separation(paths))
    caption=(f'以 RX 为原点放大最后约 25 km。主路径 A、B 分别在距站 {distances["A"]} 和 {distances["B"]} 处回地。'
             f'A、B 两个落点的 WGS84 地表测地线距离为 {separation}。'
             '金色 B₁ 取含泡总场最强方向，紫色 D₁ 取复场差最强方向。两者分落站址的西南侧和北侧。'
             '蓝色 B_RX 连通固定站。绿色 D_RX 与它接近，点图例可单独查看。四条带下标的线都从下行出射面开始。'
             '固定站接收整束波的相干响应。东向比例单独放大，B 与 B₁ 的差别见“米级对照”。')
    return traces,s,caption


def near_view(paths):
    b,stats=paths['B']
    origin=b['trajectory_ecef_km'][-1]
    lat,lon,_=b['geodetic_deg_km'][-1]
    frame=enu_basis_wgs84(lat,lon)
    traces=[]
    distances={}
    notes=[]
    items=[('B',b,MAIN_LINES['B'],RED,'solid','circle',(38,30)),
           ('B₁',fetch(ROOT/'exit/total_peak.npz'),BRANCHES['total_peak'][1],GOLD,'dash','diamond',(-57,-28)),
           ('AH',fetch(OUTPUT/'rays/bubble_only.npz'),'AH · 含泡几何参考',MUTED,'dot','square',(22,-45))]
    for tag,path,label,color,dash,symbol,pos in items:
        keep=path['path_km']>=path['path_km'][-1]-.04
        geo=path['geodetic_deg_km'][keep]
        q=1.e3*((path['trajectory_ecef_km'][keep]-origin)@frame)
        gap=PLANET.inv(lon,lat,geo[-1,1],geo[-1,0])[2]
        distances[tag]=gap
        np.testing.assert_allclose(np.linalg.norm(q[-1,:2]),gap,atol=1.e-5,rtol=0.)
        tr=line(q,label,color,6,dash)
        tr.update(legendgroup=tag,customdata=geo,
                  hovertemplate=f'<b>{label}</b><br>相对 B 东 %{{x:+.2f}} m、北 %{{y:+.2f}} m、天 %{{z:+.2f}} m'
                  '<br>'+geodetic_hover()+f'<br>两落点相距 {gap:.2f} m<extra></extra>')
        pt=mark(q[-1],label,color,symbol,text=False)
        pt.update(legendgroup=tag,customdata=geo[-1:],marker_size=6,hovertemplate=tr.hovertemplate)
        notes.append(dict(annotate(q[-1],f'{tag}  {gap:.2f} m' if tag!='B' else 'B  原点',*pos,INK),name=tag))
        if tag!='B':
            chord=line(np.stack((np.zeros(3),q[-1])),tag+' 至 B',color,2,'dot')
            chord.update(showlegend=False,legendgroup=tag,
                         hovertemplate=f'{tag} 与 B 的地表间距 {gap:.2f} m<extra></extra>')
            traces.append(chord)
        traces.extend([tr,pt])
    np.testing.assert_allclose(distances['AH'],stats['position']['separation_m'],atol=1.e-5)
    limits=[[-15.,5.],[-47.,8.],[-2.,19.]]
    s=scene(['东 (m)','北 (m)','天 (m)'],limits,np.ptp(limits,axis=1)/30.,(1.24,-1.02,2.5))
    s['annotations']=notes
    caption=(f'以含泡混合主路径 B 的落点为原点，显示各轨迹回地前最后 40 m 范围内的计算点。'
             f'灰色 AH 与 B 相距 {distances["AH"]:.2f} m，比较同一含泡介质中的几何参考射线和有限波束能流线。'
             f'金色 B₁ 与 B 相距 {distances["B₁"]:.2f} m，比较同一含泡总场的峰向与能流线。'
             '地面细虚线连接落点，数字为 WGS84 测地距离。这两种距离均以 B 为基准，'
             '与无泡、含泡两条主路径的落点间距不可相加。')
    return traces,s,caption


def rx_view(data,metrics,paths,exit_metrics):
    az,el=data['az_deg'],data['el_deg']
    X,Y = np.meshgrid(az,el)
    power = 1e3*np.abs(data['angle_response'])**2
    peaks=np.asarray(metrics['scan_peaks_az_el_W'])
    assert power.shape==(3,len(el),len(az)) and peaks.shape==(3,3)
    fixed=metrics['fixed_arrival_azel_deg']
    traces=[]
    for j,(lab,colors,point) in enumerate(zip(('无泡总场 A','含泡总场 B','差分复响应 B−A'),('Blues','Oranges','Viridis'),peaks)):
        visible=True if j==1 else 'legendonly'
        traces.append(go.Surface(x=X,y=Y,z=power[j],colorscale=colors,showscale=False,opacity=.81,
            lighting=COLOR,name=lab,legendgroup=f'rx-{j}',showlegend=True,visible=visible,
            hovertemplate='<b>%{fullData.name}</b><br>来向方位 %{x:.4f}°，仰角 %{y:.4f}°'
            '<br>模式响应功率 %{z:.4f} mW<extra></extra>'))
        peak=mark([*point[:2],point[2]*1000],lab+'峰',GOLD if j==2 else (BLUE,RED)[j],'diamond',text=True)
        peak.update(visible=visible,legendgroup=f'rx-{j}',
                    hovertemplate=f'峰：方位 {point[0]:.5f}°，仰角 {point[1]:.5f}°，功率 {point[2]*1000:.4f} mW<extra></extra>')
        traces.append(peak)
    q=np.array([*fixed,0.])
    t=max(1e3*metrics[k] for k in ('A_W','B_W','difference_field_W'))
    tr=line(np.stack([q,q+[0,0,t]]),'固定 RX 指向',INK,5,'dot')
    tr.hovertemplate=f'固定 RX 指向<br>方位 {fixed[0]:.5f}°，仰角 {fixed[1]:.5f}°<extra></extra>'
    traces.append(tr)
    span=[[az[0],az[-1]],[el[0],el[-1]],[0.,peaks[:,2].max()*1080.]]
    s=scene(['来向方位 (°)','来向仰角 (°)','功率 (mW)'],span,(1.07,1.15,.82),(1.34,-1.44,.93))
    b_el=paths['B'][1]['end']['arrival_el_deg']
    br_el=exit_metrics['components']['total_connected']['arrival_el_deg']
    caption=(f'固定站址，扫描接收模式的指向。B 主路径在自身落点的来波仰角为 {b_el:.5f}°，'
             f'B_RX 到站仰角为 {br_el:.5f}°。图中含泡总场 B 的模式功率在仰角 {peaks[1,1]:.5f}° 达到峰值 {peaks[1,2]*1000:.2f} mW。'
             f'竖虚线为原指向，此时 A 为 {metrics["A_W"]*1000:.3f} mW，B 为 {metrics["B_W"]*1000:.3f} mW，'
             f'保留 {metrics["B_W"]/metrics["A_W"]:.2%}。功率由整个到达场按接收模式相干积分得到。'
             '图例中的差分复响应取两组复响应相减后的模平方。')
    return traces,s,caption


def path_table(paths,metrics):
    rows=[]
    def add(label,rule,end,intensity='—'):
        gap=end['separation_m']
        distance=distance_label(gap) if gap>=.01 else '约 0 m'
        rows.append(f'<tr><th>{label}</th><td>{rule}</td><td>{distance}</td>'
                    f'<td>{end["arrival_el_deg"]:.5f}°</td><td>{intensity}</td></tr>')
    for case in 'AB':
        add(MAIN_LINES[case],'TX 起算，窗内跟随总场能流',paths[case][1]['end'])
    for key,(field,label,*_) in BRANCHES.items():
        branch=metrics['components'][key]
        rule='出口起算，选角强度峰值' if key.endswith('_peak') else '出口起算，回地点约束在 RX'
        power=metrics['peaks'][field][0]['W_sr']*10**(.1*branch['peak_ratio_dB'])
        add(label,rule,branch,f'{power:.1f}')
    return ('''<table><thead><tr><th>路径或分量</th><th>选取规则</th><th>落点距 RX</th>
        <th>回地仰角</th><th>出射角强度 (W/sr)</th></tr></thead><tbody>'''
        +''.join(rows)+'''</tbody></table>
        <p>回地仰角在每条轨迹自己的落点处量取。A、B 跟随波束内的一条能流线，表中不赋予单一角谱强度。
        D 是总场复振幅之差 B−A，D_RX 取两个已找到的到站解中角强度较大者。角强度描述出射方向，固定站功率由整束波相干投影得到。</p>''')


def face_table(report):
    rows=[]
    for key,t in report['tests']['sampling']['faces'].items():
        rows.append(f'<tr><th>{FACES[key]}</th><td>{t["area_km2"]:.1f}</td>'
                    f'<td>{power_label(t["differential_out_W"])}</td>'
                    f'<td>{power_label(t["differential_in_W"])}</td>'
                    f'<td>{power_label(t["differential_net_W"],signed=True)}</td></tr>')
    return ('''<table><thead><tr><th>观测面</th><th>面积 (km²)</th><th>向外功率</th>
        <th>向内功率</th><th>净向外功率</th></tr></thead><tbody>'''
        +''.join(rows)+'</tbody></table>')


def write_page(items,face_rows,path_rows,target):
    payload=json.dumps(items,cls=PlotlyJSONEncoder,separators=(',',':'),ensure_ascii=False)
    text="""<!doctype html><html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>10 MHz 场向等离子体泡 · 三维交互图</title>
<style>
body{margin:0;background:#fcfdff;color:#17304a;font:16px/1.55 'Microsoft YaHei',sans-serif}
main{max-width:1450px;margin:auto;padding:15px 3vw}
header,nav{display:flex;flex-wrap:wrap;align-items:center;gap:9px}header{justify-content:space-between}
h1{font-size:21px;margin:4px 0}p{margin:10px 0}
button{border:1px solid #a8bbcb;border-radius:5px;background:white;color:#164768;font:inherit;font-size:14px;padding:5px 10px;cursor:pointer}
button[aria-pressed=true]{background:#155a87;color:white;border-color:#155a87}
#view{width:100%;height:66vh;min-height:420px;background:white;margin-top:10px;border:1px solid #e0e7ef}
#view .modebar{top:30px}#caption{max-width:1240px}
#meta,#status{font-size:14px;color:#39566e}
details{margin-top:12px;border-top:1px solid #d4dee6;padding:10px 0;font-size:15px;max-width:1000px}
summary{cursor:pointer;font-weight:600}table{width:100%;max-width:820px;border-collapse:collapse;margin:10px 0;font-size:14px}
td,th{padding:5px 9px;text-align:right;border-bottom:1px solid #d4dee6;font-variant-numeric:tabular-nums}
th:first-child,#paths-table :is(td,th):nth-child(2){text-align:left}
#paths-table table{max-width:100%}
@media(max-width:800px){
main{padding:12px 2vw}h1{font-size:18px}button{font-size:13px;padding:4px 8px}
#view{height:62vh;min-height:440px}#view .modebar{top:84px}td,th{font-size:11px;padding:4px 2px}
}
</style><script>"""+get_plotlyjs()+"""</script></head><body><main>
<header><h1>10 MHz 场向等离子体泡</h1><nav aria-label="三维视图"></nav><button id="spin">旋转一周</button></header>
<p id="meta"><b>"""+PAIRED+"""</b>　A、B 各自采用全势 PE　｜　O → O　单跳　1 W　仰角 25°　方位 0°　固定 RX 1217.893 km　｜　2020-06-01 12:00 UTC　IGRF-14　含碰撞</p>
<section id="view" role="img" aria-label="可旋转的传播与场向泡散射图"></section>
<p id="caption" aria-live="polite"></p><p id="status">拖动旋转，滚轮缩放。通过图例开关图层，悬停查看数值。再次点击当前视图可复位。</p>
<details id="paths-table"><summary>两条全程主路径与四条出射分量　·　选取规则、落点与仰角</summary>"""+path_rows+"""</details>
<details id="faces-table"><summary>六面通量积分</summary>"""+face_rows+"""</details>
</main><script>const items="""+payload+""";
const view=document.querySelector('#view'),nav=document.querySelector('nav'),caption=document.querySelector('#caption');
const spin=document.querySelector('#spin'),compact=matchMedia('(max-width: 800px)');
const table=document.querySelector('#faces-table');
let timer=0,pending=Promise.resolve();
function stop(){clearInterval(timer);timer=0;spin.textContent='旋转一周'}
view.addEventListener('pointerdown',stop);
spin.onclick=()=>{
  if(timer){stop();return}
  const {x,y,z}=view.layout.scene.camera.eye,start=performance.now();
  spin.textContent='停止旋转';
  timer=setInterval(()=>{
    const f=Math.min((performance.now()-start)/12000,1),a=f*2*Math.PI;
    Plotly.relayout(view,{'scene.camera.eye':{x:x*Math.cos(a)-y*Math.sin(a),y:y*Math.cos(a)+x*Math.sin(a),z}});
    if(f>=1)stop();
  },50);
};
async function show(v){
  stop();
  const small=compact.matches;
  [...nav.children].forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.key===v.key)));
  const closeup=['landing','near'].includes(v.key);
  const layout={scene:structuredClone(v.axes),margin:{l:small?2:12,r:closeup?12:(small?68:118),t:4,b:0},
    font:{family:'Microsoft YaHei,Arial,sans-serif',size:13,color:'#17304a'},
    legend:{orientation:'h',x:.01,y:1,xanchor:'left',yanchor:'top',font:{size:small?10:12},
      bgcolor:'rgba(255,255,255,.85)',groupclick:'togglegroup'},paper_bgcolor:'#ffffff'};
  const graph=layout.scene;
  graph.domain={x:[0,1],y:[0,small?.77:.92]};
  if(small){
    for(const axis of 'xyz'){
      graph.aspectratio[axis]*=v.key==='path'?.52:(closeup?.65:.71);
      graph[axis+'axis'].tickfont.size=9;
      graph[axis+'axis'].title.font.size=9;
      graph[axis+'axis'].nticks=4;
    }
    for(const note of graph.annotations||[]){
      note.ax*=.50;note.ay*=.62;note.font.size=10;
      if(v.key==='landing'&&note.name)note.text=note.text.split('  ')[0];
      if(v.key==='path'&&note.text.startsWith('TX')){note.ax=-11;note.ay=18;}
      if(v.key==='path'&&note.text.startsWith('固定 RX')){note.ax=17;note.ay=15;}
      if(v.key==='path'&&note.text.startsWith('Pₐ')){note.ax=-37;note.ay=-46;}
    }
  }
  if(view.data)Plotly.purge(view);
  await Plotly.newPlot(view,structuredClone(v.data),layout,
    {responsive:true,displaylogo:false,scrollZoom:true,displayModeBar:true});
  if(closeup)view.on('plotly_restyle',()=>{
    const visible=new Set(view.data.filter(t=>t.visible===true).map(t=>t.legendgroup));
    const changes={};
    graph.annotations.forEach((note,i)=>{
      if(note.name)changes['scene.annotations['+i+'].visible']=visible.has(note.name);
    });
    Plotly.relayout(view,changes);
  });
  table.open=['faces','front'].includes(v.key);
  document.querySelector('#paths-table').open=['path','landing','near','exit','rx'].includes(v.key);
  caption.textContent=v.caption;
  view.dataset.active=v.key;
}
function openView(){
  const v=items.find(item=>item.key===location.hash.slice(1))||items[0];
  pending=pending.then(()=>show(v)).catch(e=>caption.textContent='请在支持 WebGL 的浏览器中打开。'+e.message);
}
items.forEach(v=>{
  const b=document.createElement('button');b.textContent=v.name;b.dataset.key=v.key;
  b.onclick=()=>{if(location.hash==='#'+v.key)openView();else location.hash=v.key};
  nav.appendChild(b);
});
window.addEventListener('hashchange',openView);compact.addEventListener('change',openView);openView();
</script></body></html>"""
    assert len(items)>=3
    tmp=target.with_suffix('.html.tmp')
    tmp.write_text(text,encoding='utf-8')
    tmp.replace(target)
    print('Offline bubble views',len(items),len(text),'characters',flush=True)


def build(preview=False):
    data=fetch(ROOT/'beams/main.npz')
    paths=read_paths(data)
    reference=fetch(OUTPUT/'rays/case1.npz')
    maps=fetch(ROOT/'faces/pe.npz')
    result=json.loads((ROOT/'faces/pe.json').read_text(encoding='utf-8'))
    assert result['bubble_only'] and not result['local_body'] and result['pe_corrected']
    widths=np.asarray(result['width_km'])
    np.testing.assert_allclose(data['s_km'][[0,-1]],result['section_km'],atol=1.e-11,rtol=0)
    entries=[('path','全程主路径',path_view(data,widths,paths,reference)),
             ('faces','六面通量',face_view(data,widths,result,maps)),('front','下游面',front_view(result,maps))]
    target=REPORT/'bubble.html'
    if preview:
        target=ROOT/'html'/'preview.html'
        target.parent.mkdir(parents=True,exist_ok=True)
    else:
        angles=fetch(ROOT/'radiation/angles.npz')
        summary=json.loads((ROOT/'radiation/summary.json').read_text(encoding='utf-8'))
        entries += [('angles','等效源全天球',angles_view(angles,summary)),
                    ('peak','等效源主瓣',peak_view(angles,summary)),('scan','360° 双站 RCS',scan_view(angles,summary))]
    outlet=fetch(ROOT/'exit/angular.npz')
    exit_metrics=json.loads((ROOT/'exit/metrics.json').read_text(encoding='utf-8'))
    rx=fetch(ROOT/'rx/complex_response.npz')
    rx_metrics=json.loads((ROOT/'rx/metrics.json').read_text(encoding='utf-8'))
    assert 'quadratic_transfer' in rx and not rx_metrics['local_body_enabled']
    entries += [('exit','实际出射谱',exit_view(outlet,exit_metrics,data['s_km'][-1])),
                ('landing','落点接续',landing_view(exit_metrics,paths,reference['trajectory_ecef_km'][-1])),
                ('near','米级对照',near_view(paths)),
                ('rx','固定站接收',rx_view(rx,rx_metrics,paths,exit_metrics))]
    items=[dict(key=key,name=name,data=go.Figure(data=traces).to_plotly_json()['data'],axes=axes,caption=caption)
           for key,name,(traces,axes,caption) in entries]
    write_page(items,face_table(result),path_table(paths,exit_metrics),target)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true',help='Review all but the frozen-medium angular views')
    build(parser.parse_args().preview)
