"""Self-contained, offline 3-D scenes, from the same arrays as the manuscript."""
import json
import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.utils import PlotlyJSONEncoder

from .art import REPORT, OUTPUT, INK, MUTED, RED, BLUE, TEAL, GOLD, VIOLET, mpl
from .diagnostics import face_data
from .scene import RANGE, fetch, tracks, env_slice, bubble_surface, chart, along, ecef_to_geodetic
from .uvs_example import sample, sphere, COL, AXIS_LENGTH, ZOOM
from .uvs_atlas import landscape, table, bubble_profile

HOVER = '<b>%{fullData.name}</b><br>%{x:.4f} · %{y:.4f} · %{z:.4f} km<extra></extra>'
CB = dict(len=.69, thickness=13, x=1.02, outlinewidth=0, tickfont=dict(size=12))
COLOR = dict(ambient=1, diffuse=0, specular=0, roughness=1, fresnel=0)
BODY_GROUP = 'density-structures'


def scene(titles, ranges, ratio, eye):
    axes={}
    for i,k in enumerate('xyz'):
        axes[k+'axis']=dict(title=dict(text=titles[i],font=dict(size=12)),range=ranges[i],backgroundcolor='#F1F5F9',
            showbackground=True,gridcolor='#CCD8E4',zerolinecolor='#9CB1C5',showspikes=False,
            tickfont=dict(size=11),nticks=6)
    return dict(**axes,aspectmode='manual',aspectratio=dict(zip('xyz',ratio)),dragmode='orbit',
                camera=dict(eye=dict(zip('xyz',eye)),projection=dict(type='orthographic')))


def line(q,label,col,width=6,dash='solid',visible=True,skip=1):
    q=q[np.unique(np.r_[np.arange(0,len(q),skip),len(q)-1])]
    return go.Scatter3d(x=q[:,0],y=q[:,1],z=q[:,2],mode='lines',name=label,visible=visible,
        line=dict(color=col,width=width,dash=dash),hovertemplate=HOVER)


def mark(q,label,col,sym='circle',text=True):
    return go.Scatter3d(x=[q[0]],y=[q[1]],z=[q[2]],name=label,
        mode='markers+text' if text else 'markers',text=[label],textposition='top center',textfont=dict(size=13,color=INK),
        marker=dict(color=col,size=5,symbol=sym,line=dict(color='white',width=1)),hovertemplate=HOVER,showlegend=False)


def shell(q,label,col):
    return go.Surface(x=q[...,0],y=q[...,1],z=q[...,2],surfacecolor=np.zeros(q.shape[:2]),
        colorscale=[[0,col],[1,col]],cmin=0,cmax=1,showscale=False,opacity=.29,showlegend=True,
        name=label,hovertemplate=HOVER)


def wireframe(q,label,col,stride):
    rings=[*q[stride:-1:stride],*q.swapaxes(0,1)[::stride]]
    joined=np.vstack([np.vstack([r,[np.nan]*3]) for r in rings])
    trace=line(joined,label,col,2)
    trace.update(hoverinfo='skip',hovertemplate=None,showlegend=False)
    return trace


def density_layers(bubble, transform):
    """Keep the field-aligned bubble, the local body and its centre visible together."""
    from .fig_body import C, OCHRE, body, ecef
    green=shell(bubble,'场向泡 2.5% ＋ 局部体',TEAL)
    green.update(opacity=.22,legendgroup=BODY_GROUP,
                 hovertemplate='场向泡 · 相对分层背景的 2.5% 耗减面<extra></extra>')
    grid=wireframe(bubble,'场向泡网格',TEAL,7)
    grid.update(opacity=.67,legendgroup=BODY_GROUP)
    orange=shell(transform(body()),'局部体 1/e 面',GOLD)
    orange.update(opacity=.6,legendgroup=BODY_GROUP,showlegend=False,
                  hovertemplate='局部体 · Chapman F2 相对增量系数的 1/e 面<extra></extra>')
    center=mark(transform(C),'C',OCHRE,'diamond-open',text=False)
    x,y,h=chart(ecef_to_geodetic(ecef(C)))
    center.update(legendgroup=BODY_GROUP,marker=dict(size=8,line=dict(width=1.5,color=OCHRE)),
                  hovertemplate=f'<b>C · 局部体体心</b><br>地程 {x:.3f} km，横向 {y:.3f} km<br>大地高 {h:.3f} km<extra></extra>')
    return [green,grid,orange,center]


def body_crossing():
    from .fig_body import crossing
    path,edges,_,length=crossing()
    points=go.Scatter3d(x=edges[:,0],y=edges[:,1],z=edges[:,2],mode='markers',name='1/e 面交点',
        marker=dict(color=RED,size=4,symbol='circle-open',line=dict(width=2,color=RED)),showlegend=False,
        hovertemplate=f'<b>实际穿越交点</b><br>s = %{{z:+.6f}} km<br>轮廓内三维路径 {length:.2f} m<extra></extra>')
    return path,points


def body_detail():
    from .fig_body import C, OCHRE, body
    orange=shell(body(),'局部体 1/e 面',GOLD)
    orange.update(opacity=.49,lighting=dict(ambient=.7,diffuse=.65,specular=.1),
                  hovertemplate='电子密度增量系数的 1/e 面<br>u %{x:.2f} km，v %{y:.2f} km，s %{z:.2f} km<extra></extra>')
    path,edges=body_crossing()
    track=line(path[abs(path[:,2])<=.41],'案例 2 窗内代表线',RED,7)
    trace=line(np.stack([np.zeros(3),C]),'P 至 C',MUTED,4,'dash')
    trace.hovertemplate='C 相对 P 沿 +u 偏移 2 km<extra></extra>'
    p=mark([0.,0.,0.],'P',INK,text=False)
    p.hovertemplate='P · UVS 原点<br>上行 230 km<extra></extra>'
    c=mark(C,'C',OCHRE,'diamond',text=False)
    c.hovertemplate='C · 局部体体心<br>u = +2 km，v = s = 0<extra></extra>'
    outline=wireframe(body(),'局部体网格','#B5650C',8)
    outline.opacity=.73
    data=[orange,outline,track,trace,p,c,edges]
    for tr in data:
        tr.update(scene='scene2',legendgroup=BODY_GROUP,showlegend=False)
    limits=[[-2.7,6.7],[-1.65,1.65],[-.39,.39]]
    ratio=np.ptp(limits,axis=1)*np.array([1.,1.,5.])*.12
    loc=scene(['u (km)','v (km)','s (km)'],limits,ratio,(1.12,-1.48,.72))
    loc['zaxis'].update(tickmode='array',tickvals=[-.3,0,.3])
    loc['annotations']=[dict(x=x,y=y,z=z,text='<b>'+tag+'</b>',ax=ax,ay=ay,
                             arrowhead=0,arrowcolor=color,arrowwidth=1,
                             font=dict(color=color,size=12),bgcolor='#FFFDFA',borderpad=2)
                        for (x,y,z),tag,color,ax,ay in [(np.zeros(3),'P',INK,-25,12),(C,'C',OCHRE,20,-25)]]
    return data,loc


def axes_glyph(origin, vectors, desc, ratio, ranges, *, group='局部 UVS'):
    """Arrowheads are constructed in display coordinates so their tips follow the axes."""
    scale=np.asarray(ratio)/np.ptp(ranges,axis=1)
    elements=[]
    for j,(key,vec,col) in enumerate(zip('uvs',vectors,COL)):
        tip=origin+vec
        a=vec*scale
        u=a/np.linalg.norm(a)
        v=np.cross(u,np.eye(3)[np.argmin(np.abs(u))])
        v/=np.linalg.norm(v)
        t=np.linspace(0.,2*np.pi,17)
        rim=(np.outer(np.cos(t),v)+np.outer(np.sin(t),np.cross(u,v)))*np.linalg.norm(a)*.052
        base=origin+.82*vec
        tri=np.vstack([tip,base+rim/scale])
        shaft=line(np.stack([origin,base]),group,col,7)
        shaft.update(showlegend=j==0,legendgroup=group,hovertemplate=desc[j]+'<extra></extra>')
        cone=go.Mesh3d(x=tri[:,0],y=tri[:,1],z=tri[:,2],i=[0]*16,j=list(range(1,17)),k=list(range(2,18)),
                       color=col,lighting=COLOR,showlegend=False,legendgroup=group,
                       name='+'+key,hovertemplate=desc[j]+'<extra></extra>')
        q=origin+1.19*vec
        caption=go.Scatter3d(x=[q[0]],y=[q[1]],z=[q[2]],text=['<b>+'+key+'</b>'],mode='text',
                textposition='middle center',textfont=dict(color=col,size=18),showlegend=False,legendgroup=group,
                name='+'+key,hovertemplate=desc[j]+'<extra></extra>')
        elements.extend([shaft,cone,caption])
    return elements


def axis_info(d):
    tags=['地磁场在横截面上的投影','由 s × u 确定','参考入射能流切向']
    return [f'<b>+{key}　{tag}</b><br>方位 {np.degrees(np.arctan2(x,y))%360:.3f}°　仰角 {np.degrees(np.arcsin(z)):.3f}°'
            for key,tag,(x,y,z) in zip('uvs',tags,d['axes'])]


def link(d):
    from .fig_body import ecef
    p=tracks()
    w=fetch(OUTPUT/'links/geometry.npz')
    x,h=np.linspace(0,RANGE,173),np.arange(56,346,2.)
    X,Z=np.meshgrid(x,h)
    data=[go.Surface(x=X,y=np.zeros_like(X),z=Z,surfacecolor=env_slice(x,h),opacity=.50,
        colorscale=[[i/24,mpl.colors.to_hex(mpl.colormaps['rainbow'](i/24))] for i in range(25)],
        cmin=0,cmax=11.2,lighting=COLOR,showlegend=True,name='背景电子密度',
        colorbar=dict(**CB,title='Nₑ<br>10¹¹ m⁻³'),
        hovertemplate='地程 %{x:.1f} km<br>高度 %{z:.1f} km<br>电子密度 %{surfacecolor:.3f} × 10¹¹ m⁻³<extra></extra>')]
    data+=density_layers(bubble_surface(),lambda q: chart(ecef_to_geodetic(ecef(q))))
    for k,lab,col,width,dash,vis in [
            ('A','案例 1 · 分层背景',INK,9,'solid',True),('C','案例 2 · 泡与局部体',RED,6,'dash',True),
            ('scatter_O','出窗差分谱峰',VIOLET,5,'dash','legendonly'),
            ('connected_O_difference','散射主瓣连至 RX',TEAL,5,'solid','legendonly')]:
        trace=line(p[k],lab,col,width,dash,vis,24)
        trace.hovertemplate='<b>%{fullData.name}</b><br>地程 %{x:.3f} km<br>横向 %{y:.3f} km<br>大地高 %{z:.3f} km<extra></extra>'
        if k=='A':
            a=fetch(OUTPUT/'rays/case1.npz')
            trace.customdata=np.interp(trace.x,p[k][:,0],a['absorption_dB'])
            trace.hovertemplate=trace.hovertemplate.replace('<extra>', '<br>累计碰撞吸收 %{customdata:.3f} dB<extra>')
        if k=='C':
            trace.customdata=np.c_[trace.y,trace.z]-along(p['A'],trace.x)
            trace.hovertemplate=trace.hovertemplate.replace('<extra>', '<br>同地程高度差 %{customdata[1]:+.3f} km<br>横向差 %{customdata[0]:+.4f} km<extra>')
        data.append(trace)
    ref,dep=bubble_profile()
    tr=line(ref,'带泡对照',TEAL,6,'dot','legendonly',24)
    tr.customdata=np.interp(tr.x,ref[:,0],dep)
    tr.hovertemplate='带泡对照 · 关闭局部体<br>地程 %{x:.3f} km<br>耗减 %{customdata:.3f}%<extra></extra>'
    data.append(tr)
    data.extend([mark(p['A'][0],'TX  25°',INK,'square'),mark(p['A'][-1],'固定 RX',INK,'square'),
                 mark(p['window'],'P',INK)])
    data[-1].hovertemplate='<b>P · 上行 230 km</b><br>4.918365° N，0.004526° E<br>地程 543.858 km，横向 −0.584 km<extra></extra>'
    data[-1].update(textposition='top left',marker=dict(size=4))
    limits=[[-95,1310],[-154,154],[-16,350]]
    ratio=(2.88,.64,1.02)
    # Push tangent vectors through the same curved-Earth chart as the paths.
    v=chart(ecef_to_geodetic(w['origin_km']+.01*w['basis']))-chart(ecef_to_geodetic(w['origin_km']-.01*w['basis']))
    data+=axes_glyph(p['window'],v*(131./.02),axis_info(d),ratio,limits)
    top=mark(p['C'][d['top']],'转折 251.51 km',INK,text=False)
    top.hovertemplate='案例 2 转折<br>地程 %{x:.2f} km<br>高度 %{z:.3f} km<extra></extra>'
    data.append(top)
    loc=scene(['地程 (km)','横向 (km)','高度 (km)'],limits,ratio,(.98,-1.87,.64))
    loc['zaxis'].update(tickmode='array',tickvals=[0,100,250,350])
    return data,loc,'A、C–F · 彩虹剖面是案例 1 的电子密度，透明度 50%。绿色网面围出耗减超过 2.5% 的泡区，橙色空心菱形锚定案例 2 的局部体体心 C。放大图显示橙色 1/e 轮廓、波动窗原点 P 与两处穿越交点，沿 s 拉伸 5 倍。悬停案例 1、带泡对照、案例 2 可分别读累计碰撞吸收、泡区耗减、同地程路径差。'


def geographic(d):
    grid,ne,bubble,bg=landscape(d,143,121)
    floor=d['ground']
    ranges=[[-255,255],[-660,784],[-325,262]]
    ratio=np.ptp(ranges,axis=1)*.00196
    data=[go.Surface(x=floor[...,0],y=floor[...,1],z=floor[...,2],name='WGS84 地表',
                     surfacecolor=np.zeros(floor.shape[:2]),colorscale=[[0,'#DFEBF2'],[1,'#DFEBF2']],
                     showscale=False,lighting=COLOR,hoverinfo='skip',showlegend=True),
          go.Surface(x=grid[...,0],y=grid[...,1],z=grid[...,2],surfacecolor=ne,name='背景电子密度',
                     lighting=COLOR,opacity=.5,cmin=0,cmax=11.2,showlegend=True,
                     colorscale=[[i/24,mpl.colors.to_hex(mpl.colormaps['rainbow'](i/24))] for i in range(25)],
                     colorbar=dict(**CB,title='Nₑ<br>10¹¹ m⁻³'),
                     hovertemplate='电子密度 %{surfacecolor:.3f} × 10¹¹ m⁻³<extra></extra>')]
    data+=density_layers(bubble,lambda q: q@d['axes'])
    data+=[line(bg,'案例 1',INK,9,skip=24),line(d['whole'],'案例 2 · 泡与局部体',RED,6,'dash',skip=24),
           line(d['foot'],'地面投影',MUTED,3,'dot')]
    t=np.linspace(0.,2*np.pi,121)
    disk=np.stack([np.cos(t),np.sin(t)],axis=1)@d['axes'][:2]*94.
    uv_plane=shell(np.stack([disk*0,disk]),'u–v 横截面示意',TEAL)
    uv_plane.update(hoverinfo='skip',hovertemplate=None)
    drop=line(np.array([[0.,0.,-230.],[0.,0.,0.]]),'P 的垂线',MUTED,3,'dot')
    drop.showlegend=False
    data+=[uv_plane,drop]
    data+=axes_glyph(np.zeros(3),AXIS_LENGTH*d['axes'],axis_info(d),ratio,ranges)
    for pt,lab in [(bg[0],'TX 25°'),(bg[-1],'固定 RX'),(np.zeros(3),'P')]:
        m=mark(pt,lab,INK,'circle' if lab=='P' else 'square')
        m.hovertemplate='<b>%{fullData.name}</b><br>相对 P 点<br>东 %{x:.3f} km<br>北 %{y:.3f} km<br>天 %{z:.3f} km<extra></extra>'
        if lab=='P':
            m.update(textposition='middle left',marker=dict(size=4))
        data.append(m)
    # Magnified context layers share the physical P and the ENU orientation, never the distance scale.
    transform=np.diag([10.,10.,50.])@d['axes']
    corners=d['limits']
    for j,k in enumerate('uvs'):
        for side in range(2):
            local_face=face_corners(corners,j,corners[j,side])
            tr=line(np.vstack([local_face,local_face[0]])@transform,'P 处六面示意',COL[j],3,visible='legendonly')
            tr.showlegend=(j==side==0)
            tr.legendgroup='inset'
            tr.hovertemplate=f'放大示意 · 实际 {k} = {corners[j,side]:+g} km<extra></extra>'
            data.append(tr)
    direction=direction_overlay(d,126*d['axes'])
    direction[0].opacity=.38
    data+=direction
    loc=scene(['东 (km)','北 (km)','天 (km)'],ranges,ratio,(1.65,-.77,.63))
    return data,loc,'A、G、I · 东、北、天等比例，P 是上行 230 km 的波动窗原点，橙色空心菱形锚定真实体心 C。+s 沿入射能流，+u 沿横截面的地磁场投影，+v 由 s × u 确定。独立放大图显示局部体 1/e 面和实际穿越位置，沿 s 拉伸 5 倍。叠加的六面边框沿 u、v 放大 10 倍，沿 s 放大 50 倍。散射方向层的离轴角放大 80 倍，半径用于表记方向。'


def terminal():
    from .fig_rx import relative
    data=[]
    for path,lab,col,width,dash in [('rays/case1.npz','案例 1',INK,8,'solid'),
            ('paths/fine/case2.npz','案例 2',RED,8,'solid'),
            ('paths/fine/scatter_O.npz','出窗差分谱峰',VIOLET,6,'dash'),
            ('paths/fine/connected_O_difference.npz','散射主瓣连至 RX',TEAL,8,'dash')]:
        q=relative(path)[:,[1,0,2]]/1000.
        q=q[q[:,0]>=-24.]
        data.append(line(q,lab,col,width,dash,skip=3))
        data[-1].hovertemplate='<b>%{fullData.name}</b><br>相对 RX 北 %{x:.3f} km<br>东 %{y:.3f} km<br>高度 %{z:.3f} km<extra></extra>'
        if lab in ('案例 2','出窗差分谱峰'):
            endpoint=mark(q[-1],'案例 2' if lab=='案例 2' else '差分谱峰',col,'circle' if lab=='案例 2' else 'diamond')
            endpoint.textposition='top left' if lab=='案例 2' else 'top right'
            endpoint.hovertemplate=data[-1].hovertemplate
            data[-1].legendgroup=endpoint.legendgroup=lab
            data.append(endpoint)
    data.append(mark([0.,0.,0.],'固定 RX',INK,'square'))
    s=scene(['北向 (km)','东向 (km)','高度 (km)'],[[-24,2],[-.63,.1],[-.65,12]],(2.53,.8,1.07),(-.74,-1.66,.89))
    return data,s,'B · 原点为固定 RX，三轴显示比例不同。红色总场代表线距 RX 4.995 km，紫色散射差分谱峰距 RX 4.207 km。绿线对应散射主瓣中低于差分谱峰 0.978 dB 的连通分量。点击图例隐藏案例 1 可单独查看绿线。固定 RX 的 24.442 mW 来自复场的相干积分。'


def box(d):
    from .fig_body import C, OCHRE, body
    data=[]
    faces=list(face_data(OUTPUT/'wave/fine'))
    peak=faces[0][4].max()
    for i,(tag,x,y,E,Q,where) in enumerate(faces):
        a,b=np.meshgrid(x*.001,y*.001)
        c=np.full_like(a,where*.001)
        X,Y,Z={'s':(a,b,c),'u':(c,a,b),'v':(a,c,b)}[tag[0]]
        db=10*np.log10(np.maximum(Q/peak,1.e-50))
        val=np.maximum(-61.,db)
        kw=dict(colorscale=[[0,'#DAE7F0'],[.015,'#DAE7F0'],[.02,'#130D35'],[.35,'#732076'],
                  [.65,'#D8533B'],[.85,'#F79918'],[1.,'#F7F6A9']],cmin=-61.,cmax=0.)
        if i:
            assert db.max()<-60
            X,Y,Z,val=[v[::v.shape[0]-1,::v.shape[1]-1] for v in (X,Y,Z,val)]
        lab=tag[1]+tag[0]+f' 面  {where*.001:+g} km'
        tooltip='<b>%{fullData.name}</b><br>u = %{x:.2f} km，v = %{y:.2f} km，s = %{z:.2f} km<br>'
        data.append(go.Surface(x=X,y=Y,z=Z,surfacecolor=val,opacity=.19 if i else .76,**kw,
                    name=lab,showscale=(i==0),colorbar=dict(**CB,title='相对通量<br>dB'),
                    customdata=None if i else np.stack([Q*1e12,E*1e3],axis=-1),lighting=COLOR,showlegend=True,
                    hovertemplate=tooltip+('低于 −60 dB<extra></extra>' if i else
                    '向外通量 %{customdata[0]:.3f} pW/m²<br>差分电场 %{customdata[1]:.5f} mV/m<extra></extra>')))
    path,edges=body_crossing()
    data.extend([shell(body(),'局部体 1/e 面',GOLD),mark(C,'C',OCHRE,'diamond'),
                 line(path,'案例 2 代表线',RED,6),edges])
    data.append(mark(d['peak'],'Q',INK,'cross'))
    for k in (-1,1):
        data.append(mark([0.,0.,k*1.2],'入窗' if k<0 else '出窗',BLUE,'square',False))
    loc=scene(['u (km)','v (km)','s (km)'],[[-10.5,14.5],[-4,4],[-1.4,1.4]],(2.,1.,.79),(.7,-1.53,1.))
    return data,loc,'G、H · 橙色椭球是局部体的 1/e 面，空心点标出代表线的穿越位置。+s 面上的通量峰 Q 位于 (0.20, 0, 0.90) km，峰值 107.64 pW/m²，整面向外积分 0.27665 mW。其余五面低于共同峰值 −60 dB。点击图例隐藏 +s 面可观察盒内部。'


def face_corners(limits,i,pos):
    return np.array([np.insert(np.delete(limits,i,0)[[0,1],[a,b]],i,pos)
                     for a,b in [(0,0),(1,0),(1,1),(0,1)]])


def local(d):
    from .fig_body import body, crossing
    ranges=[[-12,16],[-5,5],[-1.65,1.65]]
    ratio=np.ptp(ranges,axis=1)*np.array([1.,1.,5.])*.075
    data=[shell(body(),'局部体 1/e 面',GOLD)]
    for i,k in enumerate('uvs'):
        for pos in d['limits'][i]:
            r=face_corners(d['limits'],i,pos)
            lab=('+' if pos>0 else '−')+k+f' 面 {pos:+g} km'
            tr=shell(r[[[0,1],[3,2]]],lab,COL[i])
            tr.opacity=.115
            data.append(tr)
            edge=line(np.vstack((r,r[0])),lab,COL[i],2)
            tr.legendgroup=edge.legendgroup=lab
            edge.showlegend=False
            data.append(edge)
    path,edges=body_crossing()
    data.extend([line(path,'案例 2 代表线',RED,7),edges])
    data+=axes_glyph(np.zeros(3),np.diag([11.,3.8,1.31]),axis_info(d),ratio,ranges)
    for point,label0,col,marker,pos in [
            ([0,0,0],'P',INK,'circle','middle left'),(d['c'],'C',GOLD,'diamond','bottom right'),
            (d['peak'],'Q',RED,'cross','middle right'),
            ([0,0,-1.2],'入窗 −1.2 km',INK,'square','bottom left'),
            ([0,0,1.2],'出窗 +1.2 km',INK,'square','top right')]:
        tr=mark(point,label0,col,marker)
        tr.textposition=pos
        data.append(tr)
    c=d['c']
    tr=line(np.array([c,c+[0,0,.9],d['peak']]),'C 的投影至 Q',GOLD,4,'dash')
    data.append(tr)
    data.extend(direction_overlay(d,np.diag([3.58,3.58,.716])))
    loc=scene(['u (km)','v (km)','s (km)'],ranges,ratio,(1.04,-1.51,.55))
    length=crossing()[-1]
    return data,loc,f'F、G · 沿 s 放大 5 倍。代表线从 −1.2 km 入窗，穿过 −s 面、局部体和 +s 面，在 +1.2 km 出窗。空心点之间的三维穿行长度约 {length:.2f} m。C 在 +s 面上的投影距通量峰 Q 1.80 km。可逐面开关，也可叠加“360° 方向示意”。该层的离轴角放大 80 倍，白圈对应 0.50°。'


def direction_overlay(d,transform):
    """Optional rendering on top of the path, with angular hover values only."""
    grid,db,t,f,p=cap_values(d)
    pts=grid@transform
    surface=go.Surface(x=pts[...,0],y=pts[...,1],z=pts[...,2],surfacecolor=db,cmin=-30.,cmax=0.,
        customdata=np.stack([t,f,p],axis=-1),colorscale='Viridis',lighting=COLOR,opacity=.74,showscale=False,
        visible='legendonly',showlegend=True,legendgroup='direction',name='360° 方向示意',
        hovertemplate='方向示意 · 非空间距离<br>θ %{customdata[0]:.3f}°，φ %{customdata[1]:.1f}°<br>%{customdata[2]:.5f} W/sr<extra></extra>')
    ring=line(sphere(.50*ZOOM,d['rings']['az'])@transform*1.005,'θ = 0.50°','#FFFFFF',5,visible='legendonly')
    ring.update(legendgroup='direction',showlegend=False,customdata=np.stack([d['rings']['az'],d['rings']['dbsm'][-1]],axis=1),
                hovertemplate='θ = 0.50°，φ %{customdata[0]:.1f}°<br>%{customdata[1]:.2f} dBsm<extra></extra>')
    return [surface,ring]


def cap_values(d):
    from .fig_angle import P0
    a=d['sphere']
    keep=a['theta']<=1.
    t,f=np.meshgrid(a['theta'][keep],a['az'],indexing='ij')
    pts=sphere(t*ZOOM,f)
    p=a['W_sr'][keep]
    assert np.all(a['resolved'][keep])
    db=10*np.log10(np.maximum(p/P0,1e-50))
    return pts,db,t,f,p


def angular_cap(d):
    pts,db,t,f,p=cap_values(d)
    data=[go.Surface(x=pts[...,0],y=pts[...,1],z=pts[...,2],surfacecolor=db,cmin=-30.,cmax=0.,showlegend=True,
        customdata=np.stack([t,f,p],axis=-1),colorscale='Viridis',lighting=COLOR,showscale=True,
        colorbar=dict(**CB,title='相对峰值<br>dB'),name='前向散射面',
        hovertemplate='θ %{customdata[0]:.3f}°，φ %{customdata[1]:.1f}°<br>散射功率 %{customdata[2]:.5f} W/sr<br>相对峰值 %{surfacecolor:.2f} dB<extra></extra>')]
    ranges=[[-1.93,1.93],[-1.93,1.93],[-.44,1.57]]
    ratio=np.ptp(ranges,axis=1)*.72
    data+=axes_glyph(np.zeros(3),np.diag([1.56,1.56,1.22]),axis_info(d),ratio,ranges)
    for i,theta in enumerate(d['rings']['theta']):
        points=sphere(ZOOM*theta,d['rings']['az'])*1.005
        tr=line(points,f'θ = {theta:.2f}°',('#1B477D','#6E396A','#FFFFFF')[i],5 if i==2 else 2)
        tr.customdata=np.stack([d['rings']['az'],d['rings']['dbsm'][i]],axis=1)
        tr.hovertemplate='<b>%{fullData.name}</b><br>φ %{customdata[0]:.1f}°<br>%{customdata[1]:.2f} dBsm<extra></extra>'
        tr.showlegend=i!=2
        data.append(tr)
    point=sphere(.5*ZOOM,270)*1.01
    tr=line(np.stack([[0,0,0],point]),'θ 0.50° · φ 270°',GOLD,7)
    tr.hovertemplate='朝 −v 偏离 +s 0.50°<br>90.93 dBsm<extra></extra>'
    data.append(tr)
    dot=mark(point,'90.93 dBsm',GOLD,text=False)
    dot.hovertemplate=tr.hovertemplate
    tr.legendgroup=dot.legendgroup='observed'
    data.append(dot)
    loc=scene(['','',''],ranges,ratio,(1.34,-1.33,.83))
    loc['annotations']=[dict(x=point[0],y=point[1],z=point[2],text='φ = 270°  ·  90.93 dBsm',
                        font=dict(size=13,color=INK),ax=-105,ay=-8,arrowcolor=INK,
                        bgcolor='rgba(255,255,255,.94)',borderpad=3)]
    for key in 'xyz':
        loc[key+'axis']['visible']=False
    return data,loc,'I、J · 前向 0–1° 的离轴角 θ 放大 80 倍，局部方位 φ 保持原值。球面半径只表方向，颜色给出单位立体角功率与前向峰值 3.024 W/sr 的比值。白圈固定 θ = 0.50°，黄点对应“360° 截面”中外圈 270° 的 90.93 dBsm。点击图例隐藏前向散射面，可从原点观察黄点方向。'


def globe():
    from .fig_angle import P0, RCS0, ANG
    raw=fetch(ANG/'sphere.npz')
    db=10*np.log10(np.maximum(raw['W_sr']/P0,1.e-60))
    rho=np.clip(1+db/60,0,1)
    X,Y,Z=np.moveaxis(raw['direction_uvs']*rho[...,None],-1,0)
    val=np.maximum(db,-60.)
    assert np.all(raw['resolved'][db>=-60.])
    labels=[[f'相对强度 {v:.2f} dB<br>等效截面 {RCS0+v:.2f} dBsm'
             if v>=-60. else '低于显示下限 −60 dB' for v in row] for row in db]
    data=[go.Surface(x=X,y=Y,z=Z,surfacecolor=val,text=labels,cmin=-60,cmax=0,colorscale='Inferno',
        lighting=COLOR,showscale=True,name='4π 散射方向图',colorbar=dict(**CB,title='相对强度<br>dB'),
        hovertemplate='%{text}<extra></extra>')]
    t=np.linspace(0,2*np.pi,361)
    for k in range(3):
        v=np.zeros((len(t),3))
        v[:,k]=np.cos(t)
        v[:,(k+1)%3]=np.sin(t)
        data.append(go.Scatter3d(x=v[:,0],y=v[:,1],z=v[:,2],mode='lines',line=dict(color='#A5B9C9',width=2),
                       name='参考圆',showlegend=False,hoverinfo='skip'))
    for j,lab in enumerate('uvs'):
        data.append(mark(np.eye(3)[j],'+'+lab,INK))
        data.append(mark(-np.eye(3)[j],'−'+lab,MUTED))
    s=scene(['u','v','s'],[[-1.12,1.12]]*3,(1.,1.,1.),(.98,-1.3,.68))
    return data,s,'空间角度保持真实比例。相对功率 −60 至 0 dB 对应半径 0 至 1。前向主瓣直接解析，侧后方采用连续体源估计，低于显示下限的方向收至原点。参考圆标出方向，在“主瓣”中可放大查看。'


def lobe():
    from .fig_angle import S0, profile, RCS0
    x,y,p=profile()
    dbsm=10*np.log10(p*4*np.pi/S0)
    data=[go.Surface(x=x,y=y,z=p,surfacecolor=dbsm,cmin=RCS0-30.,cmax=RCS0,colorscale='Viridis',
                    colorbar=dict(**CB,title='等效截面<br>dBsm'),name='前向主瓣',
                    hovertemplate='u 偏角 %{x:.3f}°，v 偏角 %{y:.3f}°<br>强度 %{z:.4f} W/sr<br>等效截面 %{surfacecolor:.2f} dBsm<extra></extra>')]
    s=scene(['u 偏角 (°)','v 偏角 (°)','功率 (W/sr)'],[[-1.,1.],[-1.,1.],[0.,3.18]],(1.24,1.24,1.),(1.26,-1.3,.98))
    return data,s,'横向两轴是能流相对 +s 的方向偏角，竖轴是单位立体角散射功率。颜色表示在指定有限束和局部参考介质中，按结构中心辐照度归一化的等效双站截面。'


def ring_scan():
    from .fig_angle import ANG
    rings=fetch(ANG/'rings.npz')
    phi=np.deg2rad(rings['az'])
    assert phi[0]==0. and np.isclose(phi[-1],2*np.pi)
    data=[]
    for angle,db,color in zip(rings['theta'],rings['dbsm'],(BLUE,TEAL,RED)):
        np.testing.assert_allclose(db[0],db[-1],atol=1e-8,rtol=0.)
        data.append(go.Scatter3d(x=angle*np.cos(phi),y=angle*np.sin(phi),z=db,mode='lines',
            name=f'离轴 {angle:.2f}°',line=dict(color=color,width=7),customdata=rings['az'],
            hovertemplate='<b>%{fullData.name}</b><br>绕轴方位 %{customdata:.1f}°<br>等效截面 %{z:.2f} dBsm<extra></extra>'))
    data[-1].legendgroup='outer'
    notes=[]
    for i,direction in enumerate(['+u','+v','−u','−v']):
        k=i*180
        x,y=angle*np.cos(phi[k]),angle*np.sin(phi[k])
        q=mark([x,y,db[k]],direction,RED,text=False)
        notes.append(dict(x=x,y=y,z=db[k],text=f'<b>{direction}</b>  {db[k]:.2f}',
                 font=dict(size=13,color=INK),ax=[65,67,-71,-65][i],ay=[-8,-20,29,-24][i],
                 arrowcolor=RED,bgcolor='rgba(255,255,255,.94)',borderpad=3))
        q.hovertemplate=f'φ = {i*90}°<br>{db[k]:.3f} dBsm<extra></extra>'
        q.legendgroup='outer'
        data.append(q)
    loc=scene(['朝 u 的偏角 (°)','朝 v 的偏角 (°)','等效截面 (dBsm)'],
              [[-.57,.57],[-.57,.57],[77.,99.]],(1.31,1.31,.9),(1.37,-1.54,.92))
    loc['annotations']=notes
    return data,loc,'固定入射方向，沿三个离轴角各扫一周，方位从 +u 朝 +v 计。圆周半径表示离轴角，竖轴表示等效双站截面。外圈沿 v 向比 u 向约强 11.76 dB。三个扫描圆全部位于直接解析区。'


def metrics_html():
    m=table('metrics.csv','metric')
    def row(label,k,f,n):
        a,b,c=[f*float(m[k][j]) for j in ('case1','case2','case2_minus_case1')]
        return f'<tr><th scope="row">{label}</th><td>{a:.{n}f}</td><td>{b:.{n}f}</td><td>{c:+.{n}f}</td></tr>'.replace('>-','>−')
    return ''.join(row(*a) for a in [
        ('转折高度 (km)','turning_height_km',1,3),('回地地程 (km)','surface_to_landing_km',1,3),
        ('RX 群时延 (ms)','fixed_RX_group_delay_ms',1,6),('RX 到达仰角 (°)','RX_el_deg',1,4),
        ('RX 来向方位 (°)','RX_az_deg',1,4),('固定 RX 功率 (mW)','RX_fixed_W',1000,3),
        ('模式损耗 (dB)','RX_loss_dB',1,3)])


def build():
    d=sample()
    detail_traces,detail_axes=body_detail()
    items=[]
    for key,name,func in [('path','全程',lambda:link(d)),('uvs','路径坐标',lambda:geographic(d)),
            ('rx','接收端',terminal),('window','局部几何',lambda:local(d)),
            ('faces','观测盒',lambda:box(d)),('sphere','全天球',globe),
            ('cap','前向散射面',lambda:angular_cap(d)),('peak','主瓣',lobe),('scan','360° 截面',ring_scan)]:
        data,axes,caption=func()
        detail=detail_axes if key in ('path','uvs') else None
        if detail is not None:
            data+=detail_traces
            assert sum(tr.legendgroup==BODY_GROUP for tr in data)==len(detail_traces)+4
        items.append(dict(key=key,name=name,data=[tr.to_plotly_json() for tr in data],axes=axes,caption=caption,
                          detail=detail))
    payload=json.dumps(items,cls=PlotlyJSONEncoder,separators=(',',':'),ensure_ascii=False)
    assert len(items)==9 and 'NaN' not in payload and 'Infinity' not in payload
    text="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>10 MHz 单程反射与散射 · 三维交互图</title>
<style>body{margin:0;background:#fcfdff;color:#17304a;font:16px/1.55 'Microsoft YaHei',sans-serif}
main{max-width:1450px;margin:auto;padding:15px 3vw}header,nav{display:flex;flex-wrap:wrap;align-items:center;gap:9px}
header{justify-content:space-between}h1{font-size:21px;margin:4px 0}
button{border:1px solid #a8bbcb;border-radius:5px;background:white;color:#164768;font:inherit;font-size:14px;padding:5px 10px;cursor:pointer}
button[aria-pressed=true]{background:#155a87;color:white;border-color:#155a87}
#view{width:100%;height:65vh;min-height:410px;background:white;margin-top:10px;border:1px solid #e0e7ef}
#view.has-detail .modebar{top:30px}
#status{font-size:14px;color:#3d5970;margin:5px 0}p{margin:10px 0}#caption{max-width:1100px}
details{margin-top:12px;border-top:1px solid #d4dee6;padding:10px 0;font-size:15px}
summary{cursor:pointer;font-weight:600}a{color:#0a6588}table{width:100%;max-width:900px;border-collapse:collapse;margin:10px 0;font-size:14px}
td,th{padding:5px 9px;text-align:right;border-bottom:1px solid #d4dee6;font-variant-numeric:tabular-nums}
th:first-child{text-align:left}td:nth-child(3){color:#b23710}#meta{font-size:14px;color:#39566e;margin-top:6px}
@media(max-width:800px){button{font-size:13px;padding:4px 8px}#view{min-height:380px}#view.has-detail{height:79vh;min-height:595px}#view.has-detail .modebar{top:116px}h1{font-size:18px}td,th{font-size:11px;padding:4px 2px}}</style>
<script>""" + get_plotlyjs()+"""</script></head><body><main>
<header><h1>10 MHz 单程反射与散射</h1><nav aria-label="三维视图"></nav><button id="spin">旋转一周</button></header>
<p id="meta">O → O　单跳　1 W　仰角 25°　方位 0°　固定 RX 1217.893 km　｜　2020-06-01 12:00 UTC　IGRF-14　含碰撞　·　<a href="#overlay">路径叠加六面与散射方向</a>　·　<a href="figures/13_uvs_atlas.pdf">综合图 A–J</a></p>
<section role="img" aria-label="可旋转的传播路径与散射场" id="view"></section>
<p id="caption" aria-live="polite"></p><p id="status">拖动可分别旋转各图，滚轮可缩放。点击图例切换图层，悬停可读数。再次选择当前视图可复位。</p>
<details><summary>对照综合图查看两例结果、沿程参数和散射读数</summary>
<table><thead><tr><th>物理量</th><th>案例 1</th><th>案例 2</th><th>案例 2 减 1</th></tr></thead>
<tbody>"""+metrics_html()+"""</tbody></table>
<p><b>A、B</b>　案例 1 为分层电离层，案例 2 加入场向泡和局部体。两例发射方向与接收模式相同。主表的到达角取接收角谱峰向，功率和时延取固定 RX 模式。</p>
<p><b>C–F</b>　案例 1 的射线累计碰撞吸收为 8.820 dB。场向泡沿地磁场和垂直于地磁场的标准差为 150 和 50 km，带泡参考路径上的最大耗减为 4.847%。两例沿同一地程的高度差正峰值为 1.677 km。</p>
<p>本算例的局部体是叠加在带泡背景上的局地高斯电子密度增强区。在体心 C，增量为同点 Chapman F2 项的 5%。橙色椭球表示相对增量系数降至中心值 1/e 的位置，椭球外侧仍有平滑衰减。C 沿 +u 偏离波动窗原点 P 2 km，三个方向的 1/e 半轴依次为 4、1.2 和 0.2 km。案例 2 的代表线在该轮廓内穿行约 346.41 m。</p>
<p><b>G、H</b>　保持场向泡，切换局部体并对两组复场作差。前向面的亮斑峰 Q 在 u = 0.20 km，介质增量中心 C 在 u = 2.00 km。固定 RX 上局部体的净功率贡献为 −64.66 μW。</p>
<p><b>I、J</b>　离轴角 θ 从 +s 量起，方位 φ 由 +u 朝 +v 增加。0.50° 扫描圈上，φ = 0°、90°、180°、270° 依次为 79.17、90.92、79.33、90.93 dBsm，最大与最小相差 11.76 dB。</p>
</details>
</main><script>const items="""+payload+""";
const view=document.querySelector('#view'),nav=document.querySelector('nav'),caption=document.querySelector('#caption');
const spin=document.querySelector('#spin');
const compact=matchMedia('(max-width: 800px)');
let timer=0, pending=Promise.resolve();
function stop(){clearInterval(timer);timer=0;spin.textContent='旋转一周'}
view.addEventListener('pointerdown',stop);
spin.onclick=()=>{
  if(timer){stop();return}
  const {x,y,z}=view.layout.scene.camera.eye, start=performance.now();
  spin.textContent='停止旋转';
  timer=setInterval(()=>{
    const f=Math.min((performance.now()-start)/12000,1), a=f*2*Math.PI;
    Plotly.relayout(view,{'scene.camera.eye':{x:x*Math.cos(a)-y*Math.sin(a),y:y*Math.cos(a)+x*Math.sin(a),z}});
    if(f>=1)stop()
  },50)
};
async function show(i,overlay){
  stop();
  const v=items[i], small=compact.matches;
  view.classList.toggle('has-detail',Boolean(v.detail));
  [...nav.children].forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
  const layout={scene:structuredClone(v.axes),margin:{l:8,r:small?0:95,t:4,b:0},font:{family:'Microsoft YaHei,Arial,sans-serif',size:13,color:'#17304a'},
  legend:{orientation:'h',x:0.01,y:1,xanchor:'left',yanchor:'top',bgcolor:'rgba(255,255,255,.78)',font:{size:small?10:12},groupclick:'togglegroup'},
  paper_bgcolor:'#ffffff',hoverlabel:{font:{family:'Microsoft YaHei,Arial,sans-serif'}},showlegend:true};
  if(view.data) Plotly.purge(view);
  const traces=structuredClone(v.data);
  if(overlay && v.key==='uvs'){
    for(const tr of traces){
      if(['inset','direction'].includes(tr.legendgroup))tr.visible=true;
      if(tr.name==='u–v 横截面示意')tr.visible='legendonly';
    }
  }
  let detailTitle, centerLabel;
  if(v.detail){
    layout.margin.r=small?19:12;
    layout.scene.domain=small?{x:[.018,.89],y:[.423,.905]}:{x:[.021,.626],y:[0,.89]};
    for(const axis of 'xyz')layout.scene.aspectratio[axis]*=small?.61:.86;
    layout.scene2=structuredClone(v.detail);
    layout.scene2.domain=small?{x:[.03,.96],y:[.045,.368]}:{x:[.712,.998],y:[.06,.836]};
    if(small)for(const axis of 'xyz')layout.scene2.aspectratio[axis]*=1.21;
    detailTitle={xref:'paper',yref:'paper',x:small?.49:.855,y:small?.39:.745,
      xanchor:'center',yanchor:'bottom',showarrow:false,text:'<b>局部体放大</b> · s 向拉伸 5 倍',font:{color:'#924306',size:small?12:14}};
    layout.annotations=[structuredClone(detailTitle)];
    const center=traces.find(tr=>tr.name==='C' && !tr.scene);
    centerLabel={x:center.x[0],y:center.y[0],z:center.z[0],ax:small?35:56,ay:small?38:61,
      arrowcolor:'#924306',arrowsize:1.1,arrowhead:0,arrowwidth:1.25,
      bgcolor:'rgba(255,253,250,.93)',borderpad:2,text:'<b>C</b>　局部体体心',font:{color:'#924306',size:small?10:12}};
    layout.scene.annotations=[structuredClone(centerLabel)];
    const curtain=traces.find(tr=>tr.name==='背景电子密度');
    Object.assign(curtain.colorbar,{x:small?.883:.626,y:small?.662:.464,len:small?.345:.66,thickness:small?8:11});
  }
  await Plotly.newPlot(view,traces,layout,{responsive:true,displaylogo:false,scrollZoom:true,displayModeBar:true});
  if(v.detail){
    const tagged=view.data.findIndex(tr=>tr.legendgroup==='density-structures');
    let shown=true;
    view.on('plotly_restyle',()=>{
      const visible=view.data[tagged].visible;
      const next=visible!=='legendonly'&&visible!==false;
      if(next===shown)return;
      shown=next;
      const title=shown?structuredClone(detailTitle):{...detailTitle,text:'场向泡与局部体已隐藏'};
      Plotly.relayout(view,{annotations:[title],'scene.annotations':shown?[structuredClone(centerLabel)]:[],
                         'scene2.annotations':shown?structuredClone(v.detail.annotations):[]});
    });
  }
  if(v.key==='scan'||v.key==='cap'){
    const tagged=view.data.findIndex(tr=>tr.legendgroup===(v.key==='scan'?'outer':'observed'));
    view.on('plotly_restyle',()=>{
      const visible=view.data[tagged].visible;
      Plotly.relayout(view,{'scene.annotations':visible==='legendonly'||visible===false?[]:structuredClone(v.axes.annotations)});
    });
  }
  caption.textContent=v.caption; view.dataset.active=v.name;
}
function openView(){
  const overlay=location.hash==='#overlay';
  const key=overlay?'uvs':location.hash.slice(1);
  const i=Math.max(0,items.findIndex(v=>v.key===key));
  pending=pending.then(()=>show(i,overlay)).catch(e=>caption.textContent='请在支持 WebGL 的浏览器中打开。'+e.message);
}
items.forEach(v=>{const b=document.createElement('button');b.textContent=v.name;
  b.onclick=()=>{if(location.hash==='#'+v.key)openView();else location.hash=v.key};nav.appendChild(b)});
window.addEventListener('hashchange',openView);compact.addEventListener('change',openView);openView();
</script></body></html>"""
    out=REPORT/'3D.html'
    temporary=out.with_suffix('.html.tmp')
    temporary.write_text(text,encoding='utf-8')
    temporary.replace(out)
    print('Offline 3D HTML',len(text), 'characters')


if __name__=='__main__':
    build()
