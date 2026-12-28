"""The local 1/e surface, its intersection with case 2, and common plot symbols."""
from functools import lru_cache

import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Ellipse
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from .art import INK, RED, GOLD, OUTPUT
from .scene import chart, ecef_to_geodetic, fetch

G = fetch(OUTPUT/'links/geometry.npz')
C = G['body_uvs_m']*.001
RADII = G['scales_m']*.001
OCHRE = '#924306'
np.testing.assert_allclose([C, RADII], [[2,0,0],[4,1.2,.2]])


def ecef(uvs):
    return G['origin_km']+np.asarray(uvs)@G['basis']


def body():
    """One e-fold of the density increment coefficient, in local km."""
    t,p = np.meshgrid(np.linspace(0.,2*np.pi,61),np.linspace(-np.pi/2,np.pi/2,33))
    return C+RADII*np.stack((np.cos(t)*np.cos(p),np.sin(t)*np.cos(p),np.sin(p)),axis=-1)


@lru_cache(maxsize=1)
def crossing():
    """Use the stitched representative line, including its bubble-reference displacement."""
    track = fetch(OUTPUT/'paths/fine/case2.npz')
    pts = (track['trajectory_ecef_km'][track['segment']==1]-G['origin_km'])@G['basis'].T
    uv = PchipInterpolator(pts[:,2], pts[:,:2], extrapolate=False)
    q = np.sum(((pts-C)/RADII)**2,axis=1)-1
    indices = np.flatnonzero(np.diff(q<=0))
    assert len(indices)==2 and q[0]>0 and q[-1]>0
    def level(s):
        return np.sum(((np.r_[uv(s),s]-C)/RADII)**2)-1
    s = np.array([brentq(level,*pts[i:i+2,2]) for i in indices])
    edges = np.c_[uv(s),s]
    inside = np.vstack((edges[0],pts[q<0],edges[1]))
    length_m = np.linalg.norm(np.diff(inside,axis=0),axis=1).sum()*1000
    ground = chart(ecef_to_geodetic(ecef(edges)))[:,0]
    np.testing.assert_allclose(s,[-.173205,.173205],atol=2e-6)
    np.testing.assert_allclose(ground,[543.7088,544.0071],atol=.0001)
    assert abs(length_m-346.41)<.01
    return pts,edges,ground,length_m


def location(ax, xy):
    """C is a point symbol. The shape is shown in a separate magnified view."""
    ax.scatter(*xy,marker='D',s=68,facecolor=GOLD,edgecolors='white',lw=1.3,zorder=18)


def closeup(ax, bounds, xy, *, compact=False):
    """An oblique view of the original UVS mesh and the ray, independent of the map scale."""
    inset = ax.inset_axes(bounds,zorder=21)
    inset.set(xticks=[],yticks=[],xlim=(-3.6,7.3),ylim=(-3.6,3.6))
    inset.set_aspect('equal',anchor='E')
    inset.set_facecolor('#FFFDFA')
    for sp in inset.spines.values():
        sp.set_visible(True)
        sp.set_color('#BB7A2F')
        sp.set_linewidth(.95)
    # Rotate an orthographic camera, with fivefold longitudinal stretch for the thin body.
    a,b = np.deg2rad([21.,28.])
    rot = np.array([[np.cos(a), np.sin(a),0.],
                    [-np.sin(a)*np.sin(b),np.cos(a)*np.sin(b),np.cos(b)]]).T
    pr = np.diag([1.,1.,5.])@rot
    shell = body()@pr
    center=C@pr
    # True silhouette of the projected ellipsoid.
    t = np.linspace(0,2*np.pi,145)
    r = RADII[:,None]*pr
    hull = center+np.c_[np.cos(t),np.sin(t)]@np.linalg.cholesky(r.T@r).T
    inset.fill(*hull.T,fc='#FFCA79',ec=OCHRE,lw=1.05,zorder=1)
    for ring in [*shell[8:25:8],*shell.transpose(1,0,2)[::10]]:
        inset.plot(*ring.T,c='#B8620B',lw=.52,alpha=.78,zorder=2)
    path,edges,_,_=crossing()
    curve=path[np.abs(path[:,2])<=.47]@pr
    inset.plot(*curve.T,color=RED,lw=1.9,zorder=3)
    inset.annotate('',xy=(0,2.12),xytext=(0,1.45),
                   arrowprops=dict(arrowstyle='-|>',color=RED,lw=1.8,shrinkB=0))
    inset.plot(*(edges@pr).T,'o',ms=3.3,mfc='white',mec=RED,mew=1,zorder=4)
    inset.plot([0,center[0]],[0,center[1]],c=INK,lw=.95,ls='--',zorder=4)
    inset.scatter(0,0,c=INK,s=25,ec='white',lw=.85,zorder=5)
    inset.scatter(*center,c=OCHRE,s=30,ec='white',lw=.85,marker='D',zorder=5)
    size=8.6 if compact else 9.5
    for x,y,txt,col in [(-.66,.14,'P',INK),(center[0]+.68,center[1]-.23,'C',OCHRE),
                        (.91,1.79,'+s',RED)]:
        lab=inset.text(x,y,txt,ha='center',va='center',color=col,weight='bold',fontsize=size,zorder=6)
        lab.set_path_effects([patheffects.withStroke(linewidth=2.3,foreground='white')])
    inset.text(.5,.90,'局部体放大   ·   1/e 面',ha='center',va='center',transform=inset.transAxes,
               fontsize=size+.4,weight='bold',color=OCHRE)
    scale='PC = 2 km    s 向 ×5' if compact else 'PC = 2 km    s 向拉伸 5 倍'
    inset.text(.5,.092,scale,ha='center',va='center',transform=inset.transAxes,
               fontsize=size-.45,color=INK)
    if xy is not None:
        target=ax.transAxes.inverted().transform(ax.transData.transform(xy))
        right=target[0]>=bounds[0]+bounds[2]*.5
        start=(bounds[0]+bounds[2]*right,bounds[1]+bounds[3]*.28)
        ax.annotate('',xy=xy,xytext=start,textcoords='axes fraction',
                    arrowprops=dict(arrowstyle='-',color=OCHRE,lw=1.1,shrinkA=0,shrinkB=5),zorder=14)
        location(ax,xy)
    return inset


def projection(ax, plane='uv', *, dark=True, center=True):
    """Orthogonal projection on a face, not an intersection of the body with that face."""
    i,j = ['uvs'.index(k) for k in plane]
    c = C[[i,j]]
    ellipse = Ellipse(c,2*RADII[i],2*RADII[j],fill=False,edgecolor='#FFBB37' if dark else OCHRE,
                      linewidth=1.25 if dark else .9,linestyle=(0,(4,2.6)),zorder=4)
    ellipse.set_path_effects([patheffects.withStroke(linewidth=2.1,foreground='#432902' if dark else 'white')])
    ax.add_patch(ellipse)
    if center:
        ax.plot(*c,marker='D',color=GOLD,ms=5 if dark else 3.4,mec='white',mew=.8,zorder=5)
