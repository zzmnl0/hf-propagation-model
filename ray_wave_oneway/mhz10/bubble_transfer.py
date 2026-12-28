"""Matched RX projection on the S=1050 km common exit and PE order checks."""
import argparse
import json
import numpy as np
from .link import F0, PORTS, source_rx, fetch, optical_map
from .beam_attenuation import attenuate_gaussian
from .beam_optics import Gaussian, ReceiverKernel
from .receive import central_delay, power_change, FREQ_AXIS
from .bubble_pe import ROOT, correction, hermite, modes, propagate, hermgauss

DEST=ROOT/'transfer'


def dataset(df=0, name='main'):
    folder=f'df{df:+d}' if df else ''
    port=ROOT/'beams'/folder
    d,pe=fetch(port/'main.npz'),fetch(ROOT/'pe'/folder/(name+'.npz'))
    assert d['frequency_hz']==F0+df
    assert d['s_km'][-1]==pe['s_km'][-1]==1050.
    if name=='main':
        assert 'A_coef' in pe and pe['coef'].shape==pe['A_coef'].shape
        np.testing.assert_array_equal(d['s_km'],pe['s_km'])
    return d,pe,port


def gaussian(d,tag,i=-1):
    return Gaussian(*(d[tag+'_'+k][i] for k in ('center_m','tangent_rad_m',
                     'curvature_rad_m2','amplitude_sqrtW_m')))


def kernel(d,tag,port,rx=None):
    tail=fetch(port/f'tail_{tag}_1050.npz')
    meta=fetch(PORTS/'geometry.npz')
    assert tail['freq_hz']==d['frequency_hz']
    np.testing.assert_allclose(tail['basis_in'],d['basis'][-1],atol=1e-10)
    np.testing.assert_allclose(tail['section_origin_km'],d['origin_km'][-1],atol=1e-8)
    if rx is None:
        rx=source_rx(float(d['frequency_hz']),meta)[1]
    op=optical_map(tail,d[tag+'_pol'][-1],meta['rx_pol'])
    t=op.receiver_kernel(rx).template_on_exit
    return ReceiverKernel(attenuate_gaussian(t,tail['loss_gradient'],op.q_in_m,op.p_in_rad_m))


def project(d,pe,port):
    A,B=(gaussian(d,k) for k in 'AB')
    ka,kb=(kernel(d,k,port) for k in 'AB')
    ref,quad=ka.overlap(A),kb.overlap(B)
    # Cross-check the two independent modal projections in Cartesian metres.
    results=[]
    for extent,dx in ((18000.,150.),(20000.,100.)):
        x=np.arange(-extent,extent+dx*.5,dx)
        uv=np.stack(np.meshgrid(x,x,indexing='ij'),axis=-1)
        row=[]
        for tag,g,k,exact in [('A',A,ka,ref),('B',B,kb,quad)]:
            beam=g.sample(uv)
            z=correction(d,pe,-1,uv,tag=tag)
            assert abs(k.project(uv,beam,dx**2)-exact)<3.e-11
            assert abs(dx**2*np.sum(abs(z*beam)**2)/g.power_W-1)<2.e-9
            row.append(k.project(uv,beam*z,dx**2))
        results.append(np.array(row))
    err=np.max(abs(results[0]-results[1]))
    assert err<5.e-11
    return np.array([results[-1][0],quad,results[-1][1]]),float(err)


def checks():
    d,pe,port=dataset()
    inv,unit=modes(d)
    nodes,w=hermgauss(8)
    idx=np.linspace(0,len(inv)-1,101,dtype=int)
    identity=propagate(np.arange(101.),np.repeat(unit[:1],101,axis=0),np.zeros((101,8,8)),nodes,w)
    assert np.max(abs(identity-identity[0]))<5.e-13
    x=np.array([[320.,-140.],[560.,230.],[-525.,420.]])
    z,dz=correction(d,pe,-1,x,True)
    fd=np.stack([(correction(d,pe,-1,x+q)-correction(d,pe,-1,x-q))/.2 for q in .1*np.eye(2)],axis=-1)
    assert np.max(abs(dz-fd))<4.e-13
    H,err=project(d,pe,port)
    stats={}
    for name in ('main','test18','test24','jet31','half_sections','spatial'):
        d2,p2,_=dataset(0,name)
        h,e=project(d2,p2,port)
        report=dict(loss_shift_dB=float(-20*np.log10(abs(h[-1]/h[0]))),error=e,
                    phase_shift_deg=float(np.angle(h[-1]/h[0],deg=True)))
        for tag,prefix,ii in [('A','A_',0),('B','',2)]:
            u=p2[prefix+'coef']
            u0=pe[prefix+'coef']
            n=u0.shape[-1]-u.shape[-1]
            old=u0[::(len(u0)-1)//(len(u)-1)]
            residual=np.linalg.norm(np.pad(u,((0,0),(0,n),(0,n)))-old,axis=(1,2))
            report[tag]=dict(rx_mW=float(1e3*abs(h[ii])**2),change_vs_main_uW=float(1e6*(abs(h[ii])**2-abs(H[ii])**2)),
                             maximum_norm_residual=float(residual.max()),exit_norm_residual=float(residual[-1]))
        stats[name]=report
    stats['quadratic_rx_mW'] = float(abs(H[1])**2*1000.)
    stats['clear_rx_mW']=float(abs(H[0])**2*1000.)
    print(stats,flush=True)
    (DEST/'convergence.json').write_text(json.dumps(stats,indent=2),encoding='utf8')


def sweep():
    all_H=[]
    integrity=[]
    first=fetch(ROOT/'beams/main.npz')
    for f in FREQ_AXIS:
        d,pe,port=dataset(f)
        for key in ('s_km','basis','origin_km'):
            np.testing.assert_allclose(d[key],first[key],rtol=0,atol=5e-11)
        H,err=project(d,pe,port)
        all_H.append(H)
        integrity.append(err)
    A,Q,B=np.array(all_H).T
    j=FREQ_AXIS.tolist().index(0)
    result={'max_quadrature_error':max(integrity)}
    for tag,h in [('A',A),('quadratic',Q),('B',B),('difference',B-A)]:
        result[tag]=dict(power_W=float(abs(h[j])**2),loss_dB=float(-20*np.log10(abs(h[j]))),
                         phase_deg=float(np.angle(h[j],deg=True)),delay=central_delay(FREQ_AXIS,h,.00465))
    for tag,x,y in [('bubble',A,B),('higher_order',Q,B)]:
        result[tag]=dict(**power_change(x[j],y[j]),delay=central_delay(FREQ_AXIS,y/x,0.))
    (DEST/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    np.savez(DEST/'transfer.npz',offset_Hz=FREQ_AXIS,A=A,B=B,quadratic=Q)
    print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep',action='store_true')
    DEST.mkdir(parents=True,exist_ok=True)
    if parser.parse_args().sweep:
        sweep()
    else:
        checks()
