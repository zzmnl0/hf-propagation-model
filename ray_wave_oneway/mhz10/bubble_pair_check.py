"""Same-receiver sensitivity of the O-mode calculation to the common spatial potential."""
import argparse
import json
import numpy as np
from .bubble_pe import ROOT, modes, potential, propagate, hermgauss, correction
from .bubble_transfer import dataset, gaussian, kernel

DEST = ROOT/'pair_check'


def paired(n, jet, stride, df=0):
    d, _, port = dataset(df)
    s = d['s_km']*1000
    g,w = hermgauss(n)
    report = dict(order=n,jet_m=jet,stride=stride,frequency_offset_Hz=df)
    H = []
    out = {}
    for tag in 'AB':
        inv,unit = modes(d,tag)
        V,diag = potential(d,inv,g,jet,medium=tag)
        co = propagate(s[::stride],unit[::stride],V[::stride],g,w)
        assert np.max(abs(np.sum(abs(co)**2,axis=(1,2))-1.))<1e-8
        idx=(np.arange(n)[:,None]>=n-2)|(np.arange(n)[None,:]>=n-2)
        prefix='A_' if tag=='A' else ''
        pe = {prefix+'inverse_L':inv[::stride],prefix+'coef':co}
        b = gaussian(d,tag)
        k = kernel(d,tag,port)
        amp = []
        for dx in (125.,100.):
            x = np.arange(-20000.,20000.1,dx)
            uv = np.stack(np.meshgrid(x,x,indexing='ij'),axis=-1)
            field = b.sample(uv)*correction(d,pe,-1,uv,tag=tag)
            amp.append(k.project(uv,field,dx*dx))
        assert abs(amp[0]-amp[1]) < 3.e-10
        H.append(amp[-1])
        out[tag] = field
        report[tag] = dict(power_mW=float(1000*abs(H[-1])**2),phase_deg=float(np.angle(H[-1],deg=True)),
                           max_top_two_mode_fraction=float(np.max(np.sum(abs(co[:,idx])**2,axis=1))),
                           exit_perturbation_norm=float(np.sqrt(max(0.,2*(1-co[-1,0,0].real)))),
                           max_central_k_error=float(np.max(abs(diag[:,1]))))
        print(tag,report[tag],flush=True)
    ratio = H[1]/H[0]
    report.update(loss_increase_dB=float(-20*np.log10(abs(ratio))),
                  phase_change_deg=float(np.angle(ratio,deg=True)),
                  difference_power_W=float(np.sum(abs(out['B']-out['A'])**2)*dx**2))
    print(report,flush=True)
    DEST.mkdir(exist_ok=True)
    (DEST/f'n{n}_jet{jet:g}_ds{stride}_df{df}.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--order',type=int,default=16)
    cli.add_argument('--jet',type=float,default=125.)
    cli.add_argument('--stride',type=int,default=1)
    cli.add_argument('--df',type=int,default=0)
    a = cli.parse_args()
    paired(a.order,a.jet,a.stride,a.df)
