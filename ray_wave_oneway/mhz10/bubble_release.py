"""Stage and verify the standalone 10 MHz plasma-bubble report."""
import argparse
import re
import shutil
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .art import REPORT, ART, DATA
from .bubble_pe import ROOT

SUB=REPORT/'泡体自身'
MAIN='AH3D_10MHz_单程反射散射分析.md'
GUIDE='路径上的UVS坐标系与六面散射图解.md'


def stage(complete):
    (SUB/'figures'/'bubble_atlas').mkdir(parents=True,exist_ok=True)
    (SUB/'data').mkdir(exist_ok=True)
    files=[SUB/MAIN,SUB/GUIDE]
    inputs=[ART/'02_environment.png',DATA/'environment.csv',DATA/'absorption.csv',
            *ART.glob('bubble_*.png'),ART/'bubble_atlas.pdf',*(ART/'bubble_atlas').glob('*.png'),
            *DATA.glob('bubble_*.csv')]
    cutoff=(ROOT/'pe/main.npz').stat().st_mtime
    for source in inputs:
        if 'convergence' in source.name or '_check' in source.name:
            continue
        if source.name.startswith('bubble_radiation') and not complete:
            continue
        if source.name.startswith('bubble_') and 'backward' not in source.name:
            assert source.stat().st_mtime>=cutoff,source
        files.append(SUB/source.relative_to(REPORT))
        shutil.copy2(source,files[-1])
    if complete:
        src=REPORT/'bubble.html'
        assert src.stat().st_mtime>=max((ROOT/k).stat().st_mtime for k in
            ['radiation/summary.json','rx/metrics.json','exit/metrics.json','faces/pe.json'])
        files.append(SUB/'3D.html')
        shutil.copy2(src,files[-1])
    return files


def verify(files):
    folder=SUB
    published={p.resolve() for p in files}
    assert all(p.is_relative_to(folder.resolve()) for p in published)
    html=(folder/'3D.html').read_text(encoding='utf8')
    views=set(re.findall(r'"key":"([a-z]+)","name":',html.partition('const items=')[2]))
    assert {'path','exit','landing','near','rx'}<=views,views
    count=0
    for md in (MAIN,GUIDE):
        t=(folder/md).read_text('utf8')
        assert t.count('$$')%2==0 and '\ufffd' not in t
        for link in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',t):
            if link.startswith(('https://','http://')):
                continue
            path,_,anchor=link.partition('#')
            file=folder/(path or md)
            assert file.is_file() and file.stat().st_size>0 and file.resolve() in published,file
            if anchor and file.suffix=='.md':
                assert f'id="{anchor}"' in file.read_text('utf8'),link
            if anchor and file.suffix=='.html':
                assert anchor in views,link
            count+=1
    assert {p.stem for p in files if p.parent==SUB/'figures/bubble_atlas'}==set('ABCDEFGHIJ')
    print(folder.name,'links',count)


def archive(root,target,items):
    tmp=target.with_suffix('.zip.tmp')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=6) as bundle:
        for file in sorted(items):
            bundle.write(file,Path(target.stem)/file.relative_to(root))
    with ZipFile(tmp) as bundle:
        assert bundle.testzip() is None
        assert len(set(bundle.namelist()))==len(items)
        for file in items:
            key=(Path(target.stem)/file.relative_to(root)).as_posix()
            assert bundle.read(key)==file.read_bytes(),key
    tmp.replace(target)
    print(target.name,len(items),target.stat().st_size)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--complete',action='store_true')
    args=parser.parse_args()
    files=stage(args.complete)
    if args.complete:
        verify(files)
        archive(SUB,REPORT.parent/'AH3D_10MHz_泡体自身.zip',files)
