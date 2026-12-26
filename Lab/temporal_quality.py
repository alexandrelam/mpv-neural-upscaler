# SPDX-License-Identifier: MIT
"""Compare shader outputs with the same model given zero temporal information."""
import json
import sys
import numpy as np
from paths import root,work
from temporal_test import MODES,CLIPS,pan_frame
from validation import luma,gradient


def references(clip):
    if clip=='pan':
        for i in range(12):
            yield pan_frame(i).astype(np.float32) @ np.array([.2126,.7152,.0722],np.float32)
    else:
        name='old_town_cross' if clip=='street' else 'park_joy-motion'
        with (work/(name+'.y4m')).open('rb') as f:
            assert f.readline().startswith(b'YUV4MPEG2 W3840 H2160')
            for i in range(12):
                assert f.readline().startswith(b'FRAME')
                y=np.frombuffer(f.read(3840*2160),np.uint8).reshape(2160,3840)
                f.seek(3840*1080,1)
                yield np.clip((y.astype(np.float32)-16)*(255/219),0,255)


def detail(y):
    # Correlation with the source after a fixed horizontal + vertical high pass.
    return y[2:-2,2:-2]-.25*(y[4:,2:-2]+y[:-4,2:-2]+y[2:-2,4:]+y[2:-2,:-4])


def score(clip):
    for mode in MODES:
        stats=json.loads((work/f'{clip}-{mode}-seq.json').read_text())['stats']
        fps=24 if clip=='pan' else 50
        assert set(round(s['pts']*fps) for s in stats)==set(range(12))
        assert all(s['active'] and s['hwdec-current']=='no' for s in stats)
        if mode not in ('natural','vivid'):
            assert all(s['passes']>=6 for s in stats)
    frames=[]
    last={}
    for i,ref in enumerate(references(clip)):
        start=i==0 or (clip=='pan' and i%4==0)
        row={'reset':start}
        hr=detail(ref)
        for mode in MODES:
            y=luma(f'{clip}-{mode}-seq-{i}.png')
            if mode==MODES[0]:
                temporal=y
            if mode==MODES[1]:
                row['history_mae']=float(np.abs(temporal-y).mean())
            e=y-ref
            h=detail(y)
            metrics=dict(psnr=float(10*np.log10(255**2/np.mean(e*e))),
                         gradient=gradient(y),
                         correlation=float(np.mean(hr*h)/np.sqrt(np.mean(hr*hr)*np.mean(h*h))))
            if not start:
                metrics['change_rmse']=float(np.sqrt(np.mean((e-last[mode])**2)))
            last[mode]=e
            row[mode]=metrics
        frames.append(row)
    active=[r for r in frames if not r['reset']]
    results={m:{k:float(np.mean([r[m][k] for r in active])) for k in active[0][m]} for m in MODES}
    print(clip,results,flush=True)
    print('History MAE', [round(r['history_mae'],3) for r in frames],flush=True)
    return dict(mean_after_first=results,frames=frames)


if __name__=='__main__':
    fidelity='--fidelity' in sys.argv
    if fidelity:
        MODES=['fidelity','single']
    data={c:score(c) for c in CLIPS}
    (root/('temporal_fidelity.json' if fidelity else 'temporal_quality.json')).write_text(json.dumps(data,indent=2))
