# SPDX-License-Identifier: MIT
"""Score the actual 1080p window captures, excluding letterboxing."""
import json
import numpy as np
from PIL import Image
from paths import root, work
from restore_test import film, park


def frame(clip, mode, i):
    if mode=='ref':
        clip = 'park' if clip.startswith('park') else 'film'
    im = Image.open(work/f'r1-{clip}-{mode}-{i}.png')
    assert im.size==(1920,1080)
    return im.convert('RGB')


def luma(clip, mode, i):
    im = frame(clip,mode,i)
    if not clip.startswith('park'):
        im = im.crop((0,140,1920,940))
    return np.asarray(im,dtype='f') @ np.array([.2126,.7152,.0722],dtype='f')


def quality(ref,x):
    def avg(a):
        return a.reshape(len(a)//8,8,240,8).mean(axis=(1,3),dtype=np.float64)
    a,b = avg(ref),avg(x)
    ssim = ((2*a*b+6.5025)*(2*(avg(x*ref)-a*b)+58.5225))/((a*a+b*b+6.5025)*(avg(x*x)+avg(ref*ref)-a*a-b*b+58.5225))
    mse = np.mean((x-ref)**2,dtype=np.float64)
    return dict(psnr=10*np.log10(255**2/mse),ssim=ssim.mean(),mae=float(np.abs(x-ref).mean()))


def score():
    results = {}
    for clip,targets in [('film750',film),('film1400',film),('hevc1400',film[:13]),('park1400',park)]:
        rows = []
        for i,t in enumerate(targets):
            ref = luma(clip,'ref',i)
            row = {m:quality(ref,luma(clip,m,i)) for m in ['input','deblock','restore']}
            rows.append(dict(seconds=t,**row))
        mean = {m:{k:np.mean([r[m][k] for r in rows]) for k in row[m]} for m in row}
        results[clip] = dict(mean=mean,frames=rows)
        print(clip, json.dumps(mean))
        print('dB changes', [round(r['restore']['psnr']-r['input']['psnr'],3) for r in rows])
    (root/'restore1x_quality.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    score()
