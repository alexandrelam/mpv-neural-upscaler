# SPDX-License-Identifier: MIT
"""Compare matched native-size mpv output and isolate recurrent features."""
import json
import sys
import numpy as np
from PIL import Image
from paths import root,work
from restore_motion import score
from restore_quality import luma,quality


def samples():
    data=json.loads((root/'restore1x_quality.json').read_text())
    for clip,info in data.items():
        rows=info['frames']
        for i,row in enumerate(rows):
            row['recurrent']=quality(luma(clip,'ref',i),luma(clip,'recurrent',i))
        mean=info['mean']
        mean['recurrent']={k:np.mean([r['recurrent'][k] for r in rows]) for k in row['recurrent']}
        print(clip,'input, restore, recurrent',[(round(float(mean[m]['psnr']),5),round(float(mean[m]['ssim']),6)) for m in ['input','restore','recurrent']])
        print('wins vs Restore',sum(int(r['recurrent']['psnr']>r['restore']['psnr']) for r in rows))
    (root/'recurrent_quality.json').write_text(json.dumps(data,indent=2)+'\n')


def burst():
    data=json.loads((root/'restore1x_motion.json').read_text())
    for mode in ('recurrent','memoryless','paironly','fixed'):
        data[mode]=score(mode,'recseq-')
    def y(tag,i):
        im=Image.open(work/f'{tag}-{i}.png').convert('RGB').crop((0,140,1920,940))
        return np.asarray(im,dtype='f') @ np.array([.2126,.7152,.0722],dtype='f')
    for i in range(48):
        ref=y('burst-film-ref',i)
        recurrent=y('recseq-recurrent',i)
        for mode,row in data.items():
            prefix='burst-film750-' if mode in ('input','deblock','restore') else 'recseq-'
            out=y(prefix+mode,i)
            row.setdefault('psnr_y',[]).append(float(10*np.log10(255**2/((ref-out)**2).mean())))
            row.setdefault('mae_vs_recurrent',[]).append(float(np.abs(recurrent-out).mean()))
    for mode,row in data.items():
        row['psnr_mean']=np.mean(row['psnr_y'])
        print(mode,row['psnr_mean'],row['vmaf'],row['frame_delta_mae'],np.mean(row['mae_vs_recurrent']))
    (root/'recurrent_motion.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    if 'samples' in sys.argv:
        samples()
    if 'burst' in sys.argv:
        burst()
