# SPDX-License-Identifier: MIT
"""VMAF and frame-difference error over consecutive mpv screenshots."""
import json
import subprocess as sp
import numpy as np
from PIL import Image
from paths import root,work


def score(mode,prefix='burst-film750-'):
    dest=f'vmaf-r1-{mode}.json'
    vf='crop=1920:800:0:140,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p'
    graphs=f'[0:v]{vf}[a];[1:v]{vf}[b];[a][b]libvmaf=n_threads=4:log_fmt=json:log_path={dest}'
    sp.run(['ffmpeg','-v','error','-framerate','24','-i',f'{prefix}{mode}-%d.png',
            '-framerate','24','-i','burst-film-ref-%d.png','-filter_complex',graphs,
            '-frames:v','48','-f','null','-'],cwd=work,check=True)
    stats=json.loads((work/dest).read_text())
    assert len(stats['frames'])==48
    change=[]
    def y(tag,i):
        im=Image.open(work/f'{tag}-{i}.png').convert('RGB').crop((0,140,1920,940))
        return np.asarray(im,dtype='f') @ np.array([.2126,.7152,.0722],dtype='f')
    for i in range(48):
        err=y(prefix+mode,i)-y('burst-film-ref',i)
        if i:
            change.append(float(np.abs(err-prev).mean()))
        prev=err
    return dict(vmaf=stats['pooled_metrics']['vmaf']['mean'],frame_delta_mae=np.mean(change),
                vmaf_frames=[f['metrics']['vmaf'] for f in stats['frames']],delta_mae=change)


if __name__=='__main__':
    result={}
    for mode in ('input','deblock','restore'):
        result[mode]=score(mode)
        print(mode,result[mode]['vmaf'],result[mode]['frame_delta_mae'])
    (root/'restore1x_motion.json').write_text(json.dumps(result,indent=2)+'\n')
