# SPDX-License-Identifier: MIT
"""Check blind damage prediction on independent movie shots, with history reset."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from recurrent import load
from restore_test import film
from restore1x import ff
from paths import root


def decode(clip):
    select='+'.join(f'eq(n\\,{t*24})' for t in film)
    raw=ff(f'-i {clip} -vf select={select},crop=1920:800:0:140,extractplanes=y -fps_mode passthrough -f rawvideo')
    return torch.from_numpy(np.frombuffer(raw,np.uint8).reshape(len(film),1,800,1920).copy())


@torch.no_grad()
def measure():
    torch.set_num_threads(3)
    model=load()
    ref=decode('film-ref.mkv')
    rows={}
    for rate in [750,1400]:
        values=[]
        for source,decoded in zip(ref,decode(f'film{rate}.mp4')):
            low=decoded.float().unsqueeze(0)
            # Exclude image boundaries where training padding and runtime clamping differ.
            target=F.avg_pool2d((low-source.float()).square(),9,1,4).sqrt().clamp(max=8)
            predicted=model((low-127.5)/16,None,None)[1]*8
            def blocks(x):
                return F.avg_pool2d(x[:,:,16:-16,16:-16],32).flatten().numpy()
            values.append(np.stack([blocks(target),blocks(predicted)]))
        y,p=np.concatenate(values,axis=1)
        rows[rate]=dict(n=len(y),actual=float(y.mean()),predicted=float(p.mean()),
                        pearson=float(np.corrcoef(y,p)[0,1]),mae=float(np.abs(y-p).mean()),
                        constant_mae=float(np.abs(y-np.median(y)).mean()))
        print(rate,rows[rate])
    (root/'recurrent_damage.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    measure()
