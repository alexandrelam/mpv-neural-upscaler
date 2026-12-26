# SPDX-License-Identifier: MIT
"""Contiguous training patches and precomputed backward motion on a 12-pixel grid."""
import numpy as np
import torch
from paths import work
from restore_tune import sequences
from temporal_video import motion


def build():
    rng = np.random.default_rng(5326)
    patches,flows = [],[]
    for j,crf,ref,low,_ in sequences():
        first = 12
        luma = low[first:first+24].astype('f')/255
        field = np.zeros((24,32,60,2),dtype='f')
        for k in range(1,len(luma)):
            y,x,dy,dx,sub = motion(luma[k],luma[k-1])
            field[k,y//12,x//12] = np.stack((dx,dy),1)+sub
        t,y,x = rng.integers([0,1,1],[21,28,56],(700,3)).T
        def windows(a,n):
            v=np.lib.stride_tricks.sliding_window_view(a,(4,n,n),axis=(0,1,2))
            return v[t,y*(n//4),x*(n//4)]
        patches.append(np.stack([windows(a[first:first+24],48) for a in (ref,low)],2))
        flows.append(windows(field,4).transpose(0,2,1,3,4).copy())
        print(j,crf,flush=True)
    torch.save((torch.from_numpy(np.concatenate(patches)),torch.from_numpy(np.concatenate(flows))),
               work/'recurrent-data.pt')


if __name__=='__main__':
    build()
