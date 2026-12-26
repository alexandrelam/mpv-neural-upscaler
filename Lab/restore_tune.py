# SPDX-License-Identifier: MIT
"""Adapt to a second encode of an already compressed source. Training starts at 04:00."""
import numpy as np
import torch
import time
from torch.nn import functional as F
from restore1x import ff, load
from paths import work


def sequences():
    rng = np.random.default_rng(1081)
    for j in range(18):
        x,y = rng.integers([0,0],[600,208])*2
        opts = f'-ss {j*3+1} -i restore-train.mkv -frames:v 64 -vf crop=720:384:{x}:{y} -pix_fmt yuv420p -f rawvideo'
        data = ff(opts)
        ref = np.frombuffer(data,np.uint8).reshape(64,576,720)[:,:384]
        for crf in [21+j%4,27+j%4,33+j%5]:
            codec = ('libx265 -pix_fmt yuv420p10le -x265-params log-level=error:pools=4 -preset veryfast -f hevc'
                     if (crf+j)%5==0 else 'libx264 -preset medium -threads 5 -f h264')
            enc = ff(f'-f rawvideo -s 720x384 -pix_fmt yuv420p -r 24 -i - -crf {crf} -c:v {codec}',data)
            low = np.frombuffer(ff('-i - -vf format=yuv420p,extractplanes=y -f rawvideo',enc),np.uint8).reshape(ref.shape)
            coords = rng.integers([0,0,0],[64,337,673],(1600,3)).T
            yield j,crf,ref,low,coords


def video_data():
    parts = []
    for j,crf,ref,low,(f,y0,x0) in sequences():
        def sample(a):
            return np.lib.stride_tricks.sliding_window_view(a,(48,48),axis=(1,2))[f,y0,x0]
        parts.append(np.stack([sample(ref),sample(low)],1))
        if crf>=33:
            print('training clip',j+1,flush=True)
    result = torch.from_numpy(np.concatenate(parts))
    torch.save(result,work/'clean-film.pt')
    return result


def tune(steps=10000):
    torch.manual_seed(113)
    torch.set_num_threads(5)
    path = work/'clean-film.pt'
    data = torch.load(path,weights_only=True) if path.exists() else video_data()
    base = torch.load(work/'clean-yuv-patches.pt',weights_only=True)
    model = load(work/'restore1x.pt').train().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00002)
    start = time.perf_counter()
    for step in range(1,steps+1):
        batch = torch.cat([data[torch.randint(len(data),(23,))],base[torch.randint(len(base),(1,))]])
        batch = torch.rot90(batch,step%4,[2,3])
        if step%8>=4:
            batch = batch.flip(3)
        batch = (batch.float()-128)/16
        if step%2==0:
            batch = -batch
        ref, low = F.pixel_unshuffle(batch,2).split(4,1)
        pred = model(low.contiguous(memory_format=torch.channels_last))
        err = (pred+low-ref)[:,:,6:-6,6:-6]
        # Downweight hard texture patches so smooth areas still affect training.
        loss = (err.square().mean((1,2,3))+.003).sqrt().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step%1000==0:
            print(step,float(loss.detach()),round(time.perf_counter()-start,1),flush=True)
            torch.save(model.state_dict(),work/'clean-tuned.pt')


if __name__=='__main__':
    tune()
