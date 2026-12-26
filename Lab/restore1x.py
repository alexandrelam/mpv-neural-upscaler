# SPDX-License-Identifier: MIT
"""Train a native-resolution residual CNN on decoded SDR luma."""
import subprocess as sp
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from paths import work, root
from pairs import geometry


class Cleaner(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [4, 16, 16, 16, 16, 16, 4]
        self.layers = nn.ModuleList(nn.Conv2d(i, o, 3, padding=1)
                                    for i, o in zip(widths, widths[1:]))

    def first(self):
        # A spatially constant change in brightness must not affect corrections.
        w = self.layers[0].weight
        return w - w.mean((1, 2, 3), keepdim=True)

    def forward(self, x):
        # Here x contains four interleaved pixel phases, in units of 16 Y codes.
        z = F.conv2d(x, self.first(), self.layers[0].bias, padding=1)
        for layer in self.layers[1:]:
            z = layer(F.relu(z))
        return z


def load(path=root/'restore1x.pt'):
    model = Cleaner()
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return model.eval()


def ff(opts, data=None):
    return sp.run(['ffmpeg', '-v', 'error', *opts.split(), '-'], input=data,
                  stdout=sp.PIPE, check=True, cwd=work).stdout


def compress(a, qp, hevc=False):
    n, h, w = a.shape
    codec = (f'libx265 -x265-params log-level=error:pools=4:qp={qp} -f hevc'
             if hevc else f'libx264 -qp {qp} -f h264')
    # Keep limited-range codes intact. FFmpeg interprets gray input as full range.
    raw = np.full((n,h*w*3//2),128,np.uint8)
    raw[:,:h*w] = a.reshape(n,h*w)
    stream = ff(f'-f rawvideo -s {w}x{h} -pix_fmt yuv420p -i - '
                f'-preset veryfast -c:v {codec}', raw.tobytes())
    return np.frombuffer(ff('-i - -vf extractplanes=y -f rawvideo', stream), np.uint8).reshape(a.shape)


def examples():
    from PIL import Image
    rng = np.random.default_rng(832)
    photos = [Image.open(p).convert('L') for p in sorted(Path('C:/Windows/Web/Wallpaper').glob('Theme*/*.jpg'))]
    assert photos
    parts = []
    def sample(ref, low, count):
        for a,b in zip(ref,low):
            y,x = rng.integers([0,0],np.subtract(a.shape,48)//2+1,(count,2)).T*2
            def crops(t):
                return np.lib.stride_tricks.sliding_window_view(t,(48,48))[y,x]
            parts.append(np.stack([crops(a),crops(b)],1))
    for j in range(24):
        blocks = []
        for _ in range(4):
            im = geometry(rng).convert('L') if rng.random()<.14 else photos[rng.integers(len(photos))]
            w = int(rng.integers(430, min(900,*im.size)))
            x,y = rng.integers([0,0],np.subtract(im.size,w)+1)
            crop = im.crop((x,y,x+w,y+w)).resize((420,420),Image.Resampling.LANCZOS)
            img = np.asarray(crop,np.float32)*.86+16
            dx,dy = rng.uniform(-2.3,2.3,2)
            for f in range(8):
                x,y = 18+round(dx*f),18+round(dy*f)
                frame = img[y:y+384,x:x+384]
                blocks.append(np.clip(frame+rng.normal(0,j%3*.45,frame.shape),16,235).round().astype(np.uint8))
        ref = np.stack(blocks)
        a = compress(ref,24) if j%4==1 else ref
        low = compress(a,[26,30,34,37,40,43][j%6],j//6==2)
        sample(ref,low,52)
    for clip in ['crowd_run','ducks_take_off','in_to_tree']:
        ref = np.frombuffer(ff(f'-i {clip}-motion.y4m -frames:v 6 -vf scale=1920:1080:flags=lanczos,format=yuv420p,extractplanes=y -f rawvideo'),np.uint8).reshape(6,1080,1920)
        for qp in [28,33,37,41,44]:
            sample(ref,compress(ref,qp,qp==37),260)
    data = torch.from_numpy(np.concatenate(parts))
    torch.save(data,work/'clean-yuv-patches.pt')
    return data


def train(steps=14000):
    torch.manual_seed(71)
    torch.set_num_threads(5)
    path = work/'clean-yuv-patches.pt'
    data = torch.load(path,weights_only=True) if path.exists() else examples()
    model = Cleaner().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00004)
    start = time.perf_counter()
    print(data.shape)
    for step in range(1,steps+1):
        batch = data.index_select(0,torch.randint(len(data),(24,)))
        # Randomize the coding block alignment relative to the network.
        y,x = (step//8)%8,(step//64)%8
        batch = torch.rot90(batch[:,:,y:y+40,x:x+40],step%4,[2,3])
        if step%8>=4:
            batch = batch.flip(3)
        batch = (batch.float()-128)/16
        if step%3==0:
            batch = -batch
        ref, low = F.pixel_unshuffle(batch,2).split(4,1)
        pred = model(low.contiguous(memory_format=torch.channels_last))
        error = (pred+low-ref)[:,:,6:-6,6:-6]
        loss = error.square().mean()+.17*(error.square()+.0025).sqrt().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step%500==0 or step==steps:
            print(step,float(loss.detach()),round(time.perf_counter()-start,1),flush=True)
            torch.save(model.state_dict(),work/'restore1x.pt')


if __name__ == '__main__':
    train()
