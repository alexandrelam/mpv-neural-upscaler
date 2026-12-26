# SPDX-License-Identifier: MIT
"""Train a two-frame luma network on compressed pairs with known displacements."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from paths import root, work
from pairs import degrade, N, geometry


def pairs():
    rng = np.random.default_rng(108)
    sources = []
    for name in ['crowd_run', 'ducks_take_off', 'in_to_tree']:
        with (work / (name+'.y4m')).open('rb') as f:
            assert f.readline().startswith(b'YUV4MPEG2 W3840 H2160')
            assert f.readline().startswith(b'FRAME')
            y = np.frombuffer(f.read(3840*2160), np.uint8).reshape(2160, 3840)
            sources.append(Image.fromarray(np.clip(np.rint((y.astype(float)-16)*255/219), 0, 255).astype('uint8')))
    wallpapers = sorted(Path('C:/Windows/Web/Wallpaper').glob('Theme*/*.jpg'))
    data = []
    for j in range(24):
        group = []
        shifts = []
        for i in range(8):
            if i < 5:
                im = sources[(j+i)%3]
            elif i < 7:
                im = Image.open(wallpapers[(2*j+i)%len(wallpapers)]).convert('RGB')
            else:
                im = geometry(rng).resize((2*N+12,2*N+12),Image.Resampling.BICUBIC)
            x, y = rng.integers([4,4],[im.width-2*N-4,im.height-2*N-4])
            dx, dy = rng.integers(-1,2,2)
            shifts.append([dx/2,dy/2])
            for u,v in [(0,0),(dx,dy)]:
                group.append(im.crop((x-u,y-v,x+2*N-u,y+2*N-v)).convert('RGB'))
        low = degrade(group, [17,20,23,24,26,28][j%6], 'bicubic' if j%5==1 else 'lanczos')
        for i,shift in enumerate(shifts):
            high = np.asarray(group[2*i], np.float32) @ np.array([.2126,.7152,.0722],np.float32) / 255
            target = high.reshape(N,2,N,2).transpose(0,2,1,3).reshape(N,N,4)
            blur = sum(np.roll(high,(a,b),(0,1)) for a in range(-1,2) for b in range(-1,2))/9
            boost = (.05*np.tanh((high-blur)/.05)).reshape(N,2,N,2).transpose(0,2,1,3).reshape(N,N,4)
            y,x = rng.integers(6,N-6,(2,11000))
            def windows(lr):
                return np.lib.stride_tricks.sliding_window_view(lr,(5,5))[y-2,x-2].reshape(-1,25)
            a,b = windows(low[2*i]),windows(low[2*i+1])
            rows = np.concatenate([a,b,target[y,x]],axis=1)
            rows = np.concatenate([(rows-a[:,12:13])*16,boost[y,x]*16,np.tile(shift,(len(y),1))],axis=1)
            data.append(rows.astype(np.float32))
        print(j+1,flush=True)
    torch.save(torch.from_numpy(np.concatenate(data)),work/'temporal_pairs.pt')


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.skip = nn.Linear(24,4,bias=False)
        self.layers = nn.ModuleList([nn.Linear(52,48),nn.Linear(48,40),nn.Linear(40,24),nn.Linear(24,4,bias=False)])

    def residual(self,x):
        for layer in self.layers[:-1]:
            x = torch.relu(layer(x))
        return self.layers[-1](x)

    def forward(self,cur,prev,shift):
        x = torch.cat([cur[:,:12],cur[:,13:]],1)
        scale = (.04 + x.square().mean(1,keepdim=True)).sqrt()
        error = (prev-cur).abs().mean(1,keepdim=True)
        inp = torch.cat([x/scale,(prev-cur)/scale,shift,error/scale],1)
        return self.skip(x) + scale*(self.residual(inp)-self.residual(x.new_zeros(1,52)))


def train():
    torch.set_num_threads(4)
    torch.manual_seed(138)
    data = torch.load(work/'temporal_pairs.pt',weights_only=True)
    net = Temporal()
    steps = 24000
    opt = torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00004)
    for step in range(steps):
        batch = data.index_select(0,torch.randint(len(data),(2048,)))
        cur,prev,hi,boost,shift = batch.split([25,25,4,4,2],1)
        if step%2:
            cur,prev,hi,boost = -cur,-prev,-hi,-boost
        # Simulate imperfect alignment, static scenes and rejected history.
        shift = (shift + .14*torch.randn_like(shift)).clamp(-.5,.5)
        shift[:320] = 0
        prev[:320] = cur[:320]
        prev[320:400] = cur[320:400] + .1*torch.randn_like(prev[320:400])
        shift[320:400] = 0
        pred = net(cur,prev,shift)
        delta = pred-hi-.5*boost
        loss = (delta.square()+.0004).sqrt().mean() + .6*delta.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step+1)%2000==0:
            with torch.no_grad():
                rms = lambda t: float(t.square().mean().sqrt())*255/16
                print(step+1,rms(pred-hi),rms(net(cur,cur,shift*0)-hi),flush=True)
            torch.save(net.state_dict(),work/'temporal.pt')


if __name__=='__main__':
    if not (work/'temporal_pairs.pt').exists():
        pairs()
    train()
