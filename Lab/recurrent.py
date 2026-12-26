# SPDX-License-Identifier: MIT
"""Recurrent native-size restoration with a supervised local degradation estimate."""
import time
import sys
import torch
from torch import nn
from torch.nn import functional as F
from paths import root,work
from restore1x import load as spatial


class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = spatial().layers
        first = nn.Conv2d(12,16,3,padding=1)
        with torch.no_grad():
            first.weight.zero_()
            first.weight[:,:4].copy_(self.layers[0].weight)
            first.bias.copy_(self.layers[0].bias)
        self.layers[0] = first
        self.damage = nn.Conv2d(16,4,3,padding=1)
        nn.init.zeros_(self.damage.weight)
        nn.init.zeros_(self.damage.bias)

    def first(self):
        w = self.layers[0].weight
        raw = w[:,:4]
        return torch.cat([raw-raw.mean((1,2,3),keepdim=True),w[:,4:]],1)

    def heads(self,packed):
        x = F.relu(F.conv2d(packed,self.first(),self.layers[0].bias,padding=1))
        for layer in self.layers[1:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x),self.damage(x).sigmoid()

    def forward(self,raw,previous,grid):
        if previous is None:
            history = torch.zeros_like(raw).expand(-1,2,-1,-1)
        else:
            aligned = F.grid_sample(previous,grid,align_corners=False,padding_mode='border')
            diff = aligned[:,:1]-raw
            trust = (1-(diff.abs()-.18)/.82).clamp(0,1)
            trust = trust.square()*(3-2*trust)
            history = torch.cat([diff,aligned[:,1:]-aligned[:,:1]],1)*trust
        packed=F.pixel_unshuffle(torch.cat([raw,history],1),2).contiguous(memory_format=torch.channels_last)
        corr,damage=self.heads(packed)
        adjust=F.pixel_shuffle(corr*(.25+1.5*damage),2).clamp(-.95,.95)
        return raw+adjust,F.pixel_shuffle(damage,2)


def load(path=root/'recurrent.pt'):
    net=Recurrent()
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return net.eval()


def train(steps=7000,conservative=False):
    torch.manual_seed(3861)
    torch.set_num_threads(5)
    net=Recurrent().to(memory_format=torch.channels_last)
    if conservative:
        # Keep the original spatial features close to Restore while learning history and local error.
        original=torch.load(work/'clean-film.pt',weights_only=True)
        opt=torch.optim.AdamW([{'params':net.layers.parameters(),'lr':.000065},
                               {'params':net.damage.parameters(),'lr':.001}],weight_decay=.0001)
    else:
        opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000006 if conservative else .00002)
    pairs,fields=torch.load(work/'recurrent-data.pt',weights_only=True)
    print(pairs.shape,fields.shape)
    y,x=torch.meshgrid(torch.arange(48),torch.arange(48),indexing='ij')
    coords=torch.stack((x,y),-1)+.5
    start=time.perf_counter()
    for step in range(1,steps+1):
        ids=torch.randint(len(pairs),(8,))
        frames=(pairs.index_select(0,ids).float()-127.5)/16
        flow=fields.index_select(0,ids)
        for axis in (0,1):
            if step & (1<<axis):
                frames=frames.flip(-1-axis)
                flow=flow.flip(-1-axis)
                flow[:,:,axis].neg_()
        if step%3==0:
            frames=-frames
        if conservative:
            frames[:,0]=(original[torch.randint(len(original),(8,))].float()-127.5)/16
        elif step%13==0:
            frames[:, :, 1]=frames[:, :, 0]
        prev=None
        loss=0.
        for t in range(4):
            ref,raw=frames[:,t].split(1,1)
            vectors=F.interpolate(flow[:,t],scale_factor=12,mode='nearest').permute(0,2,3,1)
            grid=(coords+vectors)/24-1
            out,damage=net(raw,prev,grid)
            # Predict local RMS error, saturating at eight limited-range codes.
            target=(F.avg_pool2d((ref-raw).square(),9,1,4).sqrt()*2).clamp(0,1)
            roi=(slice(None),slice(None),slice(14,-14),slice(14,-14))
            err=(out-ref)[roi]
            weight=(1.5 if conservative else .4) if t==0 else 1.
            loss=loss+weight*((err.square().mean((1,2,3))+.002).sqrt().mean()
                              +.12*(damage-target)[roi].square().mean())
            if conservative and t>=2:
                # Temporal derivative of the error, compared at the same image coordinates.
                loss=loss+.25*((err-last).square().mean((1,2,3))+.002).sqrt().mean()
            last=err
            prev=None if conservative and t==0 else torch.cat([raw,out],1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        sched.step()
        if step%500==0:
            print(step,float(loss.detach()),round(time.perf_counter()-start,1),flush=True)
            torch.save(net.state_dict(),work/('conservative.pt' if conservative else 'recurrent.pt'))


if __name__=='__main__':
    if '--conservative' in sys.argv:
        train(4000,True)
    else:
        train()
