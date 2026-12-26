# SPDX-License-Identifier: MIT
"""Adapt the pair model to block motion estimates from inter-coded video."""
import subprocess as sp
import numpy as np
import torch
from paths import work
from temporal_train import Temporal


def encode(name,qp,n,kernel='lanczos'):
    args = f'-vf scale=1920:1080:flags={kernel},format=yuv420p -colorspace bt709 -color_trc bt709 -color_primaries bt709 -c:v libx264 -qp {qp} -frames:v {n}'
    sp.run(['ffmpeg','-v','error','-y','-i',f'{name}-motion.y4m',*args.split(),f'{name}-{qp}.mp4'],cwd=work,check=True)


def motion(cur,prev):
    # Approximate the shader on the 12-pixel grid. Only interior blocks are sampled.
    h,w=cur.shape
    y,x = np.mgrid[18:h-12:12,18:w-12:12]
    y,x = y.flatten()[:,None],x.flatten()[:,None]
    sy,sx = np.mgrid[-1:2,-1:2]
    sy,sx = sy.flatten(),sx.flatten()
    def box(im):
        return (im+np.roll(im,1,0)+np.roll(im,1,1)+np.roll(np.roll(im,1,0),1,1))*.25
    def search(a,b,base_y,base_x,step,spacing,count):
        yy,xx=y+sy*spacing,x+sx*spacing
        patch=a[yy,xx]
        best=((patch-b[yy,xx])**2).sum(1)
        out_y,out_x=np.zeros_like(best,dtype=int),np.zeros_like(best,dtype=int)
        for i in range(-count,count+1):
            for j in range(-count,count+1):
                dy,dx=base_y+i*step,base_x+j*step
                err=((patch-b[yy+dy,xx+dx])**2).sum(1)+1e-6*step*(dy**2+dx**2).flatten()
                mask=err<best
                out_y[mask],out_x[mask]=dy.flatten()[mask],dx.flatten()[mask]
                best=np.minimum(err,best)
        return out_y[:,None],out_x[:,None]
    dy,dx=search(box(cur),box(prev),y*0,x*0,2,3,2)
    dy,dx=search(cur,prev,dy,dx,1,2,1)
    yy,xx=y+sy*2+dy,x+sx*2+dx
    diff=cur[yy-dy,xx-dx]-prev[yy,xx]
    gx=(prev[yy,xx+1]-prev[yy,xx-1])*.5
    gy=(prev[yy+1,xx]-prev[yy-1,xx])*.5
    a,b,c=(gx*gx).sum(1)+.00008,(gx*gy).sum(1),(gy*gy).sum(1)+.00008
    u,v=(gx*diff).sum(1),(gy*diff).sum(1)
    shift=np.stack([c*u-b*v,a*v-b*u],1)/(a*c-b*b)[:,None]
    return y.ravel(),x.ravel(),dy.ravel(),dx.ravel(),np.clip(shift,-.5,.5)


def samples():
    rng=np.random.default_rng(108)
    data=[]
    for name in ['crowd_run','ducks_take_off','in_to_tree']:
        for qp in [19,25]:
            encode(name,qp,6)
            raw=sp.check_output(['ffmpeg','-v','error','-i',str(work/f'{name}-{qp}.mp4'),'-vf','extractplanes=y','-f','rawvideo','-'])
            low=(np.frombuffer(raw,np.uint8).reshape(6,1080,1920).astype(np.float32)-16)/255
            with (work/f'{name}-motion.y4m').open('rb') as f:
                assert f.readline().startswith(b'YUV4MPEG2 W3840 H2160')
                for i in range(6):
                    assert f.readline().startswith(b'FRAME')
                    high=(np.frombuffer(f.read(3840*2160),np.uint8).reshape(2160,3840).astype(np.float32)-16)/219
                    f.seek(3840*1080,1)
                    if i==0: continue
                    cy,cx,dy,dx,shift=motion(low[i],low[i-1])
                    pick=rng.integers(len(cy),size=45000)
                    y=cy[pick]+rng.integers(-6,6,len(pick))
                    x=cx[pick]+rng.integers(-6,6,len(pick))
                    def crop(img,y,x,k):
                        return np.lib.stride_tricks.sliding_window_view(img,(k,k))[y,x].reshape(-1,k*k)
                    a=crop(low[i],y-2,x-2,5)*(255/219)
                    b=crop(low[i-1],y-2+dy[pick],x-2+dx[pick],5)*(255/219)
                    target=crop(high,2*y,2*x,2)
                    patch=crop(high,2*y-1,2*x-1,4).reshape(-1,4,4)
                    blur=np.lib.stride_tricks.sliding_window_view(patch,(3,3),axis=(1,2)).mean((3,4)).reshape(-1,4)
                    boost=.05*np.tanh((target-blur)/.05)
                    data.append(np.concatenate([(np.concatenate([a,b,target],1)-a[:,12:13])*16,boost*16,shift[pick]],1))
            print(name,qp,flush=True)
    torch.save(torch.from_numpy(np.concatenate(data)).float(),work/'motion_pairs.pt')


def tune(fidelity=False):
    torch.set_num_threads(4)
    torch.manual_seed(553)
    net=Temporal()
    net.load_state_dict(torch.load(work/('adapted.pt' if fidelity else 'temporal.pt'),weights_only=True))
    video=torch.load(work/'motion_pairs.pt',weights_only=True)
    synthetic=torch.load(work/'temporal_pairs.pt',weights_only=True)
    steps=8000 if fidelity else 11500
    opt=torch.optim.AdamW(net.parameters(),lr=.00045 if fidelity else .00065,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000025)
    for step in range(steps):
        syn=synthetic.index_select(0,torch.randint(len(synthetic),(768,)))
        syn[:,-2:] = (syn[:,-2:] + .14*torch.randn_like(syn[:,-2:])).clamp(-.5,.5)
        batch=torch.cat([syn,video.index_select(0,torch.randint(len(video),(1280,)))])
        cur,prev,hi,boost,shift=batch.split([25,25,4,4,2],1)
        if step%2:
            cur,prev,hi,boost=-cur,-prev,-hi,-boost
        sigma=(.04+cur.square().sum(1,keepdim=True)/24).sqrt()
        ratio=(prev-cur).abs().mean(1,keepdim=True)/sigma
        t=((ratio-.32)/.4).clamp(0,1)
        trust=1-t*t*(3-2*t)
        trust[::6]=0
        pred=net(cur,cur+(prev-cur)*trust,shift*trust)
        delta=pred-hi if fidelity else pred-hi-.80*boost
        loss=(delta.square()+.0004).sqrt().mean()+(3.0 if fidelity else .6)*delta.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step+1)%1000==0 or step+1==steps:
            print(step+1,float(loss.detach()),flush=True)
            torch.save(net.state_dict(),work/('fidelity.pt' if fidelity else 'adapted.pt'))


if __name__=='__main__':
    if not (work/'motion_pairs.pt').exists():
        samples()
    tune()
    tune(True)
