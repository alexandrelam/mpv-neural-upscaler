# SPDX-License-Identifier: MIT
"""Fit a small luma network to independent UHD samples with partial EfRLFN supervision."""
from benchmark import *
from torch import nn
import subprocess as sp
torch.manual_seed(29)
torch.set_num_threads(4)
rng=np.random.default_rng(29)
N=384
def generate():
    _,weights=reference()
    s=session(graph(weights,N,N,True,False))
    patches=[]
    for f in sorted(Path('C:/Windows/Web/Wallpaper').glob('Theme*/*.jpg')):
        im=Image.open(f).convert('RGB')
        for _ in range(10):
            x,y=rng.integers([0,0],[im.width-2*N,im.height-2*N])
            patches.append(im.crop((x,y,x+2*N,y+2*N)))
    rng.shuffle(patches)
    print(len(patches),'patches')
    def enc(group,qp):
        frames=b''.join(im.resize((N,N),Image.Resampling.LANCZOS).tobytes() for im in group)
        if qp==0: return frames
        def pipe(args,src):
            return sp.run(['ffmpeg','-v','error',*args,'pipe:1'],input=src,stdout=sp.PIPE,check=True).stdout
        h264=pipe(['-f','rawvideo','-s',f'{N}x{N}','-pix_fmt','rgb24','-i','pipe:0','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-g','1','-c:v','libx264','-qp',str(qp),'-f','h264'],frames)
        return pipe(['-f','h264','-i','pipe:0','-vf','scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bicubic+full_chroma_int,format=rgb24','-f','rawvideo'],h264)
    def Y(a):
        return a[:,:,0]*.2126+a[:,:,1]*.7152+a[:,:,2]*.0722
    data=[]
    for j in range(0,len(patches),10):
        group=patches[j:j+10]
        raw=enc(group,[0,20,23,26,28][(j//10)%5])
        for im,low in zip(group,np.frombuffer(raw,np.uint8).reshape(-1,N,N,3)):
            low=low.astype(np.float32)/255
            high=Y(np.asarray(im,dtype=np.float32)/255)
            teacher=Y(s.run(None,{'rgb':np.ascontiguousarray(low.transpose(2,0,1)[None],np.float16)})[0][0].transpose(1,2,0).astype(np.float32))
            teacher+=high.mean()-teacher.mean()
            target=high*.8+teacher*.2
            target=target.reshape(N,2,N,2).transpose(0,2,1,3).reshape(N,N,4)
            lr=Y(low)
            windows=np.lib.stride_tricks.sliding_window_view(lr,(5,5))
            y,x=rng.integers(10,N-10,(2,12500))
            a=windows[y-2,x-2].reshape(-1,25)
            b=target[y,x]
            sample=(np.concatenate([a,b],axis=1)-a[:,12:13])*16
            data.append(sample.astype(np.float32))
        print(j+10,flush=True)
    torch.save(torch.from_numpy(np.concatenate(data)),work/'samples.pt')

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.skip=nn.Linear(24,4,bias=False)
        self.n=nn.Sequential(nn.Linear(24,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,4,bias=False))
    def forward(self,x):
        return self.skip(x)+self.n(x)-self.n(x.new_zeros(1,24))
def train():
    data=torch.load(work/'samples.pt',weights_only=True)
    net=Net()
    optim=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,7000,eta_min=.00012)
    train=data[:-125000]
    valid=data[-125000:]
    idx=torch.arange(25).reshape(5,5)
    orders=[]
    for j in range(8):
        fn=lambda t: torch.rot90(t if j<4 else t.flip(1),j%4,[0,1]).flatten()
        z=fn(idx)
        orders.append(torch.cat([z[z!=12],25+fn(torch.arange(4).reshape(2,2))]))
    for step in range(7000):
        batch=train.index_select(0,torch.randint(len(train),(2048,))).index_select(1,orders[step%8])
        x,y=batch[:,:24],batch[:,24:]
        p=net(x)
        delta=p-y
        loss=(delta.square()+0.0004).sqrt().mean()+.12*delta.square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sched.step()
        if step%1000==999:
            with torch.no_grad():
                error=(net(valid.index_select(1,orders[0][:24]))-valid[:,25:]).square().mean().sqrt()/16
                print(step,float(error),flush=True)
                torch.save(net.state_dict(),work/'student.pt')
if __name__=='__main__':
    if not (work/'samples.pt').exists(): generate()
    train()
