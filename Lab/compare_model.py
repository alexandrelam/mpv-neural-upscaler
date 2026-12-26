# SPDX-License-Identifier: MIT
"""Produce full RGB results, plus an approximate overlapped-tile optimization."""
from benchmark import *
net,state=reference()
s=session(graph(state,1920,1080,True,False))
for i in range(5):
    x=rgb(Image.open(work/f'lr{i}.png')).astype(np.float16)
    y=s.run(None,{'rgb':x})[0]
    assert np.isfinite(y).all()
    Image.fromarray((y[0].transpose(1,2,0).astype(np.float32).clip(0,1)*255).round().astype(np.uint8)).save(work/f'ef{i}.png',compress_level=1)
    print('full',i,flush=True)
del s
# Shrink the working set. Retain the real image boundary at all four edges.
# The spatial convolution radius is 21 input pixels. ECA still depends on the whole tile.
def run_tiled(tw,th,count=12):
    s=session(graph(state,tw,th,True,False))
    def segments(n,size):
        step=size-44
        m=(n-44+step-1)//step
        splits=[i*n//m for i in range(m+1)]
        for a,b in zip(splits,splits[1:]):
            offset=min(max((a+b-size)//2,0),n-size)
            yield slice(offset,offset+size),slice(2*a,2*b),slice((a-offset)*2,(b-offset)*2)
    jobs=[(a,b,c,d,e,f) for a,b,c in segments(1080,th) for d,e,f in segments(1920,tw)]
    result=np.empty_like(y)
    wall=[]
    for j in range(count+2):
        t=time.perf_counter()
        for a,b,c,d,e,f in jobs:
            z=s.run(None,{'rgb':np.ascontiguousarray(x[:,:,a,d])})[0]
            result[:,:,b,e]=z[:,:,c,f]
        if j>=2: wall.append(1000*(time.perf_counter()-t))
    err=np.abs(y.astype(np.float32)-result)*255
    return dict(shape=[tw,th],tiles=len(jobs),mean_ms=np.mean(wall),p95_ms=np.percentile(wall,95),mae_255=float(err.mean()),max_255=float(err.max()),samples_ms=wall)
rows=[]
for size in [(428,314),(364,314),(284,224)]:
    rows.append(run_tiled(*size))
    print(rows[-1],flush=True)
    (root/'tiles.json').write_text(json.dumps(rows,indent=2))
