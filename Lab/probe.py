# SPDX-License-Identifier: MIT
"""Inspect DXGI device 0, memory residency, and full-network scaling."""
import ctypes as c, uuid, time, sys, json
from benchmark import *
P,U=c.c_void_p,c.c_uint
def fn(obj,index,*types):
    address=c.cast(obj,c.POINTER(c.POINTER(P)))[0][index]
    return c.WINFUNCTYPE(c.HRESULT,P,*types)(address)
def guid(s):return (c.c_char*16).from_buffer_copy(uuid.UUID(s).bytes_le)
factory,adapter,a3=P(),P(),P()
assert c.windll.dxgi.CreateDXGIFactory1(guid('770aae78-f26f-4dba-a829-253c83d1b387'),c.byref(factory))==0
fn(factory,12,U,P)(factory,0,c.byref(adapter))
desc=c.create_string_buffer(512)
fn(adapter,10,P)(adapter,desc)
print(c.wstring_at(desc))
fn(adapter,0,P,P)(adapter,guid('645967a4-1392-4310-a798-8053ce3e93fd'),c.byref(a3))
def mem():
    ans=[]
    for group in (0,1):
        a=(c.c_uint64*4)()
        fn(a3,14,U,U,P)(a3,0,group,a)
        ans.append([int(n/1048576) for n in a[:2]])
    return ans
net,state=reference()
rows=[]
for w,hgt in [(480,360),(640,360),(960,540),(1280,720),(1920,1080)]:
    model=graph(state,w,hgt,True,False)
    s=session(model)
    inp=rgb(Image.open(work/'lr4.png').resize((w,hgt))).astype(np.float16)
    ms=[]
    for j in range(6):
        t=time.perf_counter()
        y=s.run(None,{'rgb':inp})[0]
        ms.append((time.perf_counter()-t)*1000)
    row=dict(width=w,height=hgt,mean_ms=np.mean(ms[2:]),local_shared_budget_usage_MiB=mem(),samples_ms=ms[2:])
    print(row,flush=True)
    rows.append(row)
    (root/'residency.json').write_text(json.dumps(rows,indent=2))
    del s
