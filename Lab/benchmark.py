# SPDX-License-Identifier: MIT
"""Rebuild the fixed-shape ONNX graphs from the authors' weights and time DirectML."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch, sys, json, time, hashlib, types, argparse
import onnx, onnxruntime as ort
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from paths import root, work
repo = work/'EfRLFN'
weights = work/'x2.pt'

def graph(state,w,hgt,half,fast=True):
    dt = np.float16 if half else np.float32
    dtype = T.FLOAT16 if half else T.FLOAT
    nodes, initializers = [], []
    def op(name,*inputs,**kwargs):
        out = 'v'+str(len(nodes))
        nodes.append(h.make_node(name,list(inputs),[out],name=out,**kwargs))
        return out
    def param(name):
        initializers.append(nh.from_array(state[name].numpy().astype(dt),name))
        return name
    def conv(x,name,k=3):
        return op('Conv',x,param(name+'.weight'),param(name+'.bias'),pads=[k//2]*4,kernel_shape=[k,k])
    x = skip = conv('rgb','conv_1')
    for i in range(1,7):
        p = 'block_%d.'%i
        residual=x
        for c in ('c1_r','c2_r','c3_r'):
            x=op('Tanh',conv(x,p+c))
        x=conv(op('Add',x,residual),p+'c5',1)
        # 1D attention over the 52 pooled channels as a 1x3 2D convolution
        pooled=x
        if fast:
            # Use a non-overlapping first pass so the final global reduction is small.
            k=[next(v for v in (10,8,6,5,4,3,2,1) if n%v==0) for n in (hgt,w)]
            pooled=op('AveragePool',x,kernel_shape=k,strides=k)
        s=op('Transpose',op('GlobalAveragePool',pooled),perm=[0,2,3,1])
        name=p+'eca.conv.weight'
        initializers.append(nh.from_array(state[name].numpy().astype(dt).reshape(1,1,1,3),name))
        s=op('Conv',s,name,kernel_shape=[1,3],pads=[0,1,0,1])
        x=op('Mul',x,op('Sigmoid',op('Transpose',s,perm=[0,3,1,2])))
    x=conv(conv(op('Add',x,skip),'conv_2'),'upsampler.0')
    op('DepthToSpace',x,blocksize=2,mode='CRD')
    nodes[-1].output[0]='sr'
    assert set(state)=={t.name for t in initializers}
    g=h.make_graph(nodes,'EfRLFN',[h.make_tensor_value_info('rgb',dtype,[1,3,hgt,w])],
                   [h.make_tensor_value_info('sr',dtype,[1,3,2*hgt,2*w])],initializers)
    m=h.make_model(g,ir_version=9,opset_imports=[h.make_opsetid('',17)])
    onnx.checker.check_model(m)
    return m.SerializeToString()

def session(model):
    opt=ort.SessionOptions()
    opt.enable_mem_pattern=False
    opt.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    opt.intra_op_num_threads=1
    opt.add_session_config_entry('session.disable_cpu_ep_fallback','1')
    s=ort.InferenceSession(model,sess_options=opt,providers=[('DmlExecutionProvider',{'device_id':0})])
    assert s.get_providers()[0]=='DmlExecutionProvider'
    s.disable_fallback()
    return s

def rgb(image):
    return np.ascontiguousarray(np.asarray(image.convert('RGB'),np.float32).transpose(2,0,1)[None]/255)

def reference():
    assert hashlib.sha256(weights.read_bytes()).hexdigest()=='fbfd1bb37973d2b8b53493c5b91c0ef106f74d200115250a8a025b8e6a121cb3'
    state=torch.load(weights,map_location='cpu',weights_only=True)
    # Temporarily resolve the upstream module named "code" in place of the stdlib module.
    old=sys.modules.get('code')
    pkg=types.ModuleType('code')
    pkg.__path__=[str(repo/'code')]
    sys.modules['code']=pkg
    from code.model import EfRLFN
    if old: sys.modules['code']=old
    net=EfRLFN(upscale=2).eval()
    net.load_state_dict(state,strict=True)
    return net,state

@torch.inference_mode()
def bench(count,source,tag,baseline):
    torch.set_num_threads(5)
    net,state=reference()
    im=Image.open(repo/'images/input.png')
    ref=net(torch.from_numpy(rgb(im))).numpy()
    print('parameters',sum(t.numel() for t in state.values()),'ort',ort.__version__)
    data=[]
    for half in [True,False]:
        dt=np.float16 if half else np.float32
        s=session(graph(state,*im.size,half,not baseline))
        y=s.run(None,{'rgb':rgb(im).astype(dt)})[0]
        errors=np.abs(y-ref)
        err={'mae':float(errors.mean()),'max':float(errors.max())}
        print(dt,err)
        assert err['mae']<(0.003 if half else 0.0001)
        del s
        for w,hgt in [(1920,1080),(1280,720),(480,360)]:
            model=graph(state,w,hgt,half,not baseline)
            if w==1920 and not baseline:
                (work/('ef%d.onnx'%(16 if half else 32))).write_bytes(model)
            s=session(model)
            inp=rgb(Image.open(source).resize((w,hgt))).astype(dt)
            times=[]
            for j in range(count+3):
                start=time.perf_counter()
                y=s.run(None,{'rgb':inp})[0]
                ms=(time.perf_counter()-start)*1000
                if j>=3: times.append(ms)
            assert y.shape==(1,3,2*hgt,2*w) and np.isfinite(y).all()
            row=dict(precision=dt.__name__,width=w,height=hgt,validation=err,baseline=baseline,mean_ms=np.mean(times),
                     median_ms=np.median(times),p95_ms=np.percentile(times,95),fps=1000/np.mean(times))
            print(row,flush=True)
            data.append(dict(row,samples_ms=times))
            (root/(tag+'.json')).write_text(json.dumps(data,indent=2))
            del s,y
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--count',type=int,default=24)
    a.add_argument('--source',default=repo/'images/input.png')
    a.add_argument('--tag',default='directml')
    a.add_argument('--baseline',action='store_true')
    bench(**vars(a.parse_args()))
