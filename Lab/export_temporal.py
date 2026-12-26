# SPDX-License-Identifier: MIT
"""Export the causal two-frame model and a matched no-history control."""
import sys
import torch
from paths import root, work
from temporal_train import Temporal
from export_restore import fmt

WHEN = '//!WHEN LUMA.w 1921 < LUMA.h 1081 < * OUTPUT.w LUMA.w / 1.30 > * OUTPUT.h LUMA.h / 1.30 > *'


def shader(net, enabled=True):
    src = [(root/'history.glsl').read_text(),(root/'motion.glsl').read_text(),f"""//!HOOK LUMA
{WHEN}
//!BIND PAIR
//!BIND FLOW
//!BIND DECISION
//!DESC Movie 2x temporal neural fusion
//!SAVE TPIX
//!COMPONENTS 4
vec4 hook() {{
    vec2 pos=PAIR_pos;
    vec2 grid=(floor(FLOW_pos*FLOW_size)+0.5)*FLOW_pt;
    vec4 flow=FLOW_tex(grid);
    vec2 prior=pos+flow.xy*PAIR_pt;
    float center=PAIR_tex(pos).r;"""]

    def emit(s):
        src.append('    '+s)

    offsets = [(x,y) for y in range(-2,3) for x in range(-2,3)]
    def sample(uv,idx,channel):
        x,y = offsets[idx]
        return f'PAIR_tex({uv}+vec2({x},{y})*PAIR_pt).{channel}'

    selected = [k for k in range(25) if k!=12]
    for j in range(6):
        vals = ','.join(sample('pos',idx,'r') for idx in selected[4*j:4*j+4])
        emit(f'vec4 x{j}=vec4({vals})-vec4(center);')
    energy = '+'.join(f'dot(x{i},x{i})' for i in range(6))
    emit(f'float sigma=sqrt({.04*(219/255/16)**2:.12f}+({energy})/24.0);')
    for j in range(6):
        def difference(idx):
            k = idx if idx<12 else idx-1
            base = '0.0' if idx==12 else f'x{k//4}[{k%4}]'
            return sample('prior',idx,'g')+'-center-'+base
        emit(f'vec4 d{j}=vec4('+','.join(difference(i) for i in range(4*j,4*j+4))+');')
    emit(f"float lastD={sample('prior',24,'g')}-center-x5.w;")
    err = '+'.join(f'dot(abs(d{j}),vec4(1.0))' for j in range(6))
    emit(f'float err=({err}+abs(lastD))/25.0;')
    gate = 'DECISION_tex(vec2(0.5)).g*(1.0-smoothstep(0.32,0.72,err/sigma))' if enabled else '0.0'
    emit(f'float trust={gate};')
    for j in range(6):
        emit(f'vec4 x{6+j}=d{j}*trust;')
    emit('vec4 x12=vec4(lastD,flow.zw*sigma,err)*trust;')

    def layer(name,inputs,linear,relu,bias=None):
        w = linear.weight
        b = linear.bias if bias is None else bias
        for i in range(0,len(w),4):
            v = name+str(i//4)
            emit(f'vec4 {v}=sigma*vec4({fmt(b[i:i+4])});')
            for k in range(0,w.shape[1],4):
                emit(f'{v}+=mat4({fmt(w[i:i+4,k:k+4].T)})*{inputs}{k//4};')
            if relu:
                emit(f'{v}=max({v},vec4(0.0));')

    for i,linear in enumerate(net.layers[:-1]):
        layer(f'h{i}_','x' if i==0 else f'h{i-1}_',linear,True)
    layer('y','h2_',net.layers[-1],False,-net.residual(torch.zeros(52)))
    layer('z','x',net.skip,False,torch.zeros(4))
    emit('return vec4(center)+y0+z0;')
    src.append('}')

    src.append(f"""
//!HOOK LUMA
{WHEN}
//!BIND TPIX
//!WIDTH LUMA.w 2 *
//!HEIGHT LUMA.h 2 *
//!DESC Movie 2x temporal subpixel output
vec4 hook() {{
    vec2 p=TPIX_pos*TPIX_size;
    ivec2 sub=ivec2(fract(p)*2.0);
    vec4 y=TPIX_tex((floor(p)+0.5)*TPIX_pt);
    return vec4(y[sub.x+2*sub.y],0.0,0.0,1.0);
}}""")
    return '\n'.join(src)+'\n'


def load(path):
    net = Temporal()
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return net.eval()


if __name__=='__main__':
    local='--local' in sys.argv
    dest=work if local else root.parent/'Player'
    net=load(work/'adapted.pt' if local else root/'temporal.pt')
    (dest/'temporal.glsl').write_text(shader(net))
    (work/'control.glsl').write_text(shader(net,False))
    if '--fidelity' in sys.argv:
        extra=load(work/'fidelity.pt')
        (work/'fidelity.glsl').write_text(shader(extra))
        (work/'single.glsl').write_text(shader(extra,False))
