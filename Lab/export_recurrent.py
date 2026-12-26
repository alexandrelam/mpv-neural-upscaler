# SPDX-License-Identifier: MIT
"""Recurrent 1x and matched history / feedback / adaptation controls."""
import sys
import torch
from paths import root,work
from recurrent import load
from export_restore import fmt
from export_temporal import WHEN

COND='//!WHEN LUMA.w 1921 < LUMA.h 1081 < * LUMA.w 2 % 0 = * LUMA.h 2 % 0 = *'


def shader(net,mode='recurrent'):
    lines=[(root/'recurrent_history.glsl').read_text().replace('//!WHEN NATIVE',COND),
           (root/'motion.glsl').read_text().replace(WHEN,COND).replace('Movie 2x temporal','Recurrent 1x')]
    def hook(names,desc,name=None,half=True):
        lines.extend(['','//!HOOK LUMA',COND])
        lines.extend('//!BIND '+src for src in names)
        if name:
            lines.extend(['//!SAVE '+name,'//!COMPONENTS 4'])
            if half:
                lines.extend(['//!WIDTH LUMA.w 2 /','//!HEIGHT LUMA.h 2 /'])
        lines.append('//!DESC Recurrent 1x '+desc)

    hook(['PAIR','FLOW'],'align','ALIGNED',False)
    lines.append("""vec4 hook() {
    vec4 pair=PAIR_tex(PAIR_pos);
    vec2 grid=(floor(FLOW_pos*FLOW_size)+0.5)*FLOW_pt;
    vec4 mv=FLOW_tex(grid);
    vec2 old=PAIR_tex(PAIR_pos+(mv.xy+mv.zw)*PAIR_pt).gb;
    float delta=(old.x-pair.r)*(255.0/16.0);
    float trust=pair.a*(1.0-smoothstep(0.18,1.0,abs(delta)));
    return vec4((pair.r-0.5)*(255.0/16.0),delta*trust,(old.y-old.x)*(255.0/16.0)*trust,1.0);
}""")
    if mode=='memoryless':
        lines[-1]=lines[-1].replace('pair.a*','0.0*')
    if mode=='paironly':
        lines[-1]=lines[-1].replace('(old.y-old.x)','0.0')
    inputs=['RAWPACK','DIFFPACK','PRIORPACK']
    for src,channel in zip(inputs,'rgb'):
        hook(['ALIGNED'],'pack '+channel,src)
        lines.append("""vec4 hook() {
    vec2 h=ALIGNED_pt*0.5;
    vec2 p=ALIGNED_pos;
    return vec4(ALIGNED_tex(p-h).CHANNEL,ALIGNED_tex(p+vec2(h.x,-h.y)).CHANNEL,
                ALIGNED_tex(p+vec2(-h.x,h.y)).CHANNEL,ALIGNED_tex(p+h).CHANNEL);
}""".replace('CHANNEL',channel))
    with torch.no_grad():
        flat=net.heads(torch.zeros(1,12,17,17))[0][0,:,8,8]
    for i,layer in enumerate(net.layers):
        w=net.first() if i==0 else layer.weight
        b=layer.bias
        last=i==len(net.layers)-1
        if last:
            w=torch.cat([w,net.damage.weight])
            b=torch.cat([b-flat,net.damage.bias])
        outputs=[]
        for j in range(0,len(w),4):
            name=f'RNN{i}G{j//4}'
            hook(inputs,f'layer {i+1} group {j//4+1}',name)
            outputs.append(name)
            lines.append('vec4 hook() {')
            lines.append(f'    vec4 y=vec4({fmt(b[j:j+4])});')
            for k,src in enumerate(inputs):
                for dy in range(3):
                    for dx in range(3):
                        mat=fmt(w[j:j+4,k*4:k*4+4,dy,dx].T)
                        lines.append(f'    y+=mat4({mat})*{src}_texOff(vec2({dx-1},{dy-1}));')
            lines.extend(['    return y;' if last else '    return max(y,vec4(0.0));','}'])
        inputs=outputs
    hook(['LUMA','PAIR','Memory',*inputs],'update memory','RESTORED',False)
    lines.append("""vec4 hook() {
    ivec2 p=ivec2(LUMA_pos*LUMA_size);
    int idx=p.y*1920+p.x;
    int ch=(p.x%2)+2*(p.y%2);
    vec2 uv=(vec2(p/2)+0.5)*RNN5G0_pt;
    float dy=RNN5G0_tex(uv)[ch];
    float damage=1.0/(1.0+exp(-RNN5G1_tex(uv)[ch]));
    float y=LUMA_tex(LUMA_pos).r;
    float corrected=y+clamp(dy*(0.25+1.5*damage),-0.95,0.95)*(16.0/255.0);
    frames[idx]=vec4(y,corrected,PAIR_tex(PAIR_pos).gb);
    return vec4(corrected,damage,0.0,1.0);
}""")
    if mode=='fixed':
        lines[-1]=lines[-1].replace('0.25+1.5*damage','1.0')
    hook(['RESTORED'],'native output',None,False)
    channel='g' if mode=='map' else 'r'
    lines.append('vec4 hook() { return vec4(RESTORED_tex(RESTORED_pos).'+channel+',0.0,0.0,1.0); }')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    local='--local' in sys.argv
    net=load((work if local else root)/'recurrent.pt')
    for mode in ('recurrent','memoryless','paironly','fixed','map'):
        dest=root.parent/'Player' if mode=='recurrent' and not local else work
        (dest/(mode+'.glsl')).write_text(shader(net,mode))
