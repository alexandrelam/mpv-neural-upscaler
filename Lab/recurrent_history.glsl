// SPDX-License-Identifier: MIT
//!PARAM PTS
//!TYPE DYNAMIC float
//!MINIMUM -10000000
//!MAXIMUM 10000000
0.0

//!BUFFER Memory
//!VAR vec4 frames[2073600]
//!STORAGE

//!BUFFER State
//!VAR vec4 prevState
//!STORAGE
00000000000000000000000000000000

//!HOOK LUMA
//!WHEN NATIVE
//!BIND LUMA
//!BIND Memory
//!BIND State
//!WIDTH 1
//!HEIGHT 1
//!SAVE DECISION
//!COMPONENTS 2
//!DESC Recurrent 1x scene check
vec4 hook() {
    bool reset=any(notEqual(prevState.xy,LUMA_size)) || PTS<prevState.w || PTS-prevState.w>0.075;
    float diff=0.0;
    if(!reset) for(int j=0;j<12;j++) for(int i=0;i<16;i++){
        ivec2 p=ivec2((vec2(i,j)+0.5)*LUMA_size/vec2(16.0,12.0));
        float y=LUMA_tex((vec2(p)+0.5)*LUMA_pt).r;
        diff+=abs(y-frames[p.y*1920+p.x].x);
    }
    bool redraw=!reset && PTS==prevState.w && diff<0.00001;
    float valid=reset ? 0.0 : (redraw ? prevState.z : 1.0-smoothstep(0.055,0.11,diff/192.0));
    prevState=vec4(LUMA_size,valid,PTS);
    return vec4(redraw?1.0:0.0,valid,0.0,1.0);
}

//!HOOK LUMA
//!WHEN NATIVE
//!BIND LUMA
//!BIND Memory
//!BIND DECISION
//!SAVE PAIR
//!COMPONENTS 4
//!DESC Recurrent 1x read history
vec4 hook() {
    ivec2 p=ivec2(LUMA_pos*LUMA_size);
    float y=LUMA_tex(LUMA_pos).r;
    vec2 flag=DECISION_tex(vec2(0.5)).rg;
    vec2 old=vec2(y);
    if(flag.y>0.0) {
        vec4 saved=frames[p.y*1920+p.x];
        old=flag.x>0.5 ? saved.zw : saved.xy;
    }
    return vec4(y,old,flag.y);
}
