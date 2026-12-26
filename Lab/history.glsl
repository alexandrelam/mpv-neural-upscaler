// SPDX-License-Identifier: MIT
// One pair per pixel. Limit every pass to the allocated 1080p rectangle.
//!PARAM PTS
//!TYPE DYNAMIC float
//!MINIMUM -10000000
//!MAXIMUM 10000000
0.0

//!BUFFER History
//!VAR vec2 historyPairs[2073600]
//!STORAGE

//!BUFFER State
//!VAR vec4 prevState
//!STORAGE
00000000000000000000000000000000

//!HOOK LUMA
//!WHEN LUMA.w 1921 < LUMA.h 1081 < * OUTPUT.w LUMA.w / 1.30 > * OUTPUT.h LUMA.h / 1.30 > *
//!BIND LUMA
//!BIND History
//!BIND State
//!WIDTH 1
//!HEIGHT 1
//!SAVE DECISION
//!COMPONENTS 2
//!DESC Movie 2x temporal cut detection
vec4 hook() {
    bool first=any(notEqual(prevState.xy,LUMA_size)) || PTS<prevState.w || PTS-prevState.w>0.075;
    float diff=0.0;
    for(int j=0;j<12;j++) for(int i=0;i<16;i++){
        ivec2 p=ivec2((vec2(i,j)+0.5)*LUMA_size/vec2(16.0,12.0));
        float y=LUMA_tex((vec2(p)+0.5)*LUMA_pt).r;
        if(!first) diff+=abs(y-historyPairs[p.y*1920+p.x].x);
    }
    bool repeatFrame=!first && diff<0.00001;
    float valid=first ? 0.0 : (repeatFrame ? prevState.z : 1.0-smoothstep(0.070,0.135,diff/192.0));
    prevState=vec4(LUMA_size,valid,PTS);
    return vec4(repeatFrame?1.0:0.0,valid,0.0,1.0);
}

//!HOOK LUMA
//!WHEN LUMA.w 1921 < LUMA.h 1081 < * OUTPUT.w LUMA.w / 1.30 > * OUTPUT.h LUMA.h / 1.30 > *
//!BIND LUMA
//!BIND History
//!BIND DECISION
//!SAVE PAIR
//!COMPONENTS 2
//!DESC Movie 2x temporal history
vec4 hook() {
    ivec2 p=ivec2(LUMA_pos*LUMA_size);
    int idx=p.y*1920+p.x;
    float y=LUMA_tex(LUMA_pos).r;
    vec2 flag=DECISION_tex(vec2(0.5)).rg;
    float old=y;
    if(flag.y>0.0) old=flag.x>0.5 ? historyPairs[idx].y : historyPairs[idx].x;
    if(flag.x<0.5) historyPairs[idx]=vec2(y,old);
    return vec4(y,old,0.0,1.0);
}
