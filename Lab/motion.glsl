// SPDX-License-Identifier: MIT
// Search a coarse grid on box-filtered luma, then refine at full input resolution.
//!HOOK LUMA
//!WHEN LUMA.w 1921 < LUMA.h 1081 < * OUTPUT.w LUMA.w / 1.30 > * OUTPUT.h LUMA.h / 1.30 > *
//!BIND PAIR
//!WIDTH LUMA.w 12 /
//!HEIGHT LUMA.h 12 /
//!SAVE FLOW
//!COMPONENTS 4
//!DESC Movie 2x temporal block motion
float cost(vec2 p,vec2 shift,float spacing) {
    float e=0.0;
    for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){
        vec2 uv=p+vec2(x,y)*spacing*PAIR_pt;
        float delta=PAIR_tex(uv).r-PAIR_tex(uv+shift*PAIR_pt).g;
        e+=delta*delta;
    }
    return e;
}
vec4 hook() {
    vec2 p=floor(PAIR_pos*PAIR_size)*PAIR_pt;
    vec2 coarse=vec2(0.0);
    float best=cost(p,coarse,3.0);
    for(int y=-2;y<=2;y++) for(int x=-2;x<=2;x++){
        vec2 d=vec2(x,y)*2.0;
        float e=cost(p,d,3.0)+0.000002*dot(d,d);
        if(e<best) { best=e; coarse=d; }
    }
    vec2 fine=vec2(0.0);
    p+=0.5*PAIR_pt;
    best=cost(p,fine,2.0);
    for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){
        vec2 d=coarse+vec2(x,y);
        float e=cost(p,d,2.0)+0.000001*dot(d,d);
        if(e<best) { best=e; fine=d; }
    }
    // Linearized optical flow at the winning displacement, in input pixels.
    vec3 a=vec3(0.00008,0.0,0.00008);
    vec2 b=vec2(0.0);
    for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){
        vec2 uv=p+vec2(x,y)*2.0*PAIR_pt;
        vec2 q=uv+fine*PAIR_pt;
        vec2 dx=vec2(PAIR_pt.x,0.0);
        vec2 dy=vec2(0.0,PAIR_pt.y);
        vec2 g=0.5*vec2(PAIR_tex(q+dx).g-PAIR_tex(q-dx).g,PAIR_tex(q+dy).g-PAIR_tex(q-dy).g);
        a+=vec3(g.x*g.x,g.x*g.y,g.y*g.y);
        b+=g*(PAIR_tex(uv).r-PAIR_tex(q).g);
    }
    vec2 sub=mat2(a.z,-a.y,-a.y,a.x)*b/max(a.x*a.z-a.y*a.y,1e-10);
    return vec4(fine,clamp(sub,vec2(-0.5),vec2(0.5)));
}
