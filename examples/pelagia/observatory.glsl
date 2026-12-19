#version 450
#ifdef ENTRY_sky
layout(location=0) out vec2 screen;
void main(){
    screen=vec2(float((gl_VertexIndex<<1)&2),float(gl_VertexIndex&2))*2.0-1.0;
    gl_Position=vec4(screen,0.0,1.0);
}
#endif
#ifdef ENTRY_night
layout(location=0) in vec2 screen;
layout(location=0) out vec4 color;
float hash(vec2 p){
    vec3 q=fract(p.xyx*vec3(0.1031,0.1030,0.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
void main(){
    vec2 p=screen*vec2(1.78,1.0);
    vec3 c=vec3(0.0012,0.003,0.009);
    c+=vec3(0.009,0.042,0.079)*exp(-1.9*dot(p,p));
    vec2 halo=p-vec2(-0.32,0.35);
    c+=vec3(0.026,0.013,0.049)*exp(-2.8*dot(halo,halo));
    vec2 cell=p*37.0;
    vec2 id=floor(cell);
    float seed=hash(id);
    vec2 q=fract(cell)-0.2-vec2(hash(id+2.0),hash(id+5.0))*0.6;
    float star=exp(-dot(q,q)*230.0)*pow(seed,9.0);
    c+=vec3(0.27,0.55,0.86)*star;
    float r=length(p*vec2(0.74,1.0));
    float orbit=exp(-abs(r-0.862)*530.0)+0.48*exp(-abs(r-0.878)*530.0);
    float angle=atan(p.y,p.x+0.00001);
    float marks=step(0.976,cos(angle*144.0))*smoothstep(0.88,0.882,r)*(1.0-smoothstep(0.892,0.894,r));
    c+=vec3(0.024,0.092,0.129)*(orbit+marks)*smoothstep(-0.2,0.67,p.y);
    color=vec4(c,1.0);
}
#endif
