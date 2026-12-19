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
float cloud(vec2 p){
    vec2 i=floor(p),f=fract(p); f=f*f*(3.0-2.0*f);
    return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.0),f.x),f.y);
}
void main(){
    vec2 p=screen*vec2(1.78,1.0);
    vec2 q=p-vec2(0.21,0.12);q.y-=q.x*0.13;
    float fog=0.0;
    vec2 f=p*3.4;
    for(int i=0;i<6;++i){fog+=cloud(f)*exp2(-0.81*float(i)); f=mat2(1.73,-1.2,1.2,1.73)*f+3.2;}
    vec3 c=vec3(0.0008,0.0012,0.0028);
    c+=vec3(0.095,0.146,0.195)*exp(-dot(q*q,vec2(1.59,4.4)))*(0.1+0.67*fog*fog);
    vec2 cell=p*43.0;
    vec2 id=floor(cell);
    vec2 star=fract(cell)-0.2-vec2(hash(id+2.0),hash(id+5.0))*0.6;
    c+=vec3(0.36,0.52,0.74)*exp(-dot(star,star)*232.0)*pow(hash(id),36.0);
    color=vec4(c,1.0);
}
#endif
