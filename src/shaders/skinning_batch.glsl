#version 450
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430,set=0,binding=0) readonly buffer Source {vec4 source[];};
layout(std430,set=0,binding=1) readonly buffer Pose {vec4 pose[];};
// Vertex is exactly six floats in Vela's indexed geometry pool (not two std430 vec3s).
layout(std430,set=0,binding=2) buffer Vertices {float vertices[];};
layout(std430,set=0,binding=3) buffer Previous {vec4 previous[];};

vec4 row(uvec4 joints, vec4 weights, uint offset) {
    return pose[joints.x+offset]*weights.x + pose[joints.y+offset]*weights.y
         + pose[joints.z+offset]*weights.z + pose[joints.w+offset]*weights.w;
}
void main(){
    // Vertices along x, in rows along z when one dimension does not take them all.
    uint i=gl_GlobalInvocationID.z*(gl_NumWorkGroups.x*64u)+gl_GlobalInvocationID.x;
    uint inst=gl_GlobalInvocationID.y;
    uvec4 head=uvec4(pose[0]);
    if(i>=head.x || inst>=head.w) return;
    uvec4 desc=uvec4(pose[1u+inst]);
    uint pose_base=desc.z;
    vec4 p=source[i*4u];
    vec4 old=p;
    vec3 n=source[i*4u+1u].xyz;
#ifdef VELA_MORPHS
    for(uint k=0u;k<head.z;++k){
        vec2 w=pose[pose_base+head.y*6u+k].xy;
        if(w.x==0.0 && w.y==0.0) continue;
        uint start=head.x*4u+(k*head.x+i)*2u;
        vec4 delta=source[start];
        p+=w.x*delta;
        old+=w.y*delta;
        n+=w.x*source[start+1u].xyz;
    }
    if(dot(n,n)==0.0) n=vec3(0.0,1.0,0.0);
#endif
    if(head.y>0u){
        uvec4 j=uvec4(source[i*4u+2u])*6u+pose_base;
        vec4 w=source[i*4u+3u];
        vec4 a=row(j,w,0u), b=row(j,w,1u), c=row(j,w,2u);
        p=vec4(dot(a,p),dot(b,p),dot(c,p),1.0);
        old=vec4(dot(row(j,w,3u),old),dot(row(j,w,4u),old),dot(row(j,w,5u),old),1.0);
        vec3 peak=max(abs(a.xyz),max(abs(b.xyz),abs(c.xyz)));
        float inv_scale=1.0/max(1.17549435e-38,max(peak.x,max(peak.y,peak.z)));
        a*=inv_scale; b*=inv_scale; c*=inv_scale;
        vec3 x=cross(b.xyz,c.xyz);
        float det=dot(a.xyz,x);
        if(abs(det)>1e-10){
            n=sign(det)*vec3(dot(x,n),dot(cross(c.xyz,a.xyz),n),dot(cross(a.xyz,b.xyz),n));
        }else{
            n=vec3(dot(a.xyz,n),dot(b.xyz,n),dot(c.xyz,n));
        }
    }
    n=dot(n,n)>0.0?normalize(n):vec3(0.0,1.0,0.0);
    uint base=(desc.x+i)*6u;
    vertices[base]=p.x; vertices[base+1u]=p.y; vertices[base+2u]=p.z;
    vertices[base+3u]=n.x; vertices[base+4u]=n.y; vertices[base+5u]=n.z;
    previous[desc.y+i]=old;
}
