#ifdef STAGE_VERTEX
layout(location=0) out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexIndex<<1)&2),float(gl_VertexIndex&2));
    v_uv = vec2(p.x,1.0-p.y);
    gl_Position = vec4(p*2.0-1.0,0.0,1.0);
}
#endif
#ifdef STAGE_FRAGMENT
layout(location=0) in vec2 v_uv;
layout(location=0) out vec4 o_color;
#endif
