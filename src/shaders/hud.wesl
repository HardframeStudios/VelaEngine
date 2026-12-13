struct Glyph {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) rgba: vec4f,
    @location(2) @interpolate(flat) rows: vec2u,
}

// Two 32-bit words hold the eight rows of a glyph. Solid masks double as bars.
@vertex fn vertex(@builtin(vertex_index) i: u32, @location(0) rect: vec4f,
                  @location(1) color: vec4f, @location(2) mask: vec2u) -> Glyph {
    let uv = vec2f(f32(i & 1u), f32(i >> 1u));
    return Glyph(vec4f(rect.xy + uv * rect.zw, 0.0, 1.0), uv, color, mask);
}

@fragment fn fragment(g: Glyph) -> @location(0) vec4f {
    let px = min(vec2u(g.uv * 8.0), vec2u(7u));
    let bits = g.rows[px.y >> 2u];
    let bit = (px.y & 3u) * 8u + px.x;
    if ((bits >> bit) & 1u) == 0u { discard; }
    return g.rgba;
}
