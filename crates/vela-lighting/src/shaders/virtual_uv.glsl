#ifdef VELA_MATERIALS
    v_map = map_ids[instance_row(vis.x)];
    v_uv = vec2(0.0);
    if (v_map != 0u && (vis.y & 0xc0000000u) == 0u) {
        v_uv = uvs[v_cluster_verts[vis.y + local_v]];
    }
#ifdef VELA_DAG_UVS
    // The optional UV plane follows the position/normal plane in the same page.
    else if (v_map != 0u && (vis.z & 0x40000000u) != 0u) {
        uint count = (vis.w >> 7u) & 511u;
        uint words = (vis.y & 0x80000000u) != 0u ? 4u + count * 3u : count * 6u;
        uint offset = (vis.y & 0x3fffffffu) + words;
        if ((vis.y & 0xc0000000u) == 0xc0000000u) {
            v_uv = unpackUnorm2x16(v_cluster_verts[offset + local_v]);
        } else {
            offset += local_v * 2u;
            v_uv = uintBitsToFloat(uvec2(v_cluster_verts[offset], v_cluster_verts[offset + 1u]));
        }
    }
#endif
#endif
