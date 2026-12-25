// Baked light of a vertex in a page of a cluster hierarchy. Before its first word a cluster
// has three: its group among those of the pool, where its light starts in the light of the
// group, and where its light UVs start in the cluster. Only pages of a lit pool have them.
vec3 baked_page_vertex(uint row, uint page, uint local_v) {
    uint record = baked_records[BAKED_ROWS + row];
    if (record == 0u) { return vec3(0.0, 0.0, UNLIT); }
    uint kind = baked_records[record + 1u];
    uint level = record + BAKED_LEVELS * (1u + (kind & BAKED_COUNT));
    for (uint i = (kind >> 15u) & BAKED_COUNT; i != 0u; --i) {
        uint group = v_cluster_verts[page - 3u] - baked_records[level];
        if (group < baked_records[level + 1u]) {
            if ((kind & BAKED_MAPPED) != 0u) {
                return baked_place(level, v_cluster_verts[page + v_cluster_verts[page - 1u] + local_v]);
            }
            uint planes = baked_records[level + 2u] + 4u * group;
            return baked_sum(baked_records[record], planes, v_cluster_verts[page - 2u] + local_v);
        }
        level += BAKED_LEVELS;
    }
    return vec3(0.0, 0.0, UNLIT);
}
