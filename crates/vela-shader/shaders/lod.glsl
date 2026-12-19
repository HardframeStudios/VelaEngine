#pragma once
// Low-discrepancy spatial hash with temporal phase modulation.
float spatial_noise(vec2 pixel, float frame_phase) {
    vec2 p = pixel + vec2(5.588238 * frame_phase);
    return fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
}

// Low 26 bits address the retained instance, independent of the LOD draw.
uint instance_row(uint draw) {
    return draw & 0x03FFFFFFu;
}

// Mesh split in bits 0..5, DAG exclusions in bits 8..23. Use the same
// stationary rank on every triangle of an instance, never the draw slot.
uint lod_code(uint draw, uint cluster_flags) {
    uint mask = (draw >> 26u) | ((cluster_flags >> 16u) << 8u);
    return (mask != 0u) ? (mask | (draw << 24u)) : 0u;
}

bool lod_visible(vec2 pixel, uint code) {
    if (code == 0u) {
        return true;
    }
    float seed = float(code >> 24u);
    uint split = code & 31u;
    if (split != 0u) {
        bool low = spatial_noise(pixel, seed) * 32.0 < float(split);
        if (low != ((code & 32u) != 0u)) {
            return false;
        }
    }
    // A second rank lets an authored transition contain a virtual one.
    if ((code & 0x00FFFF00u) != 0u) {
        uint rank = uint(spatial_noise(pixel.yx, seed) * 255.0);
        return rank >= ((code >> 8u) & 255u) && rank < 255u - ((code >> 16u) & 255u);
    }
    return true;
}
