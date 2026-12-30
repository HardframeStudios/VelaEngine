#pragma once
// Dispatches of more workgroups than one dimension takes, laid out in rows of that many. Only the
// last row is not full: its spare threads find no item and return at once.
// Keep in sync with `vela_shader::dispatch::ROW_WORKGROUPS`.

const uint ROW_WORKGROUPS = 65535u;

uvec3 dispatch_rows(uint workgroups) {
    uint rows = (workgroups + (ROW_WORKGROUPS - 1u)) / ROW_WORKGROUPS;
    return uvec3(min(workgroups, ROW_WORKGROUPS), max(rows, 1u), 1u);
}

// Number of a thread, by its `gl_GlobalInvocationID`, among workgroups of 64x1x1.
uint row_thread(uvec3 invocation) {
    return invocation.y * (ROW_WORKGROUPS * 64u) + invocation.x;
}
