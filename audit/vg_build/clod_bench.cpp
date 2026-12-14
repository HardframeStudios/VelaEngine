// Reference timing: meshoptimizer clusterlod (single-threaded) on the same meshes the Rust
// PoC dumps (u32 vertex_count, u32 index_count, f32 xyz[], u32 indices[]).
// Build: see audit/vg_build/build_clod.sh
#include "meshoptimizer.h"
#define CLUSTERLOD_IMPLEMENTATION
#include "clusterlod.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

struct Stats
{
	size_t groups = 0, clusters = 0, tris = 0;
	int max_depth = 0;
	std::vector<size_t> level_tris;
};

int main(int argc, char** argv)
{
	for (int a = 1; a < argc; ++a)
	{
		FILE* f = fopen(argv[a], "rb");
		if (!f)
			return 1;
		unsigned int nv = 0, ni = 0;
		if (fread(&nv, 4, 1, f) != 1 || fread(&ni, 4, 1, f) != 1)
			return 2;
		std::vector<float> pos(size_t(nv) * 3);
		std::vector<unsigned int> idx(ni);
		if (fread(pos.data(), 4, pos.size(), f) != pos.size() || fread(idx.data(), 4, idx.size(), f) != idx.size())
			return 3;
		fclose(f);

		clodMesh mesh = {};
		mesh.indices = idx.data();
		mesh.index_count = idx.size();
		mesh.vertex_count = nv;
		mesh.vertex_positions = pos.data();
		mesh.vertex_positions_stride = 12;

		int runs = ni / 3 > 1000000 ? 3 : 7;
		std::vector<double> ms;
		Stats st;
		for (int r = 0; r < runs; ++r)
		{
			st = Stats();
			clodConfig cfg = clodDefaultConfig(128);
			auto t0 = std::chrono::high_resolution_clock::now();
			clodBuild(cfg, mesh, [&](clodGroup g, const clodCluster* cl, size_t n) -> int {
				st.groups++;
				st.clusters += n;
				st.max_depth = std::max(st.max_depth, g.depth);
				if (st.level_tris.size() <= size_t(g.depth))
					st.level_tris.resize(g.depth + 1);
				for (size_t i = 0; i < n; ++i)
				{
					st.tris += cl[i].index_count / 3;
					st.level_tris[g.depth] += cl[i].index_count / 3;
				}
				return int(st.groups - 1);
			});
			auto t1 = std::chrono::high_resolution_clock::now();
			ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
		}
		std::sort(ms.begin(), ms.end());
		printf("%s: %u tris, %d runs median %.1f ms (min %.1f max %.1f) = %.2f Mtri/s; groups %zu clusters %zu total tris %zu levels %d; tris/level:",
		    argv[a], ni / 3, runs, ms[ms.size() / 2], ms.front(), ms.back(), (ni / 3) / ms[ms.size() / 2] / 1e3, st.groups, st.clusters, st.tris, st.max_depth + 1);
		for (size_t t : st.level_tris)
			printf(" %zu", t);
		printf("\n");
	}
	return 0;
}
