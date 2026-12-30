// Dumps meshoptimizer clusterlod (clodDefaultConfig(128)) level geometry for quality comparison:
// output <in>.clod = records { u32 depth; f32 xyz[9]; } per triangle, plus per-group error lines on stdout.
// Build: g++ -O3 -std=c++17 -I$M/src -I$M/demo clod_dump.cpp $M/src/*.cpp -o clod_dump
#include "meshoptimizer.h"
#define CLUSTERLOD_IMPLEMENTATION
#include "clusterlod.h"
#include <cstdio>
#include <string>
#include <vector>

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
		std::string out = std::string(argv[a]) + ".clod";
		FILE* o = fopen(out.c_str(), "wb");
		if (!o)
			return 4;
		size_t groups = 0;
		clodBuild(clodDefaultConfig(128), mesh, [&](clodGroup g, const clodCluster* cl, size_t n) -> int {
			for (size_t i = 0; i < n; ++i)
				for (size_t t = 0; t < cl[i].index_count; t += 3)
				{
					unsigned int d = unsigned(g.depth);
					fwrite(&d, 4, 1, o);
					for (int k = 0; k < 3; ++k)
						fwrite(&pos[size_t(cl[i].indices[t + k]) * 3], 4, 3, o);
				}
			return int(groups++);
		});
		fclose(o);
		printf("%s -> %s (%zu groups)\n", argv[a], out.c_str(), groups);
	}
	return 0;
}
