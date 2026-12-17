// meshoptimizer meshlet quality/time on dumped meshes (u32 nv, u32 ni, f32 xyz[], u32 idx[]).
// Limits match Vela LOD-0 clusters: <= 256 vertices, <= 128 triangles.
#include "meshoptimizer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

static void report(const char* label, const std::vector<meshopt_Meshlet>& ml, const std::vector<unsigned int>& mv,
    const std::vector<unsigned char>& mt, const std::vector<float>& pos, double ms)
{
	double tris = 0, verts = 0, small = 0, compact = 0;
	for (const meshopt_Meshlet& m : ml)
	{
		tris += m.triangle_count;
		verts += m.vertex_count;
		small += m.triangle_count < 64;
		meshopt_Bounds b = meshopt_computeMeshletBounds(&mv[m.vertex_offset], &mt[m.triangle_offset], m.triangle_count, pos.data(), pos.size() / 3, 12);
		double area = 0;
		for (unsigned t = 0; t < m.triangle_count; ++t)
		{
			const float* p[3];
			for (int k = 0; k < 3; ++k)
				p[k] = &pos[3 * mv[m.vertex_offset + mt[m.triangle_offset + 3 * t + k]]];
			double e1[3], e2[3];
			for (int k = 0; k < 3; ++k)
			{
				e1[k] = p[1][k] - p[0][k];
				e2[k] = p[2][k] - p[0][k];
			}
			double cx = e1[1] * e2[2] - e1[2] * e2[1], cy = e1[2] * e2[0] - e1[0] * e2[2], cz = e1[0] * e2[1] - e1[1] * e2[0];
			area += 0.5 * sqrt(cx * cx + cy * cy + cz * cz);
		}
		compact += b.radius / sqrt(area / 3.14159265358979);
	}
	double n = double(ml.size());
	printf("  %-22s %8zu meshlets, %.1f tris/meshlet, %.1f verts/meshlet, %.3f verts/tri, %.1f%% < 64 tris, sphere r / disk r %.3f, %.1f ms\n",
	    label, ml.size(), tris / n, verts / n, verts / tris, 100 * small / n, compact / n, ms);
}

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
		printf("%s: %u tris\n", argv[a], ni / 3);
		size_t cap = meshopt_buildMeshletsBound(ni, 256, 32);
		for (int mode = 0; mode < 2; ++mode)
		{
			std::vector<meshopt_Meshlet> ml(cap);
			std::vector<unsigned int> mv(cap * 256);
			std::vector<unsigned char> mt(cap * 128 * 3);
			auto t0 = std::chrono::high_resolution_clock::now();
			size_t n = mode == 0
			    ? meshopt_buildMeshlets(ml.data(), mv.data(), mt.data(), idx.data(), ni, pos.data(), nv, 12, 256, 128, 0.25f)
			    : meshopt_buildMeshletsSpatial(ml.data(), mv.data(), mt.data(), idx.data(), ni, pos.data(), nv, 12, 256, 32, 128, 0.f);
			auto t1 = std::chrono::high_resolution_clock::now();
			ml.resize(n);
			report(mode == 0 ? "buildMeshlets(0.25)" : "buildMeshletsSpatial", ml, mv, mt, pos,
			    std::chrono::duration<double, std::milli>(t1 - t0).count());
		}
	}
	return 0;
}
