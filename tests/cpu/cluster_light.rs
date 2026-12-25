//! Baked light and the UV set of light maps through the levels of a cluster hierarchy.
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;
use vela::{
    asset::light::{pack_rgb9e5, unpack_rgb9e5},
    dag::{ClusterDag, DagBuildConfig, INVALID_GROUP},
    geometry::{Geometry, Vertex, VertexAttributes},
    glam::{Vec2, Vec3, vec2},
};

/// Quads along each side of the sheet and its size in metres.
const SIDE: usize = 32;
const METRES: f32 = 8.;
const TEXELS_PER_METRE: f32 = 100.;
/// Texels along a side of the light map.
const TEXELS: f32 = 2. * METRES * TEXELS_PER_METRE;
const PLANES: usize = 4;
const CUTS: [f32; 4] = [0.01, 0.03, 0.1, 0.3];
/// The bound is kept at the vertices and edge middles of the source. Between them a little
/// more may show.
const SLACK: f32 = 1.1;
/// Of a page and of RGB9E5.
const ROUNDING: f32 = 0.005;

type Values = [Vec3; PLANES];

fn height(p: Vec2) -> f32 {
    0.05 * (p.x * 1.3).sin() * (p.y * 0.9).cos()
}

/// Two lights of two layers. The first goes on across the seam, the last jumps there.
fn light(chart: usize, p: Vec2) -> Values {
    let edge = |x: f32, width: f32| (x / width).clamp(0., 1.);
    let shadow = edge(p.x + p.y * 0.4 - 4., 0.4);
    [
        Vec3::new(1., 0.8, 0.6) * (0.2 + shadow),
        Vec3::splat(0.3 + 0.2 * (p.y * 0.7).sin()),
        Vec3::new(0.2, 0.4, 1.) * edge(6. - p.distance(vec2(5., 5.)), 6.),
        Vec3::splat([0.1, 1.2][chart] * edge(p.y, METRES)),
    ]
}

/// The charts lie side by side. The map is a little uneven, so a careless collapse slides it.
fn chart_uv(chart: usize, p: Vec2) -> Vec2 {
    let bent = p + vec2((p.y * 1.7).sin(), (p.x * 1.1).sin()) * 0.05;
    (vec2(0.1 + chart as f32 * (METRES * 0.5 + 0.5), 0.1) + bent) / (2. * METRES)
}

struct Sheet {
    geometry: Geometry,
    planes: Vec<Vec<u32>>,
}

/// A wavy sheet of two charts whose seam has the same positions and normals twice.
fn sheet(light_uvs: bool) -> Result<Sheet> {
    let row = SIDE / 2 + 1;
    let step = METRES / SIDE as f32;
    let count = 2 * row * (SIDE + 1);
    let mut vertices = Vec::with_capacity(count);
    let mut uvs = Vec::with_capacity(count);
    let mut planes: Vec<_> = (0..PLANES).map(|_| Vec::with_capacity(count)).collect();
    for chart in 0..2 {
        for at in 0..row * (SIDE + 1) {
            let (x, y) = (at % row + chart * SIDE / 2, at / row);
            let p = vec2(x as f32, y as f32) * step;
            let slope = |d: Vec2| (height(p + d) - height(p - d)) / 0.002;
            let normal = Vec3::new(-slope(vec2(1e-3, 0.)), 1., -slope(vec2(0., 1e-3)));
            vertices.push(Vertex {
                position: [p.x, height(p), p.y],
                normal: normal.normalize().to_array(),
            });
            uvs.push(
                (chart_uv(chart, p) * 65535.)
                    .round()
                    .to_array()
                    .map(|x| x as u16),
            );
            for (plane, value) in planes.iter_mut().zip(light(chart, p)) {
                plane.push(pack_rgb9e5(value.to_array()));
            }
        }
    }
    let mut indices = Vec::with_capacity(SIDE * SIDE * 6);
    for chart in 0..2 {
        for quad in 0..SIDE * SIDE / 2 {
            let (x, y) = (quad % (SIDE / 2), quad / (SIDE / 2));
            let a = (chart * row * (SIDE + 1) + y * row + x) as u32;
            let b = a + row as u32;
            indices.extend([a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    let attributes = VertexAttributes {
        light_uvs: light_uvs.then(|| uvs.into()),
        ..VertexAttributes::default()
    };
    Ok(Sheet {
        geometry: Geometry::new_with_attributes(vertices, indices, attributes)?,
        planes,
    })
}

impl Sheet {
    /// What the source shows at a point of a chart.
    fn at(&self, chart: usize, p: Vec2) -> (Option<Vec2>, Values) {
        let row = SIDE / 2 + 1;
        let p = p * (SIDE as f32 / METRES) - vec2((chart * SIDE / 2) as f32, 0.);
        let cell = p
            .floor()
            .clamp(Vec2::ZERO, vec2((row - 2) as f32, (SIDE - 1) as f32));
        let Vec2 { x, y } = p - cell;
        let a = chart * row * (SIDE + 1) + cell.y as usize * row + cell.x as usize;
        let b = a + row;
        let (corners, weights) = if x + y <= 1. {
            ([a, b, a + 1], [1. - x - y, y, x])
        } else {
            ([a + 1, b, b + 1], [1. - y, 1. - x, x + y - 1.])
        };
        let mut shown = Values::default();
        for (value, plane) in shown.iter_mut().zip(&self.planes) {
            for (corner, w) in corners.into_iter().zip(weights) {
                *value += Vec3::from(unpack_rgb9e5(plane[corner])) * w;
            }
        }
        let uv = self.geometry.light_uvs().map(|uvs| {
            let corners = corners.map(|c| Vec2::from(uvs[c].map(f32::from)) / 65535.);
            corners[0] * weights[0] + corners[1] * weights[1] + corners[2] * weights[2]
        });
        (uv, shown)
    }

    fn build(&self, cfg: DagBuildConfig) -> Result<(Geometry, Vec<Vec<u32>>)> {
        let planes: Vec<_> = self.planes.iter().map(Vec::as_slice).collect();
        Ok(self.geometry.virtualized_lit(cfg, &planes)?)
    }
}

#[derive(Clone, Copy)]
struct Corner {
    place: Vec3,
    uv: Option<Vec2>,
    light: Values,
}

/// Triangles of the clusters that a cut allowing `error` metres draws.
fn cut(dag: &ClusterDag, planes: &[Vec<u32>], error: f32) -> Result<Vec<[Corner; 3]>> {
    let mut start = 0;
    let mut out = Vec::with_capacity(SIDE * SIDE * 2);
    for (i, cluster) in dag.clusters.iter().enumerate() {
        let n = usize::from(cluster.vert_count);
        assert_eq!(dag.light_start(i), start);
        let own = start..start + n;
        start += n;
        let made = cluster.generating_group;
        let made = made != INVALID_GROUP && dag.groups[made as usize].error > error;
        if made || dag.groups[cluster.storage_group as usize].error <= error {
            continue;
        }
        let vertices = dag.decode_cluster_vertices(i, &[]);
        ensure!(vertices.len() == n);
        let uvs = dag.cluster_light_uvs(i);
        let corner = |v: usize| -> Result<Corner> {
            let mut light = Values::default();
            for (value, plane) in light.iter_mut().zip(planes) {
                let word = plane.get(own.clone()).context("short plane")?[v];
                *value = unpack_rgb9e5(word).into();
            }
            let uv = uvs.map(|uvs| vec2((uvs[v] & 65535) as f32, (uvs[v] >> 16) as f32) / 65535.);
            Ok(Corner {
                place: vertices[v].position.into(),
                uv,
                light,
            })
        };
        let first = cluster.tri_offset as usize;
        for tri in &dag.local_tris[first..first + usize::from(cluster.tri_count)] {
            let [a, b, c] = [tri & 511, tri >> 9 & 511, tri >> 18].map(|v| corner(v as usize));
            out.push([a?, b?, c?]);
        }
    }
    ensure!(planes.iter().all(|plane| plane.len() == start));
    Ok(out)
}

/// Largest differences to the source: light in linear RGB, the map in texels.
#[derive(Debug, Default)]
struct Off {
    light: f32,
    texels: f32,
}

/// Look straight down at points all over every triangle, vertices and edges included.
fn compare(sheet: &Sheet, triangles: &[[Corner; 3]]) -> Off {
    let mut off = Off::default();
    for tri in triangles {
        let middle = (tri[0].place.x + tri[1].place.x + tri[2].place.x) / 3.;
        let chart = usize::from(middle > METRES * 0.5);
        let longest = tri[0]
            .place
            .distance(tri[1].place)
            .max(tri[0].place.distance(tri[2].place));
        let steps = (longest / (METRES / SIDE as f32) * 2.).ceil().max(1.) as usize;
        for i in 0..=steps {
            for j in 0..=steps - i {
                let k = steps - i - j;
                let w = [i, j, k].map(|x| x as f32 / steps as f32);
                let sum = |of: &dyn Fn(&Corner) -> Vec3| {
                    of(&tri[0]) * w[0] + of(&tri[1]) * w[1] + of(&tri[2]) * w[2]
                };
                let at = sum(&|c| c.place);
                let p = vec2(at.x, at.z);
                let (source_uv, source_light) = sheet.at(chart, p);
                for (l, wanted) in source_light.into_iter().enumerate() {
                    let error = (sum(&|c| c.light[l]) - wanted).abs().max_element();
                    off.light = off.light.max(error);
                }
                if let ([Some(a), Some(b), Some(c)], Some(wanted)) = (tri.map(|c| c.uv), source_uv)
                {
                    let uv = a * w[0] + b * w[1] + c * w[2];
                    let texels = uv.distance(wanted) * TEXELS;
                    off.texels = off.texels.max(texels);
                }
            }
        }
    }
    off
}

/// Corners at one place of one chart show the same light, whatever level they are from.
fn assert_closed(triangles: &[[Corner; 3]]) {
    let mut seen = HashMap::with_capacity(triangles.len());
    for tri in triangles {
        let middle = tri.iter().map(|c| c.place.x).sum::<f32>() / 3.;
        for corner in tri {
            let key = (
                corner.place.to_array().map(f32::to_bits),
                middle > METRES * 0.5,
            );
            let (uv, light) = *seen.entry(key).or_insert((corner.uv, corner.light));
            assert_eq!(
                (uv, light),
                (corner.uv, corner.light),
                "at {}",
                corner.place
            );
        }
    }
}

#[test]
fn light_stays_within_the_error_of_a_cut() -> Result<()> {
    for (quantize_vertices, light_uvs) in [(true, true), (false, true), (true, false)] {
        let sheet = sheet(light_uvs)?;
        let cfg = DagBuildConfig {
            quantize_vertices,
            light_metres_per_unit: 0.5,
            ..DagBuildConfig::fast(128)
        };
        let (geometry, planes) = sheet.build(cfg)?;
        let dag = geometry.dag().context("hierarchy")?;
        assert!(
            dag.clusters
                .iter()
                .all(|c| c.light_uvs == light_uvs && !c.has_uvs())
        );
        let mut last = usize::MAX;
        for error in CUTS {
            let triangles = cut(dag, &planes, error)?;
            let off = compare(&sheet, &triangles);
            assert_closed(&triangles);
            let bound = error / cfg.light_metres_per_unit * SLACK + ROUNDING;
            assert!(off.light <= bound, "{off:?} at {error}");
            let bound = error * TEXELS_PER_METRE * SLACK + TEXELS / 65535.;
            assert!(off.texels <= bound, "{off:?} at {error}");
            assert!(triangles.len() <= last);
            last = triangles.len();
        }
        assert!(
            last < SIDE * SIDE / 4,
            "{last} triangles at the coarsest cut"
        );
    }
    Ok(())
}

#[test]
fn the_shape_alone_would_lose_the_light() -> Result<()> {
    let sheet = sheet(false)?;
    let cfg = DagBuildConfig {
        light_metres_per_unit: 0.,
        ..DagBuildConfig::fast(128)
    };
    let (geometry, planes) = sheet.build(cfg)?;
    let off = compare(
        &sheet,
        &cut(geometry.dag().context("hierarchy")?, &planes, 0.1)?,
    );
    assert!(off.light > 0.1 / 0.5 * SLACK + ROUNDING, "{off:?}");
    Ok(())
}

#[test]
fn the_finest_clusters_show_the_source_exactly() -> Result<()> {
    let sheet = sheet(true)?;
    let (geometry, planes) = sheet.build(DagBuildConfig::fast(128))?;
    let dag = geometry.dag().context("hierarchy")?;
    let source = geometry.light_uvs().context("light UV")?;
    // The place on the map tells the source vertex.
    let by_uv: HashMap<u32, usize> = (source.iter().enumerate())
        .map(|(v, &[x, y])| (u32::from(x) | u32::from(y) << 16, v))
        .collect();
    let mut start = 0;
    let mut leaves = 0;
    for (i, cluster) in dag.clusters.iter().enumerate() {
        let n = usize::from(cluster.vert_count);
        if cluster.generating_group == INVALID_GROUP {
            leaves += 1;
            let uvs = dag.cluster_light_uvs(i).context("light UV")?;
            for (v, uv) in uvs.iter().enumerate() {
                let own = by_uv[uv];
                for (plane, wanted) in planes.iter().zip(&sheet.planes) {
                    assert_eq!(plane[start + v], wanted[own]);
                }
            }
        }
        start += n;
    }
    assert!(leaves > 0);
    Ok(())
}

#[test]
fn a_geometry_without_light_keeps_its_hierarchy() -> Result<()> {
    let plain = sheet(false)?.geometry;
    let (lit, planes) = plain.virtualized_lit(DagBuildConfig::fast(128), &[])?;
    assert!(planes.is_empty());
    let same = plain.virtualized_with(DagBuildConfig {
        light_metres_per_unit: 100.,
        ..DagBuildConfig::fast(128)
    })?;
    let [a, b] = [&lit, &same].map(|g| g.dag().map(|d| (&d.vert_words, &d.local_tris)));
    assert_eq!(a.context("hierarchy")?, b.context("hierarchy")?);
    Ok(())
}

#[test]
fn wrong_light_is_an_error() -> Result<()> {
    let sheet = sheet(false)?;
    let build = |cfg, planes: &[&[u32]]| sheet.geometry.virtualized_lit(cfg, planes).is_err();
    let short = &sheet.planes[0][1..];
    assert!(build(DagBuildConfig::fast(128), &[&sheet.planes[0], short]));
    for light_metres_per_unit in [-1., f32::NAN, f32::INFINITY] {
        let cfg = DagBuildConfig {
            light_metres_per_unit,
            ..DagBuildConfig::fast(128)
        };
        assert!(build(cfg, &[&sheet.planes[0]]));
    }
    Ok(())
}
