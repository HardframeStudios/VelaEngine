//! Complementary screen-door coverage for adjacent mesh LODs. Only the GPU row
//! stream carries the fade; object IDs and retained instance records stay stable.
use super::{Batch, MeshExtractCtx, RenderList, select_mesh_lod, stretch};
use crate::geometry::{Bounds, Geometry, Mesh};
use glam::Affine3A;

/// Default half-width as a fraction of a projected-error threshold.
pub const DEFAULT_FADE: f32 = 0.1;
/// 26 bits address more than 4 GiB of instance data. The other six encode
/// a 1..31 split and its polarity. Cluster jobs carry sidedness separately.
pub const ROW_BITS: u32 = 26;
pub const ROW_MASK: u32 = (1 << ROW_BITS) - 1;
pub const FADE_STEPS: u8 = 32;

/// First draw owns the high ranks, second the low ranks. At the endpoints
/// emit just one unmasked draw, even when rounding hits an endpoint early.
pub struct LodDraws<'a> {
    pub first: &'a Geometry,
    pub second: Option<(&'a Geometry, u8)>,
}
impl<'a> LodDraws<'a> {
    pub fn single(first: &'a Geometry) -> Self {
        Self {
            first,
            second: None,
        }
    }
}

/// Limit each side of the band to the midpoint between successive errors.
/// Equal errors are one boundary, using the same final level as `Mesh::select`.
pub fn blend_lod(mesh: &Mesh, budget: f32, width: f32) -> LodDraws<'_> {
    let Some(levels) = &mesh.levels else {
        return LodDraws::single(mesh.geometry());
    };
    let i = levels.partition_point(|l| l.error <= budget);
    let below = levels[..i].last();
    let above = levels.get(i);
    let level = match (below, above) {
        (None, None) => return LodDraws::single(mesh.geometry()),
        (Some(a), Some(b)) if budget - a.error <= b.error - budget => a,
        (_, Some(b)) => b,
        (Some(a), None) => a,
    };
    let delta = budget - level.error;
    if delta.abs() >= width * level.error {
        return LodDraws::single(below.map_or(mesh.geometry(), |l| &l.geometry));
    }
    let start = levels.partition_point(|l| l.error < level.error);
    let end = levels.partition_point(|l| l.error <= level.error);
    let level = &levels[end - 1];
    let (prev, fine) = levels[..start]
        .last()
        .map_or((0., mesh.geometry()), |l| (l.error, &l.geometry));
    let next = levels.get(end).map_or(f32::INFINITY, |l| l.error);
    let half = (width * level.error).min(0.5 * (level.error - prev).min(next - level.error));
    if delta >= half {
        return LodDraws::single(&level.geometry);
    }
    if delta <= -half {
        return LodDraws::single(fine);
    }
    let t = 0.5 + 0.5 * delta / half;
    let split = (t * t * (3. - 2. * t) * f32::from(FADE_STEPS)).round() as u8;
    match split {
        0 => LodDraws::single(fine),
        FADE_STEPS => LodDraws::single(&level.geometry),
        _ => LodDraws {
            first: fine,
            second: Some((&level.geometry, split)),
        },
    }
}

/// Local-space equivalent of the hard screen-error test, including near clamp.
pub fn local_budget(ctx: &MeshExtractCtx<'_>, model: Affine3A, bounds: Bounds, radius: f32) -> f32 {
    let scale = stretch(ctx.view3 * model.matrix3).max(1e-12);
    let distance = if ctx.perspective {
        let center = ctx.view_affine.transform_point3(bounds.center);
        (center.length() - scale * radius).max(ctx.cam_near)
    } else {
        1.
    };
    ctx.budget * distance / scale
}

impl RenderList {
    pub fn fade_width(&self) -> f32 {
        if self.lod_fade.is_finite() {
            self.lod_fade.clamp(0., 0.5)
        } else {
            0.
        }
    }

    /// Classify both mesh column rows and expanded `InstancedMesh` rows.
    #[inline]
    pub fn classify_mesh(
        &mut self,
        ctx: &MeshExtractCtx<'_>,
        mesh: &Mesh,
        world: Option<Affine3A>,
        row: usize,
        last: &mut (usize, usize, bool),
    ) {
        let draws = if let Some(model) = world
            && mesh.has_lod()
            && ctx.budget > 0.
        {
            let bounds = self.table.bounds(row);
            let width = self.fade_width();
            if width > 0. && !ctx.casters_only {
                blend_lod(mesh, local_budget(ctx, model, bounds, mesh.radius()), width)
            } else {
                LodDraws::single(select_mesh_lod(ctx, mesh, model, bounds))
            }
        } else {
            LodDraws::single(mesh.geometry())
        };
        if draws.first.key() != mesh.geometry().key()
            || draws
                .second
                .is_some_and(|(_, split)| split >= FADE_STEPS / 2)
        {
            self.stats.simplified += 1;
        }
        if let Some((_, split)) = draws.second {
            self.stats.fading += 1;
            self.lod_tags.resize(self.visible.len(), 0);
            self.lod_tags.extend([split, split | FADE_STEPS]);
        }
        for g in std::iter::once(draws.first).chain(draws.second.map(|(g, _)| g)) {
            let key = g.key();
            if last.0 != key {
                let batch = *self.groups.entry(key).or_insert_with(|| {
                    self.batches.push(Batch {
                        geometry: g.clone(),
                        instances: 0..0,
                        clustered: 0,
                    });
                    self.batches.len() - 1
                });
                *last = (key, batch, g.clusters().is_some());
            }
            let (_, batch, clustered) = *last;
            if clustered
                && mesh.use_clusters
                && let Some(clusters) = g.clusters()
            {
                if self.gpu_clusters {
                    self.stats.clusters += clusters.len();
                    self.partial.push(self.visible.len() as u32);
                    self.batches[batch].clustered += 1;
                } else if let Some(model) = world {
                    self.classify_clusters(ctx, (clusters, &model), row, batch);
                }
            }
            self.batches[batch].instances.end += 1;
            self.visible.push((batch, row));
        }
    }
}
