//! Which draws of the main view may discard pixels, see [`super::gpu_coverage`].
use super::{
    LightingPipeline,
    gpu_coverage::{CLUSTER_JOB_CUTOUT, Coverage, DAG_JOB_CUTOUT},
};
use crate::view::{InstanceTable, RenderList, lod::ROW_MASK};

/// How an instance takes part in the prepass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowCoverage {
    Solid,
    /// A masked material, or an instance between two levels of detail.
    Cutout,
    /// A transparent material: the prepass draws nothing of it.
    Nothing,
}

/// Tells how rows of a view cover their pixels.
#[derive(Clone, Copy)]
pub struct RowCoverages<'a> {
    pub table: &'a InstanceTable,
    /// [`super::HdrConfig::split_prepass`]: without it everything is a cutout.
    pub split: bool,
    /// The materials, if one of them is not opaque.
    #[cfg(feature = "advanced-lighting")]
    pub materials: Option<&'a crate::texture::MaterialTable>,
}

impl RowCoverages<'_> {
    /// Whether a material can discard. Without one, only the level of detail counts.
    pub fn by_material(&self) -> bool {
        #[cfg(feature = "advanced-lighting")]
        return self.materials.is_some();
        #[cfg(not(feature = "advanced-lighting"))]
        false
    }

    /// Coverage of a row as the view packs it, with the level of detail in its upper bits.
    #[inline]
    pub fn of(&self, packed: u32) -> RowCoverage {
        if !self.split {
            return RowCoverage::Cutout;
        }
        let alone = if packed & !ROW_MASK == 0 {
            RowCoverage::Solid
        } else {
            RowCoverage::Cutout
        };
        #[cfg(feature = "advanced-lighting")]
        if let Some(materials) = self.materials
            && let Some(id) = (self.table.kind_of((packed & ROW_MASK) as usize).key).material_id
            && let Some(entry) = materials.entries.get(id as usize)
        {
            return match entry.alpha {
                crate::texture::AlphaMode::Opaque => alone,
                crate::texture::AlphaMode::Mask(_) => RowCoverage::Cutout,
                _ => RowCoverage::Nothing,
            };
        }
        alone
    }

    /// Whether every one of `rows` is solid without a look at its material.
    pub fn all_solid(&self, rows: &[u32]) -> bool {
        self.split
            && !self.by_material()
            && rows.iter().fold(0, |all, row| all | row) & !ROW_MASK == 0
    }
}

impl LightingPipeline {
    pub fn row_coverages<'a>(&'a self, view: &'a RenderList, split: bool) -> RowCoverages<'a> {
        RowCoverages {
            table: &view.table,
            split,
            #[cfg(feature = "advanced-lighting")]
            materials: (self.materials.table.as_ref()).filter(|_| self.materials.has_cutouts),
        }
    }

    /// Mark the cluster jobs of the main view that may discard, and leave out the flat ones
    /// that the prepass draws nothing of. `lod_fade` is the one the jobs are culled with.
    /// Without HDR there is no prepass, and what blends is drawn as a cutout.
    pub fn split_coverage(
        &mut self,
        view: &RenderList,
        settings: &super::LightingSettings,
        lod_fade: f32,
    ) -> Coverage {
        #[cfg(feature = "hdr")]
        let prepass = settings.hdr.enabled && settings.stage_enabled(super::STAGE_HDR);
        #[cfg(not(feature = "hdr"))]
        let prepass = false;
        let split = settings.hdr.split_prepass;
        self.whole_batches.all_solid =
            prepass && self.row_coverages(view, split).all_solid(view.rows());
        if !prepass {
            return Coverage::Cutout;
        }
        let mut stream = std::mem::take(&mut self.color);
        let rows = self.row_coverages(view, split);
        let (mut solid, mut cutout) = (false, lod_fade > 0. && !stream.dag_jobs.is_empty());
        let mut left_out = 0;
        stream.cluster_jobs.retain_mut(|job| {
            job[3] -= left_out;
            match rows.of(job[0]) {
                RowCoverage::Solid => solid = true,
                RowCoverage::Cutout => {
                    cutout = true;
                    job[1] |= CLUSTER_JOB_CUTOUT;
                }
                RowCoverage::Nothing => {
                    left_out += job[2];
                    return false;
                }
            }
            true
        });
        stream.total_gpu_clusters -= left_out;
        for [first, last] in stream.dag_jobs.as_chunks_mut::<2>().0 {
            if rows.of(first[0]) == RowCoverage::Solid {
                solid = true;
            } else {
                cutout = true;
                last[3] |= DAG_JOB_CUTOUT;
            }
        }
        self.color = stream;
        match (solid, cutout) {
            (_, false) => Coverage::Solid,
            (true, true) => Coverage::Split,
            (false, true) => Coverage::Cutout,
        }
    }
}
