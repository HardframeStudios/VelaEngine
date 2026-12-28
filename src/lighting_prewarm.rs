//! Compile pipelines before the frame that draws with them.
use super::{LightingPipeline, gpu::FrameNeeds};
use crate::{
    gpu::lock_scene,
    lights::{DirectionalLight, PointLight, RectAreaLight, SpotLight},
    scene::Scene,
    shader::gpu_bridge::PipelineSet,
};
#[cfg(any(feature = "transmission", feature = "clouds"))]
use std::sync::OnceLock;
#[cfg(any(feature = "transmission", feature = "clouds"))]
use wgpu as w;

/// Pipelines of what a scene may come to contain. They are described when somebody first
/// asks, which costs next to nothing, and outlive the renderers that draw with them.
#[derive(Default)]
pub struct Deferred {
    #[cfg(feature = "transmission")]
    pub glass: OnceLock<crate::optics::gpu::Pipelines>,
    /// For the display and for the linear target of a post chain.
    #[cfg(feature = "clouds")]
    pub clouds: [OnceLock<crate::gpu::cloud_layouts::CloudPipelines>; 2],
}

impl Deferred {
    #[cfg(feature = "transmission")]
    pub fn glass(&self, device: &w::Device) -> &crate::optics::gpu::Pipelines {
        self.glass
            .get_or_init(|| crate::optics::gpu::Pipelines::new(device))
    }

    /// `format` belongs to `linear`: a renderer has one for each.
    #[cfg(feature = "clouds")]
    pub fn clouds(
        &self,
        device: &w::Device,
        format: w::TextureFormat,
        linear: bool,
    ) -> &crate::gpu::cloud_layouts::CloudPipelines {
        self.clouds[usize::from(linear)]
            .get_or_init(|| crate::gpu::CloudRenderer::pipelines(device, format, linear))
    }
}

impl LightingPipeline {
    /// Whether the post chain has a pass that needs the motion of every pixel.
    pub fn tracks_motion(&self) -> bool {
        #[cfg(feature = "post")]
        let tracks = self
            .post
            .as_ref()
            .is_some_and(|post| post.settings.temporal.tracks_motion());
        #[cfg(not(feature = "post"))]
        let tracks = false;
        tracks
    }

    /// What `scene` and the current settings ask of the renderer.
    pub fn frame_needs(&self, scene: &Scene) -> FrameNeeds {
        #[cfg(feature = "post")]
        let post = self.post.is_some();
        #[cfg(not(feature = "post"))]
        let post = false;
        #[cfg(feature = "transmission")]
        let glass = self.optics.enabled
            && (self.optics.panorama.is_some()
                || self.optics.sky.is_some()
                || scene.iter::<crate::optics::Dielectric>().next().is_some());
        #[cfg(not(feature = "transmission"))]
        let glass = {
            let _ = scene;
            false
        };
        #[cfg(feature = "hdr-transparency")]
        let blend = self.materials.has_blend;
        #[cfg(not(feature = "hdr-transparency"))]
        let blend = false;
        #[cfg(all(
            feature = "transmission",
            feature = "rough-transmission",
            feature = "mip-blur"
        ))]
        let settings = {
            // As `prepare_optics` does: rough glass looks through a blurred picture.
            let mut settings = self.settings;
            settings.hdr.hdr_blur_mips |= glass
                && scene
                    .iter::<crate::optics::Dielectric>()
                    .any(|(_, material)| material.roughness > 0.);
            settings
        };
        #[cfg(not(all(
            feature = "transmission",
            feature = "rough-transmission",
            feature = "mip-blur"
        )))]
        let settings = self.settings;
        #[cfg(feature = "post")]
        let settings = {
            let mut settings = settings;
            // The chain tone maps, not the lighting.
            settings.hdr.linear_output |= post && settings.debug_view == super::DebugView::Lit;
            settings
        };
        #[cfg(feature = "clustered-lights")]
        let local = scene.iter::<super::cluster::LocalLight>().next().is_some();
        #[cfg(not(feature = "clustered-lights"))]
        let local = false;
        #[cfg(not(feature = "virtual-geometry"))]
        let (clusters, cluster_trees, whole) = (false, false, true);
        #[cfg(feature = "virtual-geometry")]
        let (mut clusters, mut cluster_trees, mut whole) = (false, false, false);
        let fades = self.list.fade_width() > 0.;
        #[cfg(feature = "mesh-fade")]
        let fades = fades || self.list.mesh_fade.is_some();
        #[cfg(not(feature = "virtual-geometry"))]
        let fading = fades;
        #[cfg(feature = "virtual-geometry")]
        let mut fading = false;
        #[cfg(feature = "virtual-geometry")]
        {
            let meshes = scene.iter::<crate::geometry::Mesh>().map(|(_, mesh)| mesh);
            let instanced = scene
                .iter::<crate::three::InstancedMesh>()
                .map(|(_, many)| &many.mesh);
            for mesh in meshes.chain(instanced) {
                let levels = mesh.lods().map(|(_, geometry)| geometry);
                for geometry in std::iter::once(&mesh.geometry).chain(levels) {
                    let clustered = mesh.use_clusters && geometry.clusters().is_some();
                    let tree = clustered && geometry.dag().is_some();
                    cluster_trees |= tree;
                    clusters |= clustered && !tree;
                    whole |= !clustered;
                    fading |= fades && (tree || mesh.lods().next().is_some());
                }
            }
        }
        #[cfg(feature = "advanced-lighting")]
        let see_through = self.materials.has_cutouts || blend;
        // The prepass draws nothing of what blends, but does not take it out of a tree. Before
        // the table is there, the flags of a program that knows what will be in it count.
        #[cfg(feature = "advanced-lighting")]
        let masked = match &self.materials.table {
            Some(table) => table.entries.iter().any(|m| match m.alpha {
                crate::texture::AlphaMode::Opaque => false,
                crate::texture::AlphaMode::Mask(_) => true,
                _ => cluster_trees,
            }),
            None => see_through,
        };
        #[cfg(not(feature = "advanced-lighting"))]
        let (masked, see_through) = (false, false);
        FrameNeeds {
            settings,
            sun: scene.iter::<DirectionalLight>().next().is_some(),
            lamps: local
                || scene.iter::<PointLight>().next().is_some()
                || scene.iter::<SpotLight>().next().is_some()
                || scene.iter::<RectAreaLight>().next().is_some(),
            clusters,
            cluster_trees,
            whole,
            cutouts: fading || masked,
            masked_casters: whole && see_through,
            // Debug views bypass both.
            intermediate: (post || glass) && self.settings.debug_view == super::DebugView::Lit,
            blend,
            #[cfg(feature = "baked-light")]
            baked: scene.iter::<super::baked::BakedLight>().next().is_some(),
        }
    }

    /// The pipelines a frame of `scene` can draw with under the current settings: lighting,
    /// the post chain, glass and clouds. Lights and geometry count by what the scene has now.
    /// A HUD, debug lines and passes that the application owns have their own. In a browser,
    /// wait for them before the first frame:
    /// `lighting.frame_pipelines(&scene).compile().await`.
    pub fn frame_pipelines(&self, scene: &Scene) -> PipelineSet {
        let needs = self.frame_needs(scene);
        let set = self.renderer.frame_pipelines(&needs);
        #[cfg(any(feature = "post", feature = "transmission", feature = "clouds"))]
        let mut set = set;
        #[cfg(all(
            feature = "hdr",
            any(feature = "post", feature = "transmission", feature = "clouds")
        ))]
        let hdr = needs.settings.hdr.enabled && needs.settings.stage_enabled(super::STAGE_HDR);
        #[cfg(feature = "post")]
        if let Some(post) = &self.post
            && needs.intermediate
            && hdr
        {
            let screen = &self.renderer.screen;
            set.append(post.frame_pipelines([screen.width, screen.height]));
            #[cfg(feature = "gpu-skinning")]
            if post.settings.temporal.tracks_motion()
                && lock_scene(&self.scene_gpu)
                    .pool
                    .slots
                    .values()
                    .any(|slot| slot.deformation.get().is_some())
            {
                let device = &self.renderer.device;
                set.add(&self.motion.deformation.pipeline(device).pipeline);
            }
        }
        #[cfg(feature = "transmission")]
        if needs.intermediate && hdr && self.optics.enabled {
            self.add_glass_pipelines(&mut set, scene);
        }
        #[cfg(feature = "clouds")]
        let clouds = scene.iter::<crate::cloud::SphereCloud>().take(2).count();
        #[cfg(feature = "clouds")]
        if clouds > 0 {
            #[cfg(feature = "hdr")]
            let linear = hdr && (needs.intermediate || needs.settings.hdr.linear_output);
            #[cfg(not(feature = "hdr"))]
            let linear = false;
            let format = if linear {
                w::TextureFormat::Rgba16Float
            } else {
                self.renderer.surface_format
            };
            let device = &self.renderer.device;
            let owners = clouds > 1 && self.tracks_motion();
            set.append(self.deferred.clouds(device, format, linear).frame(owners));
        }
        set
    }

    /// The passes of [`Self::draw_optics`] for what is in `scene`.
    #[cfg(feature = "transmission")]
    pub fn add_glass_pipelines(&self, set: &mut PipelineSet, scene: &Scene) {
        let glass = self.deferred.glass(&self.renderer.device);
        if self.optics.panorama.is_some() && self.optics.sky.is_none() {
            set.add(&glass.sky);
        }
        if scene.iter::<crate::optics::Dielectric>().next().is_none() {
            return;
        }
        #[cfg(feature = "post")]
        let moving = self
            .post
            .as_ref()
            .is_some_and(|post| post.settings.temporal.tracks_motion());
        #[cfg(not(feature = "post"))]
        let moving = false;
        if moving {
            #[cfg(feature = "post")]
            set.add(&glass.motion_surface);
        } else {
            set.add(&glass.surface);
        }
        #[cfg(feature = "caustics")]
        if self.optics.receiver.is_some() {
            set.add(&glass.splat);
        }
    }

    /// The pipelines of every setting. In a browser, compile them behind the first frame, or
    /// the first switch of a setting stops the picture for up to seconds:
    /// `spawn_local(lighting.pipelines().compile_each())`. Clouds are among them once a scene
    /// had some.
    pub fn pipelines(&self) -> PipelineSet {
        let mut set = self.renderer.pipelines();
        set.add(
            &lock_scene(&self.scene_gpu)
                .instances
                .scatter_pipeline
                .pipeline,
        );
        #[cfg(feature = "post")]
        if let Some(post) = &self.post {
            set.append(post.pipelines.all());
        }
        #[cfg(feature = "transmission")]
        set.append(self.deferred.glass(&self.renderer.device).all());
        #[cfg(feature = "clouds")]
        for clouds in self.deferred.clouds.iter().filter_map(OnceLock::get) {
            set.append(clouds.all());
        }
        set
    }
}
