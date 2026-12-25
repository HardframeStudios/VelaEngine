//! The court itself: what an application on the host has to write.
use std::{f32::consts::TAU, rc::Rc};
use vela::{
    asset::{Profile, cache::CachedAsset, cache::ResourceCache},
    prelude::*,
};
use vela_web::{Context, Frame, Loading, Result, WebApp, WebError, fetch};

/// One round of the camera, in seconds.
pub const ROUND: f32 = 40.;
pub const SKY: Vec3 = Vec3::new(0.32, 0.5, 0.8);

pub struct Court {
    pub files: String,
    pub cache: Rc<ResourceCache>,
    /// Kept for its textures: the GPU needs them again if the device is lost.
    pub court: CachedAsset,
    pub statue: Option<CachedAsset>,
    pub loading: Option<Loading<CachedAsset>>,
    /// Objects the last loaded file added, or why it did not load.
    pub outcome: Option<Result<usize>>,
    pub angle: f32,
}

/// Every file is baked once for each family of compressed textures.
pub fn file_url(context: &Context, files: &str, name: &str) -> String {
    let profile = match context.gpu.texture_profile() {
        Some(Profile::Astc) => "astc",
        _ => "bc",
    };
    format!("{files}{name}.{profile}.vela")
}

impl Court {
    pub async fn open(context: &mut Context, files: String) -> Result<Self> {
        let cache = Rc::<ResourceCache>::default();
        let url = file_url(context, &files, "court");
        let court = fetch::asset_with(&url, Rc::clone(&cache)).await?;
        let scene = &mut context.app.world.scene;
        scene.background = SKY;
        court.instantiate(scene)?;
        let sun = DirectionalLight::new(Vec3::new(1., 0.93, 0.82), 1.5).with_target(Vec3::ZERO);
        scene.add("sun").at(6., 11., 8.).with(sun);
        let sky = HemisphereLight::new(SKY, Vec3::new(0.3, 0.27, 0.24), 0.45);
        scene.add("sky").with(sky);
        Ok(Self {
            files,
            cache,
            court,
            statue: None,
            loading: None,
            outcome: None,
            angle: 0.,
        })
    }

    pub fn fetch(&mut self, context: &Context, name: &str) {
        let url = file_url(context, &self.files, name);
        self.outcome = None;
        // An earlier transfer that still runs is cancelled here.
        self.loading = Some(fetch::asset_with(&url, Rc::clone(&self.cache)));
    }

    /// Put a loaded file into the scene, once.
    pub fn show(&mut self, context: &mut Context, asset: CachedAsset) -> Result<usize> {
        if self.statue.is_some() {
            return Ok(0);
        }
        let objects = asset.instantiate(&mut context.app.world.scene)?;
        // Its materials follow those of the court in the one table there is.
        let first = self.court.materials.len() as u32;
        for id in &objects {
            if let Some(mesh) = context.app.world.scene.get_mut::<Mesh>(*id) {
                mesh.material_id = mesh.material_id.map(|id| id + first);
            }
        }
        self.statue = Some(asset);
        self.upload(context)?;
        Ok(objects.len())
    }
}

impl WebApp for Court {
    fn upload(&mut self, context: &mut Context) -> Result<()> {
        let (device, queue) = (&context.gpu.device, &context.gpu.queue);
        let mut table = self
            .court
            .upload_materials(device, queue)
            .map_err(WebError::app)?;
        if let Some(statue) = &self.statue {
            // The statue has no textures, so its entries need none of the arrays.
            let own = statue
                .upload_materials(device, queue)
                .map_err(WebError::app)?;
            table.entries.extend(own.entries);
        }
        context
            .lighting
            .set_materials(table)
            .map_err(WebError::app)?;
        Ok(())
    }

    fn update(&mut self, context: &mut Context, frame: &Frame) -> Result<()> {
        if let Some(loaded) = self.loading.as_mut().and_then(Loading::take) {
            self.loading = None;
            // A file that does not load is no reason to stop: the page says so.
            self.outcome = Some(loaded.and_then(|asset| self.show(context, asset)));
        }
        self.angle = (self.angle + frame.delta.as_secs_f32() * TAU / ROUND) % TAU;
        let (sin, cos) = self.angle.sin_cos();
        let camera = context.app.world.scene.transform_mut(context.camera)?;
        camera.position = Vec3::new(sin * 9., 6.5, cos * 9.);
        camera.look_at(Vec3::new(0., 0.6, -1.), Vec3::Y);
        Ok(())
    }
}
