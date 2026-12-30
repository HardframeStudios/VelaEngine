//! The court itself: what an application on the host has to write.
use crate::walk::{Walker, walls};
use std::{f32::consts::TAU, rc::Rc};
use vela::{
    asset::{Profile, cache::CachedAsset, cache::ResourceCache},
    prelude::*,
};
use vela_web::{Context, Event, Frame, FrameNeeds, Loading, Result, WebApp, WebError, fetch};

/// One round of the camera, in seconds.
pub const ROUND: f32 = 40.;
pub const SKY: Vec3 = Vec3::new(0.32, 0.5, 0.8);
/// The picture goes on for so many frames and milliseconds after the last change: what the
/// engine smooths over time and fades has arrived by then.
pub const SETTLE_FRAMES: u32 = 20;
pub const SETTLE_MS: f64 = 500.;
/// Room for the kinds of trouble that wait for the page.
pub const TROUBLES: usize = 4;

/// How long the picture has been the same, for [`WebApp::rests`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Still {
    /// All that a picture of the court depends on: where the camera is, how it looks, and how
    /// large the picture is.
    pub seen: Option<(Vec3, Quat, [u32; 2])>,
    pub frames: u32,
    pub since_ms: f64,
    pub now_ms: f64,
}

impl Still {
    pub fn drawn(&mut self, seen: (Vec3, Quat, [u32; 2]), now_ms: f64) {
        self.now_ms = now_ms;
        if self.seen.replace(seen) == Some(seen) {
            self.frames += 1;
        } else {
            (self.frames, self.since_ms) = (0, now_ms);
        }
    }

    pub fn settled(&self) -> bool {
        self.frames >= SETTLE_FRAMES && self.now_ms - self.since_ms >= SETTLE_MS
    }
}

pub struct Court {
    pub files: String,
    pub cache: Rc<ResourceCache>,
    /// Kept for its textures: the GPU needs them again if the device is lost.
    pub court: CachedAsset,
    pub statue: Option<CachedAsset>,
    pub loading: Option<Loading<CachedAsset>>,
    /// Objects the last loaded file added, or why it did not load.
    pub outcome: Option<Result<usize>>,
    /// Of the camera that circles the court until somebody walks.
    pub angle: f32,
    pub walker: Walker,
    /// What went wrong and the page has not asked for yet, one of each [`WebError::code`].
    pub troubles: Vec<WebError>,
    /// The tab went and came: `true` is here again.
    pub visits: Vec<bool>,
    /// Started anew by whatever the camera does not tell.
    pub still: Still,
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
        // Compiled while the file is on its way. The court has the sun and no lamp, the bake cuts
        // all of it into clusters, and nothing in it has holes. `lighting.frame_needs(&scene)` of
        // a scene that is there tells these words.
        context.compile_ahead(FrameNeeds {
            lamps: false,
            cluster_trees: false,
            whole: false,
            cutouts: false,
            masked_casters: false,
            ..FrameNeeds::default()
        });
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
        let walker = Walker::new(walls(&court, 0));
        Ok(Self {
            files,
            cache,
            court,
            statue: None,
            loading: None,
            outcome: None,
            angle: 0.,
            walker,
            troubles: Vec::with_capacity(TROUBLES),
            visits: Vec::with_capacity(8),
            still: Still::default(),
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
        let solid = walls(&asset, self.walker.walls.colliders.len() as u32);
        self.walker.walls.colliders.extend(solid);
        self.walker.walls.rebuild();
        self.statue = Some(asset);
        self.upload(context)?;
        Ok(objects.len())
    }
}

impl WebApp for Court {
    /// Not while the camera moves, nor right after: see [`Still`].
    fn rests(&mut self, _: &Context) -> bool {
        self.still.settled()
    }

    fn input(&mut self, _: &mut Context, event: Event) {
        // A key may take more than one frame to move anything. The mouse passing by does not.
        if !matches!(event, Event::Cursor(_)) {
            self.still = Still::default();
        }
        self.walker.input(event);
    }

    fn visible(&mut self, _: &mut Context, visible: bool) {
        self.visits.push(visible);
    }

    fn error(&mut self, _: &mut Context, error: &WebError) {
        error.log();
        if self.troubles.iter().all(|one| one.code() != error.code()) {
            self.troubles.push(error.clone());
        }
    }

    /// Also when the statue has come, and on a new device: the picture settles again.
    fn upload(&mut self, context: &mut Context) -> Result<()> {
        self.still = Still::default();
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
        self.walker.update(frame.delta.as_secs_f32());
        self.angle = (self.angle + frame.delta.as_secs_f32() * TAU / ROUND) % TAU;
        let (sin, cos) = self.angle.sin_cos();
        let camera = context.app.world.scene.transform_mut(context.camera)?;
        if self.walker.walking {
            camera.position = self.walker.eye();
            camera.rotation = self.walker.looks();
        } else {
            camera.position = Vec3::new(sin * 9., 6.5, cos * 9.);
            camera.look_at(Vec3::new(0., 0.6, -1.), Vec3::Y);
        }
        let seen = (camera.position, camera.rotation, frame.size);
        self.still.drawn(seen, frame.time_ms);
        Ok(())
    }
}
