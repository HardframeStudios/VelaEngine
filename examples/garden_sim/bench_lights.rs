//! Local light extraction, including sphere culling and GPU record packing.

use super::{Stats, round3};
use anyhow::Result;
use std::{hint::black_box, time::Instant};
use vela::{
    devtools::{Value, json},
    lighting::{LightingSettings, SceneLightingExtractor, cluster::LocalLight},
    prelude::*,
};

pub const LIGHT_COUNT: usize = 4096;

#[derive(Clone, Copy, Debug)]
pub enum Fixture {
    Local,
    Point,
    Spot,
    Area,
    AreaTransformed,
    Mixed,
    AllCulled,
    AllVisible,
}

#[derive(Clone, Debug)]
pub struct LightTiming {
    pub fixture: Fixture,
    pub visible: usize,
    pub p50_us: f64,
}

impl LightTiming {
    pub fn json(&self) -> Value {
        json!({
            "fixture": format!("{:?}", self.fixture),
            "count": LIGHT_COUNT,
            "visible": self.visible,
            "p50_us": round3(self.p50_us),
        })
    }
}

pub fn measure(fixture: Fixture) -> Result<LightTiming> {
    use Fixture::*;
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .with(Camera::perspective(55., 0.1, 200.))
        .id();
    // Coprime strides give every light type the same distribution across the frustum.
    for i in 0..LIGHT_COUNT {
        let x = (i * 47 % 307) as f32 * 0.5 - 77.;
        let y = (i * 23 % 127) as f32 * 0.3 - 19.;
        let z = match fixture {
            AllCulled => 110.,
            AllVisible => -110.,
            _ => 10. - (i * 103 % 307) as f32 * 0.3,
        };
        let radius = (i % 13) as f32 + 1.;
        let light = scene.add("light").at(x, y, z);
        let kind = match fixture {
            Mixed => [Local, Point, Spot, Area][i % 4],
            other => other,
        };
        match kind {
            Local => light.with(LocalLight::point(Vec3::splat(4.), radius)),
            Spot => light.with(SpotLight::new(Vec3::ONE, 4., radius, 0.45, 0.3)),
            Area | AreaTransformed => {
                let light = if matches!(kind, AreaTransformed) {
                    let angle = i as f32 * 0.13;
                    light
                        .rotate(Quat::from_rotation_y(angle) * Quat::from_rotation_x(angle * 0.3))
                        .scale(Vec3::new(0.5 + (i % 7) as f32 * 0.25, 1.5, 0.75))
                } else {
                    light
                };
                light.with(RectAreaLight::new(Vec3::ONE, 4., 2., 1.).with_distance(radius))
            }
            _ => light.with(PointLight::new(Vec3::ONE, 4., radius)),
        };
    }
    scene.update_world();
    let mut view = RenderList::new();
    view.extract(&scene, camera, 320, 180)?;
    let mut lights = SceneLightingExtractor::new();
    let settings = LightingSettings::default();
    let mut extract = || {
        lights.extract_local_lights(black_box(&scene), &view, &settings, 320, 180);
        black_box(&lights.local_lights);
    };
    extract();
    let mut samples = [0.; 60];
    for us in &mut samples {
        let start = Instant::now();
        extract();
        *us = start.elapsed().as_secs_f64() * 1e6;
    }
    Ok(LightTiming {
        fixture,
        visible: lights.local_lights.len(),
        p50_us: Stats::compute(&mut samples).p50,
    })
}

pub fn sweep() -> Result<Vec<LightTiming>> {
    use Fixture::*;
    let mut fixtures = Vec::with_capacity(8);
    fixtures.extend([Local, Point, Spot]);
    if cfg!(feature = "area-lights") {
        fixtures.extend([Area, AreaTransformed]);
    }
    fixtures.extend([Mixed, AllCulled, AllVisible]);
    fixtures.into_iter().map(measure).collect()
}
