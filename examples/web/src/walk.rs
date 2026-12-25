//! A person in the court: keys and mouse, or two thumbs.
use vela::{
    input::Actions,
    physics::{Aabb, Capsule, Character, Collider, Shape, SpatialWorld},
    prelude::*,
};
use vela_web::{
    Event, Key,
    input::{STICK_X, STICK_Y},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Right,
    Forward,
    TurnRight,
    TurnDown,
    Jump,
}

/// Metres per second.
pub const SPEED: f32 = 3.;
/// Radians per CSS pixel.
pub const TURN: f32 = 0.004;
pub const EYE: f32 = 1.6;
pub const STICK_DEAD_ZONE: f32 = 0.12;
/// As far as a neck bends.
pub const MAX_PITCH: f32 = 1.45;
pub const START: Vec3 = Vec3::new(0., 0.01, 5.);

pub struct Walker {
    pub actions: Actions<Act>,
    pub body: Character,
    pub walls: SpatialWorld,
    /// To the left from `-Z`, and up.
    pub yaw: f32,
    pub pitch: f32,
    /// Somebody has touched the controls.
    pub walking: bool,
}

/// Every mesh of these files is one unit box, so a node says all there is about its wall.
pub fn walls(asset: &vela::asset::cache::CachedAsset, first: u32) -> Vec<Collider> {
    asset
        .nodes
        .iter()
        .zip(first..)
        .map(|((node, _), id)| {
            let half = Vec3::from(node.scale) * 0.5;
            let center = node.translation.into();
            Collider::new(id, Shape::Box(Aabb { center, half }))
        })
        .collect()
}

impl Walker {
    pub fn new(walls: Vec<Collider>) -> Self {
        let mut actions = Actions::default();
        actions
            .bind(Act::Right, Key::KeyD)
            .bind(Act::Right, Key::ArrowRight)
            .axis(Act::Right, Key::KeyA, -1., 0.)
            .axis(Act::Right, Key::ArrowLeft, -1., 0.)
            .axis(Act::Right, STICK_X, 1., STICK_DEAD_ZONE)
            .bind(Act::Forward, Key::KeyW)
            .bind(Act::Forward, Key::ArrowUp)
            .axis(Act::Forward, Key::KeyS, -1., 0.)
            .axis(Act::Forward, Key::ArrowDown, -1., 0.)
            .axis(Act::Forward, STICK_Y, 1., STICK_DEAD_ZONE)
            .bind(Act::TurnRight, vela::input::Control::MotionX)
            .bind(Act::TurnDown, vela::input::Control::MotionY)
            .bind(Act::Jump, Key::Space);
        let (radius, half_segment) = (0.3, 0.55);
        let mut body = Character::new(Capsule {
            center: START + Vec3::Y * (radius + half_segment),
            radius,
            half_segment,
        });
        body.step_height = 0.3;
        Self {
            actions,
            body,
            walls: SpatialWorld::new(walls),
            yaw: 0.,
            pitch: 0.,
            walking: false,
        }
    }

    pub fn input(&mut self, event: Event) {
        self.walking |= matches!(
            event,
            Event::Key { .. } | Event::Motion(_) | Event::Stick(_) | Event::Locked(true)
        );
        event.feed(&mut self.actions);
    }

    pub fn update(&mut self, dt: f32) {
        self.yaw -= self.actions.state(Act::TurnRight).value * TURN;
        self.pitch = (self.pitch - self.actions.state(Act::TurnDown).value * TURN)
            .clamp(-MAX_PITCH, MAX_PITCH);
        let push = self.actions.direction(Act::Right, Act::Forward);
        let motion = Quat::from_rotation_y(self.yaw) * Vec3::new(push.x, 0., -push.y);
        let jump = self.actions.state(Act::Jump).pressed;
        self.body.step(&self.walls, motion * SPEED * dt, jump, dt);
        self.actions.end_frame();
    }

    pub fn eye(&self) -> Vec3 {
        self.body.feet() + Vec3::Y * EYE
    }

    pub fn looks(&self) -> Quat {
        Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch)
    }
}
