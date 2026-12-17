//! Individual short-term memory, life cycle and steering. No global random stream:
//! a beetle's next choice depends only on its own history and the frozen neighbourhood.
use super::{Beetle, Crowd, Species::*, Transfer};
use crate::planet::{HIVES, LURE, POLLEN, Planet, SAP};
use vela::{
    glam::{Vec2, Vec3A},
    prelude::Events,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activity {
    Forage,
    TapSap,
    Haul,
    Hunt,
    Defend,
    Patrol,
    Escape,
    Rest,
    Explore,
    FollowScent,
    Feed,
    Recall,
    Siege,
    Refuel,
    Recon,
    Escort,
}
use Activity::*;
impl Activity {
    pub fn label(self) -> &'static str {
        match self {
            Forage => "FIND POLLEN",
            TapSap => "TAP SAP",
            Haul => "TO THE HIVE",
            Hunt => "STALK PREY",
            Defend => "INTERCEPT",
            Patrol => "GUARD TRAIL",
            Escape => "EVADE",
            Rest => "RECOVER",
            Explore => "SCOUT",
            FollowScent => "TRACE SCENT",
            Feed => "FEED",
            Recall => "LAST SIGHTING",
            Siege => "BESIEGE HIVE",
            Refuel => "RAID SAP",
            Recon => "RECON",
            Escort => "AIR ESCORT",
        }
    }
}

#[derive(Clone, Copy)]
pub struct Mind {
    pub activity: Activity,
    pub energy: f32,
    pub memory: Vec3A,
    pub recall: f32,
    pub impulse: f32,
    pub dna: u32,
    pub missions: u32,
    pub decisions: u32,
}
impl Mind {
    pub fn new(id: usize, phase: f32) -> Self {
        Self {
            activity: Explore,
            energy: 0.18 + phase * 0.13,
            memory: Vec3A::ZERO,
            recall: 0.,
            impulse: 0.18 + phase * 0.45,
            dna: (id as u32 + 1).wrapping_mul(0x9e37_79b9),
            missions: 0,
            decisions: 0,
        }
    }
    /// Independent repeatable exploration intervals. xorshift32 has no zero state
    /// for the nonzero seeds used by this population.
    pub fn roll(&mut self) -> f32 {
        self.dna ^= self.dna << 13;
        self.dna ^= self.dna >> 17;
        self.dna ^= self.dna << 5;
        (self.dna >> 8) as f32 / 16_777_216.
    }
}

impl Beetle {
    pub fn decide(
        &mut self,
        map: &Planet,
        crowd: &Crowd,
        p: Vec2,
        dt: f32,
        events: &mut Events<Transfer>,
    ) -> (Vec2, f32) {
        let cell = &map.cells[self.cell];
        let worker = matches!(self.kind, Dune | Glass);
        let source = match self.kind {
            Glass | Titan => SAP,
            Stag => HIVES,
            _ => POLLEN,
        };
        let mind = &mut self.mind;
        mind.recall -= dt;
        mind.impulse -= dt;
        let mut speed = match self.kind {
            Dune => 0.076,
            Glass => 0.119,
            Tiger => 0.145,
            Stag => 0.094,
            Spark => 0.162,
            Titan => 0.049,
        };
        let resting = matches!(mind.activity, Rest | Feed);
        if resting {
            mind.energy = (mind.energy + dt * 0.85).min(1.);
        } else {
            let exertion = if matches!(mind.activity, Hunt | Escape | Defend) {
                0.32
            } else {
                0.135
            };
            mind.energy = (mind.energy - dt * exertion * (1. + self.bias * 0.28)).max(0.);
        }
        if worker && map.flow[if self.cargo { HIVES } else { source }][self.cell] == self.cell {
            if self.cargo {
                mind.missions += 1;
                events.send(Transfer::Deposit);
            } else {
                events.send(Transfer::Gather);
            }
            self.cargo = !self.cargo;
        }
        // Siege beasts charge at sap pools and discharge at hives. Their
        // recovery window gives couriers a chance to get past the blockade.
        if self.kind == Titan
            && map.flow[if self.cargo { HIVES } else { SAP }][self.cell] == self.cell
        {
            if self.cargo {
                mind.missions += 1;
                mind.energy = 0.;
            } else {
                mind.energy = 1.;
            }
            self.cargo = !self.cargo;
        }
        let lured = !map.sites[LURE].is_empty();
        let field = &map.flow[if lured {
            LURE
        } else if self.cargo {
            HIVES
        } else {
            source
        }];
        let next = field[self.cell];
        let aim = map.cells[next].p.lerp(map.cells[field[next]].p, 0.4);
        let mut wish = (cell.plane(aim) - p).normalize_or_zero();
        if next == self.cell {
            wish = wish * 0.45 + wish.perp();
        }
        let mut action = if lured {
            FollowScent
        } else if self.kind == Titan {
            if self.cargo { Siege } else { Refuel }
        } else if self.cargo {
            Haul
        } else {
            match self.kind {
                Dune => Forage,
                Glass => TapSap,
                Tiger => Explore,
                Stag => Patrol,
                Spark => Recon,
                Titan => Refuel,
            }
        };
        let target = match self.kind {
            Tiger => crowd.prey.relative(p),
            Spark | Titan => None,
            _ => crowd.hunters.relative(p),
        };
        // Braver couriers tolerate closer encounters. A nearby guard lets them
        // stay on course. A predator that makes contact stops to feed.
        let threat = worker
            && crowd.guards == 0
            && target.is_some_and(|d| d.length_squared() < 0.00032 - self.bias * 0.00014);
        if !threat && (mind.energy == 0. || (resting && mind.energy < 0.96)) {
            action = if mind.activity == Feed { Feed } else { Rest };
            speed = 0.;
            mind.recall = 0.;
        } else if self.kind == Spark && !lured && crowd.occupied > 0 {
            let titan = crowd.titans[0];
            let radial = cell.plane(titan.truncate().into()) - p;
            let axis = radial.normalize_or_zero();
            let side = if self.bias < 0. { -1. } else { 1. };
            wish = axis.perp() * side + axis * ((radial.length() - titan.w * 1.5) * 120.);
            action = Escort;
            if mind.activity != Escort {
                mind.missions += 1;
            }
        } else if let Some(d) = target.filter(|_| threat || (!worker && !lured)) {
            let toward = d.normalize_or_zero();
            if threat {
                // A cornered courier abandons its load and has to forage again.
                if d.length_squared() < 0.000009 && self.cargo {
                    self.cargo = false;
                    mind.energy *= 0.75;
                }
                action = Escape;
                wish -= toward * 1.75;
                speed *= 1.4;
            } else if d.length_squared() < 0.000009 && mind.impulse <= 0. {
                mind.missions += 1;
                mind.impulse = 0.45 + mind.roll();
                mind.energy = mind.energy.min(0.68);
                action = if self.kind == Tiger { Feed } else { Rest };
                speed = 0.;
            } else {
                action = if self.kind == Tiger { Hunt } else { Defend };
                wish += toward * 2.2;
            }
            mind.memory = cell.p + cell.east * (p.x + d.x) + cell.north * (p.y + d.y);
            mind.recall = 0.25 + 0.13 * self.bias;
        } else if mind.recall > 0. && !lured {
            // Preserve the sighting in world space across cell boundaries.
            let toward = cell.plane(mind.memory) - p;
            if worker {
                action = Escape;
                wish -= toward.normalize_or_zero() * 1.15;
            } else {
                action = Recall;
                wish += toward.normalize_or_zero() * 1.35;
            }
        } else if !lured && self.kind != Titan && (!worker || mind.impulse < 0.) {
            if worker {
                action = Explore;
            }
            let side = if mind.dna & 1 == 0 { 1. } else { -1. };
            wish = wish * 0.44 + wish.perp() * side;
            if mind.impulse < -0.3 {
                mind.impulse = 1.4 + 3.8 * mind.roll();
            }
        }
        if action != mind.activity {
            mind.decisions += 1;
            mind.activity = action;
        }
        (wish, speed * (0.8 + 0.2 * mind.energy))
    }
}
