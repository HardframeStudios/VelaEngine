//! What pairs of times say about two builds.
use std::fmt;

/// Fewer pairs say nothing about their own scatter.
pub const MIN_PAIRS: usize = 8;
/// A difference below this share is never called one, and runs go on until the noise is below it.
pub const RESOLUTION: f64 = 0.01;
/// Noise above this share hides differences that matter.
pub const USEFUL: f64 = 0.05;
/// Standard errors a difference has to exceed.
pub const CONFIDENCE: f64 = 3.0;

pub struct Verdict {
    /// Median of the old build, in milliseconds.
    pub old: f64,
    /// Median of `new - old` over the pairs, in milliseconds.
    pub difference: f64,
    /// Differences smaller than this are not told from chance, in milliseconds.
    pub noise: f64,
}

impl Verdict {
    /// `None` for fewer than [`MIN_PAIRS`] pairs of `(old, new)`.
    #[must_use]
    pub fn of(pairs: &[(f64, f64)]) -> Option<Self> {
        if pairs.len() < MIN_PAIRS {
            return None;
        }
        let old = median(pairs.iter().map(|(old, _)| *old));
        let difference = median(pairs.iter().map(|(old, new)| new - old));
        let scatter = median(
            pairs
                .iter()
                .map(|(old, new)| (new - old - difference).abs()),
        );
        // Standard error of a median, from the median absolute deviation: 1.4826 * 1.2533.
        let error = 1.858 * scatter / (pairs.len() as f64).sqrt();
        Some(Self {
            old,
            difference,
            noise: CONFIDENCE * error,
        })
    }

    /// The runs can stop. This looks at the noise only: stopping on a difference would find one.
    #[must_use]
    pub fn settled(&self) -> bool {
        self.noise <= RESOLUTION * self.old
    }

    #[must_use]
    pub fn slower(&self) -> bool {
        self.difference > self.noise.max(RESOLUTION * self.old)
    }

    #[must_use]
    pub fn faster(&self) -> bool {
        -self.difference > self.noise.max(RESOLUTION * self.old)
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let share = 100.0 / self.old;
        let noise = self.noise * share;
        let word = match (self.slower(), self.faster()) {
            (true, _) => "SLOWER".into(),
            (_, true) => "faster".into(),
            _ if self.settled() => "no difference".into(),
            _ if self.noise > USEFUL * self.old => "too noisy to tell".into(),
            _ => format!("no difference above {noise:.1} %"),
        };
        write!(
            out,
            "{word}, {:+.1} % ({:.3} -> {:.3} ms), noise {noise:.1} %",
            self.difference * share,
            self.old,
            self.old + self.difference,
        )
    }
}

fn median(values: impl Iterator<Item = f64>) -> f64 {
    let mut values: Vec<f64> = values.collect();
    values.sort_unstable_by(f64::total_cmp);
    let half = values.len() / 2;
    match values.len() % 2 {
        0 => f64::midpoint(values[half - 1], values[half]),
        _ => values[half],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frame times around `mean` with a slow drift, a scatter and a rare slow run.
    fn pairs(mean: f64, change: f64, seed: u64) -> Vec<(f64, f64)> {
        let mut state = seed;
        let mut random = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963);
            (state >> 33) as f64 / (1_u64 << 31) as f64
        };
        let mut time = |at: f64| {
            let spike = if random() > 0.95 { 0.4 } else { 0.0 };
            mean * (1.0 + 0.002 * at + 0.02 * (random() + random() - 1.0) + spike)
        };
        (0..16)
            .map(|at| (time(f64::from(at)), time(f64::from(at)) * change))
            .collect()
    }

    #[test]
    fn same_builds_do_not_differ_and_slow_ones_do() {
        let count = |change: f64, said: fn(&Verdict) -> bool| {
            (1..=1000)
                .filter(|seed| Verdict::of(&pairs(14.7, change, *seed)).is_some_and(|v| said(&v)))
                .count()
        };
        assert!(count(1.0, Verdict::slower) + count(1.0, Verdict::faster) < 20);
        assert!(count(1.05, Verdict::slower) > 980);
        assert!(count(0.95, Verdict::faster) > 980);
        assert!(Verdict::of(&pairs(14.7, 1.0, 1)[..MIN_PAIRS - 1]).is_none());
    }
}
