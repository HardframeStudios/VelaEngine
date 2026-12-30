//! What goes wrong with one skeleton is about that skeleton: say it and draw the frame.
use anyhow::Result;
use vela::animation::AnimationError;

/// The first error of a skeleton, printed once and not in every frame. Its skins keep their
/// last pose meanwhile.
#[derive(Default)]
pub struct SkinErrors {
    pub first: Option<AnimationError>,
}
impl SkinErrors {
    pub fn note(&mut self, name: &str, result: Result<(), AnimationError>) {
        if let Err(error) = result
            && self.first.is_none()
        {
            eprintln!("{name} keeps its pose: {error}");
            self.first = Some(error);
        }
    }

    /// Ends a run without a window with the error, so that a script sees it.
    pub fn finish(&self) -> Result<()> {
        self.first.map_or(Ok(()), |error| Err(error.into()))
    }
}
