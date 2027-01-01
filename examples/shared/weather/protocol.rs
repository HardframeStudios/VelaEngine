//! On-disk and pipe layout shared by the two demos and the native lab.
//! Files are WTH1 + pixels. A stream starts with the selected ORT target
//! and layout. Transport streams start with a view and a full response.
//! V4 prefixes subsequent requests with an Update byte. Only Full sends
//! weather controls before the view. Replies contain ORT time in ms (LE f64)
//! and just the requested contiguous range of packed layers.
use anyhow::{Result, ensure};

pub const MAGIC: [u8; 4] = *b"WTH1";
pub const TRANSPORT: [u8; 4] = *b"WTR2";
/// Garden transport plus three levels of ambient visibility and ground height.
pub const AMBIENT: [u8; 4] = *b"WTA3";
pub const SPLIT: [u8; 4] = *b"WTS4";
pub const SPLIT_AMBIENT: [u8; 4] = *b"WSA4";
/// Eye, direction to sun, sun radiance, sky and ground (world space, linear RGB).
pub type View = [[u8; 4]; 15];
pub const NPU: [u8; 4] = *b"NPU1";
pub const GPU: [u8; 4] = *b"GPU1";
pub const CPU: [u8; 4] = *b"CPU1";
pub const HEADER: usize = 12;
pub const TERRAIN: u32 = 3;
pub const INPUTS: usize = 12;
pub const MOVING: usize = 6;
pub const OFFSETS: usize = 4;
pub const COMMAND: usize = (OFFSETS * 2 + 2) * 4;
pub type Controls = [[u8; 4]; COMMAND / 4];
/// Match the unadvected input generated for the worker's first prediction.
pub const INITIAL_CLIMATE: [f32; 2] = [0.86, 0.32];

pub fn initial_controls() -> Controls {
    let mut controls = Controls::default();
    controls[OFFSETS * 2..].copy_from_slice(&INITIAL_CLIMATE.map(f32::to_le_bytes));
    controls
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Update {
    Full = 0,
    Relight = 1,
    Fog = 2,
}

impl Update {
    pub fn read(source: &mut impl std::io::Read) -> Result<Self> {
        let mut byte = [0];
        source.read_exact(&mut byte)?;
        match byte[0] {
            0 => Ok(Self::Full),
            1 => Ok(Self::Relight),
            2 => Ok(Self::Fog),
            _ => anyhow::bail!("unknown weather update"),
        }
    }

    pub fn layers(self, layout: Layout) -> std::ops::Range<u32> {
        match self {
            Self::Full => 0..layout.layers,
            Self::Relight => 2..layout.layers,
            Self::Fog => 4..5,
        }
    }

    pub fn bytes(self, layout: Layout) -> std::ops::Range<usize> {
        let range = self.layers(layout);
        let stride = (layout.side * layout.side * 4) as usize;
        range.start as usize * stride..range.end as usize * stride
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub preset: u32,
    pub side: u32,
    pub layers: u32,
    pub transport: bool,
    pub ambient: bool,
    pub split: bool,
}

impl Layout {
    pub fn new(preset: u32, side: u32) -> Result<Self> {
        ensure!(preset <= TERRAIN, "unknown weather scene");
        let layers = match side {
            256 => 3,
            512 => 5,
            _ => anyhow::bail!("unknown weather resolution"),
        };
        Ok(Self {
            preset,
            side,
            layers,
            transport: false,
            ambient: false,
            split: false,
        })
    }

    pub fn with_transport(self, ambient: bool, split: bool) -> Result<Self> {
        ensure!(
            !ambient || self.preset != TERRAIN,
            "ambient transport needs a grove"
        );
        // Original light and materials, two lit hemispheres, 16 fog tiles,
        // then the optional ambient layer. No extra traffic for WTR2.
        Ok(Self {
            layers: 5 + u32::from(ambient),
            transport: true,
            ambient,
            split,
            ..self
        })
    }

    pub fn bytes(self) -> usize {
        (self.side * self.side * self.layers * 4) as usize
    }

    pub fn header(self) -> [[u8; 4]; HEADER / 4] {
        let tag = match (self.split, self.ambient, self.transport) {
            (true, true, _) => SPLIT_AMBIENT,
            (true, false, _) => SPLIT,
            (_, true, _) => AMBIENT,
            (_, _, true) => TRANSPORT,
            _ => MAGIC,
        };
        [tag, self.preset.to_le_bytes(), self.side.to_le_bytes()]
    }

    pub fn read(source: &mut impl std::io::Read, expected: u32) -> Result<Self> {
        let mut words = [[0; 4]; HEADER / 4];
        source.read_exact(words.as_flattened_mut())?;
        let [magic, scene, side] = words;
        ensure!(
            matches!(magic, MAGIC | TRANSPORT | AMBIENT | SPLIT | SPLIT_AMBIENT)
                && u32::from_le_bytes(scene) == expected,
            "wrong weather field version, scene or planting preset"
        );
        let layout = Self::new(expected, u32::from_le_bytes(side))?;
        if magic == MAGIC {
            Ok(layout)
        } else {
            layout.with_transport(
                matches!(magic, AMBIENT | SPLIT_AMBIENT),
                matches!(magic, SPLIT | SPLIT_AMBIENT),
            )
        }
    }
}
