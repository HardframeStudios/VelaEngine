use crate::Value;
use serde::Serialize;
use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};

#[derive(Serialize, Default, Clone)]
pub struct Sample {
    pub capture: u64,
    pub frame: u64,
    pub tick: u64,
    pub elapsed_ms: f64,
    pub dt_ms: f64,
    pub wall_ms: f64,
    pub step_ms: f64,
    pub extract_ms: f64,
    pub render_ms: f64,
    pub capture_ms: f64,
    pub fixed_steps: u32,
    pub skipped_ticks: u128,
    pub clamped_ms: f64,
    pub alpha: f32,
    pub transforms: usize,
    pub objects: usize,
    pub considered: usize,
    pub visible: usize,
    pub culled: usize,
    pub simplified: usize,
    pub triangles: u64,
    pub draws: usize,
    pub stream_bytes: usize,
    pub geometry_bytes: usize,
    pub warnings: usize,
}
#[derive(Serialize)]
pub struct Span {
    pub stage: &'static str,
    pub system: u64,
    pub priority: i32,
    pub source: String,
    pub ms: f64,
}
#[derive(Serialize, PartialEq)]
pub struct Node {
    pub id: String,
    pub name: String,
    pub parent: Option<String>,
    pub components: Vec<&'static str>,
    pub data: BTreeMap<&'static str, Value>,
    pub visible: bool,
    pub inherited: bool,
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    /// Column-major, including translation, preserving shear.
    pub world: [f32; 16],
    pub camera: Option<Lens>,
    pub mesh: Option<Surface>,
}
#[derive(Serialize, PartialEq)]
pub struct Lens {
    pub projection: &'static str,
    pub fov_degrees: Option<f32>,
    pub height: Option<f32>,
    pub near: f32,
    pub far: f32,
    pub layers: u32,
    pub lod_pixels: f32,
}
#[derive(Serialize, PartialEq)]
pub struct Surface {
    pub layers: u32,
    pub color: [f32; 3],
    pub metalness: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub vertices: usize,
    pub triangles: usize,
    pub lods: Vec<(f32, usize)>,
    pub center: [f32; 3],
    pub half_size: [f32; 3],
    pub status: &'static str,
    pub batch: Option<usize>,
    pub instance: Option<usize>,
    pub simplified: bool,
}
#[derive(Serialize)]
pub struct Draw {
    pub start: u32,
    pub count: u32,
    pub vertices: usize,
    pub triangles: usize,
    pub bytes: usize,
}

pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub encoded: OnceLock<Result<Arc<[u8]>, String>>,
}
impl Image {
    /// Top-down packed sRGB. PNG encoding is lazy and never runs on publish.
    pub fn new(width: u32, height: u32, rgb: Vec<u8>) -> anyhow::Result<Self> {
        if width == 0
            || height == 0
            || (width as usize)
                .checked_mul(height as usize)
                .and_then(|n| n.checked_mul(3))
                != Some(rgb.len())
        {
            anyhow::bail!("invalid RGB dimensions");
        }
        Ok(Self {
            width,
            height,
            rgb,
            encoded: OnceLock::new(),
        })
    }
    pub fn encode(&self) -> Result<Arc<[u8]>, png::EncodingError> {
        let mut bytes = Vec::with_capacity((self.rgb.len() / 2).max(1024));
        let mut encoder = png::Encoder::new(&mut bytes, self.width, self.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fastest);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&self.rgb)?;
        writer.finish()?;
        Ok(bytes.into())
    }
    pub fn png(&self) -> Result<Arc<[u8]>, String> {
        self.encoded
            .get_or_init(|| self.encode().map_err(|e| e.to_string()))
            .clone()
    }
}

pub type Picker = Box<dyn Fn(f32, f32) -> Value + Send + Sync>;
#[derive(Serialize, Default)]
pub struct Frame {
    pub sample: Sample,
    pub camera: String,
    pub eye: [f32; 3],
    pub clip: [f32; 16],
    pub nodes: Vec<Arc<Node>>,
    pub batches: Vec<Draw>,
    pub systems: Vec<Span>,
    pub metrics: BTreeMap<String, Value>,
    pub resources: BTreeMap<&'static str, Value>,
    pub warnings: Vec<String>,
    pub size: Option<[u32; 2]>,
    #[serde(skip)]
    pub image: Option<Image>,
    #[serde(skip)]
    pub pick: Option<Picker>,
}
impl Frame {
    pub fn pixels(&mut self, image: Image) -> &mut Self {
        self.size = Some([image.width, image.height]);
        self.image = Some(image);
        self
    }
    pub fn metric(&mut self, key: impl Into<String>, value: impl Into<Value>) -> &mut Self {
        self.metrics.insert(key.into(), value.into());
        self
    }
}

/// Stream packed top-down RGB8 bytes as a PNG directly into `writer` with zero pixel copies
/// and zero intermediate PNG buffer allocation.
pub fn write_png_rgb<W: std::io::Write>(
    writer: W,
    width: u32,
    height: u32,
    rgb: &[u8],
) -> std::io::Result<()> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3));
    if width == 0 || height == 0 || expected != Some(rgb.len()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "invalid RGB dimensions",
        ));
    }
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fastest);
    let mut png_writer = encoder.write_header().map_err(std::io::Error::other)?;
    png_writer
        .write_image_data(rgb)
        .map_err(std::io::Error::other)?;
    png_writer.finish().map_err(std::io::Error::other)
}

/// Stream packed top-down RGBA8 bytes as a PNG directly into `writer` (ColorType::Rgba).
pub fn write_png_rgba8<W: std::io::Write>(
    writer: W,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> std::io::Result<()> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4));
    if width == 0 || height == 0 || expected != Some(rgba.len()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "invalid RGBA8 dimensions",
        ));
    }
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fastest);
    let mut png_writer = encoder.write_header().map_err(std::io::Error::other)?;
    png_writer
        .write_image_data(rgba)
        .map_err(std::io::Error::other)?;
    png_writer.finish().map_err(std::io::Error::other)
}

/// Stream packed top-down Grayscale+Alpha (2 bytes/pixel: `[gray, alpha]`) as a PNG
/// (`ColorType::GrayscaleAlpha`) preserving both luminance and alpha channels for OBJ `map_d`.
pub fn write_png_gray_alpha<W: std::io::Write>(
    writer: W,
    width: u32,
    height: u32,
    gray_alpha: &[u8],
) -> std::io::Result<()> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(2));
    if width == 0 || height == 0 || expected != Some(gray_alpha.len()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "invalid Grayscale+Alpha dimensions",
        ));
    }
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::GrayscaleAlpha);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fastest);
    let mut png_writer = encoder.write_header().map_err(std::io::Error::other)?;
    png_writer
        .write_image_data(gray_alpha)
        .map_err(std::io::Error::other)?;
    png_writer.finish().map_err(std::io::Error::other)
}
