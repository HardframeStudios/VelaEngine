//! Offline compiler. Only `vela`'s `asset` feature is needed to read the result.
use anyhow::{Context, Result, bail, ensure};
use std::path::Path;
use vela::{asset::*, geometry::Geometry};

#[cfg(feature = "animation")]
pub mod animation;
#[cfg(feature = "blend")]
pub mod blend;
#[cfg(feature = "hdr")]
pub mod environment;
#[cfg(feature = "gltf")]
pub mod gltf;
#[cfg(feature = "png")]
pub mod maps;
pub mod mesh;
#[cfg(any(feature = "profile-astc", feature = "profile-etc2"))]
pub mod mobile;

pub struct TextureData {
    pub header: ImageHeader,
    pub diffuse: Option<[[f32; 4]; 9]>,
    pub bytes: Vec<u8>,
}

pub fn chain_size(h: ImageHeader) -> Result<usize> {
    (0..h.mip_count())
        .try_fold(0usize, |n, mip| n.checked_add(h.level_bytes(mip)?))
        .context("texture too large")
}
#[derive(Default)]
pub struct Bake {
    pub profile: Profile,
    pub materials: Vec<Surface>,
    pub geometries: Vec<Geometry>,
    pub nodes: Vec<(Node, String)>,
    #[cfg(feature = "blend")]
    pub components: Vec<components::Component>,
    pub textures: [Option<TextureData>; IMAGE_SLOTS],
}

impl Bake {
    pub fn open(path: &Path, size: u32, samples: u32) -> Result<Self> {
        Self::open_profile(path, size, samples, Profile::Bc)
    }
    pub fn open_profile(path: &Path, size: u32, samples: u32, profile: Profile) -> Result<Self> {
        ensure!(
            match profile {
                Profile::Bc => true,
                Profile::Astc => cfg!(feature = "profile-astc"),
                Profile::Etc2 => cfg!(feature = "profile-etc2"),
            },
            "baking profile not enabled: {profile:?}"
        );
        let extension = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        match extension.as_str() {
            #[cfg(feature = "blend")]
            "blend" => blend::import(path, profile),
            #[cfg(feature = "obj")]
            "obj" => Self::obj(&std::fs::read(path)?).map(|b| Self { profile, ..b }),
            #[cfg(feature = "gltf")]
            "gltf" | "glb" => gltf::import_profile(&std::fs::read(path)?, path.parent(), profile),
            #[cfg(feature = "png")]
            "png" => {
                let mut result = Self {
                    profile,
                    ..Self::default()
                };
                result.base_map(path)?;
                Ok(result)
            }
            #[cfg(feature = "hdr")]
            "hdr" => {
                let mut result = Self {
                    profile,
                    ..Self::default()
                };
                result.environment(path, size, samples)?;
                Ok(result)
            }
            _ => {
                let _ = (size, samples);
                bail!("unsupported or disabled source format: {extension}")
            }
        }
    }

    #[cfg(feature = "obj")]
    pub fn obj(bytes: &[u8]) -> Result<Self> {
        let groups = vela::obj::decode_groups(bytes)?;
        let mut bake = Self {
            materials: vec![Surface::default()],
            geometries: Vec::with_capacity(groups.len()),
            nodes: Vec::with_capacity(groups.len()),
            ..Self::default()
        };
        for group in groups {
            bake.geometries.push(group.geometry);
            bake.nodes.push((
                Node {
                    geometry: bake.geometries.len().try_into()?,
                    material: 1,
                    ..Node::default()
                },
                group.name,
            ));
        }
        Ok(bake)
    }

    #[cfg(feature = "png")]
    pub fn base_map(&mut self, path: &Path) -> Result<()> {
        let image = image::open(path)?.into_rgba8();
        self.textures[Slot::Base as usize] =
            Some(maps::compress_profile(Slot::Base, &[image], self.profile)?);
        if let Some(extra) = self.textures.get_mut(5) {
            *extra = None;
        }
        if self.materials.is_empty() {
            self.materials = vec![Surface::default()];
        }
        for s in &mut self.materials {
            s.maps[0] = 1;
        }
        Ok(())
    }

    #[cfg(feature = "hdr")]
    pub fn environment(&mut self, path: &Path, size: u32, samples: u32) -> Result<()> {
        let rgb = image::open(path)?.into_rgb32f();
        let pixels = rgb.as_raw().as_chunks::<3>().0;
        self.textures[Slot::Environment as usize] = Some(environment::compress_profile(
            self.profile,
            pixels,
            [rgb.width(), rgb.height()],
            size,
            samples,
        )?);
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out =
            Vec::with_capacity(size_of::<Header>() + size_of_val(self.materials.as_slice()));
        self.write(&mut out)?;
        Ok(out)
    }

    /// Reuse the destination allocation and return a validated view for inspection.
    pub fn write<'a>(&self, out: &'a mut Vec<u8>) -> Result<Asset<'a>> {
        ensure!(
            cfg!(target_endian = "little"),
            "VELA v1 requires little-endian storage"
        );
        let header = Header {
            magic: MAGIC,
            version: if self.textures.iter().flatten().any(|t| t.header.slot >= 256) {
                PROFILE_VERSION
            } else if self.textures[5..].iter().any(Option::is_some) {
                BUCKET_VERSION
            } else {
                VERSION
            },
            materials: self.materials.len().try_into()?,
            geometries: self.geometries.len().try_into()?,
            nodes: self.nodes.len().try_into()?,
            textures: self.textures.iter().flatten().count().try_into()?,
        };
        #[cfg(feature = "blend")]
        let header = if self.components.is_empty() {
            header
        } else {
            Header {
                version: components::SCENE_VERSION,
                ..header
            }
        };
        out.clear();
        out.reserve(size_of::<Header>() + size_of_val(self.materials.as_slice()));
        out.extend_from_slice(bytemuck::bytes_of(&header));
        out.extend_from_slice(bytemuck::cast_slice(&self.materials));
        for g in &self.geometries {
            mesh::write(out, g)?;
        }
        for (node, name) in &self.nodes {
            let n = Node {
                name_len: name.len().try_into()?,
                ..*node
            };
            out.reserve(size_of::<Node>() + name.len());
            out.extend_from_slice(bytemuck::bytes_of(&n));
            out.extend_from_slice(name.as_bytes());
        }
        #[cfg(feature = "blend")]
        if !self.components.is_empty() {
            out.extend_from_slice(&u32::try_from(self.components.len())?.to_le_bytes());
            out.extend_from_slice(bytemuck::cast_slice(&self.components));
        }
        for texture in self.textures.iter().flatten() {
            out.reserve(
                size_of::<ImageHeader>()
                    + texture.bytes.len()
                    + texture.diffuse.as_ref().map_or(0, size_of_val),
            );
            out.extend_from_slice(bytemuck::bytes_of(&texture.header));
            if let Some(sh) = &texture.diffuse {
                out.extend_from_slice(bytemuck::bytes_of(sh));
            }
            out.extend_from_slice(&texture.bytes);
        }
        Asset::read(out).context("checking compiled asset")
    }
}
