//! Typed, contiguous arrays. All descriptor paths are relative to the manifest.
use super::*;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, PathBuf};

#[derive(Clone)]
pub struct Field<'a> {
    pub value: &'a Value,
    pub path: String,
}
impl<'a> Field<'a> {
    pub fn fields(&self, allowed: &[&str]) -> Result<()> {
        let obj = self
            .value
            .as_object()
            .with_context(|| format!("{}: expected object", self.path))?;
        for k in obj.keys() {
            ensure!(
                allowed.contains(&k.as_str()),
                "{}.{}: unknown field",
                self.path,
                k
            );
        }
        Ok(())
    }
    pub fn opt(&self, k: &str) -> Option<Self> {
        self.value.get(k).map(|value| Self {
            value,
            path: format!("{}.{}", self.path, k),
        })
    }
    pub fn get(&self, k: &str) -> Result<Self> {
        self.opt(k)
            .with_context(|| format!("{}.{}: missing", self.path, k))
    }
    pub fn list(&self, max: usize) -> Result<Vec<Self>> {
        let a = self
            .value
            .as_array()
            .with_context(|| format!("{}: expected array", self.path))?;
        ensure!(a.len() <= max, "{}: count exceeds {max}", self.path);
        Ok(a.iter()
            .enumerate()
            .map(|(i, value)| Self {
                value,
                path: format!("{}[{i}]", self.path),
            })
            .collect())
    }
    pub fn text(&self) -> Result<&'a str> {
        self.value
            .as_str()
            .filter(|s| s.len() <= 4096 && !s.contains('\0'))
            .with_context(|| format!("{}: expected string up to 4096 bytes", self.path))
    }
    pub fn number<T: TryFrom<u64>>(&self) -> Result<T> {
        self.value
            .as_u64()
            .and_then(|n| T::try_from(n).ok())
            .with_context(|| format!("{}: unsigned integer out of range", self.path))
    }
    pub fn float(&self) -> Result<f32> {
        self.value
            .as_f64()
            .map(|x| x as f32)
            .filter(|x| x.is_finite())
            .with_context(|| format!("{}: expected finite number", self.path))
    }
    pub fn boolean(&self) -> Result<bool> {
        self.value
            .as_bool()
            .with_context(|| format!("{}: expected boolean", self.path))
    }
    pub fn fixed<const N: usize, T>(&self, f: impl Fn(&Self) -> Result<T>) -> Result<[T; N]> {
        let values = self.list(N)?.iter().map(f).collect::<Result<Vec<_>>>()?;
        values
            .try_into()
            .map_err(|_| anyhow::anyhow!("{}: expected {N} items", self.path))
    }
    pub fn shape(&self) -> Result<Vec<usize>> {
        self.get("shape")?
            .list(3)?
            .iter()
            .map(Self::number)
            .collect()
    }
    pub fn count(&self, max: usize) -> Result<usize> {
        self.shape()?
            .first()
            .copied()
            .filter(|n| (1..=max).contains(n))
            .with_context(|| format!("{}.shape[0]: expected 1..={max}", self.path))
    }
}

pub trait Scalar: Copy + Default {
    const DTYPE: &'static str;
    fn decode(bytes: &[u8]) -> Result<Self>;
}
macro_rules! scalar {
    ($ty:ty) => {
        impl Scalar for $ty {
            const DTYPE: &'static str = stringify!($ty);
            fn decode(bytes: &[u8]) -> Result<Self> {
                Ok(Self::from_le_bytes(bytes.try_into()?))
            }
        }
    };
}
scalar!(i32);
scalar!(u32);
scalar!(u16);
impl Scalar for f32 {
    const DTYPE: &'static str = "f32";
    fn decode(bytes: &[u8]) -> Result<Self> {
        let x = Self::from_le_bytes(bytes.try_into()?);
        ensure!(x.is_finite(), "non-finite f32 ({x})");
        Ok(x)
    }
}

pub struct Reader {
    pub root: PathBuf,
    pub remaining: usize,
}
impl Reader {
    pub fn open(&self, file: &Field<'_>) -> Result<File> {
        let path = Path::new(file.text()?);
        ensure!(
            !path.as_os_str().is_empty()
                && path.components().all(|c| matches!(c, Component::Normal(_))),
            "{}: expected a child path",
            file.path
        );
        let p = self
            .root
            .join(path)
            .canonicalize()
            .with_context(|| file.path.clone())?;
        ensure!(
            p.starts_with(&self.root) && p.is_file(),
            "{}: expected a file within job directory",
            file.path
        );
        File::open(p).with_context(|| file.path.clone())
    }
    pub fn bytes(&mut self, mut file: File, offset: u64, len: usize) -> Result<Vec<u8>> {
        let file_len = file.metadata()?.len();
        ensure!(
            offset
                .checked_add(len as u64)
                .is_some_and(|end| end <= file_len),
            "offset or length outside buffer"
        );
        self.remaining = self
            .remaining
            .checked_sub(len)
            .context("job input byte budget")?;
        file.seek(SeekFrom::Start(offset))?;
        let mut data = vec![0; len];
        file.read_exact(&mut data)?;
        Ok(data)
    }
    pub fn array<T: Scalar>(&mut self, a: &Field<'_>, expected: &[usize]) -> Result<Vec<T>> {
        Ok(self.rows::<T, 1>(a, expected)?.into_flattened())
    }
    pub fn rows<T: Scalar, const N: usize>(
        &mut self,
        a: &Field<'_>,
        expected: &[usize],
    ) -> Result<Vec<[T; N]>> {
        ensure!(
            N > 0 && (N == 1 || expected.last() == Some(&N)),
            "{}.shape: row width",
            a.path
        );
        a.fields(&["file", "offset", "shape", "dtype"])?;
        let shape = a.shape()?;
        ensure!(
            shape == expected,
            "{}.shape: expected {expected:?}, got {shape:?}",
            a.path
        );
        ensure!(
            a.get("dtype")?.text()? == T::DTYPE,
            "{}.dtype: expected {}",
            a.path,
            T::DTYPE
        );
        let offset = a.get("offset")?.number::<u64>()?;
        let size = size_of::<T>();
        ensure!(
            offset.is_multiple_of(size as u64),
            "{}.offset: unaligned",
            a.path
        );
        let len = shape
            .iter()
            .try_fold(size, |n, &k| n.checked_mul(k))
            .with_context(|| format!("{}.shape: byte count overflow", a.path))?;
        let file = self.open(&a.get("file")?)?;
        let data = self
            .bytes(file, offset, len)
            .with_context(|| format!("{}.offset={offset}, length={len}", a.path))?;
        let step = size
            .checked_mul(N)
            .filter(|&n| n > 0)
            .context("invalid row size")?;
        let mut out = Vec::with_capacity(len / step);
        for (i, b) in data.chunks_exact(step).enumerate() {
            let mut row = [T::default(); N];
            for (j, chunk) in b.chunks_exact(size).enumerate() {
                row[j] = T::decode(chunk).with_context(|| {
                    let mut at = i * N + j;
                    let mut indices = String::with_capacity(32);
                    for dim in shape.iter().rev() {
                        indices.insert_str(0, &format!("[{}]", at % dim));
                        at /= dim;
                    }
                    format!("{}{indices}", a.path)
                })?;
            }
            out.push(row);
        }
        Ok(out)
    }
}
