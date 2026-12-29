//! Host transport contract. Validate headers before allocating or polling the body.
use super::super::*;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// A local immutable snapshot can omit the validator. HTTP requires a strong entity tag.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Revision {
    pub length: u64,
    pub etag: Option<Arc<str>>,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub generation: u64,
    pub clip: u32,
    pub at: Location,
    pub length: usize,
    pub crc: Option<u32>,
    pub revision: Option<Revision>,
    pub cancelled: Arc<AtomicBool>,
}

pub struct Response {
    pub offset: u64,
    pub revision: Revision,
    pub bytes: Vec<u8>,
}

/// Run on the host's executor or worker. Read at most request.length bytes.
/// On cancellation drop the future or abort the transfer. No Send requirement on web.
pub trait RangeSource {
    fn fetch(&mut self, request: &Request) -> impl Future<Output = Result<Response>>;
}
impl Request {
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
    pub fn end(&self) -> Result<u64> {
        self.at
            .offset
            .checked_add(self.length as u64)
            .filter(|&v| v > self.at.offset)
            .ok_or(self.at.error("empty or overflowing range"))
    }
    pub fn if_range(&self) -> Option<&str> {
        self.revision.as_ref()?.etag.as_deref()
    }
    pub fn check_revision(&self, revision: &Revision) -> Result<()> {
        self.at
            .ensure(self.end()? <= revision.length, "range beyond EOF")?;
        self.at.ensure(
            self.revision.as_ref().is_none_or(|v| v == revision),
            "changed revision",
        )
    }
    /// For an identity-encoded response. Send If-Range verbatim on subsequent requests.
    /// Drop a 200 response immediately, even when its declared size looks plausible.
    pub fn check_http(&self, status: u16, content_range: &str, etag: &str) -> Result<Revision> {
        self.at.ensure(status != 200, "RangeUnsupported")?;
        self.at.ensure(status == 206, "HTTP status")?;
        let invalid = self.at.error("Content-Range");
        let (bounds, total) = content_range
            .strip_prefix("bytes ")
            .and_then(|v| v.split_once('/'))
            .ok_or_else(|| invalid.clone())?;
        let (first, last) = bounds.split_once('-').ok_or_else(|| invalid.clone())?;
        let number = |v: &str| {
            v.bytes()
                .all(|c| c.is_ascii_digit())
                .then(|| v.parse::<u64>().ok())
                .flatten()
                .ok_or_else(|| invalid.clone())
        };
        self.at.ensure(
            number(first)? == self.at.offset && number(last)?.checked_add(1) == Some(self.end()?),
            "Content-Range",
        )?;
        let length = number(total)?;
        let tag = etag
            .strip_prefix('"')
            .and_then(|v| v.strip_suffix('"'))
            .ok_or(self.at.error("strong ETag"))?;
        self.at.ensure(
            tag.bytes().all(|b| b >= 0x21 && b != b'"' && b != 0x7f),
            "strong ETag",
        )?;
        if let Some(rev) = &self.revision {
            self.at.ensure(
                rev.length == length && self.if_range() == Some(etag),
                "changed revision",
            )?;
            self.check_revision(rev)?;
            return Ok(rev.clone());
        }
        let rev = Revision {
            length,
            etag: Some(Arc::from(etag)),
        };
        self.check_revision(&rev)?;
        Ok(rev)
    }
    /// Also used by push hosts that deliver a completed buffer from another event loop.
    pub fn check(&self, response: &Response) -> Result<()> {
        self.at.ensure(!self.is_cancelled(), "cancelled")?;
        self.at.ensure(
            response.offset == self.at.offset && response.bytes.len() == self.length,
            "range length or offset",
        )?;
        self.check_revision(&response.revision)
    }
    pub fn section(entry: &Entry, clip: u32, generation: u64, revision: Revision) -> Self {
        Self {
            generation,
            clip,
            at: entry.start(),
            length: entry.length,
            crc: Some(entry.crc),
            revision: Some(revision),
            cancelled: Arc::default(),
        }
    }
}
