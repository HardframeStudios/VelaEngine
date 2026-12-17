//! Single-pass Ogg timing. The demuxer does not expose page boundaries and
//! can undercount Opus code-3 packets with 32–48 frames. Observe the lacing
//! table and granule on the existing read, without buffering audio or seeking.
//! Both ends run on the decoder thread, never in the render callback.
use std::{
    collections::VecDeque,
    io::{self, Read},
    sync::{Arc, Mutex},
};
use symphonia::core::{
    checksum::Crc32,
    io::{MediaSource, Monitor},
};

pub struct Page {
    pub serial: u32,
    pub granule: u64,
    pub packets: usize,
    pub eos: bool,
    pub valid: bool,
}

pub type Pages = Arc<Mutex<VecDeque<Page>>>;

#[derive(Default)]
pub struct Clock {
    pub packets_left: usize,
    pub granule: Option<u64>,
    pub delta: Option<u64>,
    pub page_frames: u64,
    pub eos: bool,
}
impl Clock {
    /// RFC 7845 §4.4: the final page has a budget of EOS minus the
    /// preceding completed page, not the sum of nominal packet durations.
    pub fn next_packet(&mut self, pages: &Pages, serial: u32) -> io::Result<Option<u64>> {
        if self.packets_left > 0 {
            self.packets_left -= 1;
            return Ok(None);
        }
        if self.eos {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut queue = pages.lock().map_err(|_| io::ErrorKind::InvalidData)?;
        while let Some(page) = queue.pop_front() {
            if page.serial != serial {
                continue;
            }
            if !page.valid || page.packets == 0 {
                return Err(io::ErrorKind::InvalidData.into());
            }
            self.packets_left = page.packets - 1;
            self.delta = match self.granule {
                Some(previous) => Some(
                    page.granule
                        .checked_sub(previous)
                        .ok_or(io::ErrorKind::InvalidData)?,
                ),
                None => None,
            };
            self.granule = Some(page.granule);
            self.page_frames = 0;
            self.eos = page.eos;
            return Ok(page.eos.then_some(self.delta.unwrap_or(page.granule)));
        }
        // A packet without a matching page has no trustworthy trim budget.
        Err(io::ErrorKind::InvalidData.into())
    }

    /// Compare completed pages with actual packet lengths. Only the first
    /// page can carry a positive initial offset (§4.5), and only EOS can trim.
    pub fn account(&mut self, frames: usize) -> io::Result<()> {
        self.page_frames += frames as u64;
        if self.packets_left == 0 {
            let valid = match (self.delta, self.eos) {
                (Some(delta), true) => delta <= self.page_frames,
                (Some(delta), false) => delta == self.page_frames,
                (None, false) => self.granule.is_some_and(|g| g >= self.page_frames),
                (None, true) => true,
            };
            if !valid {
                return Err(io::ErrorKind::InvalidData.into());
            }
        }
        Ok(())
    }
}

pub struct Observer {
    pub source: Box<dyn MediaSource>,
    pub pages: Pages,
    pub header: [u8; 27 + 255],
    pub used: usize,
    pub body_left: usize,
    pub crc: Crc32,
    pub ogg: bool,
}
impl Observer {
    pub fn attach(source: Box<dyn MediaSource>) -> (Box<dyn MediaSource>, Pages) {
        let pages = Arc::new(Mutex::new(VecDeque::with_capacity(16)));
        let reader = Self {
            source,
            pages: pages.clone(),
            header: [0; 27 + 255],
            used: 0,
            body_left: 0,
            crc: Crc32::new(0),
            ogg: false,
        };
        (Box::new(reader), pages)
    }
    pub fn observe(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        const CAPTURE: &[u8; 5] = b"OggS\0";
        while !bytes.is_empty() {
            if self.body_left == 0 {
                // Match the demuxer's resynchronization after leading data.
                // A capture pattern can straddle any number of short reads.
                if self.used < CAPTURE.len() {
                    let byte = bytes[0];
                    bytes = &bytes[1..];
                    if byte == CAPTURE[self.used] {
                        self.used += 1;
                    } else {
                        self.used = usize::from(byte == CAPTURE[0]);
                    }
                    if self.used == CAPTURE.len() {
                        self.header[..CAPTURE.len()].copy_from_slice(CAPTURE);
                        self.ogg = true;
                    }
                    continue;
                }
                let end = if self.used < 27 {
                    27
                } else {
                    27 + usize::from(self.header[26])
                };
                let n = bytes.len().min(end - self.used);
                self.header[self.used..self.used + n].copy_from_slice(&bytes[..n]);
                self.used += n;
                bytes = &bytes[n..];
                if self.used < 27 {
                    continue;
                }
                if self.used < 27 + usize::from(self.header[26]) {
                    continue;
                }
                self.crc = Crc32::new(0);
                self.crc.process_buf_bytes(&self.header[..22]);
                self.crc.process_buf_bytes(&[0; 4]);
                self.crc.process_buf_bytes(&self.header[26..self.used]);
                self.body_left = self.header[27..self.used]
                    .iter()
                    .map(|&n| usize::from(n))
                    .sum();
            }
            let n = bytes.len().min(self.body_left);
            self.crc.process_buf_bytes(&bytes[..n]);
            bytes = &bytes[n..];
            self.body_left -= n;
            if self.body_left == 0 {
                self.finish_page()?;
                self.used = 0;
            }
        }
        Ok(())
    }
    pub fn finish_page(&self) -> io::Result<()> {
        let h = &self.header;
        let granule = u64::from_le_bytes(*h[6..].first_chunk().ok_or(io::ErrorKind::InvalidData)?);
        let eos = h[5] & 4 != 0;
        // OpusHead and OpusTags have granule zero. A segment shorter than
        // 255 completes one packet, including packets continued across pages.
        let valid = self.crc.crc().to_le_bytes() == h[22..26];
        if valid && granule == 0 && !eos {
            return Ok(());
        }
        let packets = h[27..self.used].iter().filter(|&&n| n < 255).count();
        // Preserve corruption in stream order. A damaged lacing table may
        // have consumed the following capture pattern even if the demuxer
        // recovered it. Reject that link instead of publishing untrimmed PCM.
        if packets != 0 || !valid {
            let serial =
                u32::from_le_bytes(*h[14..].first_chunk().ok_or(io::ErrorKind::InvalidData)?);
            let mut pages = self.pages.lock().map_err(|_| io::ErrorKind::InvalidData)?;
            // Bound metadata even for unselected tracks. More than a full
            // 64 KiB demuxer read-ahead window of minimum-size Ogg pages.
            if pages.len() == 4096 {
                pages.pop_front();
            }
            pages.push_back(Page {
                valid: valid && granule <= i64::MAX as u64,
                serial,
                granule,
                packets,
                eos,
            });
        }
        Ok(())
    }
}
impl Read for Observer {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.source.read(buf)?;
        // Non-Ogg decoders drop their queue after probing.
        if Arc::strong_count(&self.pages) > 1 {
            self.observe(&buf[..n])?;
        }
        Ok(n)
    }
}
impl io::Seek for Observer {
    fn seek(&mut self, pos: io::SeekFrom) -> io::Result<u64> {
        let offset = self.source.seek(pos)?;
        self.used = 0;
        self.body_left = 0;
        self.pages
            .lock()
            .map_err(|_| io::ErrorKind::InvalidData)?
            .clear();
        Ok(offset)
    }
}
impl MediaSource for Observer {
    fn is_seekable(&self) -> bool {
        self.source.is_seekable()
    }
    fn byte_len(&self) -> Option<u64> {
        // Disable the Ogg demuxer's speculative end scan: observing those
        // pages twice would put the clock ahead of the decoded packets.
        if self.ogg && Arc::strong_count(&self.pages) > 1 {
            None
        } else {
            self.source.byte_len()
        }
    }
}
