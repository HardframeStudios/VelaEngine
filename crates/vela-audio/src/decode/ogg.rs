//! Forward-only Ogg timing. The demuxer does not expose page boundaries and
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
    io::{MediaSource, Monitor, ReadOnlySource},
};

pub struct Page {
    pub serial: u32,
    pub granule: u64,
    pub packets: usize,
    pub eos: bool,
}

pub type Pages = Arc<Mutex<VecDeque<Page>>>;

#[derive(Default)]
pub struct Clock {
    pub packets_left: usize,
    pub granule: u64,
}
impl Clock {
    /// RFC 7845 §4.4: the final page has a budget of EOS minus the
    /// preceding completed page, not the sum of nominal packet durations.
    pub fn next_packet(&mut self, pages: &Pages, serial: u32) -> io::Result<Option<u64>> {
        if self.packets_left > 0 {
            self.packets_left -= 1;
            return Ok(None);
        }
        let mut queue = pages.lock().map_err(|_| io::ErrorKind::InvalidData)?;
        while let Some(page) = queue.pop_front() {
            if page.serial != serial {
                continue;
            }
            self.packets_left = page.packets.saturating_sub(1);
            let previous = std::mem::replace(&mut self.granule, page.granule);
            return Ok(page.eos.then(|| page.granule.saturating_sub(previous)));
        }
        Ok(None)
    }
}

pub struct Observer {
    pub source: Box<dyn MediaSource>,
    pub pages: Pages,
    pub header: [u8; 27 + 255],
    pub used: usize,
    pub body_left: usize,
    pub crc: Crc32,
    pub passthrough: bool,
}
impl Observer {
    pub fn attach(source: Box<dyn MediaSource>) -> (Box<dyn MediaSource>, Option<Pages>) {
        if source.is_seekable() && source.byte_len().is_some() {
            return (source, None);
        }
        let pages = Arc::new(Mutex::new(VecDeque::with_capacity(16)));
        let reader = Self {
            source,
            pages: pages.clone(),
            header: [0; 27 + 255],
            used: 0,
            body_left: 0,
            crc: Crc32::new(0),
            passthrough: false,
        };
        (Box::new(ReadOnlySource::new(reader)), Some(pages))
    }
    pub fn observe(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        while !bytes.is_empty() && !self.passthrough {
            if self.body_left == 0 {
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
                if !self.header.starts_with(b"OggS\0") {
                    self.passthrough = true;
                    break;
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
        if (granule == 0 && !eos)
            || granule == u64::MAX
            || self.crc.crc().to_le_bytes() != h[22..26]
        {
            return Ok(());
        }
        let packets = h[27..self.used].iter().filter(|&&n| n < 255).count();
        if packets != 0 {
            let serial =
                u32::from_le_bytes(*h[14..].first_chunk().ok_or(io::ErrorKind::InvalidData)?);
            let mut pages = self.pages.lock().map_err(|_| io::ErrorKind::InvalidData)?;
            // Bound metadata even for unselected tracks. More than a full
            // 64 KiB demuxer read-ahead window of minimum-size Ogg pages.
            if pages.len() == 4096 {
                pages.pop_front();
            }
            pages.push_back(Page {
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
        self.observe(&buf[..n])?;
        Ok(n)
    }
}
