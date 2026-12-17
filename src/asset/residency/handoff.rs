//! Reconcile the ranked working set with actual transfers. A requested mip is
//! not a reason to discard an incumbent until its first block can be written.
use super::{ResidencyManager, Resident, Tail, Texture, TextureError, Upload};

impl ResidencyManager {
    pub fn evict_resident(&mut self, key: usize) {
        if let Some(e) = self.entries.get_mut(&key)
            && let Some(old) = e.active.take()
        {
            self.stats.texture_bytes -= old.tail.bytes;
            self.stats.evicted += 1;
            self.generation += 1;
        }
    }

    /// A reduced hard cap cannot wait for I/O. Drop unfunded entries first,
    /// then oversized tails whose smaller replacements were already budgeted.
    pub fn trim_residents(&mut self) {
        while self.stats.texture_bytes > self.budget.texture_bytes {
            let Some(key) = self.victims.pop() else { break };
            self.evict_resident(key);
        }
        if self.stats.texture_bytes > self.budget.texture_bytes {
            for rank in (0..self.order.len()).rev() {
                let key = self.order[rank];
                let e = &self.entries[&key];
                if let (Some(old), Some(target)) = (&e.active, e.target)
                    && old.tail.bytes > target.bytes
                {
                    self.evict_resident(key);
                    if self.stats.texture_bytes <= self.budget.texture_bytes {
                        break;
                    }
                }
            }
        }
    }

    /// Return false to retry next frame, keeping any complete old tail live.
    pub fn admit(&mut self, key: usize, tail: Tail, remaining: u64) -> Result<bool, TextureError> {
        let e = &self.entries[&key];
        let old = e.active.as_ref().map_or(0, |a| a.tail.bytes);
        let free = self
            .budget
            .texture_bytes
            .saturating_sub(self.stats.texture_bytes);
        let quota = self.eviction_limit.saturating_sub(self.stats.evicted);
        // Prefer a usable preview to spending the entire turnover quota
        // before the first write. Keep the detail target for refinement.
        let mut tail = tail;
        if old == 0
            && tail.bytes > free
            && quota < self.victims.len()
            && let Some(preview) =
                e.source
                    .tail(1, tail.bytes, self.device.limits().max_texture_dimension_2d)
            && preview.bytes < tail.bytes
        {
            let reclaimed: u64 = self
                .victims
                .iter()
                .rev()
                .take(quota)
                .filter_map(|v| self.entries[v].active.as_ref())
                .map(|r| r.tail.bytes)
                .sum();
            if tail.bytes > free + reclaimed && preview.bytes <= free + reclaimed {
                tail = preview;
            }
        }
        let layout = e.source.header.layout(tail.first)?;
        let demote = old > tail.bytes;
        let replace = demote || e.atomic_swap;
        let end_mip = tail.first + layout.mip_count;
        #[cfg(feature = "mip-reuse")]
        let end_mip = if !replace && let Some(active) = &e.active {
            active.tail.first
        } else {
            end_mip
        };
        // A smaller tail is a suffix of the resident one: copy it on the device
        // instead of waiting for a page or for host bandwidth.
        if demote
            && quota != 0
            && let Some(active) = &e.active
        {
            let texture = Texture::allocate(&self.device, layout)?;
            self.stats.created += 1;
            let mut encoder = self.device.create_command_encoder(&Default::default());
            for mip in 0..layout.mip_count {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        mip_level: tail.first - active.tail.first + mip,
                        ..active.texture.texture.as_image_copy()
                    },
                    wgpu::TexelCopyTextureInfo {
                        mip_level: mip,
                        ..texture.texture.as_image_copy()
                    },
                    layout.level(mip)?.physical,
                );
            }
            self.queue.submit([encoder.finish()]);
            self.evict_resident(key);
            self.stats.texture_bytes += tail.bytes;
            self.stats.texture_copied += tail.bytes;
            if let Some(e) = self.entries.get_mut(&key) {
                e.active = Some(Resident { texture, tail });
            }
            return Ok(false);
        }
        if replace {
            if !e.source.can_replace(
                tail,
                remaining,
                #[cfg(feature = "range-streaming")]
                &mut self.pages,
            )? {
                self.stats.cache_hits += 1;
                return Ok(false);
            }
        } else {
            // Probe exactly the window used by Upload::advance, including the
            // shortened host prefix when the GPU will supply the suffix.
            #[cfg(feature = "range-streaming")]
            if let Some(file) = &e.source.disk {
                let levels = e
                    .source
                    .levels
                    .get(tail.first as usize..end_mip as usize)
                    .ok_or(TextureError::InvalidMipCount)?;
                let first = levels.first().ok_or(TextureError::InvalidMipCount)?.start;
                let last = levels.last().ok_or(TextureError::InvalidMipCount)?;
                if self
                    .pages
                    .window(file, first..last.end, last.start - first)
                    .map_err(|err| TextureError::Read(err.kind()))?
                    .is_none()
                {
                    return Ok(false);
                }
            }
        }
        let additional = if replace {
            tail.bytes.saturating_sub(old)
        } else {
            tail.bytes
        };
        if demote && quota == 0 {
            return Ok(false);
        }
        while additional
            > self
                .budget
                .texture_bytes
                .saturating_sub(self.stats.texture_bytes)
        {
            if self.stats.evicted >= self.eviction_limit {
                return Ok(false);
            }
            let Some(victim) = self.victims.pop() else {
                return Ok(false);
            };
            self.evict_resident(victim);
        }
        if demote {
            self.evict_resident(key);
        }
        let e = self
            .entries
            .get_mut(&key)
            .ok_or(TextureError::InvalidSize)?;
        let texture = Texture::allocate(&self.device, layout)?;
        if e.atomic_swap {
            e.active = None;
            self.stats.texture_bytes -= old;
        }
        self.stats.created += 1;
        self.stats.texture_bytes += tail.bytes;
        e.pending = Some(Upload {
            allocation: Resident { texture, tail },
            layout,
            end_mip,
            mip: end_mip - tail.first - 1,
            offset: 0,
        });
        Ok(true)
    }
}
