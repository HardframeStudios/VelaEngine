macro_rules! lighting_shadow_settle_methods {
    () => {
        /// True when cascade `cascade`'s static page currently holds non-static row `row`.
        #[inline]
        pub fn page_settled(&self, cascade: usize, row: usize) -> bool {
            self.settled_pages
                .get(cascade)
                .and_then(|page| page.get(row >> 6))
                .is_some_and(|word| (word & (1u64 << (row & 63))) != 0)
        }

        /// True when cascade `cascade`'s static page currently holds static row `row`.
        #[inline]
        pub fn page_has_static(&self, cascade: usize, row: usize) -> bool {
            self.static_pages
                .get(cascade)
                .and_then(|page| page.get(row >> 6))
                .is_some_and(|word| (word & (1u64 << (row & 63))) != 0)
        }

        /// Spawns and removals give rows to other objects, while a static page may stay valid.
        /// Count the rows in `changed` (all without a log) as drawn into each page, so that the
        /// next move of such a caster draws the page anew.
        pub fn widen_static_pages(&mut self, changed: Option<(&[u32], &[u32])>, rows: usize) {
            for page in self.static_pages.iter_mut().filter(|page| !page.is_empty()) {
                let Some((older, newer)) = changed else {
                    page.clear();
                    page.resize(rows.div_ceil(64), u64::MAX);
                    continue;
                };
                for &row in older.iter().chain(newer) {
                    let word = (row >> 6) as usize;
                    if page.len() <= word {
                        page.resize(word + 1, 0);
                    }
                    page[word] |= 1u64 << (row & 63);
                }
            }
        }

        /// Forget every resting non-static caster baked into a static page and rebuild those pages.
        /// The pages are invalidated directly: `static_revision` may already have been read
        /// by local shadows on this frame.
        pub fn drop_settled_shadows(&mut self) {
            for cascade in 0..self.settled_pages.len() {
                if !self.settled_pages[cascade].is_empty() {
                    self.settled_pages[cascade].clear();
                    self.invalidate_static_page(cascade);
                }
            }
        }

        /// Mark one cached static cascade layer stale without disturbing unrelated layers.
        pub fn invalidate_static_page(&mut self, cascade: usize) {
            #[cfg(feature = "shadow-cache")]
            if let Some(entry) = self.shadow_cache.entries.get_mut(cascade) {
                entry.static_valid = false;
                entry.pending_valid = false;
                entry.composite_clean = false;
            }
            if let Some(page) = self.static_pages.get_mut(cascade) {
                page.clear();
            }
            #[cfg(not(feature = "shadow-cache"))]
            let _ = cascade;
        }

        /// Whether the last plan cached pages, so moved rows matter to this extraction.
        pub fn tracks_moves(&self) -> bool {
            #[cfg(feature = "shadow-cache")]
            {
                self.cache_plan.caching_active
            }
            #[cfg(not(feature = "shadow-cache"))]
            {
                false
            }
        }

        /// Mark mesh rows that moved since the last extraction, and rebuild every static page
        /// that baked one of them. Marked rows stay on the movable pass until
        /// [`Self::clear_moved`]. Resting casters are baked only while a page is already
        /// rebuilding; this never invalidates a page just to capture them.
        pub fn mark_moved(&mut self, rows: impl Iterator<Item = u32>) {
            self.moved_bits
                .resize(self.row_caster_meta.len().div_ceil(64), 0);
            let (mut start, mut end) = (usize::MAX, 0);
            for row in rows {
                let word = row as usize >> 6;
                if let Some(bits) = self.moved_bits.get_mut(word) {
                    *bits |= 1u64 << (row & 63);
                    (start, end) = (start.min(word), end.max(word + 1));
                }
            }
            if end == 0 {
                return;
            }
            for cascade in 0..self.settled_pages.len() {
                let page = &mut self.settled_pages[cascade];
                let mut baked = 0;
                for (word, &moved) in page
                    .iter_mut()
                    .zip(&self.moved_bits)
                    .take(end)
                    .skip(start)
                {
                    baked |= *word & moved;
                    *word &= !moved;
                }
                if baked != 0 {
                    self.invalidate_static_page(cascade);
                    if self.settle_thrash_cooldown > 0 {
                        if self.settle_evict_window[cascade] > 0 {
                            let mult = self.settle_backoff[cascade].clamp(1, 8);
                            let span = self.settle_thrash_cooldown.saturating_mul(mult);
                            self.settle_cooldown[cascade] = span;
                            self.settle_backoff[cascade] = (mult * 2).min(8);
                            self.settle_evict_window[cascade] =
                                span.saturating_add(self.settle_thrash_cooldown);
                        } else {
                            self.settle_evict_window[cascade] = self.settle_thrash_cooldown;
                        }
                    }
                }
            }
            self.moved_words = if self.moved_words.is_empty() {
                start..end
            } else {
                self.moved_words.start.min(start)..self.moved_words.end.max(end)
            };
        }

        /// Forget the moved rows once an extraction has used them.
        pub fn clear_moved(&mut self) {
            if let Some(words) = self.moved_bits.get_mut(std::mem::take(&mut self.moved_words)) {
                words.fill(0);
            }
        }

        /// Bump `static_revision` for moved/edited static rows, invalidating only the cached CSM
        /// cascades whose old membership (`static_pages`) or new bounds (SIMD light-space overlap)
        /// intersect those rows. Local shadows still see the bumped revision conservatively.
        pub fn bump_static_revision_for_rows(
            &mut self,
            scene: &Scene,
            table: Option<&InstanceTable>,
            rebuild_movables: bool,
            changed_rows: impl Iterator<Item = u32>,
        ) {
            let old_rev = self.static_revision;
            let new_rev = old_rev.wrapping_add(1);
            self.static_revision = new_rev;
            // On log overflow A -> B -> A must not reuse B's depth
            // just because the last full digest still describes A.
            self.static_digest_stale = true;

            #[cfg(all(feature = "csm", feature = "shadow-cache"))]
            {
                let mut valid_mask = 0u8;
                for (c, entry) in self.shadow_cache.entries.iter().enumerate() {
                    if entry.static_valid && entry.static_revision == old_rev {
                        valid_mask |= 1u8 << c;
                    }
                }
                if valid_mask == 0 || rebuild_movables {
                    return;
                }
                let Some(t) = table.filter(|t| t.is_current(scene) && t.instanced_meta.is_empty())
                else {
                    return;
                };
                let mut affected = 0u8;
                self.mov_cx.clear();
                self.mov_cy.clear();
                self.mov_cz.clear();
                self.mov_hx.clear();
                self.mov_hy.clear();
                self.mov_hz.clear();
                let tlen = t.len();
                for row_u32 in changed_rows {
                    let row = row_u32 as usize;
                    if !self
                        .row_caster_meta
                        .get(row)
                        .is_some_and(|m| m.static_caster)
                    {
                        continue;
                    }
                    let remaining = valid_mask & !affected;
                    if remaining == 0 {
                        break;
                    }
                    let mut rem = remaining;
                    while rem != 0 {
                        let c = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        if self.page_has_static(c, row) {
                            affected |= 1u8 << c;
                        }
                    }
                    if (valid_mask & !affected) != 0 && row < tlen {
                        self.mov_cx.push(t.cx[row]);
                        self.mov_cy.push(t.cy[row]);
                        self.mov_cz.push(t.cz[row]);
                        self.mov_hx.push(t.hx[row]);
                        self.mov_hy.push(t.hy[row]);
                        self.mov_hz.push(t.hz[row]);
                    }
                }
                let mut rem = valid_mask & !affected;
                if rem != 0 && !self.mov_cx.is_empty() {
                    let boxes = cache::BoxStreams {
                        cx: &self.mov_cx,
                        cy: &self.mov_cy,
                        cz: &self.mov_cz,
                        hx: &self.mov_hx,
                        hy: &self.mov_hy,
                        hz: &self.mov_hz,
                    };
                    while rem != 0 {
                        let c = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        if cache::slice_overlaps_any_box_simd(
                            &self.shadow_cache.entries[c].cached_slice,
                            boxes,
                        ) {
                            affected |= 1u8 << c;
                        }
                    }
                }
                self.shadow_cache
                    .advance_unaffected_revision(affected, old_rev, new_rev);
                let mut inv = affected;
                while inv != 0 {
                    let c = inv.trailing_zeros() as usize;
                    inv &= inv - 1;
                    self.static_pages[c].clear();
                }
            }
            #[cfg(not(all(feature = "csm", feature = "shadow-cache")))]
            {
                let _ = (scene, table, rebuild_movables, changed_rows);
            }
        }

        /// Replace cascade `cascade`'s baked set with the rows just drawn into it.
        #[cfg(feature = "csm")]
        pub fn remember_baked_page(&mut self, cascade: usize) {
            self.remember_baked_page_with_settle(cascade, true);
        }

        /// Record static caster membership in `static_pages[cascade]`, and optionally record
        /// resting non-static casters in `settled_pages[cascade]` (clearing it when `settle` is false).
        #[cfg(feature = "csm")]
        pub fn remember_baked_page_with_settle(&mut self, cascade: usize, settle: bool) {
            let n = self
                .static_lists
                .get(cascade)
                .map_or(0, |list| list.rows.len());
            let words = self.row_caster_meta.len().div_ceil(64);
            let (Some(settled), Some(statics)) = (
                self.settled_pages.get_mut(cascade),
                self.static_pages.get_mut(cascade),
            ) else {
                return;
            };
            settled.clear();
            statics.clear();
            for i in 0..n {
                let row =
                    (self.static_lists[cascade].rows[i] & crate::view::lod::ROW_MASK) as usize;
                let is_static = self
                    .row_caster_meta
                    .get(row)
                    .is_some_and(|meta| meta.static_caster);
                let word = row >> 6;
                let bit = 1u64 << (row & 63);
                if is_static {
                    if statics.len() <= word {
                        statics.resize(words.max(word + 1), 0);
                    }
                    statics[word] |= bit;
                } else if settle {
                    if settled.len() <= word {
                        settled.resize(words.max(word + 1), 0);
                    }
                    settled[word] |= bit;
                }
            }
        }
    };
}
