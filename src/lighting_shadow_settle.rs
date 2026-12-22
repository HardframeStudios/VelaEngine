macro_rules! lighting_shadow_settle_methods {
    () => {
        /// Whether mesh row `row` was drawn into cascade `cascade`'s current static page.
        #[inline]
        pub fn page_settled(&self, cascade: usize, row: usize) -> bool {
            self.settled_pages
                .get(cascade)
                .and_then(|page| page.get(row >> 6))
                .is_some_and(|word| (word & (1u64 << (row & 63))) != 0)
        }

        /// Drop every baked movable caster and rebuild the static pages that hold one.
        ///
        /// The pages are invalidated directly: `static_revision` may already have been read
        /// for this frame, and a later bump would show the old pose for one more frame.
        pub fn drop_settled_shadows(&mut self) {
            for cascade in 0..self.settled_pages.len() {
                if !self.settled_pages[cascade].is_empty() {
                    self.settled_pages[cascade].clear();
                    self.invalidate_static_page(cascade);
                }
            }
        }

        /// Rebuild one static page without touching the others.
        pub fn invalidate_static_page(&mut self, cascade: usize) {
            #[cfg(feature = "shadow-cache")]
            if let Some(entry) = self.shadow_cache.entries.get_mut(cascade) {
                entry.static_valid = false;
                entry.pending_valid = false;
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

        /// Replace cascade `cascade`'s baked set with the non-static rows just drawn into it.
        #[cfg(feature = "csm")]
        pub fn remember_baked_page(&mut self, cascade: usize) {
            let n = self
                .static_lists
                .get(cascade)
                .map_or(0, |list| list.rows.len());
            let words = self.row_caster_meta.len().div_ceil(64);
            let Some(page) = self.settled_pages.get_mut(cascade) else {
                return;
            };
            page.clear();
            for i in 0..n {
                let row =
                    (self.static_lists[cascade].rows[i] & crate::view::lod::ROW_MASK) as usize;
                if self
                    .row_caster_meta
                    .get(row)
                    .is_some_and(|meta| meta.static_caster)
                {
                    continue;
                }
                let word = row >> 6;
                if page.len() <= word {
                    page.resize(words.max(word + 1), 0);
                }
                page[word] |= 1u64 << (row & 63);
            }
        }
    };
}
