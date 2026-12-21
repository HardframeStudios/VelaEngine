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

        /// Drop every baked movable caster and invalidate static pages if any were baked.
        pub fn drop_settled_shadows(&mut self) {
            if self
                .settled_pages
                .iter()
                .any(|page| page.iter().any(|&word| word != 0))
            {
                for page in &mut self.settled_pages {
                    page.fill(0);
                }
                self.static_revision = self.static_revision.wrapping_add(1);
            }
        }

        /// Forget baked poses that moved, and refresh the dirty-row bitset.
        ///
        /// Returns whether a static page must be rebuilt so the old pose cannot
        /// remain as a ghost. Stationary casters are baked only while a page is
        /// already rebuilding; this never invalidates a page just to capture them.
        pub fn sync_settled_shadows(&mut self, table: &InstanceTable) -> bool {
            if !table.instanced_meta.is_empty() {
                self.drop_settled_shadows();
            }
            let rows = table.len();
            let words = rows.div_ceil(64);
            if self.dirty_caster_bits.len() != words {
                self.dirty_caster_bits.resize(words, 0);
            }
            self.dirty_caster_bits.fill(0);
            let has_fresh_moves = table.incremental_move_sync && table.refreshed > 0;
            if has_fresh_moves {
                for &row in &table.dirty {
                    let row = row as usize;
                    if row < rows {
                        self.dirty_caster_bits[row >> 6] |= 1u64 << (row & 63);
                    }
                }
            }
            let mut changed = false;
            if has_fresh_moves {
                for (cascade, page) in self.settled_pages.iter_mut().enumerate() {
                    for &row in &table.dirty {
                        let row = row as usize;
                        let Some(bits) = page.get_mut(row >> 6) else {
                            continue;
                        };
                        let bit = 1u64 << (row & 63);
                        if (*bits & bit) != 0 {
                            *bits &= !bit;
                            // Do not invalidate unrelated static layers for a moving row.
                            #[cfg(feature = "shadow-cache")]
                            { self.shadow_cache.entries[cascade].static_valid = false; }
                            #[cfg(not(feature = "shadow-cache"))]
                            let _ = cascade;
                            changed = true;
                        }
                    }
                }
            }
            changed
        }

        /// Replace cascade `cascade`'s baked set with the non-static rows just drawn into it.
        #[cfg(feature = "csm")]
        pub fn remember_baked_page(&mut self, cascade: usize) {
            let n = self
                .static_lists
                .get(cascade)
                .map_or(0, |list| list.rows.len());
            let needed_words = self.row_caster_meta.len().div_ceil(64);
            if let Some(page) = self.settled_pages.get_mut(cascade) {
                if page.len() < needed_words {
                    page.resize(needed_words, 0);
                }
                page.fill(0);
            }
            let Some(page) = self.settled_pages.get_mut(cascade) else {
                return;
            };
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
                    page.resize(word + 1, 0);
                }
                page[word] |= 1u64 << (row & 63);
            }
        }
    };
}
