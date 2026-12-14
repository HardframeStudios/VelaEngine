//! Dense streams keyed by object slot. The scene inserts rows and retires them
//! before recycling a slot. No per-component trait objects.
//!
//! Everything here is public for tools and custom storage walks. Mutating a
//! column directly must keep `sparse[ids[i].slot] == i` and equal lengths.
use crate::scene::Object;
use std::{
    any::{Any, TypeId},
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
};

/// `TypeId` is already a hash: pass its 64 bits through instead of SipHash.
/// Measured on `Scene::get`: 7.1 ns per call with SipHash, 2.9 ns with this.
#[derive(Default, Clone, Copy)]
pub struct TypeIdHasher(pub u64);
impl Hasher for TypeIdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(b);
        }
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}
pub type TypeMap<V> = HashMap<TypeId, V, BuildHasherDefault<TypeIdHasher>>;

/// One boxed [`Column<T>`] per component type, keyed by `TypeId::of::<T>()`.
#[derive(Default)]
pub struct Stores(pub TypeMap<Box<dyn Erased>>);
pub trait Erased: Any {
    fn erase(&mut self, id: Object);
    fn component_name(&self, id: Object) -> Option<&'static str>;
    fn compact(&mut self);
    fn epoch(&self) -> u64;
}

/// Sentinel in [`Column::sparse`] for a slot without a row.
pub const VACANT: u32 = u32::MAX;

pub struct Column<T> {
    /// Slot to dense row, or [`VACANT`].
    pub sparse: Vec<u32>,
    pub ids: Vec<Object>,
    pub values: Vec<T>,
    /// Incremented whenever any entry is inserted, removed, or mutably accessed.
    pub epoch: u64,
    /// Set when `ids` may no longer be ordered by ascending `Object::slot`.
    pub disordered: bool,
}
impl<T> Default for Column<T> {
    fn default() -> Self {
        Self {
            sparse: vec![],
            ids: vec![],
            values: vec![],
            epoch: 0,
            disordered: false,
        }
    }
}
impl<T: 'static> Erased for Column<T> {
    fn component_name(&self, id: Object) -> Option<&'static str> {
        self.index(id).map(|_| std::any::type_name::<T>())
    }
    fn erase(&mut self, id: Object) {
        self.remove(id);
    }
    fn compact(&mut self) {
        self.sort_by_slot();
    }
    fn epoch(&self) -> u64 {
        self.epoch
    }
}
impl<T> Column<T> {
    #[inline]
    pub fn bump_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
    }
    pub fn index(&self, id: Object) -> Option<usize> {
        let i = *self.sparse.get(id.index())? as usize;
        (self.ids.get(i) == Some(&id)).then_some(i)
    }
    pub fn get(&self, id: Object) -> Option<&T> {
        self.values.get(self.index(id)?)
    }
    pub fn get_mut(&mut self, id: Object) -> Option<&mut T> {
        let i = self.index(id)?;
        self.bump_epoch();
        self.values.get_mut(i)
    }
    /// Returns the replaced value. The caller vouches that `id` is live.
    pub fn insert(&mut self, id: Object, value: T) -> Option<T> {
        if let Some(old) = self.get_mut(id) {
            return Some(std::mem::replace(old, value));
        }
        if self.sparse.len() <= id.index() {
            self.sparse.resize(id.index() + 1, VACANT);
        }
        if let Some(last) = self.ids.last()
            && id.slot < last.slot
        {
            self.disordered = true;
        }
        self.sparse[id.index()] = self.ids.len() as u32;
        self.ids.push(id);
        self.values.push(value);
        self.bump_epoch();
        None
    }
    pub fn remove(&mut self, id: Object) -> Option<T> {
        let i = self.index(id)?;
        self.ids.swap_remove(i);
        self.sparse[id.index()] = VACANT;
        if let Some(moved) = self.ids.get(i) {
            self.sparse[moved.index()] = i as u32;
            self.disordered = true;
        }
        self.bump_epoch();
        Some(self.values.swap_remove(i))
    }
    /// Restore deterministic ascending `Object::slot` order in place for sequential
    /// memory access during scene extraction.
    pub fn sort_by_slot(&mut self) {
        let n = self.ids.len();
        if !self.disordered || n <= 1 {
            self.disordered = false;
            return;
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by_key(|&i| self.ids[i].slot);
        for start in 0..n {
            if order[start] == start || order[start] == usize::MAX {
                order[start] = usize::MAX;
                continue;
            }
            let mut cur = start;
            loop {
                let next = order[cur];
                order[cur] = usize::MAX;
                if next == start || next == usize::MAX {
                    break;
                }
                self.ids.swap(cur, next);
                self.values.swap(cur, next);
                cur = next;
            }
        }
        for (row, &id) in self.ids.iter().enumerate() {
            self.sparse[id.index()] = row as u32;
        }
        self.disordered = false;
        self.bump_epoch();
    }
}
impl Stores {
    pub fn component_names(&self, id: Object) -> impl Iterator<Item = &'static str> {
        self.0.values().filter_map(move |c| c.component_name(id))
    }
    pub fn get<T: 'static>(&self) -> Option<&Column<T>> {
        let value: &dyn Any = self.0.get(&TypeId::of::<T>())?.as_ref();
        value.downcast_ref()
    }
    pub fn get_mut<T: 'static>(&mut self) -> Option<&mut Column<T>> {
        let value: &mut dyn Any = self.0.get_mut(&TypeId::of::<T>())?.as_mut();
        value.downcast_mut()
    }
    /// Returns the replaced value. A column stored under a foreign key through
    /// the public map is left alone and the value is dropped.
    pub fn insert<T: 'static>(&mut self, id: Object, value: T) -> Option<T> {
        let col: &mut dyn Any = self
            .0
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::new(Column::<T>::default()))
            .as_mut();
        col.downcast_mut::<Column<T>>()?.insert(id, value)
    }
    pub fn erase(&mut self, id: Object) {
        for col in self.0.values_mut() {
            col.erase(id)
        }
    }
    pub fn compact(&mut self) {
        for col in self.0.values_mut() {
            col.compact()
        }
    }
    /// Sum of all component column mutation epochs (O(number of component types)).
    pub fn epoch(&self) -> u64 {
        self.0
            .values()
            .fold(0u64, |acc, col| acc.wrapping_add(col.epoch()))
    }
}
