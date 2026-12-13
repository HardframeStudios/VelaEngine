//! Dense streams keyed by object slot. Only the scene can insert rows, and
//! retires them before recycling a slot. No per-component trait objects.
use crate::scene::Object;
use std::{
    any::{Any, TypeId},
    collections::HashMap,
};

#[derive(Default)]
pub(crate) struct Stores(HashMap<TypeId, Box<dyn Erased>>);
trait Erased: Any {
    fn erase(&mut self, id: Object);
}

pub(crate) struct Column<T> {
    sparse: Vec<u32>,
    pub ids: Vec<Object>,
    pub values: Vec<T>,
}
impl<T: 'static> Erased for Column<T> {
    fn erase(&mut self, id: Object) {
        self.remove(id);
    }
}
impl<T> Column<T> {
    fn index(&self, id: Object) -> Option<usize> {
        let i = *self.sparse.get(id.index())? as usize;
        (self.ids.get(i) == Some(&id)).then_some(i)
    }
    pub fn get(&self, id: Object) -> Option<&T> {
        self.index(id).map(|i| &self.values[i])
    }
    pub fn get_mut(&mut self, id: Object) -> Option<&mut T> {
        self.index(id).map(|i| &mut self.values[i])
    }
    pub fn insert(&mut self, id: Object, value: T) -> Option<T> {
        if let Some(old) = self.get_mut(id) {
            return Some(std::mem::replace(old, value));
        }
        if self.sparse.len() <= id.index() {
            self.sparse.resize(id.index() + 1, u32::MAX);
        }
        self.sparse[id.index()] = self.ids.len() as u32;
        self.ids.push(id);
        self.values.push(value);
        None
    }
    pub fn remove(&mut self, id: Object) -> Option<T> {
        let i = self.index(id)?;
        self.ids.swap_remove(i);
        self.sparse[id.index()] = u32::MAX;
        if let Some(moved) = self.ids.get(i) {
            self.sparse[moved.index()] = i as u32;
        }
        Some(self.values.swap_remove(i))
    }
}
impl Stores {
    pub fn get<T: 'static>(&self) -> Option<&Column<T>> {
        let value: &dyn Any = self.0.get(&TypeId::of::<T>())?.as_ref();
        value.downcast_ref()
    }
    pub fn get_mut<T: 'static>(&mut self) -> Option<&mut Column<T>> {
        let value: &mut dyn Any = self.0.get_mut(&TypeId::of::<T>())?.as_mut();
        value.downcast_mut()
    }
    pub fn insert<T: 'static>(&mut self, id: Object, value: T) -> Option<T> {
        let col: &mut dyn Any = self
            .0
            .entry(TypeId::of::<T>())
            .or_insert_with(|| {
                Box::new(Column::<T> {
                    sparse: vec![],
                    ids: vec![],
                    values: vec![],
                })
            })
            .as_mut();
        col.downcast_mut::<Column<T>>().unwrap().insert(id, value)
    }
    pub fn erase(&mut self, id: Object) {
        for col in self.0.values_mut() {
            col.erase(id)
        }
    }
}
