//! TSL control flow (`if_`, `loop_range`, `while_`), GPU barriers, typed storage/uniform/texture
//! resource accessors, atomics, and typed `EntryBuilder` stage input helpers.

use crate::{
    tsl::{
        AtomicOp, EntryBuilder, NodeId, NodeOp, SamplerRef, Stmt, StorageRef, TextureRef, TslType,
        UniformRef, with_arena,
    },
    tsl_ops::{
        Bool, Float, IVec2Node, IVec3Node, Int, TslValue, UVec2Node, UVec3Node, Uint, Vec2Node,
        Vec3Node, Vec4Node, call_pure,
    },
};
use std::borrow::Cow;

// --- Control Flow & Barriers ---

/// Conditional GPU branch (`If` in Three.js TSL).
pub fn if_(cond: Bool, then_fn: impl FnOnce()) -> ElseBuilder {
    with_arena(|a| a.stmt_stack.push(Vec::with_capacity(8)));
    then_fn();
    let then_body = with_arena(|a| a.stmt_stack.pop().unwrap_or_default());
    let stmt_idx = with_arena(|a| {
        let idx = a.stmt_stack.last().map_or(0, Vec::len);
        a.push_stmt(Stmt::If {
            cond: cond.0,
            then_body,
            else_body: Vec::new(),
        });
        idx
    });
    ElseBuilder { stmt_idx }
}

/// Fluent `.else_(|| { ... })` continuation returned by [`if_`].
pub struct ElseBuilder {
    pub stmt_idx: usize,
}

impl ElseBuilder {
    pub fn else_(self, else_fn: impl FnOnce()) {
        with_arena(|a| a.stmt_stack.push(Vec::with_capacity(8)));
        else_fn();
        let else_body = with_arena(|a| a.stmt_stack.pop().unwrap_or_default());
        with_arena(|a| {
            if let Some(frame) = a.stmt_stack.last_mut()
                && let Some(Stmt::If {
                    else_body: slot, ..
                }) = frame.get_mut(self.stmt_idx)
            {
                *slot = else_body;
            }
        });
    }
}

/// Counted `u32` GPU loop `for (var i = start; i < end; i = i + 1u)` (`Loop` in Three.js TSL).
pub fn loop_range(start: Uint, end: Uint, body_fn: impl FnOnce(Uint)) {
    let iter_var = with_arena(|a| {
        let id = a.alloc_var_id();
        a.stmt_stack.push(Vec::with_capacity(8));
        id
    });
    let idx_expr = Uint(with_arena(|a| {
        a.intern(TslType::U32, NodeOp::ReadVar(iter_var), false)
    }));
    body_fn(idx_expr);
    let body = with_arena(|a| a.stmt_stack.pop().unwrap_or_default());
    with_arena(|a| {
        a.push_stmt(Stmt::ForRange {
            iter_var,
            iter_name: Cow::Borrowed("i"),
            ty: TslType::U32,
            start: start.0,
            end: end.0,
            body,
        });
    });
}

/// GPU `while` loop whose condition closure is re-evaluated before every iteration
/// (including `Var::get`, storage loads, atomics, and `wgsl_call` helpers).
pub fn while_(cond_fn: impl FnOnce() -> Bool, body_fn: impl FnOnce()) {
    with_arena(|a| a.stmt_stack.push(Vec::with_capacity(8)));
    let cond = cond_fn();
    let cond_stmts = with_arena(|a| a.stmt_stack.pop().unwrap_or_default());
    with_arena(|a| a.stmt_stack.push(Vec::with_capacity(8)));
    body_fn();
    let body = with_arena(|a| a.stmt_stack.pop().unwrap_or_default());
    with_arena(|a| {
        a.push_stmt(Stmt::While {
            cond_stmts,
            cond: cond.0,
            body,
        });
    });
}

#[inline]
pub fn break_() {
    with_arena(|a| a.push_stmt(Stmt::Break));
}

#[inline]
pub fn continue_() {
    with_arena(|a| a.push_stmt(Stmt::Continue));
}

#[inline]
pub fn discard() {
    with_arena(|a| a.push_stmt(Stmt::Discard));
}

#[inline]
pub fn return_void() {
    with_arena(|a| a.push_stmt(Stmt::Return(None)));
}

#[inline]
pub fn workgroup_barrier() {
    with_arena(|a| a.push_stmt(Stmt::WorkgroupBarrier));
}

#[inline]
pub fn storage_barrier() {
    with_arena(|a| a.push_stmt(Stmt::StorageBarrier));
}

// --- Resource & Texture Accessors ---

impl UniformRef {
    #[inline]
    pub fn field<T: TslValue>(&self, field: &'static str) -> T {
        let id = with_arena(|a| {
            a.intern(
                T::TY,
                NodeOp::Field {
                    base: self.id,
                    field: Cow::Borrowed(field),
                },
                true,
            )
        });
        T::from_id(id)
    }
}

/// Bind an expression into an immutable `let` snapshot at the builder's current program point.
/// No `Var` is exposed for this binding, so dependent pure expressions can share it.
pub fn snapshot_named<T: TslValue>(name: &'static str, init: NodeId) -> T {
    let id = with_arena(|a| {
        let var_id = a.alloc_var_id();
        a.push_stmt(Stmt::DeclLet {
            var_id,
            name: Cow::Borrowed(name),
            ty: T::TY,
            init,
        });
        a.intern(T::TY, NodeOp::ReadVar(var_id), true)
    });
    T::from_id(id)
}

/// Bind a mutable resource read at the builder's current program point.
/// No `Var` is exposed for this binding, so dependent expressions can share it.
pub fn snapshot<T: TslValue>(init: NodeId) -> T {
    snapshot_named("load", init)
}

impl StorageRef {
    #[inline]
    pub fn at_node(&self, index: Uint) -> NodeId {
        with_arena(|a| {
            a.intern(
                TslType::Void,
                NodeOp::Index {
                    base: self.id,
                    index: index.0,
                },
                false,
            )
        })
    }

    #[inline]
    pub fn load<T: TslValue>(&self, index: Uint) -> T {
        let id = with_arena(|a| {
            a.intern(
                T::TY,
                NodeOp::Index {
                    base: self.id,
                    index: index.0,
                },
                false,
            )
        });
        snapshot(id)
    }

    #[inline]
    pub fn store<T: TslValue>(&self, index: Uint, value: T) {
        let target = self.at_node(index);
        with_arena(|a| {
            a.push_stmt(Stmt::Store {
                target,
                value: value.id(),
            });
        });
    }

    #[inline]
    pub fn field_of<T: TslValue>(&self, index: Uint, field: &'static str) -> T {
        let elem = self.at_node(index);
        let id = with_arena(|a| {
            a.intern(
                T::TY,
                NodeOp::Field {
                    base: elem,
                    field: Cow::Borrowed(field),
                },
                false,
            )
        });
        snapshot(id)
    }

    #[inline]
    pub fn atomic_load(&self, index: Uint) -> Uint {
        let ptr = self.at_node(index);
        snapshot(with_arena(|a| {
            a.intern(TslType::U32, NodeOp::AtomicLoad { ptr }, false)
        }))
    }

    #[inline]
    pub fn atomic_store(&self, index: Uint, value: Uint) {
        let target = self.at_node(index);
        with_arena(|a| {
            a.push_stmt(Stmt::AtomicStore {
                target,
                value: value.0,
            });
        });
    }

    #[inline]
    pub fn atomic_op(&self, op: AtomicOp, index: Uint, value: Uint) -> Uint {
        let ptr = self.at_node(index);
        // one statement per builder call, so the operation runs exactly
        // once whether its result is used zero, one or many times.
        snapshot(with_arena(|a| {
            a.intern(
                TslType::U32,
                NodeOp::AtomicRmw {
                    op,
                    ptr,
                    val: value.0,
                },
                false,
            )
        }))
    }

    #[inline]
    pub fn atomic_add(&self, index: Uint, value: Uint) -> Uint {
        self.atomic_op(AtomicOp::Add, index, value)
    }

    #[inline]
    pub fn atomic_max(&self, index: Uint, value: Uint) -> Uint {
        self.atomic_op(AtomicOp::Max, index, value)
    }

    #[inline]
    pub fn atomic_min(&self, index: Uint, value: Uint) -> Uint {
        self.atomic_op(AtomicOp::Min, index, value)
    }
}

impl TextureRef {
    #[inline]
    pub fn sample_level(&self, samp: &SamplerRef, uv: Vec2Node, lod: Float) -> Vec4Node {
        call_pure("textureSampleLevel", &[self.id, samp.id, uv.0, lod.0])
    }

    #[inline]
    pub fn sample_3d_lod(&self, samp: &SamplerRef, uvw: Vec3Node, lod: Float) -> Vec4Node {
        call_pure("textureSampleLevel", &[self.id, samp.id, uvw.0, lod.0])
    }

    #[inline]
    pub fn sample_compare_level(
        &self,
        cmp_samp: &SamplerRef,
        uv: Vec2Node,
        depth_ref: Float,
    ) -> Float {
        call_pure(
            "textureSampleCompareLevel",
            &[self.id, cmp_samp.id, uv.0, depth_ref.0],
        )
    }

    #[inline]
    pub fn load(&self, coord: IVec2Node, level: Int) -> Vec4Node {
        snapshot(call_pure::<Vec4Node>("textureLoad", &[self.id, coord.0, level.0]).0)
    }

    #[inline]
    pub fn load_3d(&self, coord: IVec3Node, level: Int) -> Vec4Node {
        snapshot(call_pure::<Vec4Node>("textureLoad", &[self.id, coord.0, level.0]).0)
    }

    #[inline]
    pub fn store_texel(&self, coord: IVec2Node, val: Vec4Node) {
        let expr = with_arena(|a| {
            a.intern(
                TslType::Void,
                NodeOp::Call {
                    name: Cow::Borrowed("textureStore"),
                    args: vec![self.id, coord.0, val.0],
                },
                false,
            )
        });
        with_arena(|a| a.push_stmt(Stmt::Expr(expr)));
    }

    #[inline]
    pub fn store_texel_3d(&self, coord: IVec3Node, val: Vec4Node) {
        let expr = with_arena(|a| {
            a.intern(
                TslType::Void,
                NodeOp::Call {
                    name: Cow::Borrowed("textureStore"),
                    args: vec![self.id, coord.0, val.0],
                },
                false,
            )
        });
        with_arena(|a| a.push_stmt(Stmt::Expr(expr)));
    }

    #[inline]
    pub fn dimensions(&self) -> UVec2Node {
        call_pure("textureDimensions", &[self.id])
    }

    #[inline]
    pub fn dimensions_3d(&self) -> UVec3Node {
        call_pure("textureDimensions", &[self.id])
    }
}

// --- Typed EntryBuilder Stage Builtin Helpers ---

impl EntryBuilder {
    #[inline]
    pub fn global_invocation_id(&mut self) -> UVec3Node {
        UVec3Node(self.builtin_input("global_invocation_id", "gid", TslType::Vec3U))
    }

    #[inline]
    pub fn local_invocation_index(&mut self) -> Uint {
        Uint(self.builtin_input("local_invocation_index", "lid", TslType::U32))
    }

    #[inline]
    pub fn workgroup_id(&mut self) -> UVec3Node {
        UVec3Node(self.builtin_input("workgroup_id", "wgid", TslType::Vec3U))
    }

    #[inline]
    pub fn vertex_index(&mut self) -> Uint {
        Uint(self.builtin_input("vertex_index", "vid", TslType::U32))
    }

    #[inline]
    pub fn instance_index(&mut self) -> Uint {
        Uint(self.builtin_input("instance_index", "iid", TslType::U32))
    }

    #[inline]
    pub fn frag_coord(&mut self) -> Vec4Node {
        Vec4Node(self.builtin_input("position", "frag_pos", TslType::Vec4F))
    }

    #[inline]
    pub fn attr_vec3(&mut self, location: u32, name: &'static str) -> Vec3Node {
        Vec3Node(self.location_input(location, name, TslType::Vec3F, false))
    }

    #[inline]
    pub fn attr_vec4(&mut self, location: u32, name: &'static str) -> Vec4Node {
        Vec4Node(self.location_input(location, name, TslType::Vec4F, false))
    }

    #[inline]
    pub fn attr_u32(&mut self, location: u32, name: &'static str) -> Uint {
        Uint(self.location_input(location, name, TslType::U32, true))
    }

    #[inline]
    pub fn varying_vec3(&mut self, location: u32, name: &'static str) -> Vec3Node {
        Vec3Node(self.location_input(location, name, TslType::Vec3F, false))
    }

    #[inline]
    pub fn varying_flat_vec4(&mut self, location: u32, name: &'static str) -> Vec4Node {
        Vec4Node(self.location_input(location, name, TslType::Vec4F, true))
    }

    #[inline]
    pub fn varying_flat_u32(&mut self, location: u32, name: &'static str) -> Uint {
        Uint(self.location_input(location, name, TslType::U32, true))
    }
}
