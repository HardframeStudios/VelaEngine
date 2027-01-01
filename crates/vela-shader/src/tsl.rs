//! Preallocated flat-arena Three.js Shading Language (TSL) IR with O(1) hash-consing CSE,
//! dead-node tree shaking, control flow, compute atomics, and direct WGSL code generation.

use crate::{
    contract::{CompiledShader, ShaderContract, Stage, StorageFormat},
    error::ShaderError,
    tsl_wgsl::emit_program_wgsl,
};
use std::{
    borrow::Cow,
    cell::RefCell,
    collections::HashMap,
    hash::{BuildHasherDefault, Hash, Hasher},
};

/// Compact 4-byte index into [`TslArena::nodes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct NodeId(pub u32);

/// WGSL value type carried by a TSL expression node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TslType {
    Bool,
    I32,
    U32,
    F32,
    Vec2F,
    Vec3F,
    Vec4F,
    Vec2U,
    Vec3U,
    Vec4U,
    Vec2I,
    Vec3I,
    Vec4I,
    Mat3F,
    Mat4F,
    Void,
}

impl TslType {
    pub const fn wgsl(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::F32 => "f32",
            Self::Vec2F => "vec2f",
            Self::Vec3F => "vec3f",
            Self::Vec4F => "vec4f",
            Self::Vec2U => "vec2u",
            Self::Vec3U => "vec3u",
            Self::Vec4U => "vec4u",
            Self::Vec2I => "vec2i",
            Self::Vec3I => "vec3i",
            Self::Vec4I => "vec4i",
            Self::Mat3F => "mat3x3f",
            Self::Mat4F => "mat4x4f",
            Self::Void => "",
        }
    }
}

/// Binary arithmetic, bitwise, logical, or comparison operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

impl BinOp {
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Rem => "%",
            Self::BitAnd => "&",
            Self::BitOr => "|",
            Self::BitXor => "^",
            Self::Shl => "<<",
            Self::Shr => ">>",
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::And => "&&",
            Self::Or => "||",
        }
    }
}

/// Unary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Not,
    BitNot,
}

impl UnaryOp {
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Neg => "-",
            Self::Not => "!",
            Self::BitNot => "~",
        }
    }
}

/// Atomic read-modify-write operation on `atomic<u32>` / `atomic<i32>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AtomicOp {
    Add,
    Sub,
    Min,
    Max,
    And,
    Or,
    Xor,
    Exchange,
}

impl AtomicOp {
    pub const fn wgsl(self) -> &'static str {
        match self {
            Self::Add => "atomicAdd",
            Self::Sub => "atomicSub",
            Self::Min => "atomicMin",
            Self::Max => "atomicMax",
            Self::And => "atomicAnd",
            Self::Or => "atomicOr",
            Self::Xor => "atomicXor",
            Self::Exchange => "atomicExchange",
        }
    }
}

/// Expression node stored contiguously inside [`TslArena`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum NodeOp {
    LitBool(bool),
    LitI32(i32),
    LitU32(u32),
    /// Stored as IEEE-754 bits so `Eq` and `Hash` are exact for O(1) hash-consing.
    LitF32(u32),
    /// Named identifier (builtin parameter, local `var`, uniform binding, or struct field).
    Ident(Cow<'static, str>),
    /// Field access `<base>.<field>`.
    Field {
        base: NodeId,
        field: Cow<'static, str>,
    },
    /// Indexing `<base>[<index>]`.
    Index {
        base: NodeId,
        index: NodeId,
    },
    /// Swizzle `<base>.<mask>`.
    Swizzle {
        base: NodeId,
        mask: Cow<'static, str>,
    },
    Unary {
        op: UnaryOp,
        arg: NodeId,
    },
    Binary {
        op: BinOp,
        lhs: NodeId,
        rhs: NodeId,
    },
    /// Builtin or user WGSL function call `<name>(args...)`.
    Call {
        name: Cow<'static, str>,
        args: Vec<NodeId>,
    },
    /// Bitcast `bitcast<ty>(arg)`.
    Bitcast {
        ty: TslType,
        arg: NodeId,
    },
    /// WGSL `select(if_false, if_true, cond)`.
    Select {
        cond: NodeId,
        if_true: NodeId,
        if_false: NodeId,
    },
    /// Atomic load `atomicLoad(&<ptr>)`.
    AtomicLoad {
        ptr: NodeId,
    },
    /// Atomic RMW expression returning previous value.
    AtomicRmw {
        op: AtomicOp,
        ptr: NodeId,
        val: NodeId,
    },
    /// Read from a mutable local variable (`var`).
    ReadVar(u32),
}

/// Arena node combining [`TslType`] and [`NodeOp`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Node {
    pub ty: TslType,
    pub op: NodeOp,
    /// True if pure and eligible for O(1) CSE hash-consing and `let` hoisting.
    pub pure: bool,
}

/// Imperative GPU statement inside an entry-point or control-flow block.
#[derive(Clone, Debug)]
pub enum Stmt {
    /// Declare a mutable local variable `var v{id}: ty = init;`.
    DeclVar {
        var_id: u32,
        name: Cow<'static, str>,
        ty: TslType,
        init: NodeId,
    },
    /// Declare an immutable value snapshot `let name_{id}: ty = init;`.
    DeclLet {
        var_id: u32,
        name: Cow<'static, str>,
        ty: TslType,
        init: NodeId,
    },
    /// Assign `v{var_id} = value;`.
    AssignVar {
        var_id: u32,
        value: NodeId,
    },
    /// Compound `v{var_id} += value;` or `*=`.
    CompoundVar {
        var_id: u32,
        op: BinOp,
        value: NodeId,
    },
    /// Storage buffer write `<target> = <value>;`.
    Store {
        target: NodeId,
        value: NodeId,
    },
    /// `atomicStore(&<target>, <value>);`.
    AtomicStore {
        target: NodeId,
        value: NodeId,
    },
    /// Evaluate expression for side effects (e.g. `textureStore`, `atomicAdd`).
    Expr(NodeId),
    /// Conditional `if cond { then_body } else { else_body }`.
    If {
        cond: NodeId,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    /// Counted loop `for (var i = start; i < end; i += 1) { body }`.
    ForRange {
        iter_var: u32,
        iter_name: Cow<'static, str>,
        ty: TslType,
        start: NodeId,
        end: NodeId,
        body: Vec<Stmt>,
    },
    /// `while` loop whose `cond_stmts` and `cond` execute before every iteration.
    While {
        cond_stmts: Vec<Stmt>,
        cond: NodeId,
        body: Vec<Stmt>,
    },
    Break,
    Continue,
    Discard,
    WorkgroupBarrier,
    StorageBarrier,
    Return(Option<NodeId>),
}

/// WGSL top-level struct or raw helper declaration attached to a TSL program.
#[derive(Clone, Debug)]
pub struct RawDecl {
    pub wgsl: Cow<'static, str>,
}

/// Resource declaration emitted at module scope for a TSL program.
#[derive(Clone, Debug)]
pub struct ResourceDecl {
    pub group: u32,
    pub binding: u32,
    pub name: Cow<'static, str>,
    pub wgsl_decl: Cow<'static, str>,
}

/// Workgroup shared variable declaration.
#[derive(Clone, Debug)]
pub struct WorkgroupDecl {
    pub name: Cow<'static, str>,
    pub wgsl_type: Cow<'static, str>,
}

/// Stage input or output parameter for a TSL entry point.
#[derive(Clone, Debug)]
pub struct EntryIo {
    pub name: Cow<'static, str>,
    pub attr: Cow<'static, str>,
    pub ty: Cow<'static, str>,
    pub value: Option<NodeId>,
}

/// One compiled TSL entry point (vertex, fragment, or compute).
#[derive(Clone, Debug)]
pub struct TslEntry {
    pub name: Cow<'static, str>,
    pub stage: Stage,
    pub invariant_position: bool,
    pub inputs: Vec<EntryIo>,
    pub outputs: Vec<EntryIo>,
    pub stmts: Vec<Stmt>,
}

/// Fast deterministic FNV-1a hasher for O(1) arena hash-consing with zero external crates.
#[derive(Default)]
pub struct FnvHasher(pub u64);

impl Hasher for FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 {
            0xcbf2_9ce4_8422_2325
        } else {
            self.0
        };
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }
}

/// Preallocated flat arena storing TSL expression nodes, CSE deduplication table, and statement stack.
pub struct TslArena {
    pub nodes: Vec<Node>,
    pub cse: HashMap<Node, NodeId, BuildHasherDefault<FnvHasher>>,
    pub decls: Vec<RawDecl>,
    pub resources: Vec<ResourceDecl>,
    pub workgroups: Vec<WorkgroupDecl>,
    pub entries: Vec<TslEntry>,
    pub stmt_stack: Vec<Vec<Stmt>>,
    pub next_var_id: u32,
    pub cse_hits: u32,
    pub error: Option<ShaderError>,
}

impl Default for TslArena {
    fn default() -> Self {
        Self::with_capacity(256)
    }
}

impl TslArena {
    pub fn with_capacity(node_cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(node_cap),
            cse: HashMap::with_capacity_and_hasher(node_cap, BuildHasherDefault::default()),
            decls: Vec::with_capacity(16),
            resources: Vec::with_capacity(16),
            workgroups: Vec::with_capacity(4),
            entries: Vec::with_capacity(4),
            stmt_stack: Vec::with_capacity(8),
            next_var_id: 0,
            cse_hits: 0,
            error: None,
        }
    }

    /// Clear all buffers while retaining heap capacity for zero-allocation reuse across compilations.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.cse.clear();
        self.decls.clear();
        self.resources.clear();
        self.workgroups.clear();
        self.entries.clear();
        self.stmt_stack.clear();
        self.next_var_id = 0;
        self.cse_hits = 0;
        self.error = None;
    }

    /// Intern a pure node via O(1) hash-consing, or append an impure node directly.
    #[inline]
    pub fn intern(&mut self, ty: TslType, op: NodeOp, pure: bool) -> NodeId {
        let node = Node { ty, op, pure };
        if pure {
            use std::collections::hash_map::Entry;
            match self.cse.entry(node) {
                Entry::Occupied(entry) => {
                    self.cse_hits = self.cse_hits.saturating_add(1);
                    *entry.get()
                }
                Entry::Vacant(entry) => {
                    let id = NodeId(self.nodes.len() as u32);
                    let copy = entry.key().clone();
                    entry.insert(id);
                    self.nodes.push(copy);
                    id
                }
            }
        } else {
            let id = NodeId(self.nodes.len() as u32);
            self.nodes.push(node);
            id
        }
    }

    /// Push a statement onto the active block frame.
    #[inline]
    pub fn push_stmt(&mut self, stmt: Stmt) {
        if let Some(top) = self.stmt_stack.last_mut() {
            top.push(stmt);
        }
    }

    /// Allocate a fresh mutable local variable ID.
    #[inline]
    pub fn alloc_var_id(&mut self) -> u32 {
        let id = self.next_var_id;
        self.next_var_id = self.next_var_id.saturating_add(1);
        id
    }

    /// Register a raw WGSL struct or helper function (`wgsl_fn`).
    pub fn add_raw_decl(&mut self, wgsl: impl Into<Cow<'static, str>>) {
        let wgsl = wgsl.into();
        if !self.decls.iter().any(|d| d.wgsl == wgsl) {
            self.decls.push(RawDecl { wgsl });
        }
    }

    /// Register a `@group(G) @binding(B)` resource declaration (deduplicated by `(group, binding)`).
    pub fn add_resource(
        &mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        wgsl_decl: impl Into<Cow<'static, str>>,
    ) {
        if !self
            .resources
            .iter()
            .any(|r| r.group == group && r.binding == binding)
        {
            self.resources.push(ResourceDecl {
                group,
                binding,
                name: name.into(),
                wgsl_decl: wgsl_decl.into(),
            });
        }
    }

    /// Register a `var<workgroup>` shared declaration.
    pub fn add_workgroup(
        &mut self,
        name: impl Into<Cow<'static, str>>,
        wgsl_type: impl Into<Cow<'static, str>>,
    ) {
        let name = name.into();
        if !self.workgroups.iter().any(|w| w.name == name) {
            self.workgroups.push(WorkgroupDecl {
                name,
                wgsl_type: wgsl_type.into(),
            });
        }
    }
}

thread_local! {
    pub static ACTIVE_ARENA: RefCell<TslArena> = RefCell::new(TslArena::with_capacity(256));
}

/// Access the thread-local active [`TslArena`].
#[inline]
pub fn with_arena<R>(f: impl FnOnce(&mut TslArena) -> R) -> R {
    ACTIVE_ARENA.with(|cell| {
        let mut guard = cell.borrow_mut();
        f(&mut guard)
    })
}

/// High-level TSL program builder invoked inside [`compile`].
pub struct TslProgram;

impl TslProgram {
    /// Emit a raw WGSL struct or helper function into the module (`wgslFn` equivalent).
    pub fn wgsl_decl(&mut self, wgsl: impl Into<Cow<'static, str>>) {
        with_arena(|a| a.add_raw_decl(wgsl));
    }

    /// Declare a uniform buffer binding `@group(G) @binding(B) var<uniform> name: ty;`.
    pub fn uniform_struct(
        &mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        wgsl_type: impl Into<Cow<'static, str>>,
    ) -> UniformRef {
        let name = name.into();
        let wgsl_type = wgsl_type.into();
        let decl = format!("@group({group}) @binding({binding}) var<uniform> {name}: {wgsl_type};");
        with_arena(|a| a.add_resource(group, binding, name.clone(), decl));
        let id = with_arena(|a| a.intern(TslType::Void, NodeOp::Ident(name.clone()), true));
        UniformRef { id, name }
    }

    /// Declare a read-only storage array `@group(G) @binding(B) var<storage, read> name: array<elem>;`.
    pub fn storage_ro(
        &mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        elem_wgsl: impl Into<Cow<'static, str>>,
    ) -> StorageRef {
        let name = name.into();
        let elem = elem_wgsl.into();
        let decl = format!(
            "@group({group}) @binding({binding}) var<storage, read> {name}: array<{elem}>;"
        );
        with_arena(|a| a.add_resource(group, binding, name.clone(), decl));
        let id = with_arena(|a| a.intern(TslType::Void, NodeOp::Ident(name.clone()), true));
        StorageRef { id, name }
    }

    /// Declare a read-write storage array `@group(G) @binding(B) var<storage, read_write> name: array<elem>;`.
    pub fn storage_rw(
        &mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        elem_wgsl: impl Into<Cow<'static, str>>,
    ) -> StorageRef {
        let name = name.into();
        let elem = elem_wgsl.into();
        let decl = format!(
            "@group({group}) @binding({binding}) var<storage, read_write> {name}: array<{elem}>;"
        );
        with_arena(|a| a.add_resource(group, binding, name.clone(), decl));
        let id = with_arena(|a| a.intern(TslType::Void, NodeOp::Ident(name.clone()), true));
        StorageRef { id, name }
    }

    /// Declare a sampled `texture_2d<f32>` binding.
    pub fn texture_2d(
        &mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
    ) -> TextureRef {
        let name = name.into();
        let decl = format!("@group({group}) @binding({binding}) var {name}: texture_2d<f32>;");
        with_arena(|a| a.add_resource(group, binding, name.clone(), decl));
        let id = with_arena(|a| a.intern(TslType::Void, NodeOp::Ident(name.clone()), true));
        TextureRef { id, name }
    }

    /// Declare a sampled `texture_3d<f32>` binding.
    pub fn texture_3d(
        &mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
    ) -> TextureRef {
        let name = name.into();
        let decl = format!("@group({group}) @binding({binding}) var {name}: texture_3d<f32>;");
        with_arena(|a| a.add_resource(group, binding, name.clone(), decl));
        let id = with_arena(|a| a.intern(TslType::Void, NodeOp::Ident(name.clone()), true));
        TextureRef { id, name }
    }

    /// Declare a `texture_depth_2d` binding.
    pub fn depth_texture_2d(
        &mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
    ) -> TextureRef {
        let name = name.into();
        let decl = format!("@group({group}) @binding({binding}) var {name}: texture_depth_2d;");
        with_arena(|a| a.add_resource(group, binding, name.clone(), decl));
        let id = with_arena(|a| a.intern(TslType::Void, NodeOp::Ident(name.clone()), true));
        TextureRef { id, name }
    }

    /// Declare a write-only `texture_storage_2d<format, write>` binding.
    pub fn storage_texture_2d(
        &mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        format: StorageFormat,
    ) -> TextureRef {
        let name = name.into();
        let fmt = format.wgsl_name();
        let decl = format!(
            "@group({group}) @binding({binding}) var {name}: texture_storage_2d<{fmt}, write>;"
        );
        with_arena(|a| a.add_resource(group, binding, name.clone(), decl));
        let id = with_arena(|a| a.intern(TslType::Void, NodeOp::Ident(name.clone()), true));
        TextureRef { id, name }
    }

    /// Declare a write-only `texture_storage_3d<format, write>` binding.
    pub fn storage_texture_3d(
        &mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        format: StorageFormat,
    ) -> TextureRef {
        let name = name.into();
        let fmt = format.wgsl_name();
        let decl = format!(
            "@group({group}) @binding({binding}) var {name}: texture_storage_3d<{fmt}, write>;"
        );
        with_arena(|a| a.add_resource(group, binding, name.clone(), decl));
        let id = with_arena(|a| a.intern(TslType::Void, NodeOp::Ident(name.clone()), true));
        TextureRef { id, name }
    }

    /// Declare a filtering `sampler` binding.
    pub fn sampler(
        &mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
    ) -> SamplerRef {
        let name = name.into();
        let decl = format!("@group({group}) @binding({binding}) var {name}: sampler;");
        with_arena(|a| a.add_resource(group, binding, name.clone(), decl));
        let id = with_arena(|a| a.intern(TslType::Void, NodeOp::Ident(name.clone()), true));
        SamplerRef { id, name }
    }

    /// Declare a `sampler_comparison` binding.
    pub fn comparison_sampler(
        &mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
    ) -> SamplerRef {
        let name = name.into();
        let decl = format!("@group({group}) @binding({binding}) var {name}: sampler_comparison;");
        with_arena(|a| a.add_resource(group, binding, name.clone(), decl));
        let id = with_arena(|a| a.intern(TslType::Void, NodeOp::Ident(name.clone()), true));
        SamplerRef { id, name }
    }

    /// Declare a `var<workgroup> name: wgsl_type;` shared variable.
    pub fn workgroup_var(
        &mut self,
        name: impl Into<Cow<'static, str>>,
        wgsl_type: impl Into<Cow<'static, str>>,
    ) -> NodeId {
        let name = name.into();
        with_arena(|a| a.add_workgroup(name.clone(), wgsl_type));
        with_arena(|a| a.intern(TslType::Void, NodeOp::Ident(name), false))
    }

    /// Define a `@compute @workgroup_size(...)` entry point.
    pub fn compute(
        &mut self,
        name: impl Into<Cow<'static, str>>,
        workgroup: [u32; 3],
        build: impl FnOnce(&mut EntryBuilder),
    ) {
        self.add_entry(name.into(), Stage::Compute(workgroup), false, build);
    }

    /// Define a `@vertex` entry point.
    pub fn vertex(
        &mut self,
        name: impl Into<Cow<'static, str>>,
        invariant_position: bool,
        build: impl FnOnce(&mut EntryBuilder),
    ) {
        self.add_entry(name.into(), Stage::Vertex, invariant_position, build);
    }

    /// Define a `@fragment` entry point.
    pub fn fragment(
        &mut self,
        name: impl Into<Cow<'static, str>>,
        build: impl FnOnce(&mut EntryBuilder),
    ) {
        self.add_entry(name.into(), Stage::Fragment, false, build);
    }

    pub fn add_entry(
        &mut self,
        name: Cow<'static, str>,
        stage: Stage,
        invariant_position: bool,
        build: impl FnOnce(&mut EntryBuilder),
    ) {
        with_arena(|a| {
            // Reset CSE table between entry points so `let` hoists stay scoped inside each entry.
            a.cse.clear();
            a.stmt_stack.push(Vec::with_capacity(32));
        });
        let mut builder = EntryBuilder {
            inputs: Vec::with_capacity(8),
            outputs: Vec::with_capacity(8),
        };
        build(&mut builder);
        let stmts = with_arena(|a| a.stmt_stack.pop().unwrap_or_default());
        with_arena(|a| {
            a.entries.push(TslEntry {
                name,
                stage,
                invariant_position,
                inputs: builder.inputs,
                outputs: builder.outputs,
                stmts,
            });
        });
    }
}

/// Handle to a declared uniform struct binding.
#[derive(Clone, Debug)]
pub struct UniformRef {
    pub id: NodeId,
    pub name: Cow<'static, str>,
}

/// Handle to a declared storage buffer array binding.
#[derive(Clone, Debug)]
pub struct StorageRef {
    pub id: NodeId,
    pub name: Cow<'static, str>,
}

/// Handle to a declared texture binding.
#[derive(Clone, Debug)]
pub struct TextureRef {
    pub id: NodeId,
    pub name: Cow<'static, str>,
}

/// Handle to a declared sampler binding.
#[derive(Clone, Debug)]
pub struct SamplerRef {
    pub id: NodeId,
    pub name: Cow<'static, str>,
}

/// Entry-point input/output builder passed into [`TslProgram::vertex`], `fragment`, and `compute`.
pub struct EntryBuilder {
    pub inputs: Vec<EntryIo>,
    pub outputs: Vec<EntryIo>,
}

impl EntryBuilder {
    pub fn builtin_input(
        &mut self,
        builtin: &'static str,
        name: &'static str,
        ty: TslType,
    ) -> NodeId {
        self.inputs.push(EntryIo {
            name: Cow::Borrowed(name),
            attr: Cow::Owned(format!("@builtin({builtin})")),
            ty: Cow::Borrowed(ty.wgsl()),
            value: None,
        });
        with_arena(|a| a.intern(ty, NodeOp::Ident(Cow::Borrowed(name)), true))
    }

    pub fn location_input(
        &mut self,
        location: u32,
        name: &'static str,
        ty: TslType,
        flat: bool,
    ) -> NodeId {
        let attr = if flat {
            format!("@location({location}) @interpolate(flat)")
        } else {
            format!("@location({location})")
        };
        self.inputs.push(EntryIo {
            name: Cow::Borrowed(name),
            attr: Cow::Owned(attr),
            ty: Cow::Borrowed(ty.wgsl()),
            value: None,
        });
        with_arena(|a| a.intern(ty, NodeOp::Ident(Cow::Borrowed(name)), true))
    }

    pub fn output_position(&mut self, clip: NodeId, invariant: bool) {
        let attr = if invariant {
            "@invariant @builtin(position)"
        } else {
            "@builtin(position)"
        };
        self.outputs.push(EntryIo {
            name: Cow::Borrowed("clip_pos"),
            attr: Cow::Borrowed(attr),
            ty: Cow::Borrowed("vec4f"),
            value: Some(clip),
        });
    }

    pub fn output_location(
        &mut self,
        location: u32,
        name: &'static str,
        ty: TslType,
        val: NodeId,
        flat: bool,
    ) {
        let attr = if flat {
            format!("@location({location}) @interpolate(flat)")
        } else {
            format!("@location({location})")
        };
        self.outputs.push(EntryIo {
            name: Cow::Borrowed(name),
            attr: Cow::Owned(attr),
            ty: Cow::Borrowed(ty.wgsl()),
            value: Some(val),
        });
    }

    pub fn output_frag_depth(&mut self, depth: NodeId) {
        self.outputs.push(EntryIo {
            name: Cow::Borrowed("frag_depth"),
            attr: Cow::Borrowed("@builtin(frag_depth)"),
            ty: Cow::Borrowed("f32"),
            value: Some(depth),
        });
    }
}

/// Compile a TSL shader program against `contract` into a validated WGSL [`CompiledShader`].
pub fn compile(
    contract: ShaderContract,
    build: impl FnOnce(&mut TslProgram),
) -> Result<CompiledShader, ShaderError> {
    with_arena(TslArena::clear);
    let mut prog = TslProgram;
    build(&mut prog);
    let wgsl = with_arena(|arena| {
        if let Some(err) = arena.error.take() {
            return Err(err);
        }
        emit_program_wgsl(arena, &contract)
    })?;
    #[cfg(feature = "glsl")]
    let layouts = {
        let module = contract.validate_wgsl_module(&wgsl)?;
        crate::reflect::reflect_module_blocks(&module)
    };
    #[cfg(not(feature = "glsl"))]
    let layouts = {
        contract.validate_wgsl(&wgsl)?;
        Vec::new()
    };
    Ok(CompiledShader {
        contract,
        wgsl: Cow::Owned(wgsl),
        included_files: Vec::new(),
        layouts,
    })
}

/// Return how many hash-consing CSE deduplications occurred in the most recent [`compile`] call.
pub fn last_cse_hits() -> u32 {
    with_arena(|a| a.cse_hits)
}
