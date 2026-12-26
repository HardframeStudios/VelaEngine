//! Strongly-typed 4-byte `Copy` TSL expression handles, Three.js-style fluent math/swizzle
//! methods, Rust operator overloading, control flow (`if_`, `loop_range`, `while_`),
//! mutable `Var<T>`, resource accessors, textures, and compute atomics.

use crate::tsl::{BinOp, NodeId, NodeOp, Stmt, TslType, UnaryOp, with_arena};
use crate::tsl_ctrl::snapshot_named;
pub use crate::tsl_ctrl::{
    ElseBuilder, break_, continue_, discard, if_, loop_range, return_void, storage_barrier, while_,
    workgroup_barrier,
};
use std::{
    borrow::Cow,
    marker::PhantomData,
    ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Rem, Shl, Shr, Sub},
};

/// Marker trait implemented by all strongly-typed 4-byte `Copy` TSL expression wrappers.
pub trait TslValue: Copy {
    const TY: TslType;
    fn id(self) -> NodeId;
    fn from_id(id: NodeId) -> Self;
}

macro_rules! define_tsl_handle {
    ($name:ident, $ty:expr) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(transparent)]
        pub struct $name(pub NodeId);

        impl TslValue for $name {
            const TY: TslType = $ty;
            #[inline]
            fn id(self) -> NodeId {
                self.0
            }
            #[inline]
            fn from_id(id: NodeId) -> Self {
                Self(id)
            }
        }

        impl $name {
            #[inline]
            pub fn to_var(self) -> Var<Self> {
                self.to_var_named("v")
            }

            #[inline]
            pub fn to_var_named(self, name: &'static str) -> Var<Self> {
                let var_id = with_arena(|a| {
                    let id = a.alloc_var_id();
                    a.push_stmt(Stmt::DeclVar {
                        var_id: id,
                        name: Cow::Borrowed(name),
                        ty: Self::TY,
                        init: self.0,
                    });
                    id
                });
                Var {
                    var_id,
                    _marker: PhantomData,
                }
            }

            #[inline]
            pub fn eq(self, rhs: Self) -> Bool {
                bin_op(TslType::Bool, BinOp::Eq, self.0, rhs.0)
            }

            #[inline]
            pub fn ne(self, rhs: Self) -> Bool {
                bin_op(TslType::Bool, BinOp::Ne, self.0, rhs.0)
            }
        }
    };
}

define_tsl_handle!(Bool, TslType::Bool);
define_tsl_handle!(Int, TslType::I32);
define_tsl_handle!(Uint, TslType::U32);
define_tsl_handle!(Float, TslType::F32);
define_tsl_handle!(Vec2Node, TslType::Vec2F);
define_tsl_handle!(Vec3Node, TslType::Vec3F);
define_tsl_handle!(Vec4Node, TslType::Vec4F);
define_tsl_handle!(UVec2Node, TslType::Vec2U);
define_tsl_handle!(UVec3Node, TslType::Vec3U);
define_tsl_handle!(UVec4Node, TslType::Vec4U);
define_tsl_handle!(IVec2Node, TslType::Vec2I);
define_tsl_handle!(IVec3Node, TslType::Vec3I);
define_tsl_handle!(IVec4Node, TslType::Vec4I);
define_tsl_handle!(Mat3Node, TslType::Mat3F);
define_tsl_handle!(Mat4Node, TslType::Mat4F);

/// Mutable WGSL `var` local handle (`.to_var()` / `.assign()` / `.add_assign()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Var<T: TslValue> {
    pub var_id: u32,
    pub _marker: PhantomData<T>,
}

impl<T: TslValue> Var<T> {
    /// The value the variable has here. Later assignments do not change it.
    #[inline]
    pub fn get(self) -> T {
        snapshot_named(
            "get",
            with_arena(|a| a.intern(T::TY, NodeOp::ReadVar(self.var_id), false)),
        )
    }

    #[inline]
    pub fn assign(self, value: T) {
        with_arena(|a| {
            a.push_stmt(Stmt::AssignVar {
                var_id: self.var_id,
                value: value.id(),
            });
        });
    }

    #[inline]
    pub fn add_assign(self, value: T) {
        with_arena(|a| {
            a.push_stmt(Stmt::CompoundVar {
                var_id: self.var_id,
                op: BinOp::Add,
                value: value.id(),
            });
        });
    }

    #[inline]
    pub fn mul_assign(self, value: T) {
        with_arena(|a| {
            a.push_stmt(Stmt::CompoundVar {
                var_id: self.var_id,
                op: BinOp::Mul,
                value: value.id(),
            });
        });
    }
}

#[inline]
pub fn bin_op<R: TslValue>(ty: TslType, op: BinOp, lhs: NodeId, rhs: NodeId) -> R {
    let id = with_arena(|a| a.intern(ty, NodeOp::Binary { op, lhs, rhs }, true));
    R::from_id(id)
}

#[inline]
pub fn unary_op<R: TslValue>(ty: TslType, op: UnaryOp, arg: NodeId) -> R {
    let id = with_arena(|a| a.intern(ty, NodeOp::Unary { op, arg }, true));
    R::from_id(id)
}

#[inline]
pub fn call_pure<R: TslValue>(name: &'static str, args: &[NodeId]) -> R {
    let id = with_arena(|a| {
        a.intern(
            R::TY,
            NodeOp::Call {
                name: Cow::Borrowed(name),
                args: args.to_vec(),
            },
            true,
        )
    });
    R::from_id(id)
}

/// Invoke a raw WGSL helper function registered via [`crate::tsl::TslProgram::wgsl_decl`] (`wgslFn`).
/// It runs exactly once, here, so the helper may read and write storage and private variables.
#[inline]
pub fn wgsl_call<R: TslValue>(name: impl Into<Cow<'static, str>>, args: &[NodeId]) -> R {
    snapshot_named(
        "call",
        with_arena(|a| {
            a.intern(
                R::TY,
                NodeOp::Call {
                    name: name.into(),
                    args: args.to_vec(),
                },
                false,
            )
        }),
    )
}

/// [`wgsl_call`] for a helper whose result depends only on its arguments and read-only bindings.
/// Equal calls merge, an unused one disappears, and the call may move within the entry point.
#[inline]
pub fn wgsl_call_pure<R: TslValue>(name: impl Into<Cow<'static, str>>, args: &[NodeId]) -> R {
    let id = with_arena(|a| {
        a.intern(
            R::TY,
            NodeOp::Call {
                name: name.into(),
                args: args.to_vec(),
            },
            true,
        )
    });
    R::from_id(id)
}

#[inline]
pub fn swizzle<R: TslValue>(base: NodeId, mask: &'static str) -> R {
    let id = with_arena(|a| {
        a.intern(
            R::TY,
            NodeOp::Swizzle {
                base,
                mask: Cow::Borrowed(mask),
            },
            true,
        )
    });
    R::from_id(id)
}

// --- Literals & Constructors ---

#[inline]
pub fn bool_(v: bool) -> Bool {
    Bool(with_arena(|a| {
        a.intern(TslType::Bool, NodeOp::LitBool(v), true)
    }))
}

#[inline]
pub fn int(v: i32) -> Int {
    Int(with_arena(|a| {
        a.intern(TslType::I32, NodeOp::LitI32(v), true)
    }))
}

#[inline]
pub fn uint(v: u32) -> Uint {
    Uint(with_arena(|a| {
        a.intern(TslType::U32, NodeOp::LitU32(v), true)
    }))
}

#[inline]
pub fn float(v: f32) -> Float {
    Float(with_arena(|a| {
        a.intern(TslType::F32, NodeOp::LitF32(v.to_bits()), true)
    }))
}

/// Convert a 24-bit sRGB hex color (`0xRRGGBB`) to linear RGB `Vec3Node`, matching `THREE.Color`.
#[inline]
pub fn color(hex: u32) -> Vec3Node {
    let srgb = |shift: u32| -> f32 {
        let s = ((hex >> shift) & 0xff) as f32 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    vec3(float(srgb(16)), float(srgb(8)), float(srgb(0)))
}

#[inline]
pub fn vec2(x: Float, y: Float) -> Vec2Node {
    call_pure("vec2f", &[x.0, y.0])
}

#[inline]
pub fn vec2_splat(v: Float) -> Vec2Node {
    call_pure("vec2f", &[v.0])
}

#[inline]
pub fn vec3(x: Float, y: Float, z: Float) -> Vec3Node {
    call_pure("vec3f", &[x.0, y.0, z.0])
}

#[inline]
pub fn vec3_splat(v: Float) -> Vec3Node {
    call_pure("vec3f", &[v.0])
}

#[inline]
pub fn vec4(x: Float, y: Float, z: Float, w: Float) -> Vec4Node {
    call_pure("vec4f", &[x.0, y.0, z.0, w.0])
}

#[inline]
pub fn vec4_xyz(xyz: Vec3Node, w: Float) -> Vec4Node {
    call_pure("vec4f", &[xyz.0, w.0])
}

#[inline]
pub fn vec4_splat(v: Float) -> Vec4Node {
    call_pure("vec4f", &[v.0])
}

#[inline]
pub fn uvec2(x: Uint, y: Uint) -> UVec2Node {
    call_pure("vec2u", &[x.0, y.0])
}

#[inline]
pub fn uvec3(x: Uint, y: Uint, z: Uint) -> UVec3Node {
    call_pure("vec3u", &[x.0, y.0, z.0])
}

#[inline]
pub fn uvec4(x: Uint, y: Uint, z: Uint, w: Uint) -> UVec4Node {
    call_pure("vec4u", &[x.0, y.0, z.0, w.0])
}

#[inline]
pub fn ivec2(x: Int, y: Int) -> IVec2Node {
    call_pure("vec2i", &[x.0, y.0])
}

#[inline]
pub fn ivec3(x: Int, y: Int, z: Int) -> IVec3Node {
    call_pure("vec3i", &[x.0, y.0, z.0])
}

#[inline]
pub fn ivec4(x: Int, y: Int, z: Int, w: Int) -> IVec4Node {
    call_pure("vec4i", &[x.0, y.0, z.0, w.0])
}

/// Typed `select(cond, if_true, if_false)` — emits WGSL `select(if_false, if_true, cond)`.
#[inline]
pub fn select<T: TslValue>(cond: Bool, if_true: T, if_false: T) -> T {
    let id = with_arena(|a| {
        a.intern(
            T::TY,
            NodeOp::Select {
                cond: cond.0,
                if_true: if_true.id(),
                if_false: if_false.id(),
            },
            true,
        )
    });
    T::from_id(id)
}

#[inline]
pub fn bitcast_f32(u: Uint) -> Float {
    Float(with_arena(|a| {
        a.intern(
            TslType::F32,
            NodeOp::Bitcast {
                ty: TslType::F32,
                arg: u.0,
            },
            true,
        )
    }))
}

#[inline]
pub fn bitcast_u32(f: Float) -> Uint {
    Uint(with_arena(|a| {
        a.intern(
            TslType::U32,
            NodeOp::Bitcast {
                ty: TslType::U32,
                arg: f.0,
            },
            true,
        )
    }))
}

#[inline]
pub fn f32_from_u32(u: Uint) -> Float {
    call_pure("f32", &[u.0])
}

#[inline]
pub fn u32_from_f32(f: Float) -> Uint {
    call_pure("u32", &[f.0])
}

#[inline]
pub fn i32_from_u32(u: Uint) -> Int {
    call_pure("i32", &[u.0])
}

// --- Arithmetic & Comparison Operators ---

macro_rules! impl_arith_ops {
    ($t:ident) => {
        impl Add for $t {
            type Output = Self;
            #[inline]
            fn add(self, rhs: Self) -> Self {
                bin_op(Self::TY, BinOp::Add, self.0, rhs.0)
            }
        }
        impl Sub for $t {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: Self) -> Self {
                bin_op(Self::TY, BinOp::Sub, self.0, rhs.0)
            }
        }
        impl Mul for $t {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: Self) -> Self {
                bin_op(Self::TY, BinOp::Mul, self.0, rhs.0)
            }
        }
        impl Div for $t {
            type Output = Self;
            #[inline]
            fn div(self, rhs: Self) -> Self {
                bin_op(Self::TY, BinOp::Div, self.0, rhs.0)
            }
        }
        impl $t {
            #[inline]
            pub fn min(self, rhs: Self) -> Self {
                call_pure("min", &[self.0, rhs.0])
            }
            #[inline]
            pub fn max(self, rhs: Self) -> Self {
                call_pure("max", &[self.0, rhs.0])
            }
            #[inline]
            pub fn clamp(self, lo: Self, hi: Self) -> Self {
                call_pure("clamp", &[self.0, lo.0, hi.0])
            }
        }
    };
}

macro_rules! impl_float_math {
    ($t:ident) => {
        impl Neg for $t {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self {
                unary_op(Self::TY, UnaryOp::Neg, self.0)
            }
        }
        impl $t {
            #[inline]
            pub fn abs(self) -> Self {
                call_pure("abs", &[self.0])
            }
            #[inline]
            pub fn sign(self) -> Self {
                call_pure("sign", &[self.0])
            }
            #[inline]
            pub fn floor(self) -> Self {
                call_pure("floor", &[self.0])
            }
            #[inline]
            pub fn ceil(self) -> Self {
                call_pure("ceil", &[self.0])
            }
            #[inline]
            pub fn round(self) -> Self {
                call_pure("round", &[self.0])
            }
            #[inline]
            pub fn fract(self) -> Self {
                call_pure("fract", &[self.0])
            }
            #[inline]
            pub fn sqrt(self) -> Self {
                call_pure("sqrt", &[self.0])
            }
            #[inline]
            pub fn inverse_sqrt(self) -> Self {
                call_pure("inverseSqrt", &[self.0])
            }
            #[inline]
            pub fn exp(self) -> Self {
                call_pure("exp", &[self.0])
            }
            #[inline]
            pub fn exp2(self) -> Self {
                call_pure("exp2", &[self.0])
            }
            #[inline]
            pub fn log(self) -> Self {
                call_pure("log", &[self.0])
            }
            #[inline]
            pub fn log2(self) -> Self {
                call_pure("log2", &[self.0])
            }
            #[inline]
            pub fn sin(self) -> Self {
                call_pure("sin", &[self.0])
            }
            #[inline]
            pub fn cos(self) -> Self {
                call_pure("cos", &[self.0])
            }
            #[inline]
            pub fn tan(self) -> Self {
                call_pure("tan", &[self.0])
            }
            #[inline]
            pub fn pow(self, exp: Self) -> Self {
                call_pure("pow", &[self.0, exp.0])
            }
            #[inline]
            pub fn fma(self, b: Self, c: Self) -> Self {
                call_pure("fma", &[self.0, b.0, c.0])
            }
            #[inline]
            pub fn saturate(self) -> Self {
                call_pure("saturate", &[self.0])
            }
            #[inline]
            pub fn mix(self, b: Self, t: Float) -> Self {
                call_pure("mix", &[self.0, b.0, t.0])
            }
            #[inline]
            pub fn step(self, edge: Self) -> Self {
                call_pure("step", &[edge.0, self.0])
            }
            #[inline]
            pub fn smoothstep(self, e0: Self, e1: Self) -> Self {
                call_pure("smoothstep", &[e0.0, e1.0, self.0])
            }
            #[inline]
            pub fn dpdx(self) -> Self {
                call_pure("dpdx", &[self.0])
            }
            #[inline]
            pub fn dpdy(self) -> Self {
                call_pure("dpdy", &[self.0])
            }
            #[inline]
            pub fn fwidth(self) -> Self {
                call_pure("fwidth", &[self.0])
            }
        }
    };
}

macro_rules! impl_scalar_cmp {
    ($t:ident) => {
        impl $t {
            #[inline]
            pub fn lt(self, rhs: Self) -> Bool {
                bin_op(TslType::Bool, BinOp::Lt, self.0, rhs.0)
            }
            #[inline]
            pub fn le(self, rhs: Self) -> Bool {
                bin_op(TslType::Bool, BinOp::Le, self.0, rhs.0)
            }
            #[inline]
            pub fn gt(self, rhs: Self) -> Bool {
                bin_op(TslType::Bool, BinOp::Gt, self.0, rhs.0)
            }
            #[inline]
            pub fn ge(self, rhs: Self) -> Bool {
                bin_op(TslType::Bool, BinOp::Ge, self.0, rhs.0)
            }
        }
    };
}

macro_rules! impl_int_bits {
    ($t:ident) => {
        impl Rem for $t {
            type Output = Self;
            #[inline]
            fn rem(self, rhs: Self) -> Self {
                bin_op(Self::TY, BinOp::Rem, self.0, rhs.0)
            }
        }
        impl BitAnd for $t {
            type Output = Self;
            #[inline]
            fn bitand(self, rhs: Self) -> Self {
                bin_op(Self::TY, BinOp::BitAnd, self.0, rhs.0)
            }
        }
        impl BitOr for $t {
            type Output = Self;
            #[inline]
            fn bitor(self, rhs: Self) -> Self {
                bin_op(Self::TY, BinOp::BitOr, self.0, rhs.0)
            }
        }
        impl BitXor for $t {
            type Output = Self;
            #[inline]
            fn bitxor(self, rhs: Self) -> Self {
                bin_op(Self::TY, BinOp::BitXor, self.0, rhs.0)
            }
        }
        impl Shl for $t {
            type Output = Self;
            #[inline]
            fn shl(self, rhs: Self) -> Self {
                bin_op(Self::TY, BinOp::Shl, self.0, rhs.0)
            }
        }
        impl Shr for $t {
            type Output = Self;
            #[inline]
            fn shr(self, rhs: Self) -> Self {
                bin_op(Self::TY, BinOp::Shr, self.0, rhs.0)
            }
        }
    };
}

impl_arith_ops!(Float);
impl_arith_ops!(Int);
impl_arith_ops!(Uint);
impl_arith_ops!(Vec2Node);
impl_arith_ops!(Vec3Node);
impl_arith_ops!(Vec4Node);
impl_arith_ops!(UVec2Node);
impl_arith_ops!(UVec3Node);
impl_arith_ops!(UVec4Node);
impl_arith_ops!(IVec2Node);
impl_arith_ops!(IVec3Node);
impl_arith_ops!(IVec4Node);

impl_float_math!(Float);
impl_float_math!(Vec2Node);
impl_float_math!(Vec3Node);
impl_float_math!(Vec4Node);

impl_scalar_cmp!(Float);
impl_scalar_cmp!(Int);
impl_scalar_cmp!(Uint);

impl_int_bits!(Int);
impl_int_bits!(Uint);

impl Not for Bool {
    type Output = Self;
    #[inline]
    fn not(self) -> Self {
        unary_op(TslType::Bool, UnaryOp::Not, self.0)
    }
}

impl Bool {
    #[inline]
    pub fn and(self, rhs: Self) -> Self {
        bin_op(TslType::Bool, BinOp::And, self.0, rhs.0)
    }

    #[inline]
    pub fn or(self, rhs: Self) -> Self {
        bin_op(TslType::Bool, BinOp::Or, self.0, rhs.0)
    }
}

impl Float {
    #[inline]
    pub fn acos(self) -> Self {
        call_pure("acos", &[self.0])
    }

    #[inline]
    pub fn atan2(self, x: Self) -> Self {
        call_pure("atan2", &[self.0, x.0])
    }
}

impl Uint {
    #[inline]
    pub fn count_one_bits(self) -> Self {
        call_pure("countOneBits", &[self.0])
    }

    #[inline]
    pub fn first_leading_bit(self) -> Self {
        call_pure("firstLeadingBit", &[self.0])
    }

    #[inline]
    pub fn unpack4x8unorm(self) -> Vec4Node {
        call_pure("unpack4x8unorm", &[self.0])
    }

    #[inline]
    pub fn unpack2x16float(self) -> Vec2Node {
        call_pure("unpack2x16float", &[self.0])
    }

    #[inline]
    pub fn unpack2x16snorm(self) -> Vec2Node {
        call_pure("unpack2x16snorm", &[self.0])
    }
}

// --- Scalar broadcast convenience for Vec2/Vec3/Vec4 ---

macro_rules! impl_vec_scalar_mul {
    ($v:ident) => {
        impl Mul<Float> for $v {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: Float) -> Self {
                bin_op(Self::TY, BinOp::Mul, self.0, rhs.0)
            }
        }
        impl Mul<f32> for $v {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: f32) -> Self {
                self * float(rhs)
            }
        }
        impl Div<Float> for $v {
            type Output = Self;
            #[inline]
            fn div(self, rhs: Float) -> Self {
                bin_op(Self::TY, BinOp::Div, self.0, rhs.0)
            }
        }
        impl $v {
            #[inline]
            pub fn dot(self, rhs: Self) -> Float {
                call_pure("dot", &[self.0, rhs.0])
            }
            #[inline]
            pub fn length(self) -> Float {
                call_pure("length", &[self.0])
            }
            #[inline]
            pub fn distance(self, rhs: Self) -> Float {
                call_pure("distance", &[self.0, rhs.0])
            }
            #[inline]
            pub fn normalize(self) -> Self {
                call_pure("normalize", &[self.0])
            }
            #[inline]
            pub fn reflect(self, normal: Self) -> Self {
                call_pure("reflect", &[self.0, normal.0])
            }
        }
    };
}

impl_vec_scalar_mul!(Vec2Node);
impl_vec_scalar_mul!(Vec3Node);
impl_vec_scalar_mul!(Vec4Node);

impl Mul<Float> for f32 {
    type Output = Float;
    fn mul(self, rhs: Float) -> Float {
        float(self) * rhs
    }
}
impl Add<Float> for f32 {
    type Output = Float;
    fn add(self, rhs: Float) -> Float {
        float(self) + rhs
    }
}
impl Sub<Float> for f32 {
    type Output = Float;
    fn sub(self, rhs: Float) -> Float {
        float(self) - rhs
    }
}

impl Mul<f32> for Float {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        self * float(rhs)
    }
}

impl Add<f32> for Float {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f32) -> Self {
        self + float(rhs)
    }
}

impl Sub<f32> for Float {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: f32) -> Self {
        self - float(rhs)
    }
}

impl Vec2Node {
    #[inline]
    pub fn x(self) -> Float {
        swizzle(self.0, "x")
    }
    #[inline]
    pub fn y(self) -> Float {
        swizzle(self.0, "y")
    }
    #[inline]
    pub fn pack2x16snorm(self) -> Uint {
        call_pure("pack2x16snorm", &[self.0])
    }
}

impl Vec3Node {
    #[inline]
    pub fn x(self) -> Float {
        swizzle(self.0, "x")
    }
    #[inline]
    pub fn y(self) -> Float {
        swizzle(self.0, "y")
    }
    #[inline]
    pub fn z(self) -> Float {
        swizzle(self.0, "z")
    }
    #[inline]
    pub fn xy(self) -> Vec2Node {
        swizzle(self.0, "xy")
    }
    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        call_pure("cross", &[self.0, rhs.0])
    }
    #[inline]
    pub fn extend(self, w: Float) -> Vec4Node {
        vec4_xyz(self, w)
    }
}

impl Vec4Node {
    #[inline]
    pub fn x(self) -> Float {
        swizzle(self.0, "x")
    }
    #[inline]
    pub fn y(self) -> Float {
        swizzle(self.0, "y")
    }
    #[inline]
    pub fn z(self) -> Float {
        swizzle(self.0, "z")
    }
    #[inline]
    pub fn w(self) -> Float {
        swizzle(self.0, "w")
    }
    #[inline]
    pub fn xy(self) -> Vec2Node {
        swizzle(self.0, "xy")
    }
    #[inline]
    pub fn xyz(self) -> Vec3Node {
        swizzle(self.0, "xyz")
    }
    #[inline]
    pub fn rgb(self) -> Vec3Node {
        swizzle(self.0, "rgb")
    }
}

impl UVec3Node {
    #[inline]
    pub fn x(self) -> Uint {
        swizzle(self.0, "x")
    }
    #[inline]
    pub fn y(self) -> Uint {
        swizzle(self.0, "y")
    }
    #[inline]
    pub fn z(self) -> Uint {
        swizzle(self.0, "z")
    }
    #[inline]
    pub fn xy(self) -> UVec2Node {
        swizzle(self.0, "xy")
    }
}

impl Mul<Vec4Node> for Mat4Node {
    type Output = Vec4Node;
    #[inline]
    fn mul(self, rhs: Vec4Node) -> Vec4Node {
        bin_op(TslType::Vec4F, BinOp::Mul, self.0, rhs.0)
    }
}

impl Mul<Vec3Node> for Mat3Node {
    type Output = Vec3Node;
    #[inline]
    fn mul(self, rhs: Vec3Node) -> Vec3Node {
        bin_op(TslType::Vec3F, BinOp::Mul, self.0, rhs.0)
    }
}
