//! Reflected struct member byte offsets for uniform and storage buffer blocks on [`crate::CompiledShader`].
//!
//! Data types carry zero external dependencies (`--no-default-features` compatible). When the
//! `glsl` feature is active, [`reflect_module_blocks`] populates exact byte offsets and sizes
//! directly from Naga's validated IR so build scripts can assert field order or emit host constants.

use crate::error::ShaderError;
use std::fmt::Write as _;

/// One reflected member inside a bound uniform or storage struct.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReflectedMember {
    /// Field name (nested struct members use dot-separated paths such as `"outer.inner"`).
    pub name: String,
    /// Byte offset from the start of the enclosing block or array element struct.
    pub offset: u32,
    /// Byte size of the member type in the buffer layout.
    pub size: u32,
}

/// Reflected struct layout for a bound `@group(group) @binding(binding)` uniform or storage block.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReflectedBlock {
    pub group: u32,
    pub binding: u32,
    /// Reflected struct or global variable name.
    pub name: String,
    /// Total byte span of the struct (`std140` / `std430` / WGSL host-shareable layout).
    pub size: u32,
    /// Members in declaration / ascending byte-offset order.
    pub members: Vec<ReflectedMember>,
}

impl ReflectedBlock {
    /// Look up a reflected member by exact name (or dot-separated path for nested structs).
    #[inline]
    pub fn member(&self, name: &str) -> Option<&ReflectedMember> {
        self.members.iter().find(|m| m.name == name)
    }

    /// Look up the byte offset of `name` within this block.
    #[inline]
    pub fn member_offset(&self, name: &str) -> Option<u32> {
        self.member(name).map(|m| m.offset)
    }

    /// Verify that every `(member_name, expected_byte_offset)` pair matches the reflected layout.
    pub fn assert_offsets(&self, expected: &[(&str, u32)]) -> Result<(), ShaderError> {
        for &(name, want) in expected {
            match self.member_offset(name) {
                Some(got) if got == want => {}
                Some(got) => {
                    return Err(ShaderError::ContractMismatch(format!(
                        "@group({}) @binding({}) `{}` member `{name}` offset mismatch: expected {want} bytes, got {got} bytes",
                        self.group, self.binding, self.name
                    )));
                }
                None => {
                    return Err(ShaderError::ContractMismatch(format!(
                        "@group({}) @binding({}) `{}` missing reflected member `{name}`",
                        self.group, self.binding, self.name
                    )));
                }
            }
        }
        Ok(())
    }

    /// Emit Rust `pub const` byte-offset declarations (`{prefix}_SIZE`, `{prefix}_{FIELD}`) suitable
    /// for writing into `OUT_DIR` from a `build.rs`.
    pub fn generate_offsets_rs(&self, prefix: &str) -> String {
        let prefix = prefix.trim_end_matches('_');
        let mut out = String::with_capacity(self.members.len() * 48 + 64);
        let _ = writeln!(out, "pub const {prefix}_SIZE: u32 = {};", self.size);
        for m in &self.members {
            let ident: String = m
                .name
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_uppercase()
                    } else {
                        '_'
                    }
                })
                .collect();
            let _ = writeln!(out, "pub const {prefix}_{ident}: u32 = {};", m.offset);
        }
        out
    }
}

#[cfg(feature = "glsl")]
pub fn reflect_module_blocks(module: &naga::Module) -> Vec<ReflectedBlock> {
    use naga::{AddressSpace, Handle, Type, TypeInner};

    let mut layouter = naga::proc::Layouter::default();
    let _ = layouter.update(module.to_ctx());

    fn push_struct_members(
        module: &naga::Module,
        layouter: &naga::proc::Layouter,
        ty: Handle<Type>,
        base_offset: u32,
        prefix: &str,
        out: &mut Vec<ReflectedMember>,
    ) {
        let TypeInner::Struct { members, .. } = &module.types[ty].inner else {
            return;
        };
        for (idx, m) in members.iter().enumerate() {
            let fallback = format!("field_{idx}");
            let raw_name = m.name.as_deref().unwrap_or(&fallback);
            let full_name = if prefix.is_empty() {
                raw_name.to_string()
            } else {
                format!("{prefix}.{raw_name}")
            };
            let offset = base_offset.saturating_add(m.offset);
            let size = layouter[m.ty].size;
            out.push(ReflectedMember {
                name: full_name.clone(),
                offset,
                size,
            });
            if matches!(module.types[m.ty].inner, TypeInner::Struct { .. }) {
                push_struct_members(module, layouter, m.ty, offset, &full_name, out);
            }
        }
    }

    let mut blocks = Vec::with_capacity(module.global_variables.len());
    for (_, gv) in module.global_variables.iter() {
        let Some(rb) = gv.binding else {
            continue;
        };
        if !matches!(
            gv.space,
            AddressSpace::Uniform | AddressSpace::Storage { .. }
        ) {
            continue;
        }
        // Unwrap single-member storage buffer wrapper structs holding an array of structs,
        // or direct `array<Struct>` storage buffers, while keeping plain uniform structs intact.
        let target_ty = match &module.types[gv.ty].inner {
            TypeInner::Struct { members, .. }
                if matches!(gv.space, AddressSpace::Storage { .. }) && members.len() == 1 =>
            {
                match module.types[members[0].ty].inner {
                    TypeInner::Array { base, .. }
                        if matches!(module.types[base].inner, TypeInner::Struct { .. }) =>
                    {
                        base
                    }
                    _ => gv.ty,
                }
            }
            TypeInner::Array { base, .. }
                if matches!(module.types[*base].inner, TypeInner::Struct { .. }) =>
            {
                *base
            }
            _ => gv.ty,
        };
        let TypeInner::Struct { span, .. } = module.types[target_ty].inner else {
            continue;
        };
        let mut members = Vec::new();
        push_struct_members(module, &layouter, target_ty, 0, "", &mut members);
        let name = module.types[target_ty]
            .name
            .clone()
            .or_else(|| gv.name.clone())
            .unwrap_or_else(|| format!("binding_{}_{}", rb.group, rb.binding));
        blocks.push(ReflectedBlock {
            group: rb.group,
            binding: rb.binding,
            name,
            size: span,
            members,
        });
    }
    blocks.sort_by_key(|b| (b.group, b.binding));
    blocks
}
