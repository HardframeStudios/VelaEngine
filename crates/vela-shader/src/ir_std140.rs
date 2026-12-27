//! `std140` storage blocks that the GLSL front end lays out by other rules.

use crate::{
    error::ShaderError,
    glsl::{glsl_tokens, place_in},
};
use naga::{AddressSpace, ArraySize, FastHashMap, Handle, Module, Type, TypeInner, UniqueArena};
use pp_rs::token::{Punct, TokenValue};

/// In `std140` a struct inside a block starts and ends at a multiple of 16 bytes. The front end
/// (`naga` 30) places it by its own alignment and keeps no trace of the qualifier, so such a block
/// would silently read other bytes. Uniform blocks need no check: WGSL has the same rule for them.
pub fn reject_misplaced_std140(
    module: &Module,
    source: &str,
    defines: &FastHashMap<String, String>,
) -> Result<(), ShaderError> {
    let mut suspects = module
        .global_variables
        .iter()
        .filter(|(_, g)| matches!(g.space, AddressSpace::Storage { .. }))
        .map(|(_, g)| block_type(&module.types, g.ty))
        .filter(|&ty| std140_layout(&module.types, ty).is_some_and(|block| !block.as_placed))
        .peekable();
    if suspects.peek().is_none() || !source.contains("std140") {
        return Ok(());
    }
    let blocks = std140_blocks(source, defines);
    for ty in suspects {
        let name = module.types[ty].name.as_deref().unwrap_or("?");
        // Atomic inference adds the suffix to the types it changes.
        let name = name.strip_suffix("_atomic").unwrap_or(name);
        if let Some((_, at)) = blocks.iter().find(|(block, _)| block == name) {
            let place = place_in(source, *at);
            return Err(ShaderError::ContractMismatch(format!(
                "{place}storage block `{name}`: a std140 struct member starts and ends at a multiple of 16 bytes, which the compiler cannot express; declare the block std430 or pad the struct to 16 bytes"
            )));
        }
    }
    Ok(())
}

/// The block itself when `buffer B { … } b[2]` declares several.
pub fn block_type(types: &UniqueArena<Type>, mut ty: Handle<Type>) -> Handle<Type> {
    while let TypeInner::Array { base, .. } = types[ty].inner {
        ty = base;
    }
    ty
}

/// Where `std140` puts a type, against where the module has it.
pub struct Std140 {
    pub align: u32,
    pub size: u32,
    /// All offsets and strides inside are those of the module.
    pub as_placed: bool,
}

/// `None` for a type that no `std140` block of the front end contains: it does round array strides.
pub fn std140_layout(types: &UniqueArena<Type>, ty: Handle<Type>) -> Option<Std140> {
    let placed = |align, size| Std140 {
        align,
        size,
        as_placed: true,
    };
    match &types[ty].inner {
        TypeInner::Scalar(scalar) | TypeInner::Atomic(scalar) => {
            let width = u32::from(scalar.width);
            Some(placed(width, width))
        }
        TypeInner::Vector { size, scalar } => {
            let (size, width) = (*size as u32, u32::from(scalar.width));
            Some(placed(size.next_power_of_two() * width, size * width))
        }
        TypeInner::Matrix { columns, .. } => Some(placed(16, 16 * *columns as u32)),
        TypeInner::Array { base, size, stride } => {
            let element = std140_layout(types, *base)?;
            if stride % 16 != 0 {
                return None;
            }
            let align = element.align.max(16);
            let step = element.size.next_multiple_of(align);
            let count = match size {
                ArraySize::Constant(count) => count.get(),
                ArraySize::Pending(_) | ArraySize::Dynamic => 1,
            };
            Some(Std140 {
                align,
                size: step.saturating_mul(count),
                as_placed: element.as_placed && step == *stride,
            })
        }
        TypeInner::Struct { members, .. } => {
            let (mut align, mut end, mut as_placed) = (16, 0_u32, true);
            for member in members {
                let inner = std140_layout(types, member.ty)?;
                let offset = end.next_multiple_of(inner.align);
                as_placed &= inner.as_placed && offset == member.offset;
                align = align.max(inner.align);
                end = offset.saturating_add(inner.size);
            }
            Some(Std140 {
                align,
                size: end.next_multiple_of(align),
                as_placed,
            })
        }
        _ => None,
    }
}

/// Names of the blocks declared `layout(std140) buffer`, after macros and `#if`, and where in the
/// source each of them is.
pub fn std140_blocks(source: &str, defines: &FastHashMap<String, String>) -> Vec<(String, usize)> {
    let mut blocks = Vec::with_capacity(4);
    let (mut std140, mut buffer, mut last) = (false, false, None);
    for token in glsl_tokens(source, defines) {
        match token.value {
            TokenValue::Ident(word) => match word.as_str() {
                "std140" => std140 = true,
                "std430" => std140 = false,
                "buffer" => buffer = true,
                _ => last = Some((word, token.location.start as usize)),
            },
            TokenValue::Punct(Punct::LeftBrace) => {
                if std140 && buffer {
                    blocks.extend(last.take());
                }
                (std140, buffer) = (false, false);
            }
            TokenValue::Punct(Punct::Semicolon | Punct::RightBrace) => {
                (std140, buffer) = (false, false);
            }
            _ => {}
        }
    }
    blocks
}
