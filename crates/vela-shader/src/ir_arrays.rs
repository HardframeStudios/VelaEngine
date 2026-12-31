//! Naga 30 wraps an array around the previous type for each bracket from left
//! to right. GLSL `float a[2][3]` would become three arrays of two, changing
//! indices and block layout. `float[3] a[2]` has the intended layout.

use crate::{
    glsl::glsl_tokens,
    ir_shadow::{declares, punct, word},
};
use naga::{
    FastHashMap, Module, Span, TypeInner,
    front::glsl::{Error, ErrorKind, ParseErrors},
};
use pp_rs::token::{Punct, Token, TokenValue};
use std::ops::Range;

/// Check every active declarator, not just `module.types`: Naga interns types,
/// so a previous, valid `float[2] b[3]` can hide the span of `float a[2][3]`.
/// Expanded tokens also cover sizes written with macros and comments.
pub fn reject_turned_arrays(
    module: &Module,
    source: &str,
    defines: &FastHashMap<String, String>,
) -> Result<(), ParseErrors> {
    if !module.types.iter().any(|(_, ty)| {
        matches!(ty.inner, TypeInner::Array { base, size, .. }
            if matches!(module.types[base].inner, TypeInner::Array { size: inner, .. } if inner != size))
    }) {
        return Ok(());
    }
    let tokens: Vec<_> = glsl_tokens(source, defines).collect();
    let mut dimensions = Vec::with_capacity(4);
    for (at, token) in tokens.iter().enumerate() {
        let TokenValue::Ident(name) = &token.value else {
            continue;
        };
        if punct(&tokens, at + 1) != Some(Punct::LeftBracket) {
            continue;
        }
        let end = array_dimensions(&tokens, at + 1, &mut dimensions);
        if dimensions.len() < 2 {
            continue;
        }
        // `float[2][3] a`, a constructor, or `float a[2][3]`. Never
        // diagnose an access such as `return a[i][j]` or `f(x, a[i][j])`.
        let names_type =
            word(&tokens, end).is_some() || punct(&tokens, end) == Some(Punct::LeftParen);
        if !names_type && !declares(&tokens, at) {
            continue;
        }
        let start = token.location.start;
        let stop = tokens[end - 1].location.end;
        if dimensions
            .iter()
            .zip(dimensions.iter().rev())
            .all(|(a, b)| {
                tokens[a.clone()]
                    .iter()
                    .map(|t| &t.value)
                    .eq(tokens[b.clone()].iter().map(|t| &t.value))
            })
            || symmetric_type(module, start, stop, dimensions.len())
        {
            continue;
        }
        let ty = at.checked_sub(1).and_then(|i| word(&tokens, i));
        let advice = if !names_type
            && let (Some(ty), [outer, inner]) = (ty, dimensions.as_slice())
            && let [a] = &tokens[outer.clone()]
            && let [b] = &tokens[inner.clone()]
            && let (TokenValue::Integer(a), TokenValue::Integer(b)) = (&a.value, &b.value)
        {
            format!(
                "`{ty} {name}[{}][{}]` would be read with its sizes the other way round; write `{ty}[{}] {name}[{}]`",
                a.value, b.value, b.value, a.value
            )
        } else {
            "the sizes of this array of arrays would be read the other way round; write the inner size at the type, as in `float[3] a[2]`, or put the inner array into a struct".to_owned()
        };
        return Err(vec![Error {
            kind: ErrorKind::SemanticError(advice.into()),
            meta: Span::new(start, stop.max(token.location.end)),
        }]
        .into());
    }
    Ok(())
}

/// Ranges of the consecutive dimension expressions (excluding brackets).
pub fn array_dimensions(
    tokens: &[Token],
    mut at: usize,
    dimensions: &mut Vec<Range<usize>>,
) -> usize {
    dimensions.clear();
    while punct(tokens, at) == Some(Punct::LeftBracket) {
        let start = at + 1;
        let mut depth = 1usize;
        at = start;
        while at < tokens.len() {
            match punct(tokens, at) {
                Some(Punct::LeftBracket) => depth += 1,
                Some(Punct::RightBracket) => depth -= 1,
                _ => {}
            }
            at += 1;
            if depth == 0 {
                dimensions.push(start..at - 1);
                break;
            }
        }
    }
    at
}

/// Different expressions can fold to the same size. Use the resolved IR only
/// when it belongs to this declaration, never to another use of its type.
pub fn symmetric_type(module: &Module, start: u32, stop: u32, count: usize) -> bool {
    for (handle, ty) in module.types.iter() {
        if !matches!(ty.inner, TypeInner::Array { .. })
            || !module
                .types
                .get_span(handle)
                .to_range()
                .is_some_and(|span| span.start <= start as usize && span.end == stop as usize)
        {
            continue;
        }
        let mut sizes = Vec::with_capacity(count);
        let mut current = handle;
        while sizes.len() < count
            && let TypeInner::Array { base, size, .. } = module.types[current].inner
        {
            sizes.push(size);
            current = base;
        }
        if sizes.len() == count && sizes.iter().eq(sizes.iter().rev()) {
            return true;
        }
    }
    false
}
