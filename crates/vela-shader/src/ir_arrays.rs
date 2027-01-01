//! Naga 30 wraps an array around the previous type for each bracket from left
//! to right. GLSL `float a[2][3]` would become three arrays of two, changing
//! indices and block layout. `float[3] a[2]` has the intended layout.
//!
//! Naga 30 also mutates the shared base type in multi-declarator statements, so
//! `float a[2], b;` wrongly turns `b` into an array as well.

use crate::{
    glsl::glsl_tokens,
    ir_shadow::{between_arguments, declares, punct, word},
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

/// Construct a valid `Span` even when macro expansion makes token offsets non-monotonic.
pub fn span_between(start: u32, end: u32, fallback_end: u32) -> Span {
    let stop = if end >= start {
        end
    } else {
        fallback_end.max(start)
    };
    Span::new(start, stop)
}

/// Construct a single-error [`ParseErrors`] with `message` at `meta`.
pub fn semantic_error(meta: Span, message: String) -> ParseErrors {
    vec![Error {
        kind: ErrorKind::SemanticError(message.into()),
        meta,
    }]
    .into()
}

/// Skip from an opening delimiter at `open` to the token immediately after its matching closer.
pub fn skip_balanced(tokens: &[Token], open: usize, open_p: Punct, close_p: Punct) -> usize {
    if punct(tokens, open) != Some(open_p) {
        return open;
    }
    let mut depth = 0usize;
    let mut i = open;
    while i < tokens.len() {
        match punct(tokens, i) {
            Some(p) if p == open_p => depth += 1,
            Some(p) if p == close_p => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    tokens.len()
}

/// Walk backwards from a closing delimiter at `close` to its matching opener.
pub fn match_open_rev(tokens: &[Token], close: usize, open_p: Punct, close_p: Punct) -> usize {
    let mut depth = 0usize;
    let mut i = close + 1;
    while i > 0 {
        i -= 1;
        match punct(tokens, i) {
            Some(p) if p == close_p => depth += 1,
            Some(p) if p == open_p => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return i;
                }
            }
            _ => {}
        }
    }
    0
}

pub fn is_decl_qualifier(name: &str) -> bool {
    matches!(
        name,
        "const"
            | "in"
            | "out"
            | "inout"
            | "uniform"
            | "buffer"
            | "shared"
            | "flat"
            | "smooth"
            | "noperspective"
            | "highp"
            | "mediump"
            | "lowp"
            | "coherent"
            | "volatile"
            | "restrict"
            | "readonly"
            | "writeonly"
            | "invariant"
            | "precise"
            | "centroid"
            | "sample"
            | "patch"
    )
}

pub fn is_statement_keyword(name: &str) -> bool {
    matches!(
        name,
        "return"
            | "else"
            | "do"
            | "case"
            | "break"
            | "continue"
            | "discard"
            | "if"
            | "for"
            | "while"
            | "switch"
            | "default"
    )
}

/// Skip an initializer expression after `=` until `,`, `;`, `)`, or `}` at depth 0.
pub fn skip_initializer(tokens: &[Token], mut i: usize) -> usize {
    let mut depth = 0usize;
    while i < tokens.len() {
        match punct(tokens, i) {
            Some(Punct::LeftParen | Punct::LeftBracket | Punct::LeftBrace) => depth += 1,
            Some(Punct::RightParen | Punct::RightBracket | Punct::RightBrace) => {
                if depth == 0 {
                    return i;
                }
                depth -= 1;
            }
            Some(Punct::Comma | Punct::Semicolon) if depth == 0 => return i,
            _ => {}
        }
        i += 1;
    }
    i
}

/// If `close` is the `}` of an inline `struct [Name] { ... }` specifier, return the index of `struct`.
pub fn struct_specifier_start(tokens: &[Token], close: usize) -> Option<usize> {
    if punct(tokens, close) != Some(Punct::RightBrace) {
        return None;
    }
    let open = match_open_rev(tokens, close, Punct::LeftBrace, Punct::RightBrace);
    if open > 0 && word(tokens, open - 1) == Some("struct") {
        Some(open - 1)
    } else if open > 1
        && word(tokens, open - 1).is_some()
        && word(tokens, open - 2) == Some("struct")
    {
        Some(open - 2)
    } else {
        None
    }
}

/// Whether the statement enclosing declarator `at` starts with a type declaration (not a comma
/// expression like `x = 1, a[0] = 2, b = 3;`).
pub fn statement_is_declaration(tokens: &[Token], at: usize) -> bool {
    if at > 0 && struct_specifier_start(tokens, at - 1).is_some() {
        return true;
    }
    let mut stmt_start = 0usize;
    let mut closed = 0usize;
    let mut i = at;
    while i > 0 {
        i -= 1;
        match punct(tokens, i) {
            Some(Punct::RightParen | Punct::RightBracket) => closed += 1,
            Some(Punct::LeftParen | Punct::LeftBracket) if closed > 0 => closed -= 1,
            Some(
                Punct::Semicolon
                | Punct::LeftBrace
                | Punct::RightBrace
                | Punct::Colon
                | Punct::LeftParen,
            ) if closed == 0 => {
                if punct(tokens, i) == Some(Punct::RightBrace)
                    && let Some(struct_at) = struct_specifier_start(tokens, i)
                {
                    stmt_start = struct_at;
                    break;
                }
                stmt_start = i + 1;
                break;
            }
            _ => {}
        }
    }

    let mut cur = stmt_start;
    while cur < at {
        if word(tokens, cur) == Some("layout") && punct(tokens, cur + 1) == Some(Punct::LeftParen) {
            cur = skip_balanced(tokens, cur + 1, Punct::LeftParen, Punct::RightParen);
        } else if word(tokens, cur).is_some_and(is_decl_qualifier) {
            cur += 1;
        } else {
            break;
        }
    }
    if word(tokens, cur) == Some("struct") {
        cur += 1;
        if word(tokens, cur).is_some() {
            cur += 1;
        }
        if punct(tokens, cur) == Some(Punct::LeftBrace) {
            cur = skip_balanced(tokens, cur, Punct::LeftBrace, Punct::RightBrace);
        }
        return word(tokens, cur).is_some();
    }
    let Some(ty_word) = word(tokens, cur) else {
        return false;
    };
    if is_statement_keyword(ty_word) {
        return false;
    }
    cur += 1;
    while punct(tokens, cur) == Some(Punct::LeftBracket) {
        cur = skip_balanced(tokens, cur, Punct::LeftBracket, Punct::RightBracket);
    }
    word(tokens, cur).is_some()
}

/// Reject multi-declarator array statements like `float a[2], b;` where Naga 30 leaks the
/// array dimensions of `a` onto the following declarator `b`.
pub fn reject_shared_array_declarators(tokens: &[Token]) -> Result<(), ParseErrors> {
    let mut dimensions = Vec::with_capacity(4);
    for (at, token) in tokens.iter().enumerate() {
        let TokenValue::Ident(name) = &token.value else {
            continue;
        };
        if punct(tokens, at + 1) != Some(Punct::LeftBracket) {
            continue;
        }
        let end = array_dimensions(tokens, at + 1, &mut dimensions);
        if dimensions.is_empty() {
            continue;
        }
        // `float[2] a, b;` or `float[2](...)` attaches brackets to the type, not a declarator.
        let names_type =
            word(tokens, end).is_some() || punct(tokens, end) == Some(Punct::LeftParen);
        if names_type {
            continue;
        }
        let is_struct_decl = at > 0 && struct_specifier_start(tokens, at - 1).is_some();
        if !declares(tokens, at) && !is_struct_decl {
            continue;
        }
        let after = if punct(tokens, end) == Some(Punct::Equal) {
            skip_initializer(tokens, end + 1)
        } else {
            end
        };
        if punct(tokens, after) != Some(Punct::Comma) || between_arguments(tokens, after) {
            continue;
        }
        if !statement_is_declaration(tokens, at) {
            continue;
        }
        let meta = span_between(
            token.location.start,
            tokens[after].location.end,
            token.location.end,
        );
        return Err(semantic_error(
            meta,
            format!(
                "declaring array `{name}[...]` alongside another variable leaks its array type onto \
                 following declarators in Naga; split each variable into its own declaration"
            ),
        ));
    }
    Ok(())
}

/// Split `tokens[start..end]` by top-level `,` into non-empty argument/parameter token ranges.
pub fn split_comma_ranges(tokens: &[Token], start: usize, end: usize) -> Vec<Range<usize>> {
    if start >= end {
        return Vec::new();
    }
    let mut ranges = Vec::with_capacity(6);
    let mut cur = start;
    let mut depth = 0usize;
    for i in start..end {
        match punct(tokens, i) {
            Some(Punct::LeftParen | Punct::LeftBracket | Punct::LeftBrace) => depth += 1,
            Some(Punct::RightParen | Punct::RightBracket | Punct::RightBrace) => {
                depth = depth.saturating_sub(1);
            }
            Some(Punct::Comma) if depth == 0 => {
                ranges.push(cur..i);
                cur = i + 1;
            }
            _ => {}
        }
    }
    ranges.push(cur..end);
    ranges
}

/// Scan one GLSL statement at `i`, rejecting `continue` when the innermost loop is `do ... while`.
pub fn scan_stmt_for_do_continue(
    tokens: &[Token],
    mut i: usize,
    in_do: bool,
) -> Result<usize, ParseErrors> {
    if i >= tokens.len() {
        return Ok(i);
    }
    match &tokens[i].value {
        TokenValue::Punct(Punct::LeftBrace) => {
            i += 1;
            while i < tokens.len() && punct(tokens, i) != Some(Punct::RightBrace) {
                i = scan_stmt_for_do_continue(tokens, i, in_do)?;
            }
            Ok((i + 1).min(tokens.len()))
        }
        TokenValue::Ident(w) if w == "do" => {
            i = scan_stmt_for_do_continue(tokens, i + 1, true)?;
            if word(tokens, i) == Some("while") {
                i += 1;
                if punct(tokens, i) == Some(Punct::LeftParen) {
                    i = skip_balanced(tokens, i, Punct::LeftParen, Punct::RightParen);
                }
                if punct(tokens, i) == Some(Punct::Semicolon) {
                    i += 1;
                }
            }
            Ok(i)
        }
        TokenValue::Ident(w) if w == "for" || w == "while" => {
            i += 1;
            if punct(tokens, i) == Some(Punct::LeftParen) {
                i = skip_balanced(tokens, i, Punct::LeftParen, Punct::RightParen);
            }
            scan_stmt_for_do_continue(tokens, i, false)
        }
        TokenValue::Ident(w) if w == "if" => {
            i += 1;
            if punct(tokens, i) == Some(Punct::LeftParen) {
                i = skip_balanced(tokens, i, Punct::LeftParen, Punct::RightParen);
            }
            i = scan_stmt_for_do_continue(tokens, i, in_do)?;
            if word(tokens, i) == Some("else") {
                i = scan_stmt_for_do_continue(tokens, i + 1, in_do)?;
            }
            Ok(i)
        }
        TokenValue::Ident(w) if w == "switch" => {
            i += 1;
            if punct(tokens, i) == Some(Punct::LeftParen) {
                i = skip_balanced(tokens, i, Punct::LeftParen, Punct::RightParen);
            }
            scan_stmt_for_do_continue(tokens, i, in_do)
        }
        TokenValue::Ident(w) if w == "case" => {
            i += 1;
            let mut paren = 0usize;
            let mut ternary = 0usize;
            while i < tokens.len() {
                match punct(tokens, i) {
                    Some(Punct::LeftParen | Punct::LeftBracket) => paren += 1,
                    Some(Punct::RightParen | Punct::RightBracket) => {
                        paren = paren.saturating_sub(1);
                    }
                    Some(Punct::Question) if paren == 0 => ternary += 1,
                    Some(Punct::Colon) if paren == 0 && ternary > 0 => ternary -= 1,
                    Some(Punct::Colon) if paren == 0 => return Ok(i + 1),
                    _ => {}
                }
                i += 1;
            }
            Ok(i)
        }
        TokenValue::Ident(w) if w == "default" && punct(tokens, i + 1) == Some(Punct::Colon) => {
            Ok(i + 2)
        }
        TokenValue::Ident(w) if w == "continue" => {
            if in_do {
                let loc = &tokens[i].location;
                return Err(semantic_error(
                    Span::new(loc.start, loc.end),
                    "`continue` inside a `do ... while` loop skips the `while` condition in Naga; \
                     guard the remainder of the loop body with an `if` instead"
                        .to_owned(),
                ));
            }
            while i < tokens.len() && punct(tokens, i) != Some(Punct::Semicolon) {
                i += 1;
            }
            Ok((i + 1).min(tokens.len()))
        }
        _ => {
            let mut depth = 0usize;
            while i < tokens.len() {
                match punct(tokens, i) {
                    Some(Punct::LeftParen | Punct::LeftBracket | Punct::LeftBrace) => depth += 1,
                    Some(Punct::RightParen | Punct::RightBracket) => {
                        depth = depth.saturating_sub(1);
                    }
                    Some(Punct::RightBrace) if depth > 0 => depth -= 1,
                    Some(Punct::RightBrace) => return Ok(i),
                    Some(Punct::Semicolon) if depth == 0 => return Ok(i + 1),
                    _ => {}
                }
                i += 1;
            }
            Ok(i)
        }
    }
}

/// Reject `continue` statements whose innermost enclosing loop is `do ... while`.
pub fn reject_do_while_continue(tokens: &[Token]) -> Result<(), ParseErrors> {
    let mut i = 0usize;
    while i < tokens.len() {
        if punct(tokens, i) == Some(Punct::LeftBrace) {
            if i > 0 && punct(tokens, i - 1) == Some(Punct::RightParen) {
                i = scan_stmt_for_do_continue(tokens, i, false)?;
            } else {
                i = skip_balanced(tokens, i, Punct::LeftBrace, Punct::RightBrace);
            }
        } else {
            i += 1;
        }
    }
    Ok(())
}
