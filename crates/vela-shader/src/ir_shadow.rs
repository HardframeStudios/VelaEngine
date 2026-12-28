//! Levels asked of a shadow map that the GLSL front end drops.

use crate::{
    error::ShaderError,
    glsl::{glsl_tokens, place_in},
    ir_remap::collect_calls,
};
use naga::{Block, Expression, FastHashMap, Function, Module, SampleLevel};
use pp_rs::token::{Punct, Token, TokenValue};
use std::collections::HashSet;

/// WGSL compares depth at level 0 only. The front end (`naga` 30) takes any level of a `textureLod`
/// for zero and leaves no trace of it, so another level would silently read the wrong map.
/// Call before the samples without a level are set to level 0.
pub fn reject_shadow_levels(
    module: &Module,
    source: &str,
    defines: &FastHashMap<String, String>,
) -> Result<(), ShaderError> {
    let samples = level_zero_comparisons(module);
    if samples.is_empty() {
        return Ok(());
    }
    let tokens: Vec<Token> = glsl_tokens(source, defines).collect();
    for (at, token) in tokens.iter().enumerate() {
        if samples.contains(&token.location.start)
            && let Some(level) = shadow_level(&tokens, at)
            && constant_at(&tokens, level) != Some(0.)
        {
            return Err(ShaderError::Validation(format!(
                "{}textureLod of a shadow sampler: WGSL compares depth at level 0 only; write the level as the constant 0.0",
                place_in(source, token.location.start as usize)
            )));
        }
    }
    Ok(())
}

/// Where the depth comparisons at level 0 that the entries reach start in the source.
pub fn level_zero_comparisons(module: &Module) -> HashSet<u32> {
    let mut found = HashSet::new();
    let mut calls = Vec::with_capacity(module.functions.len());
    let mut visit = |function: &Function, body: &Block, calls: &mut Vec<_>| {
        found.extend(function.expressions.iter().filter_map(|(handle, e)| {
            matches!(
                e,
                Expression::ImageSample {
                    depth_ref: Some(_),
                    level: SampleLevel::Zero,
                    ..
                }
            )
            .then(|| function.expressions.get_span(handle).to_range())
            .flatten()
            .and_then(|range| u32::try_from(range.start).ok())
        }));
        collect_calls(body, calls);
    };
    for entry in &module.entry_points {
        visit(&entry.function, &entry.function.body, &mut calls);
    }
    let mut seen = HashSet::with_capacity(module.functions.len());
    while let Some(handle) = calls.pop() {
        if seen.insert(handle) {
            let function = &module.functions[handle];
            visit(function, &function.body, &mut calls);
        }
    }
    found
}

/// The token where the level of a `textureLod(sampler…Shadow(…), coordinates, level…)` at `at` starts.
pub fn shadow_level(tokens: &[Token], at: usize) -> Option<usize> {
    let with_level = matches!(
        word(tokens, at)?,
        "textureLod" | "textureLodOffset" | "textureProjLod" | "textureProjLodOffset"
    );
    // `textureLod((sampler2DShadow(…)), …)` is the same call.
    let sampler = (at + 2..).find(|&i| punct(tokens, i) != Some(Punct::LeftParen))?;
    let shadow = word(tokens, sampler)?.ends_with("Shadow");
    if !with_level || !shadow {
        return None;
    }
    let (mut depth, mut commas) = (0_u32, 0_u32);
    for (i, token) in tokens.iter().enumerate().skip(at + 1) {
        match token.value {
            TokenValue::Punct(Punct::LeftParen | Punct::LeftBracket) => depth += 1,
            TokenValue::Punct(Punct::RightParen | Punct::RightBracket) => {
                depth = depth.checked_sub(1).filter(|&depth| depth > 0)?;
            }
            TokenValue::Punct(Punct::Comma) if depth == 1 => {
                commas += 1;
                if commas == 2 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Value of the constant expression that starts at `at` and ends its argument or declaration.
/// `None` when it depends on anything but literals and `const` names.
pub fn constant_at(tokens: &[Token], at: usize) -> Option<f64> {
    let mut expression = Constant { tokens, at };
    let value = expression.sum()?;
    matches!(
        punct(tokens, expression.at)?,
        Punct::Comma | Punct::RightParen | Punct::Semicolon
    )
    .then_some(value)
}

/// Reads a constant number: signs, `+ - *`, parentheses, scalar conversions and `const` names.
pub struct Constant<'a> {
    pub tokens: &'a [Token],
    pub at: usize,
}

impl Constant<'_> {
    pub fn take(&mut self, wanted: Punct) -> Option<()> {
        (punct(self.tokens, self.at)? == wanted).then(|| self.at += 1)
    }

    pub fn sum(&mut self) -> Option<f64> {
        let mut value = self.product()?;
        loop {
            if self.take(Punct::Plus).is_some() {
                value += self.product()?;
            } else if self.take(Punct::Minus).is_some() {
                value -= self.product()?;
            } else {
                return Some(value);
            }
        }
    }

    pub fn product(&mut self) -> Option<f64> {
        let mut value = self.operand()?;
        while self.take(Punct::Star).is_some() {
            value *= self.operand()?;
        }
        Some(value)
    }

    pub fn operand(&mut self) -> Option<f64> {
        let at = self.at;
        self.at += 1;
        match &self.tokens.get(at)?.value {
            TokenValue::Integer(integer) => Some(integer.value as f64),
            TokenValue::Float(float) => Some(f64::from(float.value)),
            TokenValue::Punct(Punct::Minus) => Some(-self.operand()?),
            TokenValue::Punct(Punct::Plus) => self.operand(),
            TokenValue::Punct(Punct::LeftParen) => {
                let value = self.sum()?;
                self.take(Punct::RightParen)?;
                Some(value)
            }
            TokenValue::Ident(name) => match name.as_str() {
                "float" => self.operand(),
                "int" | "uint" => self.operand().map(f64::trunc),
                name => named_constant(&self.tokens[..at], name),
            },
            _ => None,
        }
    }
}

/// Value of the nearest declaration of `name` when that is a `const` one.
pub fn named_constant(before: &[Token], name: &str) -> Option<f64> {
    let declared = (1..before.len()).rev().find(|&i| {
        word(before, i) == Some(name)
            && word(before, i - 1).is_some_and(|w| !matches!(w, "return" | "else" | "do"))
    })?;
    let constant = (declared.saturating_sub(3)..declared).any(|i| word(before, i) == Some("const"));
    (constant && punct(before, declared + 1)? == Punct::Equal)
        .then(|| constant_at(before, declared + 2))
        .flatten()
}

pub fn word(tokens: &[Token], at: usize) -> Option<&str> {
    match &tokens.get(at)?.value {
        TokenValue::Ident(word) => Some(word),
        _ => None,
    }
}

pub fn punct(tokens: &[Token], at: usize) -> Option<Punct> {
    match tokens.get(at)?.value {
        TokenValue::Punct(punct) => Some(punct),
        _ => None,
    }
}
