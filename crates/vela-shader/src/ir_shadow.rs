//! Levels and gradients asked of a shadow map that the GLSL front end drops.

use crate::{error::ShaderError, glsl::glsl_tokens, ir_remap::collect_calls};
use naga::{Block, Expression, FastHashMap, Function, Module, SampleLevel};
use pp_rs::token::{Punct, Token, TokenValue};
use std::collections::HashSet;

/// WGSL compares depth at level 0 only. The front end (`naga` 30) takes any level of a `textureLod`
/// and any gradients of a `textureGrad` for zero and leaves no trace of them, so others would
/// silently read the wrong map.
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
        if samples.contains(&token.location.start) && drops_level(&tokens, at) {
            return Err(ShaderError::Validation(
                "textureLod or textureGrad of a shadow sampler: WGSL compares depth at level 0 only; write the level as the constant 0.0, or both gradients as constant zeros".into(),
            ));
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

/// Whether `textureLod(sampler…Shadow(…), coordinates, level…)` or `textureGrad(…, x, y…)` at `at`
/// asks for anything but a constant zero.
pub fn drops_level(tokens: &[Token], at: usize) -> bool {
    let choosing = match word(tokens, at) {
        Some("textureLod" | "textureLodOffset" | "textureProjLod" | "textureProjLodOffset") => 1,
        Some("textureGrad" | "textureGradOffset" | "textureProjGrad" | "textureProjGradOffset") => {
            2
        }
        _ => return false,
    };
    // `textureLod((sampler2DShadow(…)), …)` is the same call.
    let shadow = (at + 2..)
        .find(|&i| punct(tokens, i) != Some(Punct::LeftParen))
        .and_then(|sampler| word(tokens, sampler))
        .is_some_and(|sampler| sampler.ends_with("Shadow"));
    shadow
        && argument_starts(tokens, at + 1)
            .into_iter()
            .skip(2)
            .take(choosing)
            .any(|argument| constant_at(tokens, argument) != Some(0.))
}

/// Where the arguments of the call with its `(` at `open` start.
pub fn argument_starts(tokens: &[Token], open: usize) -> Vec<usize> {
    let mut starts = Vec::with_capacity(8);
    starts.push(open + 1);
    let mut depth = 0_u32;
    for (i, token) in tokens.iter().enumerate().skip(open) {
        match token.value {
            TokenValue::Punct(Punct::LeftParen | Punct::LeftBracket) => depth += 1,
            TokenValue::Punct(Punct::RightParen | Punct::RightBracket) => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    break;
                }
            }
            TokenValue::Punct(Punct::Comma) if depth == 1 => starts.push(i + 1),
            _ => {}
        }
    }
    starts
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
/// A vector whose components are all the same number counts as that number.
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
                "vec2" | "vec3" => self.components(),
                name => named_constant(&self.tokens[..at], name),
            },
            _ => None,
        }
    }

    /// The number that every component in `(…)` is.
    pub fn components(&mut self) -> Option<f64> {
        self.take(Punct::LeftParen)?;
        let first = self.sum()?;
        while self.take(Punct::Comma).is_some() {
            self.sum().filter(|&next| next == first)?;
        }
        self.take(Punct::RightParen)?;
        Some(first)
    }
}

/// Value of `name` as seen from the end of `before`, when it is declared as a plain `const` there.
pub fn named_constant(before: &[Token], name: &str) -> Option<f64> {
    let declared = declaration_in_sight(before, name)?;
    let constant =
        (declared.saturating_sub(3)..declared).find(|&i| word(before, i) == Some("const"))?;
    // The value after `layout(constant_id = 1)` can be replaced, and a name declared right after
    // `if (…)`, `else` or in `for (…)` is gone after that statement.
    let plain = match constant.checked_sub(1).map(|i| &before[i].value) {
        Some(TokenValue::Punct(end)) => matches!(
            end,
            Punct::Semicolon | Punct::LeftBrace | Punct::RightBrace | Punct::Colon
        ),
        Some(TokenValue::Ident(_)) => false,
        _ => true,
    };
    (plain && punct(before, declared + 1)? == Punct::Equal)
        .then(|| constant_at(before, declared + 2))
        .flatten()
}

/// The last declaration of `name` that still holds at the end of `tokens`: not inside a block closed
/// before, nor between the parentheses in front of one or of a `;`, as a parameter or in `for (…)`.
pub fn declaration_in_sight(tokens: &[Token], name: &str) -> Option<usize> {
    let (mut closed, mut ended) = (0_u32, false);
    (0..tokens.len()).rev().find(|&i| {
        let punct = punct(tokens, i);
        let inside = closed > 0;
        match punct {
            Some(Punct::RightBrace) => closed += 1,
            Some(Punct::RightParen) if inside || ended => closed += 1,
            Some(Punct::LeftBrace | Punct::LeftParen) => closed = closed.saturating_sub(1),
            _ => {}
        }
        ended = closed == 0
            && (punct == Some(Punct::Semicolon) || inside && punct == Some(Punct::LeftBrace));
        closed == 0 && word(tokens, i) == Some(name) && declares(tokens, i)
    })
}

/// Whether the name at `at` is declared there: after a type, or later in `float a = 1.0, name = 2.0`.
pub fn declares(tokens: &[Token], at: usize) -> bool {
    let Some(last) = at.checked_sub(1) else {
        return false;
    };
    match &tokens[last].value {
        TokenValue::Ident(word) => !matches!(word.as_str(), "return" | "else" | "do"),
        TokenValue::Punct(Punct::RightBracket) => true,
        TokenValue::Punct(Punct::Comma) => !between_arguments(tokens, last),
        _ => false,
    }
}

/// Whether the `,` at `at` stands between arguments, not between declared names.
pub fn between_arguments(tokens: &[Token], at: usize) -> bool {
    let mut closed = 0_u32;
    for i in (0..at).rev() {
        match punct(tokens, i) {
            Some(Punct::RightParen | Punct::RightBracket) => closed += 1,
            Some(Punct::LeftParen | Punct::LeftBracket) if closed > 0 => closed -= 1,
            Some(Punct::LeftParen | Punct::LeftBracket) => {
                return i.checked_sub(1).and_then(|i| word(tokens, i)) != Some("for");
            }
            Some(Punct::Semicolon | Punct::LeftBrace | Punct::RightBrace) if closed == 0 => {
                return false;
            }
            _ => {}
        }
    }
    false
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
