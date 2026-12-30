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
    let invalid = || {
        ShaderError::Validation(
            "textureLod or textureGrad of a shadow sampler: WGSL compares depth at level 0 only; \
             write the level as the constant 0.0, or both gradients as constant zeros"
                .into(),
        )
    };

    for (at, token) in tokens.iter().enumerate() {
        if !samples.contains(&token.location.start) {
            continue;
        }
        for start in level_arguments(&tokens, at) {
            let end = expression_end(&tokens, start, |_| false).ok_or_else(invalid)?;
            let value = folded_argument(module, &tokens, start, end)
                .or_else(|| constant_at(&tokens, start));
            if value != Some(0.) {
                return Err(invalid());
            }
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
    level_arguments(tokens, at)
        .into_iter()
        .any(|argument| constant_at(tokens, argument) != Some(0.))
}

pub fn level_arguments(tokens: &[Token], at: usize) -> Vec<usize> {
    let choosing = match word(tokens, at) {
        Some("textureLod" | "textureLodOffset" | "textureProjLod" | "textureProjLodOffset") => 1,
        Some("textureGrad" | "textureGradOffset" | "textureProjGrad" | "textureProjGradOffset") => {
            2
        }
        _ => return Vec::default(),
    };
    // `textureLod((sampler2DShadow(…)), …)` is the same call.
    let shadow = (at + 2..)
        .find(|&i| punct(tokens, i) != Some(Punct::LeftParen))
        .and_then(|sampler| word(tokens, sampler))
        .is_some_and(|sampler| sampler.ends_with("Shadow"));
    if !shadow {
        return Vec::default();
    }
    argument_starts(tokens, at + 1)
        .into_iter()
        .skip(2)
        .take(choosing)
        .collect()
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

/// Locate a numeric expression in the preprocessed tokens. Naga owns its types and arithmetic.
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
        self.read_until(|_| false)
    }

    pub fn product(&mut self) -> Option<f64> {
        self.read_until(|p| matches!(p, Punct::Plus | Punct::Minus))
    }

    pub fn operand(&mut self) -> Option<f64> {
        self.read_until(|p| {
            matches!(
                p,
                Punct::Plus | Punct::Minus | Punct::Star | Punct::Slash | Punct::Percent
            )
        })
    }

    pub fn read_until(&mut self, stop: impl Fn(Punct) -> bool) -> Option<f64> {
        let start = self.at;
        let end = expression_end(self.tokens, start, stop)?;
        let value = evaluate(self.tokens, start, end)?;
        self.at = end;
        Some(value)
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
    plain_const(before, declared)?;
    constant_at(before, declared + 2)
}

pub fn plain_const(before: &[Token], declared: usize) -> Option<usize> {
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
    (plain && punct(before, declared + 1)? == Punct::Equal).then_some(constant)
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

/// Identify the complete argument, not a literal inside an expression.
pub fn expression_end(
    tokens: &[Token],
    start: usize,
    stop: impl Fn(Punct) -> bool,
) -> Option<usize> {
    let mut depth = 0usize;
    for (i, t) in tokens.iter().enumerate().skip(start) {
        match t.value {
            TokenValue::Punct(p)
                if depth == 0
                    && stop(p)
                    && i > start
                    && matches!(
                        tokens[i - 1].value,
                        TokenValue::Integer(_)
                            | TokenValue::Float(_)
                            | TokenValue::Ident(_)
                            | TokenValue::Punct(Punct::RightParen | Punct::RightBracket)
                    ) =>
            {
                return Some(i);
            }
            TokenValue::Punct(Punct::Semicolon | Punct::Comma | Punct::RightParen)
                if depth == 0 =>
            {
                return Some(i);
            }
            TokenValue::Punct(Punct::LeftParen | Punct::LeftBracket) => depth += 1,
            TokenValue::Punct(Punct::RightParen | Punct::RightBracket) => {
                depth = depth.checked_sub(1)?
            }
            _ => {}
        }
    }
    Some(tokens.len())
}

/// Read the same value from every lane. Unknown expressions, loads and
/// specialization overrides are not constant zero.
pub fn uniform_value(
    module: &Module,
    arena: &naga::Arena<Expression>,
    value: naga::Handle<Expression>,
) -> Option<f64> {
    use naga::Literal as L;
    match &arena[value] {
        Expression::Literal(L::F32(v)) => Some(f64::from(*v)),
        Expression::Literal(L::F64(v)) => Some(*v),
        Expression::Literal(L::I32(v)) => Some(f64::from(*v)),
        Expression::Literal(L::U32(v)) => Some(f64::from(*v)),
        Expression::ZeroValue(_) => Some(0.),
        Expression::Constant(c) => uniform_value(
            module,
            &module.global_expressions,
            module.constants[*c].init,
        ),
        Expression::Splat { value, .. } => uniform_value(module, arena, *value),
        Expression::Compose { components, .. } => {
            let (first, rest) = components.split_first()?;
            let v = uniform_value(module, arena, *first)?;
            rest.iter()
                .all(|&h| uniform_value(module, arena, h) == Some(v))
                .then_some(v)
        }
        _ => None,
    }
}

/// Spanless built-ins and local const loads have no directly usable value at
/// the call. Ask the same front end to fold just the argument and its visible
/// plain constants. Do not copy uniforms or executable statements.
pub fn evaluate(tokens: &[Token], start: usize, end: usize) -> Option<f64> {
    use naga::front::glsl::{Frontend, Options};
    let mut pending = Vec::with_capacity(4);
    pending.push(start..end);
    let mut declarations = std::collections::BTreeMap::new();
    while let Some(range) = pending.pop() {
        for i in range {
            let Some(name) = word(tokens, i) else {
                continue;
            };
            if punct(tokens, i + 1) == Some(Punct::LeftParen)
                || i > 0 && punct(tokens, i - 1) == Some(Punct::Dot)
            {
                continue;
            }
            let Some(declared) = declaration_in_sight(&tokens[..i], name) else {
                continue;
            };
            if declarations.contains_key(&declared) {
                continue;
            }
            let first = plain_const(tokens, declared)?;
            let init = declared + 2;
            let last = expression_end(tokens, init, |_| false)?;
            if last > i {
                return None;
            }
            declarations.insert(declared, first..last);
            pending.push(init..last);
        }
    }
    let mut text = String::with_capacity(128);
    text.push_str("#version 450\n");
    let append = |s: &mut String, seq: &[Token]| {
        for t in seq {
            s.push_str(&token_text(t));
            s.push(' ');
        }
    };
    for range in declarations.values() {
        append(&mut text, tokens.get(range.clone())?);
        text.push_str(";\n");
    }
    // The result type of a depth LOD is float. Derivatives can be vectors.
    let mut result_name = String::from("velaLodResult");
    while declarations
        .keys()
        .any(|&i| word(tokens, i) == Some(result_name.as_str()))
    {
        result_name.push('_');
    }
    let prefix = text.len();
    for ty in ["float", "vec2", "vec3"] {
        text.truncate(prefix);
        text.push_str("const ");
        text.push_str(ty);
        text.push(' ');
        text.push_str(&result_name);
        text.push_str(" = ");
        append(&mut text, tokens.get(start..end)?);
        text.push_str(";\nvoid main(){}");
        if let Ok(m) = Frontend::default().parse(&Options::from(naga::ShaderStage::Fragment), &text)
        {
            let (_, result) = m.constants.iter().last()?;
            return uniform_value(&m, &m.global_expressions, result.init);
        }
    }
    None
}

/// Some operators keep their exact span even though the image operation lost
/// its operand. Avoid guessing from arena order, nested expressions or macros.
pub fn folded_argument(module: &Module, tokens: &[Token], start: usize, end: usize) -> Option<f64> {
    let arg = tokens.get(start..end)?;
    let first = arg.first()?;
    if let [token] = arg {
        match &token.value {
            TokenValue::Integer(n) => return Some(n.value as f64),
            TokenValue::Float(n) => return Some(f64::from(n.value)),
            TokenValue::Ident(name) => {
                let at = declaration_in_sight(&tokens[..start], name)?;
                plain_const(tokens, at)?;
                let offset = tokens[at].location.start as usize;
                for (handle, c) in module.constants.iter() {
                    if c.name.as_ref() == Some(name)
                        && module
                            .constants
                            .get_span(handle)
                            .to_range()
                            .is_some_and(|r| r.start == offset)
                    {
                        return uniform_value(module, &module.global_expressions, c.init);
                    }
                }
            }
            _ => {}
        }
    }
    if arg
        .windows(2)
        .any(|p| p[0].location.end > p[1].location.start)
    {
        return None;
    }
    let span = first.location.start as usize..arg.last()?.location.end as usize;
    let mut found = None;
    for (_, function) in module.functions.iter() {
        let arena = &function.expressions;
        for (h, expr) in arena.iter() {
            if arena.get_span(h).to_range().as_ref() == Some(&span) {
                let value = match *expr {
                    Expression::Load { pointer } if arg.len() == 1 => {
                        let Expression::LocalVariable(local) = arena[pointer] else {
                            return None;
                        };
                        let at = declaration_in_sight(&tokens[..start], word(tokens, start)?)?;
                        plain_const(tokens, at)?;
                        if arena.get_span(pointer).to_range()?.start
                            != tokens[at].location.start as usize
                        {
                            return None;
                        }
                        uniform_value(module, arena, function.local_variables[local].init?)?
                    }
                    _ => uniform_value(module, arena, h)?,
                };
                if found.is_some_and(|prior| prior != value) {
                    return None;
                }
                found = Some(value);
            }
        }
    }
    found
}

/// A token as text. Directives are lines of their own and start with `\n`.
pub fn token_text(token: &Token) -> String {
    let directive = |name: &str, tokens: &[Token]| {
        let mut line = format!("\n#{name}");
        for token in tokens {
            line.push(' ');
            line.push_str(&token_text(token));
        }
        line.push('\n');
        line
    };
    match &token.value {
        TokenValue::Ident(name) => name.clone(),
        TokenValue::Integer(integer) if integer.signed => integer.value.to_string(),
        TokenValue::Integer(integer) => format!("{}u", integer.value),
        TokenValue::Float(float) => format!("{:?}", float.value),
        TokenValue::Punct(punct) => punct_text(*punct).to_owned(),
        TokenValue::Version(version) => directive("version", &version.tokens),
        TokenValue::Extension(extension) => directive("extension", &extension.tokens),
        TokenValue::Pragma(pragma) => directive("pragma", &pragma.tokens),
    }
}

pub fn punct_text(punct: Punct) -> &'static str {
    match punct {
        Punct::AddAssign => "+=",
        Punct::SubAssign => "-=",
        Punct::MulAssign => "*=",
        Punct::DivAssign => "/=",
        Punct::ModAssign => "%=",
        Punct::LeftShiftAssign => "<<=",
        Punct::RightShiftAssign => ">>=",
        Punct::AndAssign => "&=",
        Punct::XorAssign => "^=",
        Punct::OrAssign => "|=",
        Punct::Increment => "++",
        Punct::Decrement => "--",
        Punct::LogicalAnd => "&&",
        Punct::LogicalOr => "||",
        Punct::LogicalXor => "^^",
        Punct::LessEqual => "<=",
        Punct::GreaterEqual => ">=",
        Punct::EqualEqual => "==",
        Punct::NotEqual => "!=",
        Punct::LeftShift => "<<",
        Punct::RightShift => ">>",
        Punct::LeftBrace => "{",
        Punct::RightBrace => "}",
        Punct::LeftParen => "(",
        Punct::RightParen => ")",
        Punct::LeftBracket => "[",
        Punct::RightBracket => "]",
        Punct::LeftAngle => "<",
        Punct::RightAngle => ">",
        Punct::Semicolon => ";",
        Punct::Comma => ",",
        Punct::Colon => ":",
        Punct::Dot => ".",
        Punct::Equal => "=",
        Punct::Bang => "!",
        Punct::Minus => "-",
        Punct::Tilde => "~",
        Punct::Plus => "+",
        Punct::Star => "*",
        Punct::Slash => "/",
        Punct::Percent => "%",
        Punct::Pipe => "|",
        Punct::Caret => "^",
        Punct::Ampersand => "&",
        Punct::Question => "?",
    }
}
