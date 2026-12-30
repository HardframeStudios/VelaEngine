//! Rewrites GLSL lists of variables that the front end reads with another type.
//!
//! In `float a[2], b` `naga` 30 hands the `[2]` on to `b`. A source with such a list is written out
//! again before it is parsed, after macros and `#if`, as `float a[2]; float b`. Any other source
//! goes to the front end as it is.

use crate::error::ShaderError;
use naga::{
    FastHashMap, Module,
    front::glsl::{Frontend, Options, ParseErrors},
};
use pp_rs::token::{Punct, Token, TokenValue};
use std::{borrow::Cow, ops::Range};

/// The front end behind [`split_lists`].
pub struct ListsFrontend {
    pub frontend: Frontend,
    /// The source may have a list to split.
    pub lists: bool,
}

impl ListsFrontend {
    pub fn new(source: &str) -> Self {
        Self {
            frontend: Frontend::default(),
            lists: may_declare_lists(source),
        }
    }

    /// Parse one entry point. The text is what the places of the module and of its errors are in.
    pub fn parse<'a>(
        &mut self,
        options: &Options,
        source: &'a str,
    ) -> Result<(Cow<'a, str>, Result<Module, ParseErrors>), ShaderError> {
        if self.lists
            && let Some(split) = split_lists(source, &options.defines)?
        {
            let parsed = self.frontend.parse(options, &split);
            if parsed.is_ok() {
                return Ok((Cow::Owned(split), parsed));
            }
            // An error in the source as written has places that its author knows.
            let as_written = self.frontend.parse(options, source);
            return Ok(if as_written.is_err() {
                (Cow::Borrowed(source), as_written)
            } else {
                (Cow::Owned(split), parsed)
            });
        }
        let parsed = self.frontend.parse(options, source);
        Ok((Cow::Borrowed(source), parsed))
    }
}

/// Tokens of any source, after macros and `#if`.
pub fn glsl_token_results<'a>(
    source: &'a str,
    defines: &naga::FastHashMap<String, String>,
) -> pp_rs::pp::Preprocessor<'a> {
    let mut tokens = pp_rs::pp::Preprocessor::new(source);
    for (name, value) in defines {
        // A definition with an error has already failed in the front end.
        if tokens.add_define(name, value).is_err() {
            break;
        }
    }
    tokens
}

/// The source to give to the front end instead, or `None` to keep it.
pub fn split_lists(
    source: &str,
    defines: &FastHashMap<String, String>,
) -> Result<Option<String>, ShaderError> {
    let words = glsl_token_results(source, defines).map(|token| token.map(|token| word(&token)));
    // The front end reports a source without tokens better.
    let Ok(words) = words.collect::<Result<Vec<_>, _>>() else {
        return Ok(None);
    };
    let mut text = Text::new(words);
    let rewritten = text.part_lists()?;
    Ok(rewritten.then(|| text.finish()))
}

/// Whether a source may have a list that the front end gets wrong: a quick look at the text before
/// macros, once for all entries. It may find too much, never too little.
pub fn may_declare_lists(source: &str) -> bool {
    let text = without_comments(source);
    let mut code = String::with_capacity(text.len());
    for line in text.lines() {
        let Some(directive) = line.trim_start().strip_prefix('#') else {
            code.push_str(line);
            code.push('\n');
            continue;
        };
        if directive.trim_start().starts_with("define")
            && (directive.contains('[') || line.ends_with('\\') || parts_sized(directive, true))
        {
            return true;
        }
    }
    parts_sized(&code, false)
}

/// Whether a comma outside of brackets follows an array, or in a macro any such comma.
pub fn parts_sized(code: &str, any: bool) -> bool {
    let (mut depth, mut sized, mut value) = (0_usize, any, false);
    let mut last = b';';
    code.bytes().enumerate().any(|(i, byte)| {
        match byte {
            // The header of a loop holds statements.
            b'(' if depth == 0 && code[..i].trim_end().ends_with("for") => {}
            b'(' | b'[' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b']' => {
                depth = depth.saturating_sub(1);
                sized |= depth == 0 && !value;
            }
            b';' | b'{' | b'}' => (depth, sized, value) = (0, any, false),
            b'=' if depth == 0 => value = true,
            // After `}` it is a list of values, or the values of an array end.
            b',' if depth == 0 && (sized || last == b'}') => return true,
            b',' if depth == 0 => value = false,
            _ => {}
        }
        if !byte.is_ascii_whitespace() {
            last = byte;
        }
        false
    })
}

/// A list of variables with one type, up to one of its commas.
pub struct List {
    /// Qualifiers and type.
    pub ty: Range<usize>,
    /// The name of the last variable before the comma.
    pub name: usize,
}

/// A source as words, one for a token.
pub struct Text {
    pub words: Vec<String>,
    /// For a bracket of any kind, the place of the other one.
    pub partner: Vec<usize>,
}

impl Text {
    pub fn new(words: Vec<String>) -> Self {
        Self {
            partner: Vec::with_capacity(words.len()),
            words,
        }
    }

    pub fn is(&self, at: usize, word: &str) -> bool {
        self.words.get(at).is_some_and(|w| w == word)
    }

    pub fn pair_brackets(&mut self) {
        self.partner.clear();
        self.partner.resize(self.words.len(), usize::MAX);
        let mut open = Vec::with_capacity(16);
        for (i, word) in self.words.iter().enumerate() {
            match word.as_str() {
                "(" | "[" | "{" => open.push(i),
                ")" | "]" | "}" => {
                    if let Some(start) = open.pop() {
                        self.partner[start] = i;
                        self.partner[i] = start;
                    }
                }
                _ => {}
            }
        }
    }

    pub fn opens(&self, at: usize) -> bool {
        matches!(self.words[at].as_str(), "(" | "[" | "{") && self.partner[at] != usize::MAX
    }

    pub fn closes(&self, at: usize) -> bool {
        matches!(self.words[at].as_str(), ")" | "]" | "}") && self.partner[at] != usize::MAX
    }

    pub fn replace(&mut self, range: Range<usize>, words: Vec<String>) {
        self.words.splice(range, words);
        self.pair_brackets();
    }

    pub fn finish(self) -> String {
        let length: usize = self.words.iter().map(|word| word.len() + 1).sum();
        let mut out = String::with_capacity(length);
        for word in &self.words {
            out.push_str(word);
            // A directive ends its line itself.
            if !word.starts_with('\n') {
                out.push(if word == ";" { '\n' } else { ' ' });
            }
        }
        out
    }

    pub fn is_name(&self, at: usize) -> bool {
        self.words.get(at).is_some_and(|word| {
            word.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                && !matches!(word.as_str(), "return" | "else" | "do" | "case")
        })
    }

    /// Where the type starts that stands before a name which is declared.
    pub fn type_before(&self, name: usize) -> Option<usize> {
        let (mut at, mut start) = (name, None);
        while at > 0 {
            let last = at - 1;
            if self.is_name(last) {
                at = last;
                start = Some(at);
            } else if !self.closes(last) {
                break;
            } else if !self.is(last, ")") {
                // Sizes, or the members of a struct.
                at = self.partner[last];
            } else if self.partner[last] > 0 && self.is(self.partner[last] - 1, "layout") {
                at = self.partner[last] - 1;
                start = Some(at);
            } else {
                break;
            }
        }
        start
    }

    /// The bracket around a place.
    pub fn enclosing(&self, at: usize) -> Option<usize> {
        let mut at = at;
        while at > 0 {
            at -= 1;
            if self.closes(at) {
                at = self.partner[at];
            } else if self.opens(at) {
                return Some(at);
            }
        }
        None
    }

    /// The list of variables that the comma at `comma` parts, if it does.
    pub fn list_before(&self, comma: usize) -> Option<List> {
        let (mut at, mut name) = (comma, None);
        while at > 0 {
            at -= 1;
            if self.closes(at) {
                let open = self.partner[at];
                let values = open > 0 && self.is(open - 1, "=");
                if self.is(at, "}") && !values {
                    return None;
                }
                at = open;
            } else if self.opens(at) || self.is(at, ";") {
                return None;
            } else if self.is(at, ",") {
                name = name.or(Some(at + 1));
            } else if self.is_name(at)
                && let Some(start) = self.type_before(at)
            {
                return Some(List {
                    ty: start..at,
                    name: name.unwrap_or(at),
                });
            }
        }
        None
    }

    /// `float a[2], b` becomes `float a[2]; float b`.
    pub fn part_lists(&mut self) -> Result<bool, ShaderError> {
        self.pair_brackets();
        let mut parted = false;
        let mut at = 0;
        while at < self.words.len() {
            if self.is(at, ",")
                && let Some(List { ty, name }) = self.list_before(at)
                && self.is(name + 1, "[")
            {
                let around = self.enclosing(at).filter(|&open| self.is(open, "("));
                if around.is_none() {
                    let mut words = Vec::with_capacity(ty.len() + 1);
                    words.push(";".to_owned());
                    words.extend(self.type_again(ty));
                    self.replace(at..at + 1, words);
                    parted = true;
                } else if around.is_some_and(|open| open > 0 && self.is(open - 1, "for")) {
                    return Err(ShaderError::Validation(format!(
                        "`{} {}[…], {}` in the header of a loop: the compiler would give the size of the first variable to the second; declare the array before the loop",
                        self.words[ty].join(" "),
                        self.words[name],
                        self.words[at + 1],
                    )));
                }
            }
            at += 1;
        }
        Ok(parted)
    }

    /// The words of a type for one more declaration: a struct is defined once.
    pub fn type_again(&self, ty: Range<usize>) -> Vec<String> {
        let mut words = Vec::with_capacity(ty.len());
        let mut at = ty.start;
        while at < ty.end {
            if self.is(at, "{") && self.opens(at) {
                at = self.partner[at];
            } else if !self.is(at, "struct") {
                words.push(self.words[at].clone());
            }
            at += 1;
        }
        words
    }
}

/// A token as text. Directives are lines of their own and start with `\n`.
pub fn word(token: &Token) -> String {
    let directive = |name: &str, tokens: &[Token]| {
        let mut line = format!("\n#{name}");
        for token in tokens {
            line.push(' ');
            line.push_str(&word(token));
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

pub fn without_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find('/') {
        out.push_str(&rest[..start]);
        let comment = &rest[start..];
        let end = if comment.starts_with("//") {
            comment.find('\n')
        } else if comment.starts_with("/*") {
            out.push(' ');
            comment.find("*/").map(|end| end + 2)
        } else {
            out.push('/');
            Some(1)
        };
        rest = &comment[end.unwrap_or(comment.len())..];
    }
    out.push_str(rest);
    out
}
