//! Rewrites GLSL declarations that the front end reads as other array types.
//!
//! `naga` 30 applies the sizes of `float a[2][3]` from left to right and gets three arrays of two:
//! other elements, and in a block other bytes. In `float a[2], b` it hands the `[2]` on to `b`.
//! A source with one of the two is written out again before it is parsed, after macros and `#if`:
//! `float a[3][2]`, which the front end reads as GLSL means `a[2][3]`, and `float a[2]; float b`.
//! What takes an element of an array stays. Any other source goes to the front end as it is.

use crate::{
    error::ShaderError,
    glsl_effects::{Calls, Text, is_word, word},
};
use naga::FastHashMap;
use std::ops::Range;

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
pub fn rewrite_arrays(
    source: &str,
    defines: &FastHashMap<String, String>,
) -> Result<Option<String>, ShaderError> {
    let words = glsl_token_results(source, defines).map(|token| token.map(|token| word(&token)));
    // The front end reports a source without tokens better.
    let Ok(words) = words.collect::<Result<Vec<_>, _>>() else {
        return Ok(None);
    };
    let mut text = Text::new(words, Calls::default());
    let rewritten = text.turn_sizes() | text.part_lists()?;
    Ok(rewritten.then(|| text.finish()))
}

/// Whether a source may declare what the front end gets wrong: a quick look at the text before
/// macros, once for all entries. `code` has no comments and no directives, `macros` are the lines
/// after `#define`. It may find too much, never too little.
pub fn may_declare_arrays(code: &str, macros: &[&str]) -> bool {
    macros
        .iter()
        .any(|line| line.contains('[') || line.ends_with('\\') || parts_sized(line, true))
        || parts_sized(code, false)
        || code.match_indices(']').any(|(i, _)| {
            let rest = code[i + 1..].trim_start();
            if rest.starts_with('[') {
                return may_declare(code, i);
            }
            // `float[3] a[2]` is right, but a macro may leave nothing of what is between.
            let gap = rest.trim_start_matches(|c: char| c == ')' || c.is_whitespace());
            gap.len() < rest.len() && gap.starts_with('[')
        })
}

/// Whether the array with a size or an index that ends at `close` may be one that is declared.
pub fn may_declare(code: &str, close: usize) -> bool {
    let mut before = &code[..=close];
    while before.ends_with(']') {
        let open = end_of_brackets(before.bytes().rev(), b']', b'[');
        before = before[..before.len() - open].trim_end();
    }
    let owner = before.trim_end_matches(is_word).trim_end();
    let word = &owner[owner.trim_end_matches(is_word).len()..];
    // Neither a member, nor an operand, nor the start of a statement.
    let used = owner.is_empty()
        || owner.ends_with(|c: char| ".=+-*/%<>&|^!~?:;{[".contains(c))
        || matches!(word, "return" | "else" | "do" | "case");
    let next = code[close + 1..].trim_start();
    let after = next[end_of_brackets(next.bytes(), b'[', b']')..].trim_start();
    !used || after.starts_with(|c: char| c == '(' || is_word(c))
}

/// The length of the brackets that `bytes` start with.
pub fn end_of_brackets(bytes: impl Iterator<Item = u8>, open: u8, close: u8) -> usize {
    let (mut depth, mut length) = (0_usize, 0);
    for byte in bytes {
        length += 1;
        if byte == open {
            depth += 1;
        } else if byte == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                break;
            }
        }
    }
    length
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

impl Text {
    pub fn is_name(&self, at: usize) -> bool {
        self.words.get(at).is_some_and(|word| {
            word.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                && !matches!(word.as_str(), "return" | "else" | "do" | "case")
        })
    }

    /// `a[2][3]` becomes `a[3][2]` where it declares.
    pub fn turn_sizes(&mut self) -> bool {
        self.pair_brackets();
        let mut turned = false;
        for at in 1..self.words.len() {
            if !self.is(at, "[") || self.is(at - 1, "]") {
                continue;
            }
            let mut sizes = Vec::with_capacity(4);
            let mut end = at;
            while self.is(end, "[") && self.opens(end) {
                let next = self.partner[end] + 1;
                sizes.push(end..next);
                end = next;
            }
            if sizes.len() > 1 && self.declares(at - 1, end) {
                let sizes = sizes.into_iter().rev();
                let words = sizes.flat_map(|size| self.words[size].iter().cloned());
                let words = words.collect();
                self.replace(at..end, words);
                turned = true;
            }
        }
        turned
    }

    /// Whether the brackets between the word at `owner` and `end` are sizes, not indices.
    pub fn declares(&self, owner: usize, end: usize) -> bool {
        // `float[2][3] a` and `float[2][3](…)`.
        if self.is_name(end) || self.is(end, "(") {
            return true;
        }
        if !self.is_name(owner) || owner == 0 {
            return false;
        }
        if self.type_before(owner).is_some() {
            return true;
        }
        // `float a, b[2][3]`, or a parameter without a name.
        let parameter = || {
            let open = self.enclosing(owner)?;
            (open > 0 && self.is(open, "(")).then(|| self.type_before(open - 1))?
        };
        self.is(owner - 1, ",") && self.list_before(owner - 1).is_some()
            || (self.is(owner - 1, ",") || self.is(owner - 1, "(")) && parameter().is_some()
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
