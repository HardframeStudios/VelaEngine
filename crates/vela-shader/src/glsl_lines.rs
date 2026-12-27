//! Lines of a source that is written out again: each word keeps the place it comes from.

use crate::{
    glsl::{push_line_mark, source_places},
    glsl_effects::word,
};
use pp_rs::token::Token;
use std::{borrow::Borrow, ops::Deref};

/// A token as text.
#[derive(Clone, Debug)]
pub struct Word {
    pub text: String,
    /// The line of the source, from 1, or 0 for a word that was added.
    pub line: usize,
}

impl Deref for Word {
    type Target = String;

    fn deref(&self) -> &String {
        &self.text
    }
}

impl Borrow<str> for Word {
    fn borrow(&self) -> &str {
        &self.text
    }
}

/// A word that is in no source.
impl From<&str> for Word {
    fn from(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            line: 0,
        }
    }
}

/// Where the lines of a source start, and which file and line each of them is.
pub struct Lines<'a> {
    pub starts: Vec<usize>,
    pub places: Vec<Option<(&'a str, usize)>>,
}

impl<'a> Lines<'a> {
    pub fn new(source: &'a str) -> Self {
        let places: Vec<_> = source_places(source).collect();
        let mut starts = Vec::with_capacity(places.len() + 1);
        starts.push(0);
        starts.extend(source.match_indices('\n').map(|(at, _)| at + 1));
        Self { starts, places }
    }

    pub fn word(&self, token: &Token) -> Word {
        let start = token.location.start as usize;
        Word {
            text: word(token),
            line: self.starts.partition_point(|&line| line <= start),
        }
    }

    /// The file and the line in it that `line` of the source comes from.
    pub fn place(&self, line: usize) -> Option<(&'a str, usize)> {
        *self.places.get(line.checked_sub(1)?)?
    }

    /// `words` as text that names the same places as the source.
    pub fn write(&self, words: &[Word], out: &mut String) {
        let mut line = 0;
        let mut place = None;
        for word in words {
            if word.line != 0 && word.line != line {
                line = word.line;
                let next = self.place(line);
                if next.is_some() && !out.ends_with('\n') {
                    out.push('\n');
                }
                let expected = place.map(|(name, number)| (name, number + 1));
                if let Some((name, number)) = next.filter(|_| next != expected) {
                    push_line_mark(out, name, number);
                }
                place = next;
            }
            out.push_str(word);
            if word.ends_with('\n') {
                // A directive takes lines of its own: what follows needs its place again.
                (line, place) = (0, None);
            } else {
                let ends = word.text == ";" && place.is_none();
                out.push(if ends { '\n' } else { ' ' });
            }
        }
    }
}
