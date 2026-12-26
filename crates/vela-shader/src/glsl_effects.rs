//! Rewrites GLSL that the front end would run in another order than the language says.
//!
//! `naga` 30 evaluates both sides of `&&` and `||`, skips the condition of `do … while` after a
//! `continue`, and evaluates the index of `d[k++] += 3` twice. It lowers `?:`, `for` and `,` as the
//! language says, so a source with one of the three is written out again with those, after macros
//! and `#if`. Any other source goes to the front end as it is.

use crate::{
    error::ShaderError,
    glsl::glsl_tokens,
    glsl_arrays::{may_declare_arrays, rewrite_arrays},
    ir_remap::collect_calls,
};
use naga::{
    Block, Expression, FastHashMap, Function, Handle, Module, Statement, TypeInner,
    front::glsl::{Frontend, Options, ParseErrors},
};
use pp_rs::token::{Punct, Token, TokenValue};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    ops::Range,
};

/// The front end behind [`rewrite_arrays`] and [`rewrite_effects`]. Reads each source once if there is nothing to rewrite.
pub struct EffectsFrontend {
    pub frontend: Frontend,
    pub forms: Forms,
    /// What the front end made of the source that [`Self::prepare`] left as it is.
    pub parsed: Option<Result<Module, ParseErrors>>,
}

impl EffectsFrontend {
    pub fn new(source: &str) -> Self {
        Self {
            frontend: Frontend::default(),
            forms: Forms::new(source),
            parsed: None,
        }
    }

    /// The source to [`parse`](Self::parse) for one entry point, and to look up its errors in.
    pub fn prepare<'a>(
        &mut self,
        options: &Options,
        source: &'a str,
    ) -> Result<Cow<'a, str>, ShaderError> {
        let arranged = if self.forms.arrays {
            rewrite_arrays(source, &options.defines)?
        } else {
            None
        };
        let arranged = arranged.map_or(Cow::Borrowed(source), Cow::Owned);
        let parsed = self.frontend.parse(options, &arranged);
        if parsed.is_err() && matches!(arranged, Cow::Owned(_)) {
            // An error in the source as written has places that its author knows.
            let as_written = self.frontend.parse(options, source);
            if as_written.is_err() {
                self.parsed = Some(as_written);
                return Ok(Cow::Borrowed(source));
            }
        }
        let rewritten = match &parsed {
            Ok(module) => rewrite_effects(module, &arranged, &options.defines, &self.forms)?,
            Err(_) => None,
        };
        self.parsed = rewritten.is_none().then_some(parsed);
        Ok(rewritten.map_or(arranged, Cow::Owned))
    }

    /// Parse what [`Self::prepare`] returned last.
    pub fn parse(&mut self, options: &Options, source: &str) -> Result<Module, ParseErrors> {
        (self.parsed.take()).unwrap_or_else(|| self.frontend.parse(options, source))
    }
}

/// The source to give to the front end instead, or `None` to keep it. `module` is what the front
/// end made of `source`, `forms` what [`Forms::new`] found in it.
pub fn rewrite_effects(
    module: &Module,
    source: &str,
    defines: &FastHashMap<String, String>,
    forms: &Forms,
) -> Result<Option<String>, ShaderError> {
    let mut names = module.functions.iter().filter_map(|(_, f)| f.name.as_ref());
    if !forms.certain && !names.any(|name| forms.names.contains(name)) {
        return Ok(None);
    }
    let calls = Calls::new(module);
    if !forms.certain && forms.names.is_disjoint(&calls.writing) {
        return Ok(None);
    }
    let words = glsl_tokens(source, defines).map(|token| word(&token));
    let mut text = Text::new(words.collect(), calls);
    let rewritten = text.name_indices()? | text.write_loops_as_for() | text.write_logic_as_choice();
    Ok(rewritten.then(|| text.finish()))
}

/// Where a source may hold what the front end gets wrong: a quick look at the text before macros,
/// once for all entries. It may find too much, never too little.
pub struct Forms {
    /// There is something to look at whatever the functions do.
    pub certain: bool,
    /// Names on the right of `&&` and `||` and in indices. Those of functions that write matter.
    pub names: HashSet<String>,
    /// The source may declare arrays that [`rewrite_arrays`] has to write in another way.
    pub arrays: bool,
}

impl Forms {
    pub fn new(source: &str) -> Self {
        let text = without_comments(source);
        let mut forms = Self {
            certain: holds_word(&text, "do") && holds_word(&text, "continue"),
            names: HashSet::with_capacity(64),
            arrays: false,
        };
        let mut macros = Vec::with_capacity(16);
        let starts = ["&&", "||", "["];
        let mut code = String::with_capacity(text.len());
        for line in text.lines() {
            let Some(directive) = line.trim_start().strip_prefix('#') else {
                code.push_str(line);
                code.push('\n');
                continue;
            };
            if directive.trim_start().starts_with("define") {
                // The form may stand in the macro and the effect in its argument.
                forms.certain |= line.ends_with('\\');
                forms.certain |= starts.iter().any(|start| directive.contains(start));
                forms.add(directive);
                macros.push(directive);
            }
        }
        forms.arrays = may_declare_arrays(&code, &macros);
        for start in starts {
            for (i, _) in code.match_indices(start) {
                forms.add(operand(&code[i + start.len()..]));
            }
        }
        forms
    }

    pub fn add(&mut self, text: &str) {
        self.certain |= assigns(text);
        for name in text.split(|c: char| !is_word(c)) {
            if name.starts_with(|c: char| !c.is_ascii_digit()) && !self.names.contains(name) {
                self.names.insert(name.to_owned());
            }
        }
    }
}

/// What the functions of a module do besides returning a value.
#[derive(Default)]
pub struct Calls {
    /// Functions that write anything but their own variables.
    pub writing: HashSet<String>,
    /// Which parameters are `out` or `inout`.
    pub by_reference: HashMap<String, Vec<bool>>,
    /// Functions without a value.
    pub without_value: HashSet<String>,
}

impl Calls {
    pub fn new(module: &Module) -> Self {
        let count = module.functions.len();
        let mut writes = HashSet::with_capacity(count);
        let mut by_reference = HashMap::<_, Vec<bool>>::with_capacity(count);
        let mut without_value = HashSet::with_capacity(count);
        let mut called = Vec::with_capacity(8);
        // The arena may hold a caller before what it calls.
        loop {
            let known = writes.len();
            for (handle, function) in module.functions.iter() {
                called.clear();
                collect_calls(&function.body, &mut called);
                if called.iter().any(|handle| writes.contains(handle))
                    || writes_outside(function, &function.body)
                {
                    writes.insert(handle);
                }
            }
            if writes.len() == known {
                break;
            }
        }
        for (_, function) in module.functions.iter() {
            let Some(name) = &function.name else { continue };
            let arguments = function.arguments.iter();
            let references =
                arguments.map(|a| matches!(module.types[a.ty].inner, TypeInner::Pointer { .. }));
            let known = by_reference.entry(name.clone()).or_default();
            for (i, reference) in references.enumerate() {
                match known.get_mut(i) {
                    Some(known) => *known |= reference,
                    None => known.push(reference),
                }
            }
            if function.result.is_none() {
                without_value.insert(name.clone());
            }
        }
        let name = |handle: &Handle<Function>| module.functions[*handle].name.clone();
        Self {
            writing: writes.iter().filter_map(name).collect(),
            by_reference,
            without_value,
        }
    }
}

/// Whether a function itself stores through anything but its own variables, or stops the shader.
pub fn writes_outside(function: &Function, block: &Block) -> bool {
    let own = |mut pointer: Handle<Expression>| {
        loop {
            match function.expressions[pointer] {
                Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                    pointer = base;
                }
                Expression::LocalVariable(_) => return true,
                _ => return false,
            }
        }
    };
    block.iter().any(|statement| match statement {
        Statement::Block(block) => writes_outside(function, block),
        Statement::If { accept, reject, .. } => {
            writes_outside(function, accept) || writes_outside(function, reject)
        }
        Statement::Switch { cases, .. } => cases
            .iter()
            .any(|case| writes_outside(function, &case.body)),
        Statement::Loop {
            body, continuing, ..
        } => writes_outside(function, body) || writes_outside(function, continuing),
        Statement::Store { pointer, .. } => !own(*pointer),
        Statement::Emit(_)
        | Statement::Break
        | Statement::Continue
        | Statement::Return { .. }
        | Statement::Call { .. } => false,
        _ => true,
    })
}

/// How the names of all variables start that are added to a source.
pub const ADDED_NAMES: &str = "vela_";

/// A source as words, one for a token.
pub struct Text {
    pub words: Vec<String>,
    /// Words like the added names: those of the source, then the added ones.
    pub taken: HashSet<String>,
    /// For a bracket of any kind, the place of the other one.
    pub partner: Vec<usize>,
    pub calls: Calls,
    /// Variables added for indices.
    pub indices: Vec<String>,
}

impl Text {
    pub fn new(words: Vec<String>, calls: Calls) -> Self {
        let taken = words.iter().filter(|word| word.starts_with(ADDED_NAMES));
        Self {
            taken: taken.cloned().collect(),
            partner: Vec::with_capacity(words.len()),
            words,
            calls,
            indices: Vec::with_capacity(4),
        }
    }

    pub fn is(&self, at: usize, word: &str) -> bool {
        self.words.get(at).is_some_and(|w| w == word)
    }

    /// A name for a variable to add, `kind` with the first number that the source does not use.
    pub fn new_name(&mut self, kind: &str) -> String {
        let mut number = 0_usize;
        loop {
            let name = format!("{ADDED_NAMES}{kind}{number}");
            if self.taken.insert(name.clone()) {
                return name;
            }
            number += 1;
        }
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

    /// The first place from `at` on, outside inner brackets, where `stop` holds.
    pub fn find(&self, range: Range<usize>, stop: impl Fn(usize) -> bool) -> usize {
        let mut at = range.start;
        while at < range.end && !stop(at) {
            at = if self.opens(at) {
                self.partner[at] + 1
            } else {
                at + 1
            };
        }
        at.min(range.end)
    }

    /// Whether running these words changes anything.
    pub fn has_effect(&self, mut range: Range<usize>) -> bool {
        range.any(|i| {
            let word = self.words[i].as_str();
            matches!(word, "++" | "--" | "=")
                || is_compound_assignment(word)
                || self.is(i + 1, "(") && self.calls.writing.contains(word)
        })
    }

    pub fn replace(&mut self, range: Range<usize>, words: Vec<String>) {
        self.words.splice(range, words);
        self.pair_brackets();
    }

    /// The source again. Declarations of indices come after `#version` and `#extension`.
    pub fn finish(self) -> String {
        let length: usize = self.words.iter().map(|word| word.len() + 1).sum();
        let mut out = String::with_capacity(length + 32 * self.indices.len());
        let body = self.words.iter().position(|word| !word.starts_with('\n'));
        let (directives, body) = self.words.split_at(body.unwrap_or(self.words.len()));
        out.extend(directives.iter().map(String::as_str));
        for name in &self.indices {
            out.push_str(&format!("uint {name};\n"));
        }
        for word in body {
            out.push_str(word);
            out.push(if word == ";" { '\n' } else { ' ' });
        }
        out
    }

    // `d[k++] += 3` is `(i = uint(k++), d[i] += 3)`.

    /// Evaluate once each index with an effect that the front end would evaluate twice.
    pub fn name_indices(&mut self) -> Result<bool, ShaderError> {
        self.pair_brackets();
        let first = self.indices.len();
        while let Some(place) = self.repeated_index()? {
            let name = self.new_name("index");
            let Range { start, end } = place.whole;
            let index = place.index;
            let mut words = Vec::with_capacity(end - start + 12);
            let mut add = |word: &str| words.push(word.to_owned());
            let (open, comma, close) = if place.statement {
                ("{", ";", "; }")
            } else {
                ("(", ",", ")")
            };
            [open, &name, "=", "uint", "("]
                .into_iter()
                .for_each(&mut add);
            self.words[index.clone()].iter().for_each(|word| add(word));
            [")", comma].into_iter().for_each(&mut add);
            self.words[start..index.start]
                .iter()
                .for_each(|word| add(word));
            add(&name);
            self.words[index.end..end].iter().for_each(|word| add(word));
            close.split(' ').for_each(&mut add);
            // The `;` of the statement stays behind the block as an empty one, which would part an
            // `if` from its `else`.
            let end = if place.statement { end + 1 } else { end };
            self.replace(start..end, words);
            self.indices.push(name);
        }
        Ok(self.indices.len() > first)
    }

    pub fn repeated_index(&self) -> Result<Option<RepeatedIndex>, ShaderError> {
        for i in 0..self.words.len() {
            if is_compound_assignment(&self.words[i]) && i > 0 {
                let start = self.start_of_place(i - 1);
                if let Some(index) = self.index_to_name(start..i) {
                    let mut choices = 0_usize;
                    let mut at = i + 1;
                    while at < self.words.len() {
                        match self.words[at].as_str() {
                            "," | ";" | ")" | "]" | "}" => break,
                            ":" if choices == 0 => break,
                            ":" => choices -= 1,
                            "?" => choices += 1,
                            _ => {}
                        }
                        at = if self.opens(at) {
                            self.partner[at] + 1
                        } else {
                            at + 1
                        };
                    }
                    return Ok(Some(RepeatedIndex {
                        whole: start..at,
                        index,
                        statement: false,
                    }));
                }
            }
            if let Some(place) = self.repeated_argument(i)? {
                return Ok(Some(place));
            }
        }
        Ok(None)
    }

    /// An `out` argument with such an index, in the call that starts at `at`.
    pub fn repeated_argument(&self, at: usize) -> Result<Option<RepeatedIndex>, ShaderError> {
        let Some(references) = self.calls.by_reference.get(&self.words[at]) else {
            return Ok(None);
        };
        // A definition has the type in front of the name.
        let defines = at > 0
            && self.words[at - 1].starts_with(|c: char| c.is_alphabetic() || c == '_')
            && !matches!(self.words[at - 1].as_str(), "return" | "else" | "do");
        if !self.is(at + 1, "(") || defines || !self.opens(at + 1) {
            return Ok(None);
        }
        let end = self.partner[at + 1];
        let mut start = at + 2;
        for reference in references {
            let stop = self.find(start..end, |i| self.is(i, ","));
            if *reference && let Some(index) = self.index_to_name(start..stop) {
                let has_no_value = self.calls.without_value.contains(&self.words[at]);
                let statement = has_no_value && self.starts_statement(at) && self.is(end + 1, ";");
                if has_no_value && !statement || self.depend_on_order(at + 2..start, index.clone())
                {
                    return Err(ShaderError::Validation(format!(
                        "`{}({})`: the compiler would run an index with a side effect twice; put it into a variable before the call",
                        self.words[at],
                        self.words[at + 2..end].join(" "),
                    )));
                }
                return Ok(Some(RepeatedIndex {
                    whole: at..end + 1,
                    index,
                    statement,
                }));
            }
            start = stop + 1;
            if start >= end {
                break;
            }
        }
        Ok(None)
    }

    /// Whether it matters which of two pieces of an expression runs first.
    pub fn depend_on_order(&self, a: Range<usize>, b: Range<usize>) -> bool {
        if !self.has_effect(a.clone()) && !self.has_effect(b.clone()) {
            return false;
        }
        let names = |range: Range<usize>| {
            range.filter(|&i| {
                self.words[i].starts_with(|c: char| c.is_alphabetic() || c == '_')
                    && !(i > 0 && self.is(i - 1, "."))
                    && (!self.is(i + 1, "(")
                        || self.calls.by_reference.contains_key(&self.words[i]))
            })
        };
        let calls = |range: Range<usize>| names(range).any(|i| self.is(i + 1, "("));
        let empty = |range: Range<usize>| names(range).next().is_none();
        calls(a.clone()) && !empty(b.clone())
            || calls(b.clone()) && !empty(a.clone())
            || names(a).any(|i| names(b.clone()).any(|j| self.words[i] == self.words[j]))
    }

    pub fn starts_statement(&self, at: usize) -> bool {
        at == 0
            || matches!(
                self.words[at - 1].as_str(),
                ";" | "{" | "}" | ")" | "else" | "do" | ":"
            )
    }

    /// Where the variable, members and indices that end at `last` start.
    pub fn start_of_place(&self, last: usize) -> usize {
        let mut at = last;
        loop {
            if self.closes(at) {
                at = self.partner[at];
                if self.is(at, "(") {
                    return at;
                }
            } else if at < 2 || !self.is(at - 1, ".") {
                return at;
            } else {
                at -= 1;
            }
            if at == 0 {
                return 0;
            }
            at -= 1;
        }
    }

    /// The next index to put into a variable. When one has an effect, those before it go first.
    pub fn index_to_name(&self, place: Range<usize>) -> Option<Range<usize>> {
        let mut indices = Vec::with_capacity(4);
        let mut at = place.start;
        while at < place.end {
            if self.is(at, "[") && self.opens(at) {
                indices.push(at + 1..self.partner[at]);
                at = self.partner[at];
            }
            at += 1;
        }
        if !indices.iter().any(|index| self.has_effect(index.clone())) {
            return None;
        }
        let named = |index: &Range<usize>| {
            let word = &self.words[index.start];
            index.len() == 1
                && (self.indices.contains(word) || word.starts_with(|c: char| c.is_ascii_digit()))
        };
        indices.into_iter().find(|index| !named(index))
    }

    // `do BODY while (C);` is `for (bool first = true; first ? true : (C); first = false) BODY`.

    pub fn write_loops_as_for(&mut self) -> bool {
        self.pair_brackets();
        let mut rewritten = false;
        while let Some(at) = (0..self.words.len()).find(|&i| self.skips_condition(i)) {
            let body = at + 1..self.end_of_statement(at + 1);
            let condition = body.end + 2..self.partner[body.end + 1];
            let name = self.new_name("first");
            let mut words = Vec::with_capacity(condition.end - at + 24);
            let mut add = |word: &str| words.push(word.to_owned());
            [
                "for", "(", "bool", &name, "=", "true", ";", &name, "?", "true", ":", "(",
            ]
            .into_iter()
            .for_each(&mut add);
            self.words[condition.clone()]
                .iter()
                .for_each(|word| add(word));
            [")", ";", &name, "=", "false", ")"]
                .into_iter()
                .for_each(&mut add);
            self.words[body].iter().for_each(|word| add(word));
            self.replace(at..condition.end + 2, words);
            rewritten = true;
        }
        rewritten
    }

    /// Whether a `do` starts at `at` whose own body holds a `continue`.
    pub fn skips_condition(&self, at: usize) -> bool {
        if !self.is(at, "do") {
            return false;
        }
        let end = self.end_of_statement(at + 1);
        let mut i = at + 1;
        while i < end {
            match self.words[i].as_str() {
                "continue" => return self.is(end, "while") && self.is(end + 1, "("),
                "for" | "while" | "do" => i = self.end_of_statement(i),
                _ => i += 1,
            }
        }
        false
    }

    pub fn end_of_statement(&self, at: usize) -> usize {
        let count = self.words.len();
        if at >= count {
            return count;
        }
        let after_header = |at: usize| match self.partner.get(at + 1) {
            Some(&close) if close != usize::MAX => close + 1,
            _ => count,
        };
        match self.words[at].as_str() {
            "{" => self.partner[at].saturating_add(1).min(count),
            "for" | "while" | "switch" => self.end_of_statement(after_header(at)),
            "if" => {
                let end = self.end_of_statement(after_header(at));
                if self.is(end, "else") {
                    self.end_of_statement(end + 1)
                } else {
                    end
                }
            }
            "do" => (after_header(self.end_of_statement(at + 1)) + 1).min(count),
            _ => (self.find(at..count, |i| self.is(i, ";")) + 1).min(count),
        }
    }

    // `a && b` is `(a ? b : false)`, `a || b` is `(a ? true : b)`.

    pub fn write_logic_as_choice(&mut self) -> bool {
        self.pair_brackets();
        let mut out = Vec::with_capacity(self.words.len() + 64);
        let before = self.words.len();
        self.write_statements(0..before, &mut out);
        let rewritten = out.len() != before;
        if rewritten {
            self.words = out;
        }
        rewritten
    }

    /// Everything between two brackets: operands of weaker operators, and what parts them.
    pub fn write_statements(&self, range: Range<usize>, out: &mut Vec<String>) {
        let mut at = range.start;
        while at < range.end {
            let stop = self.find(at..range.end, |i| self.parts_operands(i));
            self.write_logic(at..stop, 0, out);
            if stop == range.end {
                return;
            }
            out.push(self.words[stop].clone());
            at = stop + 1;
            let header = matches!(self.words[stop].as_str(), "if" | "for" | "while" | "switch");
            let group = if header { at } else { stop };
            if group < range.end && self.opens(group) {
                let close = self.partner[group];
                if header {
                    out.push(self.words[group].clone());
                }
                self.write_statements(group + 1..close, out);
                out.push(self.words[close].clone());
                at = close + 1;
            }
        }
    }

    pub fn parts_operands(&self, at: usize) -> bool {
        let word = self.words[at].as_str();
        matches!(
            word,
            ";" | ","
                | "?"
                | ":"
                | "="
                | "{"
                | "}"
                | "return"
                | "else"
                | "do"
                | "case"
                | "if"
                | "for"
                | "while"
                | "switch"
        ) || is_compound_assignment(word)
            || word.starts_with('\n')
    }

    /// Operands of `||`, then of `^^`, then of `&&`.
    pub fn write_logic(&self, range: Range<usize>, level: usize, out: &mut Vec<String>) {
        let Some(operator) = ["||", "^^", "&&"].get(level) else {
            return self.write_operand(range, out);
        };
        let mut operands = Vec::with_capacity(4);
        let mut at = range.start;
        loop {
            let stop = self.find(at..range.end, |i| self.is(i, operator));
            operands.push(at..stop);
            if stop == range.end {
                break;
            }
            at = stop + 1;
        }
        let short = *operator != "^^" && operands[1..].iter().any(|o| self.has_effect(o.clone()));
        let last = operands.len() - 1;
        for (i, operand) in operands.into_iter().enumerate() {
            if !short {
                self.write_logic(operand, level + 1, out);
                if i < last {
                    out.push((*operator).to_owned());
                }
                continue;
            }
            let mut add = |words: &[&str]| out.extend(words.iter().map(|&word| word.to_owned()));
            add(&["("]);
            if i < last {
                add(&["("]);
            }
            self.write_logic(operand, level + 1, out);
            let mut add = |words: &[&str]| out.extend(words.iter().map(|&word| word.to_owned()));
            if i < last {
                add(&[")", "?"]);
                if *operator == "||" {
                    add(&["true", ":"]);
                }
                continue;
            }
            add(&[")"]);
            for _ in 0..last {
                add(if *operator == "&&" {
                    &[":", "false", ")"]
                } else {
                    &[")"]
                });
            }
        }
    }

    pub fn write_operand(&self, range: Range<usize>, out: &mut Vec<String>) {
        let mut at = range.start;
        while at < range.end {
            out.push(self.words[at].clone());
            if self.opens(at) {
                let close = self.partner[at];
                self.write_statements(at + 1..close, out);
                out.push(self.words[close].clone());
                at = close;
            }
            at += 1;
        }
    }
}

/// An index that has to run once, before the expression it is in.
pub struct RepeatedIndex {
    pub whole: Range<usize>,
    pub index: Range<usize>,
    /// `whole` is a statement without a value, not an expression.
    pub statement: bool,
}

pub fn is_compound_assignment(word: &str) -> bool {
    matches!(
        word,
        "+=" | "-=" | "*=" | "/=" | "%=" | "<<=" | ">>=" | "&=" | "^=" | "|="
    )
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

/// Whether a piece of text assigns or counts.
pub fn assigns(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.iter().enumerate().any(|(i, b)| match b {
        b'+' | b'-' => bytes.get(i + 1) == Some(b),
        b'=' => {
            let before = i.checked_sub(1).and_then(|i| bytes.get(i));
            let compares = matches!(before, Some(b'=' | b'!' | b'<' | b'>'));
            let shifts = i >= 2 && matches!(&bytes[i - 2..i], b"<<" | b">>");
            bytes.get(i + 1) != Some(&b'=') && (!compares || shifts)
        }
        _ => false,
    })
}

pub fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

pub fn holds_word(text: &str, word: &str) -> bool {
    text.match_indices(word)
        .any(|(i, _)| !text[..i].ends_with(is_word) && !text[i + word.len()..].starts_with(is_word))
}

/// The start of `text` up to where an operand or an index must have ended.
pub fn operand(text: &str) -> &str {
    let mut depth = 0_usize;
    let end = text.bytes().position(|byte| {
        match byte {
            b'(' | b'[' => depth += 1,
            b')' | b']' if depth == 0 => return true,
            b')' | b']' => depth -= 1,
            b';' | b'{' | b'}' => return true,
            _ => {}
        }
        false
    });
    &text[..end.unwrap_or(text.len())]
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
