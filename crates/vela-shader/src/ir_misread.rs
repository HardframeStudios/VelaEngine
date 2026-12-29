//! GLSL that the front end takes and would compute in another way than the language says.
//!
//! `naga` 30 runs both sides of `&&` and `||`, jumps past the condition of `do … while` at a
//! `continue`, runs the index of `d[k++] += 3` and of `atomicAdd(d[k++], 3)` twice and reads `float a[2][3]` as three arrays of
//! two. Each is an error here that says what to write instead. The front end makes the expressions
//! of a function in the order in which they run, so that order tells what belongs to a side of `&&`
//! or to an index, also behind a macro.

use crate::{error::ShaderError, glsl::PreprocessedGlsl};
use naga::{
    BinaryOperator, Block, Expression, Function, Handle, Literal, Module, Span, Statement,
    TypeInner,
    front::glsl::{Error, ErrorKind, ParseErrors},
};
use std::{collections::HashSet, ops::Range, path::PathBuf};

pub const TWICE: &str = "the side effect in this index would run twice; put the index into a variable first, as in `uint i = k++; d[i] += 3u;`";
pub const TWICE_ARGUMENT: &str = "the side effect in the index of this `out`, `inout` or atomic argument would run twice; put the index into a variable first, as in `uint i = k++; atomicAdd(d[i], 3u);`";
pub const CHANGED_LATER: &str = "a later argument changes the index of this `out`, `inout` or atomic argument before it is used; put the index into a variable first, as in `uint i = k; f(d[i], k++);`";
pub const ALWAYS_AND: &str = "the right side of this `&&` changes data and would run even if the left side is false; write `if (a) { if (f()) { … } }` or `a ? f() : false`";
pub const ALWAYS_OR: &str = "the right side of this `||` changes data and would run even if the left side is true; write `a ? true : f()`";
pub const PAST_CONDITION: &str = "`continue` in `do … while` would skip the condition of the loop; put the rest of the body into an `if` instead, as in `do { if (!skip) { … } } while (c);`";

/// Refuse a parsed entry point that would compute something else than its `source` says.
/// `source` is what the front end has read, `pp` is where it comes from.
/// Call before the stubs of the atomics are lowered: they are calls that write.
pub fn reject_misread_glsl(
    module: &Module,
    source: &str,
    pp: &PreprocessedGlsl,
    entry: &str,
) -> Result<(), ShaderError> {
    let mut found = Vec::new();
    find_turned_arrays(module, source, &mut found);
    let functions = reachable_functions(module);
    let writers = Writers::find(module, &functions);
    let mut effects = Vec::with_capacity(16);
    for &handle in &functions {
        let function = &module.functions[handle];
        effects.clear();
        collect_effects(function, &function.body, &writers.any, &mut effects);
        if !effects.is_empty() {
            effects.sort_by_key(|effect| effect.made);
            find_repeated_indices(function, &function.body, &effects, &mut found);
            find_repeated_arguments(module, function, &effects, &mut found);
            find_eager_sides(
                module,
                function,
                source,
                &writers.shared,
                &effects,
                &mut found,
            );
        }
        find_skipped_conditions(&function.body, source, &mut found);
    }
    if found.is_empty() {
        return Ok(());
    }
    found.sort_by_key(|error| error.meta.to_range().map(|range| range.start));
    // A part of a swizzle or of a chain of `&&` says the same again.
    found.dedup_by(|a, b| a.meta == b.meta);
    Err(ShaderError::GlslParse {
        entry: entry.to_owned(),
        errors: found
            .into_iter()
            .map(|error| describe(error, source, pp))
            .collect(),
    })
}

pub fn misread(meta: Span, advice: impl Into<std::borrow::Cow<'static, str>>) -> Error {
    Error {
        kind: ErrorKind::SemanticError(advice.into()),
        meta,
    }
}

/// Call `visit` for each statement of a block and of the blocks inside, in order.
pub fn each_statement<'a>(block: &'a Block, visit: &mut dyn FnMut(&'a Statement, Span)) {
    for (statement, &span) in block.span_iter() {
        visit(statement, span);
        each_inner_block(statement, &mut |block| each_statement(block, visit));
    }
}

/// Call `visit` for the blocks that stand in a statement itself.
pub fn each_inner_block<'a>(statement: &'a Statement, visit: &mut dyn FnMut(&'a Block)) {
    match statement {
        Statement::Block(block) => visit(block),
        Statement::If { accept, reject, .. } => {
            visit(accept);
            visit(reject);
        }
        Statement::Switch { cases, .. } => {
            for case in cases {
                visit(&case.body);
            }
        }
        Statement::Loop {
            body, continuing, ..
        } => {
            visit(body);
            visit(continuing);
        }
        _ => {}
    }
}

/// The functions that the entry points call. What nothing calls does not reach the WGSL.
pub fn reachable_functions(module: &Module) -> Vec<Handle<Function>> {
    let mut found = Vec::with_capacity(module.functions.len());
    let mut seen = HashSet::with_capacity(module.functions.len());
    let mut add = |block: &Block, found: &mut Vec<_>| {
        each_statement(block, &mut |statement, _| {
            if let Statement::Call { function, .. } = statement
                && seen.insert(*function)
            {
                found.push(*function);
            }
        });
    };
    for entry in &module.entry_points {
        add(&entry.function.body, &mut found);
    }
    let mut next = 0;
    while let Some(&handle) = found.get(next) {
        add(&module.functions[handle].body, &mut found);
        next += 1;
    }
    found
}

/// The variable, parameter or buffer that a pointer leads to.
pub fn place_root(function: &Function, mut pointer: Handle<Expression>) -> &Expression {
    loop {
        match &function.expressions[pointer] {
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                pointer = *base;
            }
            root => return root,
        }
    }
}

/// The functions that change anything but their own variables, or stop the shader.
#[derive(Default)]
pub struct Writers {
    pub any: HashSet<Handle<Function>>,
    /// Without those that write only to their `out` parameters.
    pub shared: HashSet<Handle<Function>>,
}

impl Writers {
    pub fn find(module: &Module, functions: &[Handle<Function>]) -> Self {
        let mut writers = Self::default();
        let mut calls = Vec::with_capacity(functions.len());
        for &caller in functions {
            let function = &module.functions[caller];
            each_statement(&function.body, &mut |statement, _| {
                let (any, shared) = match statement {
                    Statement::Store { pointer, .. } => match place_root(function, *pointer) {
                        Expression::LocalVariable(_) => (false, false),
                        Expression::FunctionArgument(_) => (true, false),
                        _ => (true, true),
                    },
                    Statement::Call { function, .. } => {
                        calls.push((caller, *function));
                        (false, false)
                    }
                    Statement::Emit(_)
                    | Statement::Block(_)
                    | Statement::If { .. }
                    | Statement::Switch { .. }
                    | Statement::Loop { .. }
                    | Statement::Break
                    | Statement::Continue
                    | Statement::Return { .. } => (false, false),
                    _ => (true, true),
                };
                if any {
                    writers.any.insert(caller);
                }
                if shared {
                    writers.shared.insert(caller);
                }
            });
        }
        for set in [&mut writers.any, &mut writers.shared] {
            // A caller mostly stands before what it calls, so few passes from the end find all.
            loop {
                let known = set.len();
                for (caller, callee) in calls.iter().rev() {
                    if set.contains(callee) {
                        set.insert(*caller);
                    }
                }
                if set.len() == known {
                    break;
                }
            }
        }
        writers
    }
}

/// An assignment, or a call of a function that writes.
pub struct Effect {
    /// How many expressions there were when it ran: those with a lower index ran before.
    pub made: usize,
    pub span: Span,
    /// The place and the value of an assignment.
    pub assigned: Option<(Handle<Expression>, Handle<Expression>)>,
}

impl Effect {
    /// Whether it does something else the second time, unlike `k = 0u`.
    pub fn adds_up(&self, function: &Function) -> bool {
        self.assigned.is_none_or(|(_, value)| {
            !matches!(
                function.expressions[value],
                Expression::Literal(_)
                    | Expression::Constant(_)
                    | Expression::Override(_)
                    | Expression::FunctionArgument(_)
            )
        })
    }

    /// Whether it is the `++` or `--` of a `k++` with this value.
    pub fn follows(&self, function: &Function, value: Handle<Expression>) -> bool {
        self.assigned.is_some_and(|(_, assigned)| {
            matches!(function.expressions[assigned], Expression::Binary { left, .. } if left == value)
                && matches!(function.expressions[value], Expression::Load { .. })
        })
    }
}

pub fn collect_effects(
    function: &Function,
    block: &Block,
    writing: &HashSet<Handle<Function>>,
    out: &mut Vec<Effect>,
) {
    let mut emitted = 0;
    each_statement(block, &mut |statement, span| {
        let (made, assigned) = match *statement {
            Statement::Emit(ref range) => {
                emitted = range.index_range().end as usize;
                return;
            }
            Statement::Store { pointer, value } => {
                // A variable without a name is the front end's own, such as the value of `?:`.
                if let Expression::LocalVariable(variable) = *place_root(function, pointer)
                    && function.local_variables[variable].name.is_none()
                {
                    return;
                }
                // A constant or a parameter is older than what ran before.
                (emitted.max(value.index() + 1), Some((pointer, value)))
            }
            Statement::Call {
                function,
                result: Some(result),
                ..
            } if writing.contains(&function) => (result.index() + 1, None),
            _ => return,
        };
        out.push(Effect {
            made,
            span,
            assigned,
        });
    });
}

/// `d[k++] += 3`: the front end makes the place once to write and once more to read.
pub fn find_repeated_indices(
    function: &Function,
    block: &Block,
    effects: &[Effect],
    found: &mut Vec<Error>,
) {
    let expressions = &function.expressions;
    each_statement(block, &mut |statement, span| {
        let Statement::Store { pointer, value } = *statement else {
            return;
        };
        // Only a compound assignment has a value with the span of the whole.
        if !span.is_defined() || expressions.get_span(value) != span {
            return;
        }
        let mut place = pointer;
        // The parts of a swizzle are made last and have the span of the whole as well.
        while expressions.get_span(place) == span
            && let Expression::AccessIndex { base, .. } = expressions[place]
        {
            place = base;
        }
        if !matches!(
            expressions[place],
            Expression::Access { .. } | Expression::AccessIndex { .. }
        ) {
            return;
        }
        let written = expressions.get_span(place);
        let again = expressions
            .iter()
            .skip(place.index() + 1)
            .take_while(|(handle, _)| handle.index() < value.index())
            .find(|(handle, expression)| {
                matches!(
                    expression,
                    Expression::Access { .. } | Expression::AccessIndex { .. }
                ) && expressions.get_span(*handle) == written
            });
        if let Some((again, _)) = again
            && effects.iter().any(|effect| {
                effect.adds_up(function)
                    && (place.index() + 1..=again.index()).contains(&effect.made)
            })
        {
            found.push(misread(written, TWICE));
        }
    });
}

/// `atomicAdd(d[k++], 3)`: the front end makes all arguments as values, and then the places among
/// them once more, each just before the call.
pub fn find_repeated_arguments(
    module: &Module,
    function: &Function,
    effects: &[Effect],
    found: &mut Vec<Error>,
) {
    let expressions = &function.expressions;
    let is_place = |handle| {
        matches!(
            expressions[handle],
            Expression::Access { .. } | Expression::AccessIndex { .. }
        )
    };
    let mut check = |block: &[Statement]| {
        for (index, statement) in block.iter().enumerate() {
            let Statement::Call {
                function: callee,
                arguments,
                ..
            } = statement
            else {
                continue;
            };
            // Where the places are made anew: after all values.
            let mut start = 0;
            let mut places = Vec::with_capacity(arguments.len());
            for (&argument, parameter) in arguments.iter().zip(&module.functions[*callee].arguments)
            {
                if !matches!(module.types[parameter.ty].inner, TypeInner::Pointer { .. }) {
                    let value = without_conversion(function, argument);
                    let step = effects
                        .iter()
                        .find(|effect| effect.follows(function, value));
                    start = start.max(step.map_or(value.index() + 1, |step| step.made));
                    continue;
                }
                let mut place = written_back(function, argument, &block[index + 1..]);
                // The parts of a swizzle have no span.
                while !expressions.get_span(place).is_defined()
                    && let Expression::AccessIndex { base, .. } = expressions[place]
                {
                    place = base;
                }
                let span = expressions.get_span(place);
                let mut before = expressions.iter().take(place.index()).rev();
                let value = before
                    .find(|(handle, _)| is_place(*handle) && expressions.get_span(*handle) == span);
                if let Some((value, _)) = value.filter(|_| is_place(place)) {
                    start = start.max(value.index() + 1);
                    places.push((value.index(), place));
                }
            }
            for (value, place) in places {
                let made_anew = start + 1..=place.index();
                let repeated = effects
                    .iter()
                    .any(|effect| effect.adds_up(function) && made_anew.contains(&effect.made));
                let reads = |variable: Handle<Expression>| {
                    let mut anew = expressions.iter().take(place.index()).skip(start);
                    anew.any(|(_, expression)| matches!(*expression, Expression::Load { pointer } if pointer == variable))
                };
                let changed = || {
                    effects
                        .iter()
                        .filter(|effect| (value + 2..=start).contains(&effect.made))
                        .any(|effect| effect.assigned.is_some_and(|(place, _)| reads(place)))
                };
                if repeated {
                    found.push(misread(expressions.get_span(place), TWICE_ARGUMENT));
                } else if changed() {
                    found.push(misread(expressions.get_span(place), CHANGED_LATER));
                }
                start = start.max(place.index());
            }
        }
    };
    check(&function.body);
    each_statement(&function.body, &mut |statement, _| {
        each_inner_block(statement, &mut |block| check(block));
    });
}

/// An argument before it was converted to the type of the parameter.
pub fn without_conversion(
    function: &Function,
    mut value: Handle<Expression>,
) -> Handle<Expression> {
    while let Expression::As { expr, .. } = function.expressions[value] {
        value = expr;
    }
    value
}

/// The place behind an `out` argument. What a pointer cannot be passed for goes through a variable
/// of the front end, and what follows the call copies that to the place.
pub fn written_back(
    function: &Function,
    argument: Handle<Expression>,
    after_call: &[Statement],
) -> Handle<Expression> {
    let Expression::LocalVariable(passed) = function.expressions[argument] else {
        return argument;
    };
    after_call
        .iter()
        .take_while(|statement| matches!(statement, Statement::Emit(_) | Statement::Store { .. }))
        .find_map(|statement| {
            let Statement::Store { pointer, value } = *statement else {
                return None;
            };
            let value = without_conversion(function, value);
            let Expression::Load { pointer: from } = function.expressions[value] else {
                return None;
            };
            let copied = matches!(*place_root(function, from), Expression::LocalVariable(variable)
                if variable == passed && function.local_variables[passed].name.is_none());
            copied.then_some(pointer)
        })
        .unwrap_or(argument)
}

/// The value of a constant condition.
pub fn constant_bool(
    module: &Module,
    function: &Function,
    condition: Handle<Expression>,
) -> Option<bool> {
    let literal = match function.expressions[condition] {
        Expression::Literal(literal) => literal,
        Expression::Constant(constant) => {
            match module.global_expressions[module.constants[constant].init] {
                Expression::Literal(literal) => literal,
                _ => return None,
            }
        }
        _ => return None,
    };
    match literal {
        Literal::Bool(value) => Some(value),
        _ => None,
    }
}

/// `a && f()` and `a || f()` where `f` writes: the front end runs `f` before it looks at `a`.
pub fn find_eager_sides(
    module: &Module,
    function: &Function,
    source: &str,
    shared: &HashSet<Handle<Function>>,
    effects: &[Effect],
    found: &mut Vec<Error>,
) {
    let expressions = &function.expressions;
    for (handle, expression) in expressions.iter() {
        let (left, always, advice) = match *expression {
            Expression::Binary {
                op: BinaryOperator::LogicalAnd,
                left,
                ..
            } => (left, true, ALWAYS_AND),
            Expression::Binary {
                op: BinaryOperator::LogicalOr,
                left,
                ..
            } => (left, false, ALWAYS_OR),
            _ => continue,
        };
        if constant_bool(module, function, left) == Some(always) {
            continue;
        }
        // A name of something constant was made at its declaration, not here.
        let named = matches!(
            expressions[left],
            Expression::FunctionArgument(_) | Expression::Constant(_) | Expression::Override(_)
        );
        // Those that ran before this `&&` was made, and after its left side if that says it.
        let start = if named { 0 } else { left.index() + 1 };
        let effects = &effects[effects.partition_point(|effect| effect.made < start)
            ..effects.partition_point(|effect| effect.made <= handle.index())];
        if effects.is_empty() {
            continue;
        }
        let span = expressions.get_span(handle);
        let left_span = expressions.get_span(left);
        // With a macro the span may reach from its definition to here, over other statements.
        let whole = text_of(source, span).filter(|text| !text.contains(';'));
        // The first expression of the right side.
        let first = |effect: &Effect| {
            if !named {
                return start;
            }
            let before = expressions.iter().take(effect.made).rev();
            let run = before.take_while(|(handle, _)| {
                let part = expressions.get_span(*handle);
                !part.is_defined() || contains(span, part)
            });
            effect.made - run.count()
        };
        let effect = effects.iter().find(|effect| {
            let on_the_right = if named {
                whole.is_some() && contains(span, effect.span)
            } else {
                // What a call on the left writes back has the span of that call.
                effect.span != left_span
            };
            on_the_right
                && !(always
                    && stays_inside(module, function, shared, effect, handle, first(effect)))
        });
        if let Some(effect) = effect {
            let at = if whole.is_some() { span } else { effect.span };
            found.push(misread(at, advice));
        }
    }
}

/// Whether nobody can see that the call `effect` on the right side of the `&&` at `and` runs always:
/// in `if (a && ray(p, t)) { … t … }` it writes only `t`, and only the block reads that.
/// `first` is the index of the first expression of the right side.
pub fn stays_inside(
    module: &Module,
    function: &Function,
    shared: &HashSet<Handle<Function>>,
    effect: &Effect,
    and: Handle<Expression>,
    first: usize,
) -> bool {
    let (mut call, mut in_loop) = (None, false);
    each_statement(&function.body, &mut |statement, _| match statement {
        Statement::Call {
            function,
            arguments,
            result: Some(result),
        } if result.index() + 1 == effect.made => call = Some((*function, arguments)),
        Statement::Loop {
            body, continuing, ..
        } => {
            for block in [body, continuing] {
                each_statement(block, &mut |statement, _| {
                    in_loop |= matches!(statement, Statement::Call { result: Some(result), .. }
                        if result.index() + 1 == effect.made);
                });
            }
        }
        _ => {}
    });
    let Some((callee, arguments)) = call.filter(|(callee, _)| !shared.contains(callee)) else {
        return false;
    };
    // `a && ray(p, t) && t < 5.0` as a whole: a false `a` makes it false whatever `t` is.
    let expressions = &function.expressions;
    let whole = expressions.iter().fold(and, |whole, (handle, expression)| {
        let grows = matches!(*expression, Expression::Binary { op: BinaryOperator::LogicalAnd, left, right }
            if left == whole || right == whole);
        if grows { handle } else { whole }
    });
    let hidden = first..whole.index();
    let callee = &module.functions[callee];
    arguments.iter().enumerate().all(|(index, &argument)| {
        let parameter = callee.arguments.get(index).map(|parameter| parameter.ty);
        let is_pointer =
            parameter.is_some_and(|ty| matches!(module.types[ty].inner, TypeInner::Pointer { .. }));
        if !is_pointer {
            return true;
        }
        let Expression::LocalVariable(variable) = *place_root(function, argument) else {
            return false;
        };
        let is_variable =
            |root: &Expression| matches!(root, Expression::LocalVariable(v) if *v == variable);
        let mut inside = 0;
        each_statement(&function.body, &mut |statement, _| {
            if let Statement::If {
                condition, accept, ..
            } = statement
                && *condition == whole
            {
                inside += count_reads(function, accept, &hidden, &is_variable);
            }
        });
        // In a loop, a function that reads the parameter first would see what the last pass wrote.
        count_reads(function, &function.body, &hidden, &is_variable) == inside
            && !(in_loop && reads_first(callee, index))
    })
}

/// How often a block reads a variable or passes it to a function, but for the expressions `hidden`.
pub fn count_reads(
    function: &Function,
    block: &Block,
    hidden: &Range<usize>,
    is_variable: &dyn Fn(&Expression) -> bool,
) -> usize {
    let reads = |pointer| is_variable(place_root(function, pointer));
    let mut count = 0;
    each_statement(block, &mut |statement, _| {
        count += match statement {
            Statement::Emit(range) => range
                .clone()
                .filter(|handle| !hidden.contains(&handle.index()))
                .filter(|&handle| {
                    matches!(function.expressions[handle], Expression::Load { pointer } if reads(pointer))
                })
                .count(),
            Statement::Call {
                arguments, result, ..
            } if result.is_none_or(|result| !hidden.contains(&result.index())) => {
                arguments.iter().filter(|&&argument| reads(argument)).count()
            }
            _ => 0,
        };
    });
    count
}

/// Whether a function may read a parameter before it has written all of it.
pub fn reads_first(function: &Function, parameter: usize) -> bool {
    let is_parameter = |root: &Expression| matches!(root, Expression::FunctionArgument(index) if *index as usize == parameter);
    for statement in &function.body {
        if let Statement::Store { pointer, .. } = statement
            && is_parameter(&function.expressions[*pointer])
        {
            return false;
        }
        let block = Block::from_vec(vec![statement.clone()]);
        if count_reads(function, &block, &(0..0), &is_parameter) > 0 {
            return true;
        }
    }
    false
}

/// `continue` in a `do … while`: the front end tests the condition at the end of the body.
pub fn find_skipped_conditions(block: &Block, source: &str, found: &mut Vec<Error>) {
    each_statement(block, &mut |statement, span| {
        let Statement::Loop { body, .. } = statement else {
            return;
        };
        let Some(at) = own_continue(body) else {
            return;
        };
        let text = text_of(source, span).unwrap_or_default();
        let tested_last = body.span_iter().last().is_some_and(|(last, span)| {
            // Unlike an `if` of the source, the test of a loop has no span.
            !span.is_defined()
                && matches!(last, Statement::If { accept, .. } if matches!(accept[..], [Statement::Break]))
        });
        let is_do = tested_last
            || text
                .strip_prefix("do")
                .is_some_and(|rest| !rest.starts_with(is_word));
        let forever = text.rsplit_once("while").is_some_and(|(_, condition)| {
            condition.trim_matches(|c: char| c.is_whitespace() || "()".contains(c)) == "true"
        });
        if is_do && !forever {
            found.push(misread(at, PAST_CONDITION));
        }
    });
}

/// The first `continue` that belongs to the loop with this body.
pub fn own_continue(body: &Block) -> Option<Span> {
    body.span_iter()
        .find_map(|(statement, &span)| match statement {
            Statement::Continue => Some(span),
            Statement::Block(block) => own_continue(block),
            Statement::If { accept, reject, .. } => {
                own_continue(accept).or_else(|| own_continue(reject))
            }
            Statement::Switch { cases, .. } => {
                cases.iter().find_map(|case| own_continue(&case.body))
            }
            _ => None,
        })
}

/// `float a[2][3]`: the front end applies the sizes from left to right and gets three arrays of
/// two. The same sizes both ways round, as in `a[3][3]`, are right, and so is `float[3] a[2]`.
pub fn find_turned_arrays(module: &Module, source: &str, found: &mut Vec<Error>) {
    for (handle, ty) in module.types.iter() {
        let TypeInner::Array { base, .. } = ty.inner else {
            continue;
        };
        if !matches!(module.types[base].inner, TypeInner::Array { .. }) {
            continue;
        }
        // The span ends with the size that made this type.
        let span = module.types.get_span(handle);
        let (Some(text), Some(range)) = (text_of(source, span), span.to_range()) else {
            continue;
        };
        let next = source[range.end..].trim_start();
        if next.starts_with('[') {
            continue;
        }
        let (declared, written) = split_sizes(text);
        let mut sizes = Vec::with_capacity(written.len());
        let mut inner = handle;
        while sizes.len() < written.len()
            && let TypeInner::Array { base, size, .. } = module.types[inner].inner
        {
            sizes.push(size);
            inner = base;
        }
        if sizes.iter().eq(sizes.iter().rev()) {
            continue;
        }
        // The span of a member starts at its type, that of a variable at its name.
        let names_type = next.starts_with(|c: char| c == '(' || is_word(c));
        let (ty, name) = declared
            .rsplit_once(char::is_whitespace)
            .unwrap_or_else(|| {
                let before = source[..range.start].trim_end();
                (&before[before.trim_end_matches(is_word).len()..], declared)
            });
        let advice = match written[..] {
            [outer, inner] if !names_type && !ty.is_empty() && ty.chars().all(is_word) => format!(
                "`{ty} {name}{outer}{inner}` would be read with its sizes the other way round; write `{ty}{inner} {name}{outer}`"
            ),
            _ => "the sizes of this array of arrays would be read the other way round; write the inner size at the type, as in `float[3] a[2]`, or put the inner array into a struct".to_owned(),
        };
        found.push(misread(span, advice));
    }
}

/// `float a[2][3]` as `float a` and `[2]`, `[3]`.
pub fn split_sizes(text: &str) -> (&str, Vec<&str>) {
    let mut sizes = Vec::with_capacity(4);
    let mut rest = text.trim_end();
    while rest.ends_with(']') {
        let mut depth = 0_usize;
        let open = rest.bytes().rposition(|byte| {
            match byte {
                b']' => depth += 1,
                b'[' => depth -= 1,
                _ => {}
            }
            depth == 0
        });
        let Some(open) = open else { break };
        sizes.push(&rest[open..]);
        rest = rest[..open].trim_end();
    }
    sizes.reverse();
    (rest, sizes)
}

pub fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

pub fn text_of(source: &str, span: Span) -> Option<&str> {
    source.get(span.to_range()?)
}

pub fn contains(outer: Span, inner: Span) -> bool {
    match (outer.to_range(), inner.to_range()) {
        (Some(outer), Some(inner)) => outer.start <= inner.start && inner.end <= outer.end,
        _ => false,
    }
}

/// The text of an error with the file and the line that the author wrote.
pub fn describe(mut error: Error, source: &str, pp: &PreprocessedGlsl) -> String {
    let emit = |error: Error, source: &str, path: &str| {
        ParseErrors::from(vec![error]).emit_to_string_with_path(source, path)
    };
    // The stubs of the atomics stand before the code, so places are the same from the end. Not in
    // a source with a list that was split.
    let range = error.meta.to_range().and_then(|range| {
        let start = (pp.source.len() + range.start).checked_sub(source.len())?;
        let same = pp.source.get(start..)? == source.get(range.start..)?;
        same.then(|| start..start + range.len())
    });
    let Some(range) = range else {
        return emit(error, source, "glsl");
    };
    if let Some(place) = place_in_files(&pp.source, range.clone(), &pp.included_files) {
        error.meta = place.range.into();
        return emit(error, &place.text, &place.path.display().to_string());
    }
    error.meta = range.into();
    let text = emit(error, &pp.source, "glsl");
    if pp.included_files.is_empty() {
        text
    } else {
        format!("expanded from {:?}:\n{text}", pp.included_files)
    }
}

/// A piece of a file.
pub struct FilePlace {
    pub path: PathBuf,
    pub text: String,
    pub range: Range<usize>,
}

/// Where a piece of an expanded source stands in the files that it was put together from: at the
/// line with the longest run of the same lines before it. `None` if two places are as good.
pub fn place_in_files(source: &str, range: Range<usize>, files: &[PathBuf]) -> Option<FilePlace> {
    let start = source.get(..range.start)?.rfind('\n').map_or(0, |i| i + 1);
    let before: Vec<&str> = source[..start].lines().collect();
    let line = source[start..].lines().next()?;
    let (mut best, mut best_run, mut tied) = (None, 0, false);
    for path in files {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        let lines: Vec<&str> = text.lines().collect();
        let mut found = None;
        for at in (0..lines.len()).filter(|&at| is_line(lines[at], line)) {
            let pairs = lines[..at].iter().rev().zip(before.iter().rev());
            let run = 1 + pairs.take_while(|(file, code)| is_line(file, code)).count();
            tied = run == best_run || run < best_run && tied;
            if run > best_run {
                best_run = run;
                found = Some(at);
            }
        }
        if let Some(at) = found {
            let line_start = lines[at].as_ptr() as usize - text.as_ptr() as usize;
            let end = range.end.min(start + line.trim_end().len());
            let range = line_start + range.start - start..line_start + end - start;
            best = Some(FilePlace {
                path: path.clone(),
                text,
                range,
            });
        }
    }
    best.filter(|_| !tied)
}

/// Whether the preprocessor makes `code` of a line of a file: it takes comments out.
pub fn is_line(file: &str, code: &str) -> bool {
    file.strip_prefix(code.trim_end()).is_some_and(|rest| {
        let rest = rest.trim_start();
        rest.is_empty() || rest.starts_with("//") || rest.starts_with("/*")
    })
}
