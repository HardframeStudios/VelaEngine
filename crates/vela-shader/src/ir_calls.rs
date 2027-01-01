//! Copy-in/copy-out lowering of GLSL `out` / `inout` call arguments, and the matching check for WGSL.
//!
//! GLSL copies an `inout` argument into the callee and back. `naga::front::glsl` passes a pointer
//! instead whenever the argument already lives in a function variable, including a pointer to a
//! *part* of it: a struct member, an array element, a matrix column or a vector component.
//! Validation accepts such a call, yet `naga::back::spv` has no id for the pointer and panics
//! (`Expression [N] is not cached!`), so the shader runs on Metal and stops the process on Vulkan.
//! Later naga versions reject the call in the validator, on every backend (gfx-rs/wgpu#11091).

use crate::{
    error::ShaderError,
    glsl::glsl_tokens,
    ir_arrays::{
        match_open_rev, reject_do_while_continue, reject_shared_array_declarators, semantic_error,
        skip_balanced, span_between, split_comma_ranges,
    },
    ir_shadow::{punct, word},
};
use naga::{
    AddressSpace, Arena, Block, Expression, FastHashMap, Function, GlobalVariable, Handle,
    LocalVariable, Module, Range, Span, Statement, Type, TypeInner, front::glsl::ParseErrors,
};
use pp_rs::token::{Punct, Token, TokenValue};
use std::{
    collections::{HashMap, HashSet},
    ops::Range as StdRange,
};

/// What a pointer parameter points to. Naga allows the `function` and `private` spaces here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointerParameter {
    pub pointee: Handle<Type>,
    pub space: AddressSpace,
}

/// For each function that takes pointers: every parameter in order, `None` for values.
pub type PointerParameters = HashMap<Handle<Function>, Vec<Option<PointerParameter>>>;

/// Collect the functions of `module` that take at least one pointer.
pub fn pointer_parameters(module: &Module) -> PointerParameters {
    let pointer = |ty: Handle<Type>| match module.types[ty].inner {
        TypeInner::Pointer { base, space } => Some(PointerParameter {
            pointee: base,
            space,
        }),
        _ => None,
    };
    module
        .functions
        .iter()
        .filter_map(|(handle, function)| {
            let parameters: Vec<_> = function.arguments.iter().map(|a| pointer(a.ty)).collect();
            parameters
                .iter()
                .any(Option::is_some)
                .then_some((handle, parameters))
        })
        .collect()
}

/// Whether `pointer` addresses a part of a variable rather than a whole one.
pub fn is_partial_pointer(expressions: &Arena<Expression>, pointer: Handle<Expression>) -> bool {
    matches!(
        expressions[pointer],
        Expression::Access { .. } | Expression::AccessIndex { .. }
    )
}

/// The variable a pointer leads into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaseVariable {
    Local(Handle<LocalVariable>),
    Argument(u32),
    Global(Handle<GlobalVariable>),
}

/// Follow the accesses of `pointer` down to its variable, so `s.x` and `s` have the same base.
pub fn base_variable(
    expressions: &Arena<Expression>,
    mut pointer: Handle<Expression>,
) -> Option<BaseVariable> {
    loop {
        match expressions[pointer] {
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                pointer = base;
            }
            Expression::LocalVariable(variable) => return Some(BaseVariable::Local(variable)),
            Expression::FunctionArgument(index) => return Some(BaseVariable::Argument(index)),
            Expression::GlobalVariable(variable) => return Some(BaseVariable::Global(variable)),
            _ => return None,
        }
    }
}

/// Give every `out` / `inout` argument of a GLSL module a whole variable of its own.
///
/// An argument goes through a temporary if it addresses a part of a variable, or if an earlier
/// argument of the call leads into the same variable. All temporaries are loaded before the call
/// and stored back after it in argument order, so for `f(s.x, s)` the value of `s` wins.
/// Other whole variables keep their direct pointer, and shaders without such calls do not change.
///
/// Only `function` pointers are lowered, the one kind GLSL parameters become: the front end copies
/// module variables into locals by itself. Calls that take `private` pointers exist in WGSL alone
/// and stay as they are, since a local temporary would have the wrong type for them.
///
/// Not repaired here: the front end evaluates an `out` / `inout` argument twice before this pass
/// sees it, so `f(a[i++])` advances `i` by two.
pub fn lower_partial_pointer_arguments(module: &mut Module) {
    let parameters = pointer_parameters(module);
    if parameters.is_empty() {
        return;
    }
    let functions = module.functions.iter_mut().map(|(_, function)| function);
    let entries = module.entry_points.iter_mut().map(|e| &mut e.function);
    for function in functions.chain(entries) {
        let mut body = std::mem::take(&mut function.body);
        lower_calls_in_block(&mut body, function, &parameters);
        function.body = body;
    }
}

/// Apply [`lower_partial_pointer_arguments`] to one block of `function` and the blocks inside it.
pub fn lower_calls_in_block(
    block: &mut Block,
    function: &mut Function,
    parameters: &PointerParameters,
) {
    let mut out = Block::with_capacity(block.len());
    for (mut statement, span) in std::mem::take(block).span_into_iter() {
        let mut copy_out = Vec::new();
        match &mut statement {
            Statement::Call {
                function: callee,
                arguments,
                ..
            } => {
                if let Some(pointers) = parameters.get(callee) {
                    copy_out = copy_arguments_in(arguments, pointers, function, &mut out, span);
                }
            }
            Statement::Block(inner) => lower_calls_in_block(inner, function, parameters),
            Statement::If { accept, reject, .. } => {
                lower_calls_in_block(accept, function, parameters);
                lower_calls_in_block(reject, function, parameters);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    lower_calls_in_block(&mut case.body, function, parameters);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                lower_calls_in_block(body, function, parameters);
                lower_calls_in_block(continuing, function, parameters);
            }
            _ => {}
        }
        out.push(statement, span);
        for (temporary, original) in copy_out {
            push_copy(
                &mut out,
                &mut function.expressions,
                temporary,
                original,
                span,
            );
        }
    }
    *block = out;
}

/// Replace the arguments that need a temporary, copy them in, and return `(temporary, original)`
/// pointer pairs to copy back after the call.
pub fn copy_arguments_in(
    arguments: &mut [Handle<Expression>],
    pointers: &[Option<PointerParameter>],
    function: &mut Function,
    out: &mut Block,
    span: Span,
) -> Vec<(Handle<Expression>, Handle<Expression>)> {
    let mut copies = Vec::with_capacity(arguments.len());
    let mut bases = Vec::with_capacity(arguments.len());
    for (argument, pointer) in arguments.iter_mut().zip(pointers) {
        let Some(PointerParameter {
            pointee,
            space: AddressSpace::Function,
        }) = *pointer
        else {
            continue;
        };
        let original = *argument;
        let expressions = &mut function.expressions;
        let base = base_variable(expressions, original);
        let shared = bases.contains(&base);
        bases.push(base);
        if !shared && !is_partial_pointer(expressions, original) {
            continue;
        }
        let variable = function.local_variables.append(
            LocalVariable {
                name: None,
                ty: pointee,
                init: None,
            },
            span,
        );
        let temporary = expressions.append(Expression::LocalVariable(variable), span);
        push_copy(out, expressions, original, temporary, span);
        *argument = temporary;
        copies.push((temporary, original));
    }
    copies
}

/// Append `*to = *from` to `out`.
pub fn push_copy(
    out: &mut Block,
    expressions: &mut Arena<Expression>,
    from: Handle<Expression>,
    to: Handle<Expression>,
    span: Span,
) {
    let value = expressions.append(Expression::Load { pointer: from }, span);
    out.push(Statement::Emit(Range::new_from_bounds(value, value)), span);
    out.push(Statement::Store { pointer: to, value }, span);
}

/// Reject hand-written WGSL that passes a pointer to a part of a variable.
///
/// The text goes to `wgpu` as written, so it cannot be lowered like GLSL. Without this check the
/// author meets the naga panic, and only on Vulkan.
pub fn check_pointer_arguments(module: &Module, wgsl: &str) -> Result<(), ShaderError> {
    let parameters = pointer_parameters(module);
    if parameters.is_empty() {
        return Ok(());
    }
    let functions = module.functions.iter().map(|(_, function)| function);
    let entries = module.entry_points.iter().map(|e| &e.function);
    functions.chain(entries).try_for_each(|function| {
        check_calls_in_block(&function.body, function, module, &parameters, wgsl)
    })
}

/// Apply [`check_pointer_arguments`] to one block of `function` and the blocks inside it.
pub fn check_calls_in_block(
    block: &Block,
    function: &Function,
    module: &Module,
    parameters: &PointerParameters,
    wgsl: &str,
) -> Result<(), ShaderError> {
    let check = |inner| check_calls_in_block(inner, function, module, parameters, wgsl);
    for (statement, span) in block.span_iter() {
        match statement {
            Statement::Call {
                function: callee,
                arguments,
                ..
            } => {
                let Some(pointers) = parameters.get(callee) else {
                    continue;
                };
                let mut passed = pointers.iter().zip(arguments).enumerate();
                let partial = passed.find_map(|(index, (parameter, &argument))| {
                    parameter
                        .filter(|_| is_partial_pointer(&function.expressions, argument))
                        .map(|parameter| (index, parameter.space))
                });
                if let Some((index, space)) = partial {
                    let at = span.location(wgsl);
                    let name = module.functions[*callee].name.as_deref().unwrap_or("?");
                    let temporary = match space {
                        AddressSpace::Private => "`var<private>` of the module",
                        _ => "local `var`",
                    };
                    return Err(ShaderError::Validation(format!(
                        "line {}:{}: argument {} of `{name}` points to a part of a variable \
                         (struct member, array element or matrix column), which cannot be \
                         translated for Vulkan. Copy the part to a {temporary}, pass a pointer \
                         to that variable, and assign it back after the call",
                        at.line_number,
                        at.line_position,
                        index + 1,
                    )));
                }
            }
            Statement::Block(inner) => check(inner)?,
            Statement::If { accept, reject, .. } => {
                check(accept)?;
                check(reject)?;
            }
            Statement::Switch { cases, .. } => {
                cases.iter().try_for_each(|case| check(&case.body))?;
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                check(body)?;
                check(continuing)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Reject GLSL constructs that `naga` 30 accepts yet silently miscompiles:
/// - Multi-declarator array statements (`float a[2], b;` leaks `array<f32, 2>` onto `b`).
/// - Compound assignment whose LHS has side effects (`d[k++] += 3` evaluates `k++` twice).
/// - `atomic*` / `out` / `inout` arguments with side effects or sibling-argument index mutations.
/// - `&&` / `||` whose RHS has side effects (Naga evaluates both operands eagerly).
/// - `continue` whose innermost loop is `do ... while` (Naga skips the `while` condition).
pub fn reject_glsl_semantics(
    module: &Module,
    source: &str,
    defines: &FastHashMap<String, String>,
) -> Result<(), ParseErrors> {
    let check_shared_array = source.contains(',')
        && module
            .types
            .iter()
            .any(|(_, ty)| matches!(ty.inner, TypeInner::Array { .. }));
    let check_compound = has_compound_assign_str(source);
    let check_out_args = has_out_or_atomic_source(module, source);
    let check_short_circuit = source.contains("&&") || source.contains("||");
    let check_do_continue = source.contains("do") && source.contains("continue");

    if !check_shared_array
        && !check_compound
        && !check_out_args
        && !check_short_circuit
        && !check_do_continue
    {
        return Ok(());
    }

    let tokens: Vec<Token> = glsl_tokens(source, defines).collect();
    if check_shared_array {
        reject_shared_array_declarators(&tokens)?;
    }
    if check_compound || check_out_args || check_short_circuit {
        let mutating_starts = collect_mutating_call_starts(module);
        if check_compound {
            reject_compound_lhs_side_effects(&tokens, &mutating_starts)?;
        }
        if check_out_args {
            reject_out_arg_side_effects(&tokens, &mutating_starts)?;
        }
        if check_short_circuit {
            reject_short_circuit_side_effects(&tokens, &mutating_starts)?;
        }
    }
    if check_do_continue {
        reject_do_while_continue(&tokens)?;
    }
    Ok(())
}

pub fn has_compound_assign_str(source: &str) -> bool {
    ["+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="]
        .iter()
        .any(|op| source.contains(op))
}

pub fn has_out_or_atomic_source(module: &Module, source: &str) -> bool {
    let any_pointer = module.functions.iter().any(|(_, func)| {
        func.arguments
            .iter()
            .any(|arg| matches!(module.types[arg.ty].inner, TypeInner::Pointer { .. }))
    });
    any_pointer
        || [
            "atomic",
            "modf",
            "frexp",
            "uaddCarry",
            "usubBorrow",
            "umulExtended",
            "imulExtended",
        ]
        .iter()
        .any(|name| source.contains(name))
}

pub fn is_compound_assign_punct(p: Punct) -> bool {
    matches!(
        p,
        Punct::AddAssign
            | Punct::SubAssign
            | Punct::MulAssign
            | Punct::DivAssign
            | Punct::ModAssign
            | Punct::LeftShiftAssign
            | Punct::RightShiftAssign
            | Punct::AndAssign
            | Punct::XorAssign
            | Punct::OrAssign
    )
}

pub fn is_mutating_punct(p: Punct) -> bool {
    matches!(p, Punct::Increment | Punct::Decrement | Punct::Equal) || is_compound_assign_punct(p)
}

pub fn is_mutating_builtin(name: &str) -> bool {
    matches!(
        name,
        "atomicAdd"
            | "atomicMin"
            | "atomicMax"
            | "atomicAnd"
            | "atomicOr"
            | "atomicXor"
            | "atomicExchange"
            | "atomicCompSwap"
            | "imageStore"
            | "imageAtomicAdd"
            | "imageAtomicMin"
            | "imageAtomicMax"
            | "imageAtomicAnd"
            | "imageAtomicOr"
            | "imageAtomicXor"
            | "imageAtomicExchange"
            | "imageAtomicCompSwap"
            | "modf"
            | "frexp"
            | "uaddCarry"
            | "usubBorrow"
            | "umulExtended"
            | "imulExtended"
    )
}

/// Scan `block` for non-local side effects and collect direct callees for transitive closure.
pub fn block_has_side_effects(
    block: &Block,
    func: &Function,
    callees: &mut Vec<Handle<Function>>,
) -> bool {
    let mut mutates = false;
    for stmt in block.iter() {
        match stmt {
            Statement::Store { pointer, .. } => {
                if !matches!(
                    base_variable(&func.expressions, *pointer),
                    Some(BaseVariable::Local(_))
                ) {
                    mutates = true;
                }
            }
            Statement::Atomic { .. }
            | Statement::ImageStore { .. }
            | Statement::ImageAtomic { .. }
            | Statement::Kill
            | Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_) => mutates = true,
            Statement::Call { function, .. } => callees.push(*function),
            Statement::Block(inner) => mutates |= block_has_side_effects(inner, func, callees),
            Statement::If { accept, reject, .. } => {
                mutates |= block_has_side_effects(accept, func, callees);
                mutates |= block_has_side_effects(reject, func, callees);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    mutates |= block_has_side_effects(&case.body, func, callees);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                mutates |= block_has_side_effects(body, func, callees);
                mutates |= block_has_side_effects(continuing, func, callees);
            }
            _ => {}
        }
    }
    mutates
}

/// Collect every function handle in `module` with observable side effects (direct or transitive).
pub fn collect_mutating_functions(module: &Module) -> HashSet<Handle<Function>> {
    let mut mutating = HashSet::with_capacity(module.functions.len());
    let mut direct_calls: HashMap<Handle<Function>, Vec<Handle<Function>>> =
        HashMap::with_capacity(module.functions.len());

    for (handle, func) in module.functions.iter() {
        let has_out = func
            .arguments
            .iter()
            .any(|arg| matches!(module.types[arg.ty].inner, TypeInner::Pointer { .. }));
        let mut callees = Vec::new();
        let body_mutates = block_has_side_effects(&func.body, func, &mut callees);
        if has_out || body_mutates {
            mutating.insert(handle);
        } else if !callees.is_empty() {
            direct_calls.insert(handle, callees);
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        direct_calls.retain(|&fh, callees| {
            if callees.iter().any(|c| mutating.contains(c)) {
                mutating.insert(fh);
                changed = true;
                false
            } else {
                true
            }
        });
    }
    mutating
}

pub fn collect_mutating_spans_in_block(
    block: &Block,
    mutating: &HashSet<Handle<Function>>,
    out: &mut HashSet<u32>,
) {
    for (stmt, span) in block.span_iter() {
        let record = match stmt {
            Statement::Call { function, .. } => mutating.contains(function),
            Statement::Atomic { .. }
            | Statement::ImageStore { .. }
            | Statement::ImageAtomic { .. } => true,
            _ => false,
        };
        if record
            && let Some(range) = span.to_range()
            && let Ok(start) = u32::try_from(range.start)
        {
            out.insert(start);
        }
        match stmt {
            Statement::Block(inner) => collect_mutating_spans_in_block(inner, mutating, out),
            Statement::If { accept, reject, .. } => {
                collect_mutating_spans_in_block(accept, mutating, out);
                collect_mutating_spans_in_block(reject, mutating, out);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    collect_mutating_spans_in_block(&case.body, mutating, out);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_mutating_spans_in_block(body, mutating, out);
                collect_mutating_spans_in_block(continuing, mutating, out);
            }
            _ => {}
        }
    }
}

/// Source byte start offsets of every call/atomic/image-store with observable side effects.
pub fn collect_mutating_call_starts(module: &Module) -> HashSet<u32> {
    let mutating = collect_mutating_functions(module);
    let mut starts = HashSet::with_capacity(16);
    for (_, func) in module.functions.iter() {
        collect_mutating_spans_in_block(&func.body, &mutating, &mut starts);
    }
    for ep in &module.entry_points {
        collect_mutating_spans_in_block(&ep.function.body, &mutating, &mut starts);
    }
    starts
}

/// First side-effecting operator or mutating call in `tokens[range]`, returning its `Span`.
pub fn first_side_effect(
    tokens: &[Token],
    range: StdRange<usize>,
    mutating_starts: &HashSet<u32>,
) -> Option<Span> {
    for (i, token) in tokens.iter().enumerate().take(range.end).skip(range.start) {
        match &token.value {
            TokenValue::Punct(p) if is_mutating_punct(*p) => {
                return Some(Span::new(token.location.start, token.location.end));
            }
            TokenValue::Ident(name) if punct(tokens, i + 1) == Some(Punct::LeftParen) => {
                let loc = &token.location;
                if mutating_starts.contains(&loc.start) || is_mutating_builtin(name) {
                    return Some(Span::new(loc.start, loc.end));
                }
            }
            _ => {}
        }
    }
    None
}

/// Start index of the GLSL postfix l-value immediately preceding an assignment operator at `op_idx`.
pub fn lvalue_start(tokens: &[Token], op_idx: usize) -> usize {
    let mut i = op_idx;
    while i > 0 {
        match &tokens[i - 1].value {
            TokenValue::Punct(Punct::RightBracket) => {
                i = match_open_rev(tokens, i - 1, Punct::LeftBracket, Punct::RightBracket);
            }
            TokenValue::Punct(Punct::RightParen)
                if i == op_idx
                    || matches!(punct(tokens, i), Some(Punct::Dot | Punct::LeftBracket)) =>
            {
                i = match_open_rev(tokens, i - 1, Punct::LeftParen, Punct::RightParen);
                break;
            }
            TokenValue::Ident(_) => {
                i -= 1;
                if i > 0 && punct(tokens, i - 1) == Some(Punct::Dot) {
                    i -= 1;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    i
}

/// Reject compound assignments (`+=`, `-=`, ...) whose LHS contains side effects.
pub fn reject_compound_lhs_side_effects(
    tokens: &[Token],
    mutating_starts: &HashSet<u32>,
) -> Result<(), ParseErrors> {
    for (op_idx, token) in tokens.iter().enumerate() {
        let TokenValue::Punct(p) = token.value else {
            continue;
        };
        if !is_compound_assign_punct(p) {
            continue;
        }
        let lhs_start = lvalue_start(tokens, op_idx);
        if first_side_effect(tokens, lhs_start..op_idx, mutating_starts).is_some() {
            let meta = span_between(
                tokens[lhs_start].location.start,
                token.location.end,
                token.location.end,
            );
            return Err(semantic_error(
                meta,
                "compound assignment left-hand side contains a side effect, which Naga evaluates \
                 twice; bind the index to a temporary variable before the assignment"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

/// Map each function name with `out`/`inout` or atomic parameters to its per-overload `out` masks.
pub fn collect_out_param_signatures(tokens: &[Token]) -> HashMap<&str, Vec<Vec<bool>>> {
    let mut sigs: HashMap<&str, Vec<Vec<bool>>> = HashMap::with_capacity(16);
    for (name, mask) in [
        ("atomicAdd", vec![true, false]),
        ("atomicMin", vec![true, false]),
        ("atomicMax", vec![true, false]),
        ("atomicAnd", vec![true, false]),
        ("atomicOr", vec![true, false]),
        ("atomicXor", vec![true, false]),
        ("atomicExchange", vec![true, false]),
        ("atomicCompSwap", vec![true, false, false]),
        ("modf", vec![false, true]),
        ("frexp", vec![false, true]),
        ("uaddCarry", vec![false, false, true]),
        ("usubBorrow", vec![false, false, true]),
        ("umulExtended", vec![false, false, true, true]),
        ("imulExtended", vec![false, false, true, true]),
    ] {
        sigs.entry(name).or_default().push(mask);
    }

    let mut brace_depth = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        match &tokens[i].value {
            TokenValue::Punct(Punct::LeftBrace) => brace_depth += 1,
            TokenValue::Punct(Punct::RightBrace) => brace_depth = brace_depth.saturating_sub(1),
            TokenValue::Ident(name)
                if brace_depth == 0
                    && punct(tokens, i + 1) == Some(Punct::LeftParen)
                    && !matches!(name.as_str(), "layout" | "if" | "while" | "for" | "switch") =>
            {
                let after = skip_balanced(tokens, i + 1, Punct::LeftParen, Punct::RightParen);
                if matches!(
                    punct(tokens, after),
                    Some(Punct::LeftBrace | Punct::Semicolon)
                ) {
                    let close = after.saturating_sub(1);
                    let params = split_comma_ranges(tokens, i + 2, close);
                    let is_void_only = params.len() == 1
                        && params[0].len() == 1
                        && word(tokens, params[0].start) == Some("void");
                    if !is_void_only && !params.is_empty() {
                        let mask: Vec<bool> = params
                            .iter()
                            .map(|r| {
                                tokens[r.clone()].iter().any(|t| {
                                    matches!(&t.value, TokenValue::Ident(w) if w == "out" || w == "inout")
                                })
                            })
                            .collect();
                        if mask.iter().any(|&b| b) {
                            let list = sigs.entry(name.as_str()).or_default();
                            if !list.contains(&mask) {
                                list.push(mask);
                            }
                        }
                    }
                }
                i = after;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    sigs
}

/// Identifiers read inside `[...]` subscripts of `tokens[range]`.
pub fn subscript_identifiers(tokens: &[Token], range: StdRange<usize>) -> Vec<&str> {
    let mut idents = Vec::new();
    let mut bracket_depth = 0usize;
    for (i, token) in tokens.iter().enumerate().take(range.end).skip(range.start) {
        match &token.value {
            TokenValue::Punct(Punct::LeftBracket) => bracket_depth += 1,
            TokenValue::Punct(Punct::RightBracket) => {
                bracket_depth = bracket_depth.saturating_sub(1);
            }
            TokenValue::Ident(name)
                if bracket_depth > 0
                    && (i == range.start || punct(tokens, i - 1) != Some(Punct::Dot))
                    && punct(tokens, i + 1) != Some(Punct::LeftParen)
                    && !idents.contains(&name.as_str()) =>
            {
                idents.push(name.as_str());
            }
            _ => {}
        }
    }
    idents
}

/// Whether `tokens[range]` directly mutates `ident` via `++`, `--`, `=`, or compound assignment.
pub fn range_mutates_ident(tokens: &[Token], range: StdRange<usize>, ident: &str) -> bool {
    for (i, token) in tokens.iter().enumerate().take(range.end).skip(range.start) {
        let TokenValue::Ident(w) = &token.value else {
            continue;
        };
        if w != ident || (i > range.start && punct(tokens, i - 1) == Some(Punct::Dot)) {
            continue;
        }
        if i > range.start
            && matches!(
                punct(tokens, i - 1),
                Some(Punct::Increment | Punct::Decrement)
            )
        {
            return true;
        }
        let mut after = i + 1;
        while after + 1 < range.end
            && punct(tokens, after) == Some(Punct::Dot)
            && word(tokens, after + 1).is_some()
        {
            after += 2;
        }
        if after < range.end && punct(tokens, after).is_some_and(is_mutating_punct) {
            return true;
        }
    }
    false
}

/// Reject side effects inside `atomic*` / `out` / `inout` arguments and sibling arguments that
/// mutate an index used by an `out` / `inout` argument.
pub fn reject_out_arg_side_effects(
    tokens: &[Token],
    mutating_starts: &HashSet<u32>,
) -> Result<(), ParseErrors> {
    let sigs = collect_out_param_signatures(tokens);
    let mut brace_depth = 0usize;
    for (i, token) in tokens.iter().enumerate() {
        match &token.value {
            TokenValue::Punct(Punct::LeftBrace) => brace_depth += 1,
            TokenValue::Punct(Punct::RightBrace) => brace_depth = brace_depth.saturating_sub(1),
            TokenValue::Ident(name)
                if brace_depth > 0
                    && punct(tokens, i + 1) == Some(Punct::LeftParen)
                    && (i == 0 || punct(tokens, i - 1) != Some(Punct::Dot)) =>
            {
                let Some(overloads) = sigs.get(name.as_str()) else {
                    continue;
                };
                let after = skip_balanced(tokens, i + 1, Punct::LeftParen, Punct::RightParen);
                let close = after.saturating_sub(1);
                let args = split_comma_ranges(tokens, i + 2, close);
                for (arg_idx, arg_range) in args.iter().enumerate() {
                    let is_out = overloads
                        .iter()
                        .any(|mask| mask.len() == args.len() && mask[arg_idx]);
                    if !is_out {
                        continue;
                    }
                    if let Some(se_span) =
                        first_side_effect(tokens, arg_range.clone(), mutating_starts)
                    {
                        return Err(semantic_error(
                            se_span,
                            format!(
                                "argument {} of `{name}` is an `out`/`inout` or atomic target \
                                 containing a side effect, which Naga evaluates twice; bind the \
                                 index to a temporary variable before the call",
                                arg_idx + 1
                            ),
                        ));
                    }
                    for ident in subscript_identifiers(tokens, arg_range.clone()) {
                        let mutated_elsewhere = args.iter().enumerate().any(|(j, other)| {
                            j != arg_idx && range_mutates_ident(tokens, other.clone(), ident)
                        });
                        if mutated_elsewhere {
                            let meta = span_between(
                                token.location.start,
                                tokens[close].location.end,
                                token.location.end,
                            );
                            return Err(semantic_error(
                                meta,
                                format!(
                                    "call to `{name}` mutates `{ident}` while using it to index \
                                     an `out`/`inout` argument; copy `{ident}` to a temporary \
                                     variable before the call"
                                ),
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Token index ending the RHS operand of `&&` or `||` starting at `start`.
pub fn logical_rhs_end(tokens: &[Token], start: usize, stop_at_and: bool) -> usize {
    let mut depth = 0usize;
    let mut i = start;
    while i < tokens.len() {
        match punct(tokens, i) {
            Some(Punct::LeftParen | Punct::LeftBracket | Punct::LeftBrace) => depth += 1,
            Some(Punct::RightParen | Punct::RightBracket | Punct::RightBrace) => {
                if depth == 0 {
                    return i;
                }
                depth -= 1;
            }
            Some(Punct::Semicolon | Punct::Comma | Punct::Question | Punct::Colon)
                if depth == 0 =>
            {
                return i;
            }
            Some(Punct::LogicalOr) if depth == 0 => return i,
            Some(Punct::LogicalAnd) if depth == 0 && stop_at_and => return i,
            _ => {}
        }
        i += 1;
    }
    i
}

/// Reject `&&` and `||` whose RHS contains side effects (Naga 30 evaluates both sides eagerly).
pub fn reject_short_circuit_side_effects(
    tokens: &[Token],
    mutating_starts: &HashSet<u32>,
) -> Result<(), ParseErrors> {
    let mut brace_depth = 0usize;
    for (op_idx, token) in tokens.iter().enumerate() {
        match token.value {
            TokenValue::Punct(Punct::LeftBrace) => brace_depth += 1,
            TokenValue::Punct(Punct::RightBrace) => brace_depth = brace_depth.saturating_sub(1),
            TokenValue::Punct(Punct::LogicalAnd | Punct::LogicalOr) if brace_depth > 0 => {
                let is_and = token.value == TokenValue::Punct(Punct::LogicalAnd);
                let rhs_end = logical_rhs_end(tokens, op_idx + 1, is_and);
                if let Some(se_span) =
                    first_side_effect(tokens, (op_idx + 1)..rhs_end, mutating_starts)
                {
                    let op_str = if is_and { "&&" } else { "||" };
                    return Err(semantic_error(
                        se_span,
                        format!(
                            "right-hand side of `{op_str}` contains a side effect, which Naga \
                             evaluates eagerly without short-circuiting; guard it with an \
                             explicit `if` instead"
                        ),
                    ));
                }
            }
            _ => {}
        }
    }
    Ok(())
}
