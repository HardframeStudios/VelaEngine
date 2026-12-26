//! Copy-in/copy-out lowering of GLSL `out` / `inout` call arguments, and the matching check for WGSL.
//!
//! GLSL copies an `inout` argument into the callee and back. `naga::front::glsl` passes a pointer
//! instead whenever the argument already lives in a function variable, including a pointer to a
//! *part* of it: a struct member, an array element, a matrix column or a vector component.
//! Validation accepts such a call, yet `naga::back::spv` has no id for the pointer and panics
//! (`Expression [N] is not cached!`), so the shader runs on Metal and stops the process on Vulkan.
//! Later naga versions reject the call in the validator, on every backend (gfx-rs/wgpu#11091).

use crate::error::ShaderError;
use naga::{
    AddressSpace, Arena, Block, Expression, Function, GlobalVariable, Handle, LocalVariable,
    Module, Range, Span, Statement, Type, TypeInner,
};
use std::collections::HashMap;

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
/// The front end evaluates an `out` / `inout` argument twice before this pass sees it, so the
/// source of `f(a[i++])` is rewritten before that: see [`rewrite_effects`](crate::glsl_effects).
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
