//! Reads of a depth texture, which gives one number where the GLSL front end expects four.

use crate::{
    error::ShaderError,
    glsl::PreprocessedGlsl,
    ir_misread::{describe, misread},
    ir_remap::{ModuleRemap, remap_expr_with},
};
use naga::{
    Arena, Block, Expression, Function, GlobalVariable, Handle, ImageClass, Module, Span,
    Statement, SwizzleComponent, Type, TypeInner, UniqueArena,
};
use std::collections::HashSet;

/// GLSL reads `vec4` from any texture, WGSL a number from a depth one. Make `.x` and `.r` of such
/// a read the number itself and refuse every other use of the four components, at its place in
/// `source`. Call once the textures have the types of the contract and unused functions are gone.
pub fn read_depth_as_number(
    module: &mut Module,
    source: &str,
    pp: &PreprocessedGlsl,
) -> Result<(), ShaderError> {
    if !module.types.iter().any(|(_, ty)| is_depth(&ty.inner)) {
        return Ok(());
    }
    let same = ModuleRemap::identity(module);
    let (types, globals) = (&module.types, &module.global_variables);
    let functions = module.functions.iter_mut().map(|(_, function)| function);
    let entries = module.entry_points.iter_mut().map(|e| &mut e.function);
    for function in functions.chain(entries) {
        let reads = depth_reads(function, types, globals);
        if !reads.is_empty() {
            take_numbers(function, &reads, &same, source, pp)?;
        }
    }
    Ok(())
}

pub fn is_depth(ty: &TypeInner) -> bool {
    matches!(
        ty,
        TypeInner::Image {
            class: ImageClass::Depth { .. },
            ..
        }
    )
}

/// The reads in `function` that the front end took for a `vec4`. A comparison is a number in GLSL
/// too, and a gather has four components in both.
pub fn depth_reads(
    function: &Function,
    types: &UniqueArena<Type>,
    globals: &Arena<GlobalVariable>,
) -> HashSet<Handle<Expression>> {
    let reads = function.expressions.iter().filter(|(_, read)| {
        let (Expression::ImageLoad { image, .. }
        | Expression::ImageSample {
            image,
            gather: None,
            depth_ref: None,
            ..
        }) = read
        else {
            return false;
        };
        let ty = match function.expressions[*image] {
            Expression::GlobalVariable(global) => Some(globals[global].ty),
            Expression::FunctionArgument(at) => function
                .arguments
                .get(at as usize)
                .map(|argument| argument.ty),
            _ => None,
        };
        ty.is_some_and(|ty| is_depth(&types[ty].inner))
    });
    reads.map(|(handle, _)| handle).collect()
}

/// Put the read in place of its first component. The read itself is left without a user.
pub fn take_numbers(
    function: &mut Function,
    reads: &HashSet<Handle<Expression>>,
    same: &ModuleRemap,
    source: &str,
    pp: &PreprocessedGlsl,
) -> Result<(), ShaderError> {
    let refusal = |read: Handle<Expression>, user: Span| {
        // The front end keeps no place for a `texelFetch` itself.
        let coordinate = match function.expressions[read] {
            Expression::ImageLoad { coordinate, .. }
            | Expression::ImageSample { coordinate, .. } => coordinate,
            _ => read,
        };
        let spans = [read, coordinate].map(|handle| function.expressions.get_span(handle));
        let span = spans.into_iter().find(Span::is_defined).unwrap_or(user);
        let error = misread(
            span,
            "a depth texture gives one number. Take `.x` or `.r` at the read, as in `texelFetch(shadow_map, at, 0).x`",
        );
        ShaderError::Validation(describe(error, source, pp))
    };
    if let Some((read, user)) = used_whole(&function.body, reads) {
        return Err(refusal(read, user));
    }
    let mut numbers = Vec::with_capacity(reads.len());
    for (handle, expression) in function.expressions.iter() {
        match expression {
            Expression::AccessIndex { base, index: 0 } if reads.contains(base) => {
                numbers.push((handle, function.expressions[*base].clone()));
            }
            &Expression::Swizzle {
                size,
                vector,
                pattern,
            } if reads.contains(&vector)
                && pattern[..size as usize]
                    .iter()
                    .all(|&component| component == SwizzleComponent::X) =>
            {
                numbers.push((
                    handle,
                    Expression::Splat {
                        size,
                        value: vector,
                    },
                ));
            }
            other => {
                remap_expr_with(other, same, &|used| {
                    if reads.contains(&used) {
                        Err(refusal(used, function.expressions.get_span(handle)))
                    } else {
                        Ok(used)
                    }
                })?;
            }
        }
    }
    for (handle, number) in numbers {
        function.expressions[handle] = number;
    }
    Ok(())
}

/// A read whose four components a statement of `block` stores, returns or passes on, and where.
pub fn used_whole(
    block: &Block,
    reads: &HashSet<Handle<Expression>>,
) -> Option<(Handle<Expression>, Span)> {
    block.span_iter().find_map(|(statement, &span)| {
        let read = |value: &Handle<Expression>| reads.get(value).map(|&read| (read, span));
        match statement {
            Statement::Store { value, .. } | Statement::ImageStore { value, .. } => read(value),
            Statement::Return { value } => value.as_ref().and_then(read),
            Statement::Call { arguments, .. } => arguments.iter().find_map(read),
            Statement::Block(inner) => used_whole(inner, reads),
            Statement::If { accept, reject, .. } => {
                used_whole(accept, reads).or_else(|| used_whole(reject, reads))
            }
            Statement::Switch { cases, .. } => {
                cases.iter().find_map(|case| used_whole(&case.body, reads))
            }
            Statement::Loop {
                body, continuing, ..
            } => used_whole(body, reads).or_else(|| used_whole(continuing, reads)),
            _ => None,
        }
    })
}
