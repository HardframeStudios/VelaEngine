//! Names that a GLSL entry point declares outside its functions.

use naga::{
    ArraySize, Expression, Function, GlobalVariable, Handle, Module, Span, StructMember, TypeInner,
    compact::{KeepUnused, compact},
    front::glsl::{Error, ErrorKind, ParseErrors},
};
use std::collections::{HashMap, HashSet};

/// Names that a declaration puts into the scope of the shader: its own one, or those of the
/// members of a block without an instance name.
pub fn declared_names<'a>(
    module: &'a Module,
    variable: &'a GlobalVariable,
) -> impl Iterator<Item = &'a str> {
    let members = match (&variable.name, &module.types[variable.ty].inner) {
        (None, TypeInner::Struct { members, .. }) => members.as_slice(),
        _ => &[],
    };
    let members = members.iter().filter_map(|member| member.name.as_deref());
    variable.name.as_deref().into_iter().chain(members)
}

/// Global names of a parsed `module` in the order of the source, with the place of each. Without
/// what GLSL lets a shader declare again: a built-in variable, and an array that has no size yet.
pub fn global_names(module: &Module) -> Vec<(Span, &str)> {
    let variables = &module.global_variables;
    let count = variables.len() + module.constants.len() + module.overrides.len();
    let mut declared = Vec::with_capacity(count);
    for (handle, variable) in variables.iter() {
        let unsized_array = matches!(
            module.types[variable.ty].inner,
            TypeInner::Array {
                size: ArraySize::Dynamic,
                ..
            }
        );
        if !unsized_array {
            let span = variables.get_span(handle);
            declared.extend(declared_names(module, variable).map(|name| (span, name)));
        }
    }
    declared.extend(module.constants.iter().filter_map(|(handle, constant)| {
        Some((module.constants.get_span(handle), constant.name.as_deref()?))
    }));
    declared.extend(module.overrides.iter().filter_map(|(handle, constant)| {
        Some((module.overrides.get_span(handle), constant.name.as_deref()?))
    }));
    declared.retain(|(_, name)| !name.starts_with("gl_"));
    // Three lists, each in the order of the source.
    declared.sort_by_key(|&(span, _)| start(span));
    declared
}

pub fn start(span: Span) -> Option<usize> {
    span.to_range().map(|range| range.start)
}

/// Pass on a parsed `module` unless its entry point declares a global name twice.
///
/// The front end checks this for local variables only. Of two inputs, outputs, buffers, variables
/// or constants of one name it uses the later one, so the shader reads something else than it says.
pub fn reject_repeated_names(module: Module) -> Result<Module, ParseErrors> {
    let declared = global_names(&module);
    let mut names = HashSet::with_capacity(declared.len());
    let errors: Vec<_> = declared
        .iter()
        .filter(|&&(_, name)| !names.insert(name))
        .map(|&(meta, name)| Error {
            kind: ErrorKind::VariableAlreadyDeclared(name.into()),
            meta,
        })
        .collect();
    if errors.is_empty() {
        Ok(module)
    } else {
        Err(errors.into())
    }
}

/// Members of a block or an array of blocks with an instance name. A variable of a structure looks
/// the same.
pub fn named_block_members<'a>(
    module: &'a Module,
    variable: &'a GlobalVariable,
) -> &'a [StructMember] {
    let mut ty = &module.types[variable.ty].inner;
    while let TypeInner::Array { base, .. } = ty {
        ty = &module.types[*base].inner;
    }
    match (&variable.name, ty) {
        (Some(_), TypeInner::Struct { members, .. }) => members,
        _ => &[],
    }
}

/// A global name that the front end took for the member of a block.
pub struct BareMember<'a> {
    pub expression: Handle<Expression>,
    pub block: &'a str,
    pub name: &'a str,
    /// Where the block is declared.
    pub place: Span,
}

/// Expressions of `function` that name a member without its block. The front end starts each
/// function with one for every such member. They have the place of the block, `a.x` its own.
pub fn bare_members<'a>(
    module: &'a Module,
    function: &'a Function,
) -> impl Iterator<Item = BareMember<'a>> {
    let expressions = &function.expressions;
    expressions.iter().filter_map(|(expression, access)| {
        let Expression::AccessIndex { base, index } = *access else {
            return None;
        };
        let Expression::GlobalVariable(block) = expressions[base] else {
            return None;
        };
        let place = module.global_variables.get_span(block);
        let block = &module.global_variables[block];
        let member = named_block_members(module, block).get(index as usize)?;
        (expressions.get_span(expression) == place).then_some(BareMember {
            expression,
            block: block.name.as_deref()?,
            name: member.name.as_deref()?,
            place,
        })
    })
}

/// Pass on a parsed `module` unless it uses a member of a block in place of a global.
///
/// The front end puts the members of a block into the global scope even if the block has an instance
/// name. After `in vec4 x; uniform A { vec4 x; } a;` it takes `x` for `a.x`. A global that comes
/// after the block, or that nothing uses, does no harm.
pub fn reject_hidden_names(module: Module) -> Result<Module, ParseErrors> {
    let globals: HashMap<_, _> = (global_names(&module).into_iter())
        .map(|(span, name)| (name, span))
        .collect();
    let shared = (module.global_variables.iter())
        .flat_map(|(_, variable)| named_block_members(&module, variable))
        .filter_map(|member| member.name.as_deref())
        .any(|name| globals.contains_key(name));
    if !shared {
        return Ok(module);
    }

    // What is left of a function without the expressions that it does not use.
    let mut used = module.clone();
    compact(&mut used, KeepUnused::No);
    let in_functions =
        (used.functions.iter()).flat_map(|(_, function)| bare_members(&used, function));
    // The entry point holds the values of global variables, and loses one that is not constant.
    let in_values = module.entry_points.iter().flat_map(|entry| {
        let function = &entry.function;
        bare_members(&module, function).filter(|member| {
            function.expressions.iter().any(|(_, user)| {
                matches!(user, Expression::Load { pointer: used }
                    | Expression::Access { base: used, .. }
                    | Expression::AccessIndex { base: used, .. } if *used == member.expression)
            })
        })
    });
    let mut errors: Vec<Error> = Vec::new();
    for BareMember {
        block, name, place, ..
    } in in_functions.chain(in_values)
    {
        let global = globals.get(name).copied();
        let Some(meta) = global.filter(|&global| start(global) < start(place)) else {
            continue;
        };
        if !errors.iter().any(|error| error.meta == meta) {
            let text = format!(
                "The global `{name}` is taken for `{block}.{name}`, a member of a later block: \
                 rename the global or the member"
            );
            errors.push(Error {
                kind: ErrorKind::SemanticError(text.into()),
                meta,
            });
        }
    }
    if errors.is_empty() {
        Ok(module)
    } else {
        Err(errors.into())
    }
}
