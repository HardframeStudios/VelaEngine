//! Names that a GLSL entry point declares outside its functions.

use naga::{
    ArraySize, GlobalVariable, Module, TypeInner,
    front::glsl::{Error, ErrorKind, ParseErrors},
};
use std::collections::HashSet;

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

/// Pass on a parsed `module` unless its entry point declares a global name twice.
///
/// The front end checks this for local variables only. Of two inputs, outputs, buffers, variables
/// or constants of one name it uses the later one, so the shader reads something else than it says.
/// GLSL lets a shader declare a built-in variable again, and an array that had no size.
pub fn reject_repeated_names(module: Module) -> Result<Module, ParseErrors> {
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
            declared.extend(declared_names(&module, variable).map(|name| (span, name)));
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
    declared.sort_by_key(|(span, _)| span.to_range().map(|range| range.start));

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
