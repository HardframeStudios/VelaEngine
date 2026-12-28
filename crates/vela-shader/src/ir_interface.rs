//! Names of the inputs and the outputs of a GLSL entry point.

use crate::ir_calls::{BaseVariable, base_variable};
use naga::{
    Expression, GlobalVariable, Handle, Module, Statement, TypeInner,
    front::glsl::{Error, ErrorKind, ParseErrors},
};

/// Names that a declaration puts into the scope of the shader: its own one, or those of the
/// members of a block without an instance name.
pub fn declared_names(
    module: &Module,
    variable: Handle<GlobalVariable>,
) -> impl Iterator<Item = &str> {
    let variable = &module.global_variables[variable];
    let members = match (&variable.name, &module.types[variable.ty].inner) {
        (None, TypeInner::Struct { members, .. }) => members.as_slice(),
        _ => &[],
    };
    let members = members.iter().filter_map(|member| member.name.as_deref());
    variable.name.as_deref().into_iter().chain(members)
}

/// Pass on a parsed `module` unless an entry point declares one name as an input and as an output.
///
/// The front end lets the later declaration hide the earlier one, so the shader reads an output
/// that nothing has written instead of its input.
pub fn reject_in_out_names(module: Module) -> Result<Module, ParseErrors> {
    let mut errors = Vec::new();
    for entry in &module.entry_points {
        // The front end stores the arguments into the inputs first and returns the outputs last.
        let function = &entry.function;
        let global = |pointer| match base_variable(&function.expressions, pointer)? {
            BaseVariable::Global(variable) => Some(variable),
            _ => None,
        };
        let mut inputs: Vec<_> = function
            .body
            .iter()
            .filter_map(|statement| match *statement {
                Statement::Store { pointer, value } => {
                    let argument = &function.expressions[value];
                    matches!(argument, Expression::FunctionArgument(_)).then_some(pointer)
                }
                _ => None,
            })
            .filter_map(global)
            .collect();
        inputs.dedup();
        let result = match function.body.last() {
            Some(&Statement::Return { value: Some(value) }) => &function.expressions[value],
            _ => continue,
        };
        let Expression::Compose { components, .. } = result else {
            continue;
        };
        let mut outputs: Vec<_> = components
            .iter()
            .filter_map(|&component| match function.expressions[component] {
                Expression::Load { pointer } => global(pointer),
                _ => None,
            })
            .collect();
        outputs.dedup();
        for output in outputs {
            for name in declared_names(&module, output) {
                let same = |&&input: &&_| declared_names(&module, input).any(|other| other == name);
                let Some(&input) = inputs.iter().find(same) else {
                    continue;
                };
                errors.push(Error {
                    kind: ErrorKind::SemanticError(
                        format!(
                            "`{name}` is an input and an output of one entry point: \
                             the later declaration hides the earlier one"
                        )
                        .into(),
                    ),
                    meta: module.global_variables.get_span(input.max(output)),
                });
            }
        }
    }
    if errors.is_empty() {
        Ok(module)
    } else {
        Err(errors.into())
    }
}
