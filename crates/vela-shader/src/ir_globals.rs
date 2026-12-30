//! Initial values of GLSL global variables that are not constant, like `vec4 y = i;` for an input.
//!
//! `naga::front::glsl` computes such a value where GLSL wants it: at the start of the entry point,
//! after the inputs are there and before `main`, in the order of the source. Then it forgets to
//! store it, so the variable stays zero. The stores are added here.
//!
//! This relies on the order in which `naga` 30 adds the expressions of the entry point. After an
//! update of `naga` check again which kinds of values are stored and which are refused: every kind
//! of expression as an initial value, compared with the same assignment in `main`.

use crate::ir_calls::{BaseVariable, base_variable};
use naga::{
    AddressSpace, Block, Expression, Function, GlobalVariable, Handle, Module, Span, Statement,
    front::glsl::{Error, ErrorKind, ParseErrors},
};

/// The value that an entry point computes for a global variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitialValue {
    pub variable: Handle<GlobalVariable>,
    /// The variable itself among the expressions of the entry point.
    pub pointer: Handle<Expression>,
    /// `None` if the parsed module does not tell what or when to store.
    pub value: Option<Handle<Expression>>,
}

/// Last byte of `span` in the source, if it has a place there.
pub fn end(span: Span) -> Option<usize> {
    span.to_range().map(|range| range.end)
}

/// Whether the top level of `function` stores an input in `variable`, or stores anything by an
/// expression between `after` and `before`: an assignment, `++` or an `out` argument in a value.
pub fn stores_otherwise(
    function: &Function,
    variable: Handle<GlobalVariable>,
    after: usize,
    before: usize,
) -> bool {
    let expressions = &function.expressions;
    function.body.iter().any(|statement| {
        let Statement::Store { pointer, value } = *statement else {
            return false;
        };
        if let Expression::FunctionArgument(_) = expressions[value] {
            return base_variable(expressions, pointer) == Some(BaseVariable::Global(variable));
        }
        // A constant stands where it is declared, not where it is used.
        let constant = matches!(expressions[value], Expression::Constant(_));
        let inside = |handle: Handle<Expression>| (after..before).contains(&handle.index());
        inside(pointer) || !constant && inside(value)
    })
}

/// Values in `function`, the entry point of `module`, that are missing from their variables.
///
/// The front end adds an expression for each global variable when it is declared, right after those
/// of its value. So the last expression since the variable before is the value.
pub fn missing_values(module: &Module, function: &Function) -> Vec<InitialValue> {
    let variables = &module.global_variables;
    let expressions = &function.expressions;
    let mut missing = Vec::with_capacity(variables.len());
    let (mut next_variable, mut start) = (0, 0);
    let (mut last, mut needs_local) = (None, false);
    for (handle, expression) in expressions.iter() {
        let variable = match *expression {
            // Other names. The pointer to a member is not a value either.
            Expression::Constant(_) | Expression::Override(_) => continue,
            Expression::AccessIndex { base, .. }
                if matches!(expressions[base], Expression::GlobalVariable(_)) =>
            {
                continue;
            }
            Expression::GlobalVariable(variable) => variable,
            _ => {
                // The front end drops the local variables of the entry point.
                needs_local |= matches!(expression, Expression::LocalVariable(_));
                last = Some(handle);
                continue;
            }
        };
        let global = &variables[variable];
        let name = global.name.as_deref().unwrap_or_default();
        // Later uses, and built-in variables, which are declared by their first use in a value.
        if variable.index() < next_variable || name.starts_with("gl_") {
            continue;
        }
        next_variable = variable.index() + 1;

        let place = variables.get_span(variable);
        // A specialization constant alone leaves no expression of its own. The place of the
        // variable reaches to the end of the value, so there the last expression must end too.
        let may_be_override = module.overrides.iter().any(|(_, o)| o.ty == global.ty)
            && match last {
                Some(value) => end(expressions.get_span(value)) != end(place),
                None => place
                    .to_range()
                    .is_some_and(|range| range.len() > name.len()),
            };
        let lost = global.init.is_none() && (last.is_some() || may_be_override);
        if lost || needs_local {
            let clear = global.space == AddressSpace::Private
                && !needs_local
                && !may_be_override
                && !stores_otherwise(function, variable, start, handle.index());
            missing.push(InitialValue {
                variable,
                pointer: handle,
                value: last.filter(|_| clear),
            });
        }
        (start, last, needs_local) = (handle.index() + 1, None, false);
    }
    missing
}

/// Whether `value` can be used right after `statement`, and not before.
pub fn provides(statement: &Statement, value: Handle<Expression>) -> bool {
    match statement {
        Statement::Emit(range) => range.index_range().contains(&(value.index() as u32)),
        Statement::Call { result, .. } => *result == Some(value),
        _ => false,
    }
}

/// Store the initial values of global variables that the front end computes and drops, or refuse a
/// `module` that does not tell them exactly.
///
/// Each store follows its value directly. A value that comes later, or a function called by it,
/// reads the variables before it as GLSL says.
pub fn store_initial_values(mut module: Module) -> Result<Module, ParseErrors> {
    let mut errors: Vec<Error> = Vec::new();
    for index in 0..module.entry_points.len() {
        let missing = missing_values(&module, &module.entry_points[index].function);
        if missing.is_empty() {
            continue;
        }
        let function = &mut module.entry_points[index].function;
        let body = std::mem::take(&mut function.body);
        let mut stored = Block::with_capacity(body.len() + missing.len());
        let mut values = missing
            .iter()
            .filter_map(|m| Some((m, m.value?)))
            .peekable();
        let mut refused: Vec<_> = missing.iter().filter(|m| m.value.is_none()).collect();
        for (statement, span) in body.span_into_iter() {
            let ready = values.next_if(|&(_, value)| provides(&statement, value));
            stored.push(statement, span);
            if let Some((&InitialValue { pointer, .. }, value)) = ready {
                let place = function.expressions.get_span(pointer);
                stored.push(Statement::Store { pointer, value }, place);
            }
        }
        refused.extend(values.map(|(m, _)| m));
        function.body = stored;
        errors.extend(refused.into_iter().map(|m| {
            let name = module.global_variables[m.variable].name.as_deref();
            let text = format!(
                "The initial value of the global `{}` is not supported: assign it in `main`",
                name.unwrap_or_default()
            );
            Error {
                kind: ErrorKind::SemanticError(text.into()),
                meta: module.global_variables.get_span(m.variable),
            }
        }));
    }
    if errors.is_empty() {
        Ok(module)
    } else {
        Err(errors.into())
    }
}
