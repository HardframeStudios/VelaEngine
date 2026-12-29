//! Reads and writes of structs and arrays that hold an atomic, one member at a time.
//!
//! `naga::front::glsl` reads `s.x` of a `shared` struct as "load `s`, take `x`", and copies a
//! struct as one value. Neither exists for a type with an atomic in it: the module fails
//! validation, or loads a value that WGSL does not have.

use crate::{error::ShaderError, ir_atomic::trace_pointer_target};
use naga::{
    Arena, ArraySize, Block, Expression, Function, Handle, Module, Range, Span, Statement, Type,
    TypeInner, UniqueArena,
};
use std::collections::HashSet;

/// Copies of more members than this are refused instead of written out.
pub const MAX_COPIED_MEMBERS: usize = 256;

/// Split what the front end does with whole structs and arrays that hold an atomic.
pub fn split_atomic_accesses(module: &mut Module) -> Result<(), ShaderError> {
    let holders = atomic_holders(&module.types);
    if !holders.contains(&true) {
        return Ok(());
    }
    let handles: Vec<_> = module.functions.iter().map(|(handle, _)| handle).collect();
    for handle in handles {
        let mut function = std::mem::take(&mut module.functions[handle]);
        let split = split_in_function(&mut function, module, &holders);
        module.functions[handle] = function;
        split?;
    }
    for i in 0..module.entry_points.len() {
        let mut function = std::mem::take(&mut module.entry_points[i].function);
        let split = split_in_function(&mut function, module, &holders);
        module.entry_points[i].function = function;
        split?;
    }
    Ok(())
}

/// For each type, whether it is a struct or an array with an atomic inside.
pub fn atomic_holders(types: &UniqueArena<Type>) -> Vec<bool> {
    let mut holders = Vec::with_capacity(types.len());
    for (_, ty) in types.iter() {
        let holds = |inner: Handle<Type>| {
            matches!(types[inner].inner, TypeInner::Atomic(_))
                || holders.get(inner.index()) == Some(&true)
        };
        holders.push(match &ty.inner {
            TypeInner::Array { base, .. } => holds(*base),
            TypeInner::Struct { members, .. } => members.iter().any(|member| holds(member.ty)),
            _ => false,
        });
    }
    holders
}

pub fn split_in_function(
    function: &mut Function,
    module: &Module,
    holders: &[bool],
) -> Result<(), ShaderError> {
    let pointees = read_members_by_pointer(&mut function.expressions, module, holders);
    if pointees.iter().all(Option::is_none) {
        return Ok(());
    }
    let mut copies = Copies {
        module,
        holders,
        pointees,
        dropped: HashSet::with_capacity(8),
    };
    copies.collect(&function.body, &function.expressions);
    copies.split(&mut function.body, &mut function.expressions)
}

/// The type at `index` of a struct, or of any element of an array.
pub fn part_type(module: &Module, ty: Handle<Type>, index: Option<u32>) -> Option<Handle<Type>> {
    match &module.types[ty].inner {
        TypeInner::Array { base, .. } => Some(*base),
        TypeInner::Struct { members, .. } => Some(members.get(index? as usize)?.ty),
        _ => None,
    }
}

/// "Load all, take a member" becomes "point at the member, load it". The two take the same two
/// places, which the front end always writes one after the other. Returns for each expression
/// what it points to, if that is a struct or an array with an atomic inside. Such a type occurs
/// in global variables only.
pub fn read_members_by_pointer(
    expressions: &mut Arena<Expression>,
    module: &Module,
    holders: &[bool],
) -> Vec<Option<Handle<Type>>> {
    let handles: Vec<_> = expressions.iter().map(|(handle, _)| handle).collect();
    let mut pointees: Vec<Option<Handle<Type>>> = Vec::with_capacity(handles.len());
    for (i, &handle) in handles.iter().enumerate() {
        if let Expression::Load { pointer } = expressions[handle]
            && pointees[pointer.index()].is_some()
            && let Some(&next) = handles.get(i + 1)
            && let Expression::AccessIndex { base, index } = expressions[next]
            && base == handle
        {
            expressions[handle] = Expression::AccessIndex {
                base: pointer,
                index,
            };
            expressions[next] = Expression::Load { pointer: handle };
        }
        let pointee = match expressions[handle] {
            Expression::GlobalVariable(global) => Some(module.global_variables[global].ty),
            Expression::Access { base, .. } => {
                pointees[base.index()].and_then(|ty| part_type(module, ty, None))
            }
            Expression::AccessIndex { base, index } => {
                pointees[base.index()].and_then(|ty| part_type(module, ty, Some(index)))
            }
            _ => None,
        };
        pointees.push(pointee.filter(|ty| holders.get(ty.index()) == Some(&true)));
    }
    pointees
}

/// Copies of whole structs and arrays in the body of one function.
pub struct Copies<'a> {
    pub module: &'a Module,
    pub holders: &'a [bool],
    /// By expression: what a pointer points to, if that holds an atomic.
    pub pointees: Vec<Option<Handle<Type>>>,
    /// Loads that are now done member by member where the value is stored.
    pub dropped: HashSet<Handle<Expression>>,
}

impl Copies<'_> {
    pub fn pointee(&self, pointer: Handle<Expression>) -> Option<Handle<Type>> {
        self.pointees.get(pointer.index()).copied().flatten()
    }

    /// The pointer behind a value that is loaded whole.
    pub fn loaded(
        &self,
        value: Handle<Expression>,
        expressions: &Arena<Expression>,
    ) -> Option<Handle<Expression>> {
        match expressions[value] {
            Expression::Load { pointer } if self.pointee(pointer).is_some() => Some(pointer),
            _ => None,
        }
    }

    pub fn collect(&mut self, block: &Block, expressions: &Arena<Expression>) {
        for statement in block {
            match statement {
                Statement::Store { value, .. } if self.loaded(*value, expressions).is_some() => {
                    self.dropped.insert(*value);
                }
                Statement::Block(inner) => self.collect(inner, expressions),
                Statement::If { accept, reject, .. } => {
                    self.collect(accept, expressions);
                    self.collect(reject, expressions);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        self.collect(&case.body, expressions);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    self.collect(body, expressions);
                    self.collect(continuing, expressions);
                }
                _ => {}
            }
        }
    }

    pub fn split(
        &self,
        block: &mut Block,
        expressions: &mut Arena<Expression>,
    ) -> Result<(), ShaderError> {
        let mut out = Block::with_capacity(block.len());
        for (mut statement, span) in std::mem::take(block).span_into_iter() {
            match &mut statement {
                Statement::Emit(range) => {
                    self.emit_kept(range.clone(), expressions, &mut out, span)?;
                    continue;
                }
                Statement::Store { pointer, value } => {
                    let from = self.loaded(*value, expressions);
                    let to = self.pointee(*pointer);
                    if from.is_some() || to.is_some() {
                        let types = (from.and_then(|from| self.pointee(from)), to);
                        let copy = Copy {
                            from: from.unwrap_or(*value),
                            loads: from.is_some(),
                            to: *pointer,
                        };
                        let mut left = MAX_COPIED_MEMBERS;
                        if !self.copy(copy, types, expressions, &mut out, span, &mut left) {
                            return Err(self.refusal(from.unwrap_or(*pointer), expressions));
                        }
                        continue;
                    }
                }
                Statement::Block(inner) => self.split(inner, expressions)?,
                Statement::If { accept, reject, .. } => {
                    self.split(accept, expressions)?;
                    self.split(reject, expressions)?;
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        self.split(&mut case.body, expressions)?;
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    self.split(body, expressions)?;
                    self.split(continuing, expressions)?;
                }
                _ => {}
            }
            out.push(statement, span);
        }
        *block = out;
        Ok(())
    }

    /// `range` without the loads that are done elsewhere.
    pub fn emit_kept(
        &self,
        range: Range<Expression>,
        expressions: &Arena<Expression>,
        out: &mut Block,
        span: Span,
    ) -> Result<(), ShaderError> {
        let mut kept: Option<(Handle<Expression>, Handle<Expression>)> = None;
        for handle in range {
            if self.dropped.contains(&handle) {
                if let Some((first, last)) = kept.take() {
                    out.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
                }
                continue;
            }
            if let Some(pointer) = self.loaded(handle, expressions) {
                return Err(self.refusal(pointer, expressions));
            }
            kept = Some((kept.map_or(handle, |(first, _)| first), handle));
        }
        if let Some((first, last)) = kept {
            out.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
        }
        Ok(())
    }

    /// Write one copy as copies of the parts without an atomic and of the atomics. `types` are
    /// those of the two sides which hold an atomic. False if there are too many.
    pub fn copy(
        &self,
        copy: Copy,
        types: (Option<Handle<Type>>, Option<Handle<Type>>),
        expressions: &mut Arena<Expression>,
        out: &mut Block,
        span: Span,
        left: &mut usize,
    ) -> bool {
        let Some(ty) = types.0.or(types.1) else {
            if *left == 0 {
                return false;
            }
            *left -= 1;
            let mut value = copy.from;
            if copy.loads {
                value = expressions.append(Expression::Load { pointer: value }, span);
                out.push(Statement::Emit(Range::new_from_bounds(value, value)), span);
            }
            let pointer = copy.to;
            out.push(Statement::Store { pointer, value }, span);
            return true;
        };
        let count = match &self.module.types[ty].inner {
            TypeInner::Array {
                size: ArraySize::Constant(count),
                ..
            } => count.get(),
            TypeInner::Struct { members, .. } => members.len() as u32,
            _ => return false,
        };
        let part = |ty: Option<Handle<Type>>, index: u32| {
            part_type(self.module, ty?, Some(index))
                .filter(|inner| self.holders.get(inner.index()) == Some(&true))
        };
        (0..count).all(|index| {
            let mut access =
                |base| expressions.append(Expression::AccessIndex { base, index }, span);
            let (from, to) = (access(copy.from), access(copy.to));
            out.push(Statement::Emit(Range::new_from_bounds(from, to)), span);
            let types = (part(types.0, index), part(types.1, index));
            self.copy(
                Copy { from, to, ..copy },
                types,
                expressions,
                out,
                span,
                left,
            )
        })
    }

    /// Name of the member of a block that `pointer` leads into. Without an instance name of the
    /// block the source knows it by that.
    pub fn outer_member(
        &self,
        pointer: Handle<Expression>,
        expressions: &Arena<Expression>,
    ) -> Option<&str> {
        match expressions[pointer] {
            Expression::Access { base, .. } => self.outer_member(base, expressions),
            Expression::AccessIndex { base, index } => self
                .outer_member(base, expressions)
                .or_else(|| match &self.module.types[self.pointee(base)?].inner {
                    TypeInner::Struct { members, .. } => {
                        members.get(index as usize)?.name.as_deref()
                    }
                    _ => None,
                }),
            _ => None,
        }
    }

    pub fn refusal(
        &self,
        pointer: Handle<Expression>,
        expressions: &Arena<Expression>,
    ) -> ShaderError {
        let globals = &self.module.global_variables;
        let name = trace_pointer_target(expressions, pointer, &self.module.types, globals)
            .and_then(|(global, _)| globals[global].name.as_deref())
            .or_else(|| self.outer_member(pointer, expressions))
            .unwrap_or("?");
        ShaderError::Validation(format!(
            "`{name}` holds an atomic, so it cannot be used as one value here; use its members one by one"
        ))
    }
}

/// One copy: from a value or, with `loads`, from what a pointer points to.
#[derive(Clone, Copy)]
pub struct Copy {
    pub from: Handle<Expression>,
    pub loads: bool,
    pub to: Handle<Expression>,
}
