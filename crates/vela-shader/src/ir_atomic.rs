//! Naga IR GLSL atomic lowering (`atomicAdd`/`Min`/`Max`/`And`/`Or`/`Xor`/`Exchange` stubs →
//! `Statement::Atomic`) and automatic scalar-to-`TypeInner::Atomic` global type upgrading.

use crate::{
    contract::{BindingKind, ShaderContract},
    error::ShaderError,
};
use naga::{
    AddressSpace, AtomicFunction, Block, Expression, Function, GlobalVariable, Handle, Module,
    Statement, StructMember, Type, TypeInner,
};
use std::collections::{HashMap, HashSet};

/// Map a GLSL atomic stub name (`atomicAdd`, `atomicMin`, ...) to `naga::AtomicFunction`.
pub fn stub_atomic_function(name: &str) -> Option<AtomicFunction> {
    let base = name.split('_').next().unwrap_or(name);
    match base {
        "atomicAdd" => Some(AtomicFunction::Add),
        "atomicMin" => Some(AtomicFunction::Min),
        "atomicMax" => Some(AtomicFunction::Max),
        "atomicAnd" => Some(AtomicFunction::And),
        "atomicOr" => Some(AtomicFunction::InclusiveOr),
        "atomicXor" => Some(AtomicFunction::ExclusiveOr),
        "atomicExchange" => Some(AtomicFunction::Exchange { compare: None }),
        _ => None,
    }
}

/// Push `Statement::Emit(range)` into `out` while excluding `exclude` (splitting the range if needed).
pub fn push_emit_without(
    out: &mut Block,
    range: naga::Range<Expression>,
    exclude: Handle<Expression>,
    span: naga::Span,
    exprs: &naga::Arena<Expression>,
) {
    let idx = exclude.index() as u32;
    let ir = range.index_range();
    if idx < ir.start || idx >= ir.end {
        out.push(Statement::Emit(range), span);
        return;
    }
    if ir.start < idx {
        out.push(
            Statement::Emit(naga::Range::from_index_range(ir.start..idx, exprs)),
            span,
        );
    }
    if idx + 1 < ir.end {
        out.push(
            Statement::Emit(naga::Range::from_index_range((idx + 1)..ir.end, exprs)),
            span,
        );
    }
}

/// Rewrite every injected GLSL atomic stub call (`Call(atomic*, [lv, val])` + copy-out `Store`)
/// in `block` directly into `Statement::Atomic`.
pub fn rewrite_atomic_stub_calls_in_block(
    block: &mut Block,
    exprs: &mut naga::Arena<Expression>,
    stubs: &HashMap<Handle<Function>, (AtomicFunction, Handle<Type>)>,
) -> Result<(), ShaderError> {
    let items: Vec<(Statement, naga::Span)> = std::mem::take(block).span_into_iter().collect();
    let mut out = Block::with_capacity(items.len());
    let mut i = 0usize;

    while i < items.len() {
        let (stmt, span) = items[i].clone();
        match stmt {
            Statement::Call {
                function,
                ref arguments,
                result,
            } if stubs.contains_key(&function) => {
                let (atomic_fun, res_ty) = stubs[&function];
                if arguments.len() != 2 {
                    return Err(ShaderError::Validation(format!(
                        "GLSL atomic stub call expected 2 arguments, got {}",
                        arguments.len()
                    )));
                }
                let lv_ptr = arguments[0];
                let val_expr = arguments[1];
                let Expression::LocalVariable(lv) = exprs[lv_ptr] else {
                    return Err(ShaderError::Validation(format!(
                        "GLSL atomic stub arg0 expected LocalVariable, got {:?}",
                        exprs[lv_ptr]
                    )));
                };

                let mut found: Option<(usize, Handle<Expression>, Handle<Expression>)> = None;
                let mut j = i + 1;
                while j < items.len() {
                    match &items[j].0 {
                        Statement::Emit(_) => j += 1,
                        Statement::Store { pointer, value } => {
                            if let Expression::Load { pointer: load_ptr } = exprs[*value]
                                && matches!(exprs[load_ptr], Expression::LocalVariable(lv2) if lv2 == lv)
                            {
                                found = Some((j, *pointer, *value));
                                break;
                            }
                            break;
                        }
                        _ => break,
                    }
                }

                let Some((store_idx, real_ptr, load_lv_expr)) = found else {
                    return Err(ShaderError::Validation(format!(
                        "GLSL atomic stub call did not find expected copy-out Store after Call (next statements: {:?})",
                        items.get(i + 1..items.len().min(i + 5))
                    )));
                };

                for (mid_stmt, mid_span) in &items[(i + 1)..store_idx] {
                    if let Statement::Emit(range) = mid_stmt {
                        push_emit_without(&mut out, range.clone(), load_lv_expr, *mid_span, exprs);
                    }
                }

                if let Some(res_h) = result {
                    exprs[res_h] = Expression::AtomicResult {
                        ty: res_ty,
                        comparison: false,
                    };
                }

                out.push(
                    Statement::Atomic {
                        pointer: real_ptr,
                        fun: atomic_fun,
                        value: val_expr,
                        result,
                    },
                    span,
                );
                i = store_idx + 1;
            }
            Statement::Block(mut inner) => {
                rewrite_atomic_stub_calls_in_block(&mut inner, exprs, stubs)?;
                out.push(Statement::Block(inner), span);
                i += 1;
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                rewrite_atomic_stub_calls_in_block(&mut accept, exprs, stubs)?;
                rewrite_atomic_stub_calls_in_block(&mut reject, exprs, stubs)?;
                out.push(
                    Statement::If {
                        condition,
                        accept,
                        reject,
                    },
                    span,
                );
                i += 1;
            }
            Statement::Switch {
                selector,
                mut cases,
            } => {
                for c in &mut cases {
                    rewrite_atomic_stub_calls_in_block(&mut c.body, exprs, stubs)?;
                }
                out.push(Statement::Switch { selector, cases }, span);
                i += 1;
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                rewrite_atomic_stub_calls_in_block(&mut body, exprs, stubs)?;
                rewrite_atomic_stub_calls_in_block(&mut continuing, exprs, stubs)?;
                out.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
                i += 1;
            }
            other => {
                out.push(other, span);
                i += 1;
            }
        }
    }

    *block = out;
    Ok(())
}

/// Replace calls to injected GLSL atomic stub functions with direct `naga::Statement::Atomic` nodes.
pub fn lower_glsl_atomic_stubs(module: &mut Module) -> Result<(), ShaderError> {
    let mut stubs: HashMap<Handle<Function>, (AtomicFunction, Handle<Type>)> =
        HashMap::with_capacity(14);
    for (fh, func) in module.functions.iter() {
        if func.arguments.len() == 2
            && func.arguments[0].name.as_deref() == Some("_vela_mem")
            && func.arguments[1].name.as_deref() == Some("_vela_val")
            && let Some(res) = &func.result
            && let Some(name) = func.name.as_deref()
            && let Some(af) = stub_atomic_function(name)
        {
            stubs.insert(fh, (af, res.ty));
        }
    }
    if stubs.is_empty() {
        return Ok(());
    }

    let fn_handles: Vec<Handle<Function>> = module
        .functions
        .iter()
        .map(|(h, _)| h)
        .filter(|h| !stubs.contains_key(h))
        .collect();
    for fh in fn_handles {
        let func = &mut module.functions[fh];
        rewrite_atomic_stub_calls_in_block(&mut func.body, &mut func.expressions, &stubs)?;
    }
    for ep in &mut module.entry_points {
        rewrite_atomic_stub_calls_in_block(
            &mut ep.function.body,
            &mut ep.function.expressions,
            &stubs,
        )?;
    }
    Ok(())
}

/// Target within a `GlobalVariable` whose scalar leaf must be upgraded to `TypeInner::Atomic`.
#[derive(Clone, Debug, Default)]
pub struct AtomicTarget {
    /// Upgrade the entire global / array element scalar to `Atomic`.
    pub whole: bool,
    /// Upgrade specific struct member indices inside an array-of-struct (or top-level struct) to `Atomic`.
    pub fields: HashSet<u32>,
}

/// Trace a pointer expression back to `(GlobalVariable, optional struct member index)`.
pub fn trace_pointer_target(
    exprs: &naga::Arena<Expression>,
    mut ptr: Handle<Expression>,
    types: &naga::UniqueArena<Type>,
    globals: &naga::Arena<GlobalVariable>,
) -> Option<(Handle<GlobalVariable>, Option<u32>)> {
    let mut member_chain: Vec<u32> = Vec::with_capacity(4);
    loop {
        match &exprs[ptr] {
            Expression::GlobalVariable(gv) => {
                let target_field =
                    resolve_inner_struct_field(globals[*gv].ty, &member_chain, types);
                return Some((*gv, target_field));
            }
            Expression::Access { base, .. } => {
                ptr = *base;
            }
            Expression::AccessIndex { base, index } => {
                member_chain.push(*index);
                ptr = *base;
            }
            _ => return None,
        }
    }
}

/// Given a `GlobalVariable`'s type and reversed `AccessIndex` chain, determine whether the atomic
/// targets a specific struct field inside an element struct (`Some(field_idx)`) or the whole buffer (`None`).
pub fn resolve_inner_struct_field(
    root_ty: Handle<Type>,
    rev_indices: &[u32],
    types: &naga::UniqueArena<Type>,
) -> Option<u32> {
    let mut ty = root_ty;
    let mut depth_structs = 0usize;
    let mut last_struct_field = None;
    for &idx in rev_indices.iter().rev() {
        match &types[ty].inner {
            TypeInner::Struct { members, .. } => {
                depth_structs += 1;
                if depth_structs >= 2 {
                    last_struct_field = Some(idx);
                }
                if let Some(m) = members.get(idx as usize) {
                    ty = m.ty;
                } else {
                    break;
                }
            }
            TypeInner::Array { base, .. } => {
                ty = *base;
            }
            _ => break,
        }
    }
    if let TypeInner::Struct { members, .. } = &types[root_ty].inner
        && let Some(first_idx) = rev_indices.last().copied()
        && let Some(m) = members.get(first_idx as usize)
        && let TypeInner::Array { base, .. } = &types[m.ty].inner
        && let TypeInner::Struct { .. } = &types[*base].inner
    {
        return last_struct_field;
    }
    if depth_structs == 1
        && matches!(&types[root_ty].inner, TypeInner::Struct { .. })
        && let Some(first_idx) = rev_indices.last().copied()
        && let TypeInner::Struct { members, .. } = &types[root_ty].inner
        && let Some(m) = members.get(first_idx as usize)
        && matches!(&types[m.ty].inner, TypeInner::Scalar(_))
        && members.len() > 1
    {
        return Some(first_idx);
    }
    None
}

/// Recursively scan a `Block` for `Statement::Atomic` and record global targets.
pub fn collect_block_atomics(
    block: &Block,
    func: &Function,
    types: &naga::UniqueArena<Type>,
    globals: &naga::Arena<GlobalVariable>,
    out: &mut HashMap<Handle<GlobalVariable>, AtomicTarget>,
) {
    for stmt in block {
        match stmt {
            Statement::Atomic { pointer, .. } => {
                if let Some((gv, field)) =
                    trace_pointer_target(&func.expressions, *pointer, types, globals)
                {
                    let entry = out.entry(gv).or_default();
                    match field {
                        Some(f) => {
                            entry.fields.insert(f);
                        }
                        None => entry.whole = true,
                    }
                }
            }
            Statement::Block(b) => collect_block_atomics(b, func, types, globals, out),
            Statement::If { accept, reject, .. } => {
                collect_block_atomics(accept, func, types, globals, out);
                collect_block_atomics(reject, func, types, globals, out);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_block_atomics(&c.body, func, types, globals, out);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_block_atomics(body, func, types, globals, out);
                collect_block_atomics(continuing, func, types, globals, out);
            }
            _ => {}
        }
    }
}

/// Upgrade a type tree from `Scalar` to `Atomic(Scalar)` according to `target`.
pub fn upgrade_type_to_atomic(
    ty: Handle<Type>,
    target: &AtomicTarget,
    in_ssbo_wrapper: bool,
    types: &mut naga::UniqueArena<Type>,
) -> Handle<Type> {
    let span = types.get_span(ty);
    let cloned = types[ty].clone();
    match cloned.inner {
        TypeInner::Scalar(s) if target.whole => types.insert(
            Type {
                name: None,
                inner: TypeInner::Atomic(s),
            },
            span,
        ),
        TypeInner::Array { base, size, stride } => {
            let new_base = upgrade_type_to_atomic(base, target, false, types);
            if new_base == base {
                ty
            } else {
                types.insert(
                    Type {
                        name: None,
                        inner: TypeInner::Array {
                            base: new_base,
                            size,
                            stride,
                        },
                    },
                    span,
                )
            }
        }
        TypeInner::Struct { members, span: s } => {
            let mut new_members = Vec::with_capacity(members.len());
            let mut changed = false;
            for (idx, m) in members.into_iter().enumerate() {
                let new_ty = if in_ssbo_wrapper {
                    upgrade_type_to_atomic(m.ty, target, false, types)
                } else if target.whole || target.fields.contains(&(idx as u32)) {
                    let sub_target = AtomicTarget {
                        whole: true,
                        fields: HashSet::new(),
                    };
                    upgrade_type_to_atomic(m.ty, &sub_target, false, types)
                } else {
                    m.ty
                };
                if new_ty != m.ty {
                    changed = true;
                }
                new_members.push(StructMember { ty: new_ty, ..m });
            }
            if !changed {
                ty
            } else {
                let new_name = cloned.name.map(|n| format!("{n}_atomic"));
                types.insert(
                    Type {
                        name: new_name,
                        inner: TypeInner::Struct {
                            members: new_members,
                            span: s,
                        },
                    },
                    span,
                )
            }
        }
        _ => ty,
    }
}

/// Upgrade GLSL storage/workgroup globals touched by `Statement::Atomic` or marked atomic in
/// `contract` from `Scalar` to `TypeInner::Atomic`.
///
/// In Naga IR, `Expression::Load` on an `Atomic` pointer emits WGSL `atomicLoad`, and
/// `Statement::Store` emits WGSL `atomicStore`, so plain GLSL reads/writes become zero-RMW
/// `atomicLoad`/`atomicStore` automatically!
pub fn upgrade_glsl_atomics(
    module: &mut Module,
    contract: &ShaderContract,
) -> Result<(), ShaderError> {
    let mut targets: HashMap<Handle<GlobalVariable>, AtomicTarget> = HashMap::with_capacity(8);

    for (_, func) in module.functions.iter() {
        collect_block_atomics(
            &func.body,
            func,
            &module.types,
            &module.global_variables,
            &mut targets,
        );
    }
    for ep in &module.entry_points {
        collect_block_atomics(
            &ep.function.body,
            &ep.function,
            &module.types,
            &module.global_variables,
            &mut targets,
        );
    }

    for (gv_h, gv) in module.global_variables.iter() {
        if let Some(rb) = gv.binding
            && let Some(spec) = contract.find_binding(rb.group, rb.binding)
            && let BindingKind::Storage {
                atomic,
                atomic_fields,
                ..
            } = &spec.kind
        {
            if *atomic {
                targets.entry(gv_h).or_default().whole = true;
            }
            if !atomic_fields.is_empty() {
                let entry = targets.entry(gv_h).or_default();
                for &f in *atomic_fields {
                    entry.fields.insert(f);
                }
            }
        }
    }

    // The writer prints structs in the order they enter `module.types`. Walk the arena, not the
    // map: its order changes from run to run, and the WGSL would change with it.
    for (gv_h, gv) in module.global_variables.iter_mut() {
        let Some(target) = targets.get(&gv_h) else {
            continue;
        };
        let in_ssbo_wrapper = matches!(gv.space, AddressSpace::Storage { .. });
        if in_ssbo_wrapper || gv.space == AddressSpace::WorkGroup {
            gv.ty = upgrade_type_to_atomic(gv.ty, target, in_ssbo_wrapper, &mut module.types);
        }
    }

    Ok(())
}
