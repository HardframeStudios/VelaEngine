//! Naga IR handle remapping utilities used by [`crate::ir_link`] to merge
//! multiple single-entry GLSL modules into one unified multi-entry WGSL module.

use crate::error::ShaderError;
use naga::{
    AddressSpace, Arena, Block, Constant, EntryPoint, Expression, Function, FunctionArgument,
    FunctionResult, GlobalVariable, Handle, LocalVariable, Module, Override, Range,
    ResourceBinding, Span, Statement, StorageAccess, StructMember, SwitchCase, Type, TypeInner,
};
use std::collections::HashMap;

/// Handle translation tables from one source `naga::Module` into the merged target `naga::Module`.
pub struct ModuleRemap {
    pub types: Vec<Handle<Type>>,
    pub constants: Vec<Handle<Constant>>,
    pub overrides: Vec<Handle<Override>>,
    pub global_expressions: Vec<Handle<Expression>>,
    pub globals: Vec<Handle<GlobalVariable>>,
    pub functions: Vec<Handle<Function>>,
}

impl ModuleRemap {
    pub fn with_capacities(src: &Module) -> Self {
        Self {
            types: Vec::with_capacity(src.types.len()),
            constants: Vec::with_capacity(src.constants.len()),
            overrides: Vec::with_capacity(src.overrides.len()),
            global_expressions: Vec::with_capacity(src.global_expressions.len()),
            globals: Vec::with_capacity(src.global_variables.len()),
            functions: Vec::with_capacity(src.functions.len()),
        }
    }

    /// Every handle of `src` stays what it is.
    pub fn identity(src: &Module) -> Self {
        Self {
            types: src.types.iter().map(|(h, _)| h).collect(),
            constants: src.constants.iter().map(|(h, _)| h).collect(),
            overrides: src.overrides.iter().map(|(h, _)| h).collect(),
            global_expressions: src.global_expressions.iter().map(|(h, _)| h).collect(),
            globals: src.global_variables.iter().map(|(h, _)| h).collect(),
            functions: src.functions.iter().map(|(h, _)| h).collect(),
        }
    }

    #[inline]
    pub fn ty(&self, h: Handle<Type>) -> Result<Handle<Type>, ShaderError> {
        self.types
            .get(h.index())
            .copied()
            .ok_or_else(|| ShaderError::IrLink(format!("unmapped type handle {}", h.index())))
    }

    #[inline]
    pub fn constant(&self, h: Handle<Constant>) -> Result<Handle<Constant>, ShaderError> {
        self.constants
            .get(h.index())
            .copied()
            .ok_or_else(|| ShaderError::IrLink(format!("unmapped constant handle {}", h.index())))
    }

    #[inline]
    pub fn over(&self, h: Handle<Override>) -> Result<Handle<Override>, ShaderError> {
        self.overrides
            .get(h.index())
            .copied()
            .ok_or_else(|| ShaderError::IrLink(format!("unmapped override handle {}", h.index())))
    }

    #[inline]
    pub fn global_expr(&self, h: Handle<Expression>) -> Result<Handle<Expression>, ShaderError> {
        self.global_expressions
            .get(h.index())
            .copied()
            .ok_or_else(|| {
                ShaderError::IrLink(format!("unmapped global expression handle {}", h.index()))
            })
    }

    #[inline]
    pub fn global(&self, h: Handle<GlobalVariable>) -> Result<Handle<GlobalVariable>, ShaderError> {
        self.globals
            .get(h.index())
            .copied()
            .ok_or_else(|| ShaderError::IrLink(format!("unmapped global handle {}", h.index())))
    }

    #[inline]
    pub fn func(&self, h: Handle<Function>) -> Result<Handle<Function>, ShaderError> {
        self.functions
            .get(h.index())
            .copied()
            .ok_or_else(|| ShaderError::IrLink(format!("unmapped function handle {}", h.index())))
    }
}

/// Remap a `TypeInner` using `remap.types` and `remap.overrides`.
pub fn remap_type_inner(inner: &TypeInner, remap: &ModuleRemap) -> Result<TypeInner, ShaderError> {
    Ok(match inner {
        TypeInner::Scalar(s) => TypeInner::Scalar(*s),
        TypeInner::Vector { size, scalar } => TypeInner::Vector {
            size: *size,
            scalar: *scalar,
        },
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => TypeInner::Matrix {
            columns: *columns,
            rows: *rows,
            scalar: *scalar,
        },
        TypeInner::Atomic(s) => TypeInner::Atomic(*s),
        TypeInner::Pointer { base, space } => TypeInner::Pointer {
            base: remap.ty(*base)?,
            space: *space,
        },
        TypeInner::ValuePointer {
            size,
            scalar,
            space,
        } => TypeInner::ValuePointer {
            size: *size,
            scalar: *scalar,
            space: *space,
        },
        TypeInner::Array { base, size, stride } => TypeInner::Array {
            base: remap.ty(*base)?,
            size: remap_array_size(*size, remap)?,
            stride: *stride,
        },
        TypeInner::Struct { members, span } => {
            let mut out = Vec::with_capacity(members.len());
            for m in members {
                out.push(StructMember {
                    name: m.name.clone(),
                    ty: remap.ty(m.ty)?,
                    binding: m.binding.clone(),
                    offset: m.offset,
                });
            }
            TypeInner::Struct {
                members: out,
                span: *span,
            }
        }
        TypeInner::Image {
            dim,
            arrayed,
            class,
        } => TypeInner::Image {
            dim: *dim,
            arrayed: *arrayed,
            class: *class,
        },
        TypeInner::Sampler { comparison } => TypeInner::Sampler {
            comparison: *comparison,
        },
        TypeInner::BindingArray { base, size } => TypeInner::BindingArray {
            base: remap.ty(*base)?,
            size: remap_array_size(*size, remap)?,
        },
        other => other.clone(),
    })
}

pub fn remap_array_size(
    size: naga::ArraySize,
    remap: &ModuleRemap,
) -> Result<naga::ArraySize, ShaderError> {
    Ok(match size {
        naga::ArraySize::Constant(c) => naga::ArraySize::Constant(c),
        naga::ArraySize::Pending(ov) => naga::ArraySize::Pending(remap.over(ov)?),
        naga::ArraySize::Dynamic => naga::ArraySize::Dynamic,
    })
}

/// Remap a constant/global expression inside `module.global_expressions`.
pub fn remap_global_expr(
    expr: &Expression,
    remap: &ModuleRemap,
) -> Result<Expression, ShaderError> {
    remap_expr_with(expr, remap, &|h| remap.global_expr(h))
}

/// Remap any expression inside a function or global expression arena.
pub fn remap_expr_with(
    expr: &Expression,
    remap: &ModuleRemap,
    map_e: &impl Fn(Handle<Expression>) -> Result<Handle<Expression>, ShaderError>,
) -> Result<Expression, ShaderError> {
    Ok(match expr {
        Expression::Literal(lit) => Expression::Literal(*lit),
        Expression::Constant(c) => Expression::Constant(remap.constant(*c)?),
        Expression::Override(o) => Expression::Override(remap.over(*o)?),
        Expression::ZeroValue(ty) => Expression::ZeroValue(remap.ty(*ty)?),
        Expression::Compose { ty, components } => {
            let mut comps = Vec::with_capacity(components.len());
            for &c in components {
                comps.push(map_e(c)?);
            }
            Expression::Compose {
                ty: remap.ty(*ty)?,
                components: comps,
            }
        }
        Expression::Access { base, index } => Expression::Access {
            base: map_e(*base)?,
            index: map_e(*index)?,
        },
        Expression::AccessIndex { base, index } => Expression::AccessIndex {
            base: map_e(*base)?,
            index: *index,
        },
        Expression::Splat { size, value } => Expression::Splat {
            size: *size,
            value: map_e(*value)?,
        },
        Expression::Swizzle {
            size,
            vector,
            pattern,
        } => Expression::Swizzle {
            size: *size,
            vector: map_e(*vector)?,
            pattern: *pattern,
        },
        Expression::FunctionArgument(i) => Expression::FunctionArgument(*i),
        Expression::GlobalVariable(g) => Expression::GlobalVariable(remap.global(*g)?),
        Expression::LocalVariable(l) => Expression::LocalVariable(*l),
        Expression::Load { pointer } => Expression::Load {
            pointer: map_e(*pointer)?,
        },
        Expression::ImageSample {
            image,
            sampler,
            gather,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            clamp_to_edge,
        } => Expression::ImageSample {
            image: map_e(*image)?,
            sampler: map_e(*sampler)?,
            gather: *gather,
            coordinate: map_e(*coordinate)?,
            array_index: array_index.map(map_e).transpose()?,
            offset: offset.map(map_e).transpose()?,
            level: remap_sample_level(*level, map_e)?,
            depth_ref: depth_ref.map(map_e).transpose()?,
            clamp_to_edge: *clamp_to_edge,
        },
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => Expression::ImageLoad {
            image: map_e(*image)?,
            coordinate: map_e(*coordinate)?,
            array_index: array_index.map(map_e).transpose()?,
            sample: sample.map(map_e).transpose()?,
            level: level.map(map_e).transpose()?,
        },
        Expression::ImageQuery { image, query } => Expression::ImageQuery {
            image: map_e(*image)?,
            query: match query {
                naga::ImageQuery::Size { level } => naga::ImageQuery::Size {
                    level: level.map(map_e).transpose()?,
                },
                naga::ImageQuery::NumLevels => naga::ImageQuery::NumLevels,
                naga::ImageQuery::NumLayers => naga::ImageQuery::NumLayers,
                naga::ImageQuery::NumSamples => naga::ImageQuery::NumSamples,
            },
        },
        Expression::Unary { op, expr } => Expression::Unary {
            op: *op,
            expr: map_e(*expr)?,
        },
        Expression::Binary { op, left, right } => Expression::Binary {
            op: *op,
            left: map_e(*left)?,
            right: map_e(*right)?,
        },
        Expression::Select {
            condition,
            accept,
            reject,
        } => Expression::Select {
            condition: map_e(*condition)?,
            accept: map_e(*accept)?,
            reject: map_e(*reject)?,
        },
        Expression::Derivative { axis, ctrl, expr } => Expression::Derivative {
            axis: *axis,
            ctrl: *ctrl,
            expr: map_e(*expr)?,
        },
        Expression::Relational { fun, argument } => Expression::Relational {
            fun: *fun,
            argument: map_e(*argument)?,
        },
        Expression::Math {
            fun,
            arg,
            arg1,
            arg2,
            arg3,
        } => Expression::Math {
            fun: *fun,
            arg: map_e(*arg)?,
            arg1: arg1.map(map_e).transpose()?,
            arg2: arg2.map(map_e).transpose()?,
            arg3: arg3.map(map_e).transpose()?,
        },
        Expression::As {
            expr,
            kind,
            convert,
        } => Expression::As {
            expr: map_e(*expr)?,
            kind: *kind,
            convert: *convert,
        },
        Expression::CallResult(f) => Expression::CallResult(remap.func(*f)?),
        Expression::AtomicResult { ty, comparison } => Expression::AtomicResult {
            ty: remap.ty(*ty)?,
            comparison: *comparison,
        },
        Expression::WorkGroupUniformLoadResult { ty } => {
            Expression::WorkGroupUniformLoadResult { ty: remap.ty(*ty)? }
        }
        Expression::ArrayLength(arr) => Expression::ArrayLength(map_e(*arr)?),
        Expression::SubgroupBallotResult => Expression::SubgroupBallotResult,
        Expression::SubgroupOperationResult { ty } => {
            Expression::SubgroupOperationResult { ty: remap.ty(*ty)? }
        }
        other => other.clone(),
    })
}

pub fn remap_sample_level(
    level: naga::SampleLevel,
    map_e: &impl Fn(Handle<Expression>) -> Result<Handle<Expression>, ShaderError>,
) -> Result<naga::SampleLevel, ShaderError> {
    Ok(match level {
        naga::SampleLevel::Auto => naga::SampleLevel::Auto,
        naga::SampleLevel::Zero => naga::SampleLevel::Zero,
        naga::SampleLevel::Exact(e) => naga::SampleLevel::Exact(map_e(e)?),
        naga::SampleLevel::Bias(e) => naga::SampleLevel::Bias(map_e(e)?),
        naga::SampleLevel::Gradient { x, y } => naga::SampleLevel::Gradient {
            x: map_e(x)?,
            y: map_e(y)?,
        },
    })
}

pub fn remap_block(block: &Block, remap: &ModuleRemap) -> Result<Block, ShaderError> {
    let mut out = Block::with_capacity(block.len());
    for (stmt, &span) in block.span_iter() {
        let mapped = remap_statement(stmt, remap)?;
        out.push(mapped, span);
    }
    Ok(out)
}

pub fn remap_statement(stmt: &Statement, remap: &ModuleRemap) -> Result<Statement, ShaderError> {
    Ok(match stmt {
        Statement::Emit(range) => Statement::Emit(range.clone()),
        Statement::Block(b) => Statement::Block(remap_block(b, remap)?),
        Statement::If {
            condition,
            accept,
            reject,
        } => Statement::If {
            condition: *condition,
            accept: remap_block(accept, remap)?,
            reject: remap_block(reject, remap)?,
        },
        Statement::Switch { selector, cases } => {
            let mut out = Vec::with_capacity(cases.len());
            for c in cases {
                out.push(SwitchCase {
                    value: c.value,
                    body: remap_block(&c.body, remap)?,
                    fall_through: c.fall_through,
                });
            }
            Statement::Switch {
                selector: *selector,
                cases: out,
            }
        }
        Statement::Loop {
            body,
            continuing,
            break_if,
        } => Statement::Loop {
            body: remap_block(body, remap)?,
            continuing: remap_block(continuing, remap)?,
            break_if: *break_if,
        },
        Statement::Call {
            function,
            arguments,
            result,
        } => Statement::Call {
            function: remap.func(*function)?,
            arguments: arguments.clone(),
            result: *result,
        },
        other => other.clone(),
    })
}

/// Remap a `naga::Function` (or entry-point body) into target handle space.
pub fn remap_function(
    src: &Function,
    name_override: Option<String>,
    remap: &ModuleRemap,
) -> Result<Function, ShaderError> {
    let mut arguments = Vec::with_capacity(src.arguments.len());
    for arg in &src.arguments {
        arguments.push(FunctionArgument {
            name: arg.name.clone(),
            ty: remap.ty(arg.ty)?,
            binding: arg.binding.clone(),
        });
    }
    let result = match &src.result {
        Some(r) => Some(FunctionResult {
            ty: remap.ty(r.ty)?,
            binding: r.binding.clone(),
        }),
        None => None,
    };

    let mut local_variables: Arena<LocalVariable> = Arena::new();
    for (handle, lv) in src.local_variables.iter() {
        let span = src.local_variables.get_span(handle);
        local_variables.append(
            LocalVariable {
                name: lv.name.clone(),
                ty: remap.ty(lv.ty)?,
                init: lv.init,
            },
            span,
        );
    }

    // Expressions inside a Function keep identical indices (1-to-1 append).
    let mut expressions: Arena<Expression> = Arena::new();
    for (handle, expr) in src.expressions.iter() {
        let span = src.expressions.get_span(handle);
        let mapped = remap_expr_with(expr, remap, &|h| Ok(h))?;
        expressions.append(mapped, span);
    }

    let body = remap_block(&src.body, remap)?;
    Ok(Function {
        name: name_override.or_else(|| src.name.clone()),
        arguments,
        result,
        local_variables,
        expressions,
        named_expressions: src.named_expressions.clone(),
        body,
        diagnostic_filter_leaf: None,
    })
}

/// Remap a `naga::EntryPoint` into target handle space.
pub fn remap_entry_point(ep: &EntryPoint, remap: &ModuleRemap) -> Result<EntryPoint, ShaderError> {
    Ok(EntryPoint {
        name: ep.name.clone(),
        stage: ep.stage,
        early_depth_test: ep.early_depth_test,
        workgroup_size: ep.workgroup_size,
        workgroup_size_overrides: ep.workgroup_size_overrides,
        function: remap_function(&ep.function, Some(ep.name.clone()), remap)?,
        mesh_info: ep.mesh_info.clone(),
        task_payload: ep.task_payload.map(|g| remap.global(g)).transpose()?,
        incoming_ray_payload: ep
            .incoming_ray_payload
            .map(|g| remap.global(g))
            .transpose()?,
    })
}

/// The functions in arena order, except that a callee declared by a prototype and defined below
/// its caller moves in front of it: Naga accepts calls of earlier functions only.
pub fn callees_first(functions: &Arena<Function>) -> Result<Vec<Handle<Function>>, ShaderError> {
    let name = |h: Handle<Function>| functions[h].name.as_deref().unwrap_or("?");
    let mut calls = Vec::with_capacity(functions.len());
    for (_, function) in functions.iter() {
        let mut callees = Vec::with_capacity(8);
        collect_calls(&function.body, &mut callees);
        calls.push(callees.into_iter());
    }
    let mut seen = vec![false; functions.len()];
    let mut open = Vec::with_capacity(functions.len());
    let mut order = Vec::with_capacity(functions.len());
    for (root, _) in functions.iter() {
        if std::mem::replace(&mut seen[root.index()], true) {
            continue;
        }
        open.push(root);
        while let Some(&caller) = open.last() {
            let Some(callee) = calls[caller.index()].next() else {
                order.push(caller);
                open.pop();
                continue;
            };
            if !std::mem::replace(&mut seen[callee.index()], true) {
                open.push(callee);
            } else if open.contains(&callee) {
                return Err(ShaderError::IrLink(format!(
                    "function `{}` is recursive, which GLSL and WGSL forbid",
                    name(callee)
                )));
            }
        }
    }
    Ok(order)
}

/// Re-index `Range<Expression>` spans (helper kept for potential expression compaction).
#[inline]
pub fn identity_range(range: Range<Expression>) -> Range<Expression> {
    range
}

/// Give all storage buffers of one binding the union of their accesses: `wgpu` compares the access
/// of each variable with the one bind group layout they share.
pub fn share_storage_access(globals: &mut Arena<GlobalVariable>, slot: ResourceBinding) {
    let mut all = StorageAccess::empty();
    for (_, global) in globals.iter() {
        if let AddressSpace::Storage { access } = global.space
            && global.binding == Some(slot)
        {
            all |= access;
        }
    }
    for (_, global) in globals.iter_mut() {
        if let AddressSpace::Storage { access } = &mut global.space
            && global.binding == Some(slot)
        {
            *access = all;
        }
    }
}

/// Remap `global_expressions` and insert them into `dst.global_expressions`.
pub fn append_global_expressions(
    src: &Module,
    dst: &mut Module,
    remap: &mut ModuleRemap,
) -> Result<(), ShaderError> {
    for (h, expr) in src.global_expressions.iter() {
        let span = src.global_expressions.get_span(h);
        let mapped = remap_global_expr(expr, remap)?;
        let new_h = dst.global_expressions.append(mapped, span);
        remap.global_expressions.push(new_h);
    }
    Ok(())
}

/// Collect the functions that `block` calls, in order and with repeats.
pub fn collect_calls(block: &Block, out: &mut Vec<Handle<Function>>) {
    for statement in block {
        match statement {
            Statement::Call { function, .. } => out.push(*function),
            Statement::Block(b) => collect_calls(b, out),
            Statement::If { accept, reject, .. } => {
                collect_calls(accept, out);
                collect_calls(reject, out);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    collect_calls(&case.body, out);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_calls(body, out);
                collect_calls(continuing, out);
            }
            _ => {}
        }
    }
}

/// Remap `types`, `overrides`, `constants`, `global_expressions`, and `global_variables` from `src`
/// into `dst`, sharing overrides by id, bindings by `ResourceBinding` and type, and workgroup vars
/// by `(name, ty)`. `binding_map` holds the first variable of each binding: entries that declare
/// other types there get variables of their own.
pub fn merge_module_declarations(
    ep_name: &str,
    src: &Module,
    dst: &mut Module,
    binding_map: &mut HashMap<(u32, u32), Handle<GlobalVariable>>,
    workgroup_map: &mut HashMap<(String, Handle<Type>), Handle<GlobalVariable>>,
) -> Result<ModuleRemap, ShaderError> {
    let mut remap = ModuleRemap::with_capacities(src);

    // 1. Insert overrides first if any (types may reference Pending(override) in ArraySize).
    // Note: overrides themselves reference a type (usually Scalar), so handle types in two steps
    // only if overrides exist; for standard GLSL shaders overrides is empty.
    for (h, ty) in src.types.iter() {
        let span = src.types.get_span(h);
        let mapped_inner = remap_type_inner(&ty.inner, &remap)?;
        let new_h = dst.types.insert(
            Type {
                name: ty.name.clone(),
                inner: mapped_inner,
            },
            span,
        );
        remap.types.push(new_h);
    }

    // 2. Global expressions, constants, and overrides.
    // Interleave constants & global expressions carefully: global_expressions may reference
    // constants, and constants reference init in global_expressions. In naga IR, constants'
    // `init` handles point into `global_expressions`, while `Expression::Constant` points
    // into `constants`. Insert constants with placeholder init first only if needed; in practice
    // global_expressions are emitted before/with constants cleanly via two passes when constants exist.
    if src.constants.is_empty() && src.overrides.is_empty() {
        append_global_expressions(src, dst, &mut remap)?;
    } else {
        // Reserve constant & override slots with dummy init, remap global_expressions, then patch init.
        let dummy_expr = dst
            .global_expressions
            .append(Expression::Literal(naga::Literal::U32(0)), Span::UNDEFINED);
        let known = dst.overrides.len();
        for (h, ov) in src.overrides.iter() {
            // Entries compiled from one source declare the same pipeline constant.
            let shared = dst
                .overrides
                .iter()
                .find(|(_, seen)| ov.id.is_some() && seen.id == ov.id && seen.name == ov.name);
            if let Some((shared, _)) = shared {
                remap.overrides.push(shared);
                continue;
            }
            let span = src.overrides.get_span(h);
            let new_h = dst.overrides.append(
                Override {
                    name: ov.name.clone(),
                    id: ov.id,
                    ty: remap.ty(ov.ty)?,
                    init: None,
                },
                span,
            );
            remap.overrides.push(new_h);
        }
        for (h, c) in src.constants.iter() {
            let span = src.constants.get_span(h);
            let new_h = dst.constants.append(
                Constant {
                    name: c.name.clone(),
                    ty: remap.ty(c.ty)?,
                    init: dummy_expr,
                },
                span,
            );
            remap.constants.push(new_h);
        }
        append_global_expressions(src, dst, &mut remap)?;
        for (idx, (_, c)) in src.constants.iter().enumerate() {
            let target_h = remap.constants[idx];
            dst.constants[target_h].init = remap.global_expr(c.init)?;
        }
        for (idx, (_, ov)) in src.overrides.iter().enumerate() {
            let target_h = remap.overrides[idx];
            let init = ov.init.map(|e| remap.global_expr(e)).transpose()?;
            if target_h.index() >= known {
                dst.overrides[target_h].init = init;
                continue;
            }
            // One declaration serves every entry. Compare literals, not the arena indices
            // of expressions compiled independently from the same source.
            let previous = &dst.overrides[target_h];
            let value = |init: Option<Handle<Expression>>| init.map(|e| &dst.global_expressions[e]);
            let conflict = match (value(previous.init), value(init)) {
                (Some(Expression::Literal(a)), Some(Expression::Literal(b))) => a != b,
                (a, b) => a.is_some() != b.is_some(),
            };
            if previous.ty != remap.ty(ov.ty)? || conflict {
                return Err(ShaderError::IrLink(format!(
                    "entry `{ep_name}` declares constant_id {} `{}` with another type or default value than an earlier entry",
                    ov.id.unwrap_or_default(),
                    ov.name.as_deref().unwrap_or("?")
                )));
            }
        }
    }

    // 3. Global variables: share ResourceBindings & Workgroup vars; isolate Private vars per entry.
    for (h, gv) in src.global_variables.iter() {
        let span = src.global_variables.get_span(h);
        let mapped_ty = remap.ty(gv.ty)?;
        let mapped_init = gv.init.map(|e| remap.global_expr(e)).transpose()?;

        if let Some(rb) = gv.binding {
            // Accesses name members by number, so an entry needs the very type it was compiled with.
            let same = |g: &GlobalVariable| {
                g.binding == Some(rb)
                    && g.ty == mapped_ty
                    && std::mem::discriminant(&g.space) == std::mem::discriminant(&gv.space)
            };
            let first = binding_map.get(&(rb.group, rb.binding)).copied();
            let shared = first.and_then(|first| {
                if same(&dst.global_variables[first]) {
                    return Some(first);
                }
                let mut globals = dst.global_variables.iter();
                globals.find(|(_, g)| same(g)).map(|(handle, _)| handle)
            });
            if let Some(shared) = shared {
                // One entry reads, another writes.
                if let (
                    AddressSpace::Storage { access: known },
                    AddressSpace::Storage { access: new },
                ) = (&mut dst.global_variables[shared].space, gv.space)
                    && !known.contains(new)
                {
                    *known |= new;
                    share_storage_access(&mut dst.global_variables, rb);
                }
                remap.globals.push(shared);
                continue;
            }
            let new_h = dst.global_variables.append(
                GlobalVariable {
                    name: gv.name.clone(),
                    space: gv.space,
                    binding: Some(rb),
                    ty: mapped_ty,
                    init: mapped_init,
                    memory_decorations: gv.memory_decorations,
                },
                span,
            );
            if first.is_some() {
                share_storage_access(&mut dst.global_variables, rb);
            } else {
                binding_map.insert((rb.group, rb.binding), new_h);
            }
            remap.globals.push(new_h);
            continue;
        }

        if gv.space == AddressSpace::WorkGroup {
            let wg_name = gv
                .name
                .clone()
                .unwrap_or_else(|| format!("wg_{}", h.index()));
            let key = (wg_name, mapped_ty);
            if let Some(&existing) = workgroup_map.get(&key) {
                remap.globals.push(existing);
                continue;
            }
            let new_h = dst.global_variables.append(
                GlobalVariable {
                    name: gv.name.clone(),
                    space: gv.space,
                    binding: None,
                    ty: mapped_ty,
                    init: mapped_init,
                    memory_decorations: gv.memory_decorations,
                },
                span,
            );
            workgroup_map.insert(key, new_h);
            remap.globals.push(new_h);
            continue;
        }

        // AddressSpace::Private (or PushConstant/Immediate): keep isolated per entry point.
        let isolated_name = gv
            .name
            .as_ref()
            .map(|n| format!("_{ep_name}_{n}"))
            .or_else(|| Some(format!("_{ep_name}_priv_{}", h.index())));
        let new_h = dst.global_variables.append(
            GlobalVariable {
                name: isolated_name,
                space: gv.space,
                binding: None,
                ty: mapped_ty,
                init: mapped_init,
                memory_decorations: gv.memory_decorations,
            },
            span,
        );
        remap.globals.push(new_h);
    }

    // 4. Functions: prefix helper names with entry name so multi-entry modules never collide.
    // Reserve the handles first: a prototype may stand anywhere among the functions.
    let order = callees_first(&src.functions)?;
    remap.functions.clone_from(&order);
    for &h in &order {
        let span = src.functions.get_span(h);
        remap.functions[h.index()] = dst.functions.append(Function::default(), span);
    }
    for h in order {
        let func = &src.functions[h];
        let new_name = match func.name.as_deref() {
            Some("main") | None => format!("{ep_name}_body"),
            Some(raw) => format!("{ep_name}_{raw}"),
        };
        dst.functions[remap.func(h)?] = remap_function(func, Some(new_name), &remap)?;
    }

    // 5. Entry points.
    for ep in &src.entry_points {
        dst.entry_points.push(remap_entry_point(ep, &remap)?);
    }

    Ok(remap)
}
