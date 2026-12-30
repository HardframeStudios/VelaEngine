//! Naga IR normalization, multi-entry-point linking, compaction, validation, and contract verification.

use crate::{
    contract::{
        BindingKind, CompiledShader, EntryPointSpec, SampleKind, SamplerKind, ShaderContract,
        Stage, StorageFormat, TextureDim,
    },
    error::ShaderError,
    features::ShaderFeatures,
    ir_remap::merge_module_declarations,
};
use naga::{
    AddressSpace, Barrier, Binding, Block, BuiltIn, Expression, Function, GlobalVariable, Handle,
    ImageClass, ImageDimension, Module, SampleLevel, Scalar, Statement, StorageAccess,
    StorageFormat as NagaStorageFormat, Type, TypeInner,
};
use std::{borrow::Cow, collections::HashMap};

/// Normalize GLSL barrier lowering for WebGPU/WGSL conformance and peak compute speed.
///
/// `naga::front::glsl` translates plain GLSL `barrier();` to `Statement::ControlBarrier(Barrier::all())`,
/// which emits `storageBarrier(); workgroupBarrier(); subgroupBarrier(); textureBarrier();`.
/// Here we collapse plain `barrier()` to `Barrier::WORK_GROUP` (`workgroupBarrier()`), while
/// preserving `Barrier::STORAGE` whenever `memoryBarrierBuffer()` precedes `barrier()`.
pub fn normalize_barriers_in_block(block: &mut Block) {
    let items: Vec<(Statement, naga::Span)> = std::mem::take(block).span_into_iter().collect();
    let mut out = Block::with_capacity(items.len());
    let mut i = 0usize;

    while i < items.len() {
        let (stmt, span) = items[i].clone();
        match stmt {
            Statement::MemoryBarrier(mem_flags) => {
                if let Some((Statement::ControlBarrier(_), ctrl_span)) = items.get(i + 1) {
                    let merged = Barrier::WORK_GROUP | (mem_flags & Barrier::STORAGE);
                    out.push(Statement::ControlBarrier(merged), *ctrl_span);
                    i += 2;
                } else {
                    let keep = mem_flags & (Barrier::WORK_GROUP | Barrier::STORAGE);
                    if !keep.is_empty() {
                        out.push(Statement::ControlBarrier(keep), span);
                    }
                    i += 1;
                }
            }
            Statement::ControlBarrier(_) => {
                out.push(Statement::ControlBarrier(Barrier::WORK_GROUP), span);
                i += 1;
            }
            Statement::Block(mut inner) => {
                normalize_barriers_in_block(&mut inner);
                out.push(Statement::Block(inner), span);
                i += 1;
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                normalize_barriers_in_block(&mut accept);
                normalize_barriers_in_block(&mut reject);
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
                    normalize_barriers_in_block(&mut c.body);
                }
                out.push(Statement::Switch { selector, cases }, span);
                i += 1;
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                normalize_barriers_in_block(&mut body);
                normalize_barriers_in_block(&mut continuing);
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
}

/// True when a block unconditionally diverges (`return` / `discard` / `continue`) without
/// falling through to the statement after it (an inner `break` only exits its own loop/switch).
pub fn block_diverges(block: &Block) -> bool {
    for stmt in block.iter() {
        match stmt {
            Statement::Return { .. } | Statement::Kill | Statement::Continue => return true,
            Statement::Block(inner) if block_diverges(inner) => return true,
            Statement::If { accept, reject, .. }
                if block_diverges(accept) && block_diverges(reject) =>
            {
                return true;
            }
            Statement::Switch { cases, .. }
                if !cases.is_empty()
                    && cases
                        .iter()
                        .any(|c| matches!(c.value, naga::SwitchValue::Default))
                    && cases
                        .iter()
                        .all(|c| c.body.is_empty() || block_diverges(&c.body)) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// True when a switch case body unconditionally exits the enclosing `switch` (`break`, `return`,
/// `discard`, `continue`, or exhaustive diverging branches), so it can never fall through.
pub fn case_exits_switch(block: &Block) -> bool {
    for stmt in block.iter() {
        match stmt {
            Statement::Break | Statement::Return { .. } | Statement::Kill | Statement::Continue => {
                return true;
            }
            Statement::Block(inner) if case_exits_switch(inner) => return true,
            Statement::If { accept, reject, .. }
                if case_exits_switch(accept) && case_exits_switch(reject) =>
            {
                return true;
            }
            Statement::Switch { cases, .. }
                if !cases.is_empty()
                    && cases
                        .iter()
                        .any(|c| matches!(c.value, naga::SwitchValue::Default))
                    && cases
                        .iter()
                        .all(|c| c.body.is_empty() || block_diverges(&c.body)) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Clear spurious `fall_through` flags emitted by `naga::front::glsl` on switch cases that
/// terminate with `return`/`discard`/`break` (or are the final case), which WGSL otherwise
/// rejects as `"fall-through switch case block"`.
pub fn normalize_switches_in_block(block: &mut Block) {
    let items: Vec<(Statement, naga::Span)> = std::mem::take(block).span_into_iter().collect();
    let mut out = Block::with_capacity(items.len());
    for (stmt, span) in items {
        let next = match stmt {
            Statement::Block(mut inner) => {
                normalize_switches_in_block(&mut inner);
                Statement::Block(inner)
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                normalize_switches_in_block(&mut accept);
                normalize_switches_in_block(&mut reject);
                Statement::If {
                    condition,
                    accept,
                    reject,
                }
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                normalize_switches_in_block(&mut body);
                normalize_switches_in_block(&mut continuing);
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                }
            }
            Statement::Switch {
                selector,
                mut cases,
            } => {
                let last = cases.len().saturating_sub(1);
                for (idx, c) in cases.iter_mut().enumerate() {
                    normalize_switches_in_block(&mut c.body);
                    if c.fall_through
                        && (idx == last || (!c.body.is_empty() && case_exits_switch(&c.body)))
                    {
                        c.fall_through = false;
                    }
                }
                Statement::Switch { selector, cases }
            }
            other => other,
        };
        out.push(next, span);
    }
    *block = out;
}

/// Normalize GLSL-parsed Naga IR for WebGPU/WGSL conformance:
/// 1. Align depth texture and comparison sampler types with `ShaderContract`.
/// 2. Rewrite depth-comparison `ImageSample` with `SampleLevel::Auto` or `Exact(0.0)` to
///    `SampleLevel::Zero` (`textureSampleCompareLevel`, valid in non-uniform control flow).
/// 3. Normalize `barrier()` to `Barrier::WORK_GROUP` (`workgroupBarrier()`).
/// 4. Enforce `BuiltIn::Position { invariant: true }` when `ep_spec.invariant_position` is true.
/// 5. Compact unused globals/functions out of this single-entry module before linking.
pub fn normalize_glsl_ir(
    module: &mut Module,
    ep_spec: &EntryPointSpec,
    contract: &ShaderContract,
) -> Result<(), ShaderError> {
    // 1. Align Depth textures and Comparison samplers with contract.
    let gv_handles: Vec<Handle<GlobalVariable>> =
        module.global_variables.iter().map(|(h, _)| h).collect();
    for gv_h in gv_handles {
        let Some(rb) = module.global_variables[gv_h].binding else {
            continue;
        };
        let Some(spec) = contract.find_binding(rb.group, rb.binding) else {
            continue;
        };
        let ty_h = module.global_variables[gv_h].ty;
        let span = module.types.get_span(ty_h);
        match &spec.kind {
            BindingKind::Texture {
                sample: SampleKind::Depth,
                ..
            } => {
                if let TypeInner::Image {
                    dim,
                    arrayed,
                    class: ImageClass::Sampled { multi, .. },
                } = module.types[ty_h].inner
                {
                    let new_ty = module.types.insert(
                        Type {
                            name: None,
                            inner: TypeInner::Image {
                                dim,
                                arrayed,
                                class: ImageClass::Depth { multi },
                            },
                        },
                        span,
                    );
                    module.global_variables[gv_h].ty = new_ty;
                }
            }
            BindingKind::Sampler(SamplerKind::Comparison) => {
                if matches!(
                    module.types[ty_h].inner,
                    TypeInner::Sampler { comparison: false }
                ) {
                    let new_ty = module.types.insert(
                        Type {
                            name: None,
                            inner: TypeInner::Sampler { comparison: true },
                        },
                        span,
                    );
                    module.global_variables[gv_h].ty = new_ty;
                }
            }
            _ => {}
        }
    }

    // 2. Rewrite shadow depth comparisons to SampleLevel::Zero (textureSampleCompareLevel)
    //    and normalize GLSL barriers to WGSL workgroupBarrier().
    for (_, func) in module.functions.iter_mut() {
        normalize_shadow_samples(func)?;
        normalize_barriers_in_block(&mut func.body);
        normalize_switches_in_block(&mut func.body);
    }
    for ep in &mut module.entry_points {
        normalize_shadow_samples(&mut ep.function)?;
        normalize_barriers_in_block(&mut ep.function.body);
        normalize_switches_in_block(&mut ep.function.body);
    }

    // 3. Enforce @invariant @builtin(position) on vertex output when required by contract.
    if ep_spec.invariant_position {
        for ep in &mut module.entry_points {
            if ep.stage == naga::ShaderStage::Vertex
                && let Some(res) = &mut ep.function.result
            {
                if let Some(Binding::BuiltIn(BuiltIn::Position { invariant })) = &mut res.binding {
                    *invariant = true;
                } else {
                    let res_ty = res.ty;
                    if let TypeInner::Struct { members, span } = &module.types[res_ty].inner {
                        let mut new_members = members.clone();
                        let mut changed = false;
                        for m in &mut new_members {
                            if let Some(Binding::BuiltIn(BuiltIn::Position { invariant })) =
                                &mut m.binding
                                && !*invariant
                            {
                                *invariant = true;
                                changed = true;
                            }
                        }
                        if changed {
                            let ty_span = module.types.get_span(res_ty);
                            let name = module.types[res_ty].name.clone();
                            let new_ty = module.types.insert(
                                Type {
                                    name,
                                    inner: TypeInner::Struct {
                                        members: new_members,
                                        span: *span,
                                    },
                                },
                                ty_span,
                            );
                            res.ty = new_ty;
                            for (_, expr) in ep.function.expressions.iter_mut() {
                                if let Expression::Compose { ty, .. } = expr
                                    && *ty == res_ty
                                {
                                    *ty = new_ty;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Compact unused globals and dead helpers from this entry point before multi-entry link.
    naga::compact::compact(module, naga::compact::KeepUnused::No);
    Ok(())
}

/// Convert `Expression::ImageSample { depth_ref: Some(_), level: SampleLevel::Auto | Exact(0), .. }`
/// into `SampleLevel::Zero` so Naga writes WGSL `textureSampleCompareLevel`.
pub fn normalize_shadow_samples(func: &mut Function) -> Result<(), ShaderError> {
    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    for h in handles {
        let should_zero = matches!(
            &func.expressions[h],
            Expression::ImageSample {
                depth_ref: Some(_),
                level: SampleLevel::Auto | SampleLevel::Exact(_),
                ..
            }
        );
        if should_zero && let Expression::ImageSample { level, .. } = &mut func.expressions[h] {
            if let SampleLevel::Exact(lod) = *level {
                let lod = func.expressions[lod].clone();
                if !matches!(
                    lod,
                    Expression::Literal(naga::Literal::F32(0.0)) | Expression::ZeroValue(_)
                ) {
                    return Err(ShaderError::Validation(
                        "WGSL shadow comparisons require explicit LOD zero".into(),
                    ));
                }
            }
            if let Expression::ImageSample { level, .. } = &mut func.expressions[h] {
                *level = SampleLevel::Zero;
            }
        }
    }
    Ok(())
}

/// Link 1..N single-entry `naga::Module`s into one validated multi-entry WGSL [`CompiledShader`].
pub fn link_entry_modules(
    entries: Vec<(&EntryPointSpec, Module)>,
    contract: &ShaderContract,
) -> Result<CompiledShader, ShaderError> {
    link_entry_modules_with_source(entries, contract, None)
}

/// Link 1..N single-entry `naga::Module`s into one validated multi-entry WGSL [`CompiledShader`],
/// attaching `source_label` (file path or module name) to validation and WGSL writer diagnostics.
pub fn link_entry_modules_with_source(
    entries: Vec<(&EntryPointSpec, Module)>,
    contract: &ShaderContract,
    source_label: Option<&str>,
) -> Result<CompiledShader, ShaderError> {
    link_entry_modules_with_needs(entries, contract, source_label, ShaderFeatures::NONE)
        .map(|(compiled, _)| compiled)
}

/// [`link_entry_modules_with_source`], and those of `asked` that the WGSL cannot do without.
pub fn link_entry_modules_with_needs(
    entries: Vec<(&EntryPointSpec, Module)>,
    contract: &ShaderContract,
    source_label: Option<&str>,
    asked: ShaderFeatures,
) -> Result<(CompiledShader, ShaderFeatures), ShaderError> {
    let mut merged = Module::default();
    let mut binding_map: HashMap<(u32, u32), Handle<GlobalVariable>> =
        HashMap::with_capacity(contract.bindings.len().max(8));
    let mut workgroup_map: HashMap<(String, Handle<Type>), Handle<GlobalVariable>> =
        HashMap::with_capacity(8);

    let entry_names: Vec<&str> = entries.iter().map(|(e, _)| e.name.as_ref()).collect();
    let diag_ctx = || -> String {
        match source_label {
            Some(file) => format!(
                "contract `{}` ({file}, entries [{}])",
                contract.name,
                entry_names.join(", ")
            ),
            None => format!(
                "contract `{}` (entries [{}])",
                contract.name,
                entry_names.join(", ")
            ),
        }
    };

    for (ep_spec, ep_mod) in &entries {
        merge_module_declarations(
            &ep_spec.name,
            ep_mod,
            &mut merged,
            &mut binding_map,
            &mut workgroup_map,
        )?;
    }

    naga::compact::compact(&mut merged, naga::compact::KeepUnused::No);
    // What is left is called, and the front end closes even an empty body with a `return`.
    let mut functions = merged.functions.iter();
    if let Some((_, function)) = functions.find(|(_, function)| function.body.is_empty()) {
        return Err(ShaderError::IrLink(format!(
            "{}: function `{}` is called but has a prototype only",
            diag_ctx(),
            function.name.as_deref().unwrap_or("?")
        )));
    }

    let info = contract.features.check(
        || {
            let entries = entries_beyond(&merged, contract.features.capabilities());
            format!("entry point `{}`", entries.join("` and `"))
        },
        |capabilities| {
            validate(&merged, capabilities).map_err(|err| format!("{}: {err}", diag_ctx()))
        },
    )?;

    validate_contract_with_info(&merged, &info, contract)?;

    let wgsl =
        naga::back::wgsl::write_string(&merged, &info, naga::back::wgsl::WriterFlags::empty())
            .map_err(|err| ShaderError::WgslWrite(format!("{}: {err}", diag_ctx())))?;
    let needs = verify_written_wgsl_for(&merged, &wgsl, asked)?;
    let layouts = crate::reflect::reflect_module_blocks(&merged);

    let compiled = CompiledShader {
        contract: contract.clone(),
        wgsl: Cow::Owned(wgsl),
        included_files: Vec::new(),
        layouts,
    };
    Ok((compiled, needs))
}

/// The WGSL writer drops struct offsets and array strides, and can print
/// text its own parser rejects. Parse the text back and compare every bound buffer layout.
pub fn verify_written_wgsl(ir: &Module, wgsl: &str) -> Result<(), ShaderError> {
    verify_written_wgsl_for(ir, wgsl, ShaderFeatures::NONE).map(|_| ())
}

/// [`verify_written_wgsl`], and those of `asked` that the text cannot do without.
pub fn verify_written_wgsl_for(
    ir: &Module,
    wgsl: &str,
    asked: ShaderFeatures,
) -> Result<ShaderFeatures, ShaderError> {
    let text = naga::front::wgsl::parse_str(wgsl)
        .map_err(|err| ShaderError::Validation(err.emit_to_string(wgsl)))?;
    let needs = asked.used_by(&text, wgsl)?;
    // Several variables may share a binding, and the writer may rename them. It keeps their order.
    let bound = |module: &Module| -> Vec<_> {
        let globals = module.global_variables.iter();
        globals
            .filter_map(|(_, g)| Some((g.binding?, g.ty)))
            .collect()
    };
    let (declared, written) = (bound(ir), bound(&text));
    if !declared.iter().map(|g| g.0).eq(written.iter().map(|g| g.0)) {
        return Err(ShaderError::WgslWrite(
            "the written WGSL declares other bindings than the module".into(),
        ));
    }
    for ((slot, a), (_, b)) in declared.into_iter().zip(written) {
        if !same_layout(ir, a, &text, b) {
            return Err(ShaderError::ContractMismatch(format!(
                "@group({}) @binding({}): the GLSL block layout has no WGSL equivalent (std140 array stride or struct alignment)",
                slot.group, slot.binding
            )));
        }
    }
    Ok(needs)
}

pub fn same_layout(a: &Module, x: Handle<Type>, b: &Module, y: Handle<Type>) -> bool {
    match (&a.types[x].inner, &b.types[y].inner) {
        (
            TypeInner::Struct {
                members: m,
                span: s,
            },
            TypeInner::Struct {
                members: n,
                span: t,
            },
        ) => {
            s.next_multiple_of(16) == t.next_multiple_of(16)
                && m.len() == n.len()
                && m.iter()
                    .zip(n)
                    .all(|(p, q)| p.offset == q.offset && same_layout(a, p.ty, b, q.ty))
        }
        (
            TypeInner::Array {
                base: p, stride: s, ..
            },
            TypeInner::Array {
                base: q, stride: t, ..
            },
        ) => s == t && same_layout(a, *p, b, *q),
        _ => true,
    }
}

/// AUDIT fix sketch: the WGSL writer drops struct offsets and array strides, and can print
/// text its own parser rejects. Parse the text back and compare every bound buffer layout.
pub fn verify_written_wgsl(ir: &Module, wgsl: &str) -> Result<(), ShaderError> {
    let text = naga::front::wgsl::parse_str(wgsl)
        .map_err(|err| ShaderError::Validation(err.emit_to_string(wgsl)))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&text)
    .map_err(|err| ShaderError::Validation(err.emit_to_string(wgsl)))?;
    for (_, a) in ir.global_variables.iter() {
        let Some(slot) = a.binding else { continue };
        let Some((_, b)) = text
            .global_variables
            .iter()
            .find(|(_, g)| g.binding == Some(slot))
        else {
            continue;
        };
        if !same_layout(ir, a.ty, &text, b.ty) {
            return Err(ShaderError::ContractMismatch(format!(
                "@group({}) @binding({}): the GLSL block layout has no WGSL equivalent (std140 array stride or struct alignment)",
                slot.group, slot.binding
            )));
        }
    }
    Ok(())
}

pub fn same_layout(a: &Module, x: Handle<Type>, b: &Module, y: Handle<Type>) -> bool {
    match (&a.types[x].inner, &b.types[y].inner) {
        (
            TypeInner::Struct { members: m, span: s },
            TypeInner::Struct { members: n, span: t },
        ) => {
            s.next_multiple_of(16) == t.next_multiple_of(16)
                && m.len() == n.len()
                && m.iter()
                    .zip(n)
                    .all(|(p, q)| p.offset == q.offset && same_layout(a, p.ty, b, q.ty))
        }
        (
            TypeInner::Array { base: p, stride: s, .. },
            TypeInner::Array { base: q, stride: t, .. },
        ) => s == t && same_layout(a, *p, b, *q),
        _ => true,
    }
}

/// Verify that a validated `naga::Module` satisfies all entry-point and binding constraints in `contract`.
pub fn validate_module_contract(
    module: &Module,
    contract: &ShaderContract,
) -> Result<(), ShaderError> {
    let info = contract.features.check(
        || format!("contract `{}`", contract.name),
        |capabilities| validate(module, capabilities),
    )?;
    validate_contract_with_info(module, &info, contract)
}

/// Reuse validation's transitive global-use analysis, including helper calls.
pub fn validate_contract_with_info(
    module: &Module,
    info: &naga::valid::ModuleInfo,
    contract: &ShaderContract,
) -> Result<(), ShaderError> {
    use crate::contract::{ScalarKind, StageMask};
    for (i, b) in contract.bindings.iter().enumerate() {
        if contract.bindings[..i]
            .iter()
            .any(|p| p.group == b.group && p.binding == b.binding)
        {
            return Err(ShaderError::ContractMismatch(format!(
                "duplicate resource slot {}:{}",
                b.group, b.binding
            )));
        }
    }
    for spec in &contract.overrides {
        let scalar = match spec.ty {
            ScalarKind::Bool => Scalar::BOOL,
            ScalarKind::U32 => Scalar::U32,
            ScalarKind::F32 => Scalar::F32,
            ScalarKind::I32 => Scalar::I32,
        };
        if !module.overrides.iter().any(|(_, o)| {
            o.name.as_deref() == Some(spec.name.as_ref())
                && o.id == spec.id
                && module.types[o.ty].inner == TypeInner::Scalar(scalar)
        }) {
            return Err(ShaderError::ContractMismatch(format!(
                "missing or incompatible override `{}`",
                spec.name
            )));
        }
    }
    validate_vertex_streams(module, contract)?;
    // Verify every declared entry point exists with matching stage and workgroup size.
    for ep_spec in &contract.entry_points {
        let Some(ep) = module.entry_points.iter().find(|e| e.name == ep_spec.name) else {
            return Err(ShaderError::ContractMismatch(format!(
                "contract `{}` missing entry point `{}`",
                contract.name, ep_spec.name
            )));
        };
        let expected_stage = match ep_spec.stage {
            Stage::Vertex => naga::ShaderStage::Vertex,
            Stage::Fragment => naga::ShaderStage::Fragment,
            Stage::Compute(_) => naga::ShaderStage::Compute,
        };
        if ep.stage != expected_stage {
            return Err(ShaderError::ContractMismatch(format!(
                "contract `{}` entry `{}` stage mismatch: expected {:?}, got {:?}",
                contract.name, ep_spec.name, expected_stage, ep.stage
            )));
        }
        if let Stage::Compute(expected_wg) = ep_spec.stage
            && ep.workgroup_size != expected_wg
        {
            return Err(ShaderError::ContractMismatch(format!(
                "contract `{}` entry `{}` workgroup_size mismatch: expected {:?}, got {:?}",
                contract.name, ep_spec.name, expected_wg, ep.workgroup_size
            )));
        }
    }

    // 2. Verify every bound global variable in the module matches the contract slot.
    for (handle, gv) in module.global_variables.iter() {
        let Some(rb) = gv.binding else {
            continue;
        };
        let Some(spec) = contract.find_binding(rb.group, rb.binding) else {
            return Err(ShaderError::ContractMismatch(format!(
                "contract `{}` has undeclared @group({}) @binding({})",
                contract.name, rb.group, rb.binding
            )));
        };
        for (idx, ep) in module.entry_points.iter().enumerate() {
            let stage = match ep.stage {
                naga::ShaderStage::Vertex => StageMask::VERTEX,
                naga::ShaderStage::Fragment => StageMask::FRAGMENT,
                naga::ShaderStage::Compute => StageMask::COMPUTE,
                _ => continue,
            };
            if !spec.visibility.contains(stage) && !info.get_entry_point(idx)[handle].is_empty() {
                return Err(ShaderError::ContractMismatch(format!(
                    "{}:{} not visible to `{}`",
                    rb.group, rb.binding, ep.name
                )));
            }
        }
        validate_global_binding(module, gv, spec, &contract.name)?;
    }

    Ok(())
}

/// Validate stream footprints and shader inputs. Unused attributes are legal
/// when several entry points or passes share the same geometry layout.
pub fn validate_vertex_streams(
    module: &Module,
    contract: &ShaderContract,
) -> Result<(), ShaderError> {
    use crate::contract::AttrFormat::*;
    use naga::VectorSize::{Bi, Quad, Tri};
    let vector = |size, scalar| TypeInner::Vector { size, scalar };
    let mut attrs = HashMap::with_capacity(
        contract
            .vertex_buffers
            .iter()
            .map(|s| s.attributes.len())
            .sum(),
    );
    for (i, stream) in contract.vertex_buffers.iter().enumerate() {
        if !stream.stride.is_multiple_of(4)
            || contract.vertex_buffers[..i]
                .iter()
                .any(|s| s.slot == stream.slot)
        {
            return Err(ShaderError::ContractMismatch(format!(
                "invalid vertex stream {}",
                stream.slot
            )));
        }
        for a in &stream.attributes {
            let (size, ty) = match a.format {
                Float32 => (4, TypeInner::Scalar(Scalar::F32)),
                Uint32 => (4, TypeInner::Scalar(Scalar::U32)),
                Sint32 => (4, TypeInner::Scalar(Scalar::I32)),
                Float32x2 => (8, vector(Bi, Scalar::F32)),
                Float32x3 => (12, vector(Tri, Scalar::F32)),
                Float32x4 => (16, vector(Quad, Scalar::F32)),
                Unorm8x4 => (4, vector(Quad, Scalar::F32)),
                Uint32x2 => (8, vector(Bi, Scalar::U32)),
                Uint32x4 => (16, vector(Quad, Scalar::U32)),
                #[cfg(feature = "packed-vertices")]
                Snorm8x4 => (4, vector(Quad, Scalar::F32)),
                #[cfg(feature = "packed-vertices")]
                Uint16x4 => (8, vector(Quad, Scalar::U32)),
                #[cfg(feature = "packed-vertices")]
                Float16x2 => (4, vector(Bi, Scalar::F32)),
            };
            if !a.offset.is_multiple_of(4)
                || a.offset
                    .checked_add(size)
                    .is_none_or(|end| stream.stride != 0 && end > stream.stride)
                || attrs.insert(a.location, ty).is_some()
            {
                return Err(ShaderError::ContractMismatch(format!(
                    "invalid vertex attribute {} in stream {}",
                    a.location, stream.slot
                )));
            }
        }
    }
    let check = |binding: &Option<Binding>, ty: Handle<Type>| {
        if let Some(Binding::Location { location, .. }) = binding
            && attrs.get(location) != Some(&module.types[ty].inner)
        {
            return Err(ShaderError::ContractMismatch(format!(
                "{}: missing or incompatible vertex location {}",
                contract.name, location
            )));
        }
        Ok(())
    };
    for ep in module
        .entry_points
        .iter()
        .filter(|ep| ep.stage == naga::ShaderStage::Vertex)
    {
        for arg in &ep.function.arguments {
            if let TypeInner::Struct { members, .. } = &module.types[arg.ty].inner {
                for m in members {
                    check(&m.binding, m.ty)?;
                }
            } else {
                check(&arg.binding, arg.ty)?;
            }
        }
    }
    Ok(())
}

pub fn validate_global_binding(
    module: &Module,
    gv: &GlobalVariable,
    spec: &crate::contract::BindingSpec,
    contract_name: &str,
) -> Result<(), ShaderError> {
    let ty = &module.types[gv.ty];
    match (&spec.kind, gv.space, &ty.inner) {
        (BindingKind::Uniform { size_bytes, .. }, AddressSpace::Uniform, _) => {
            if let Some(expected_bytes) = size_bytes {
                let size =
                    |g: &GlobalVariable| u64::from(module.types[g.ty].inner.size(module.to_ctx()));
                let actual = size(gv);
                // An entry may declare the start of a block that another one declares in full.
                let start_of_whole = actual < *expected_bytes
                    && module.global_variables.iter().any(|(_, g)| {
                        g.binding == gv.binding && g.space == gv.space && size(g) == *expected_bytes
                    });
                if actual != *expected_bytes && !start_of_whole {
                    return Err(ShaderError::ContractMismatch(format!(
                        "contract `{contract_name}` uniform @group({}) @binding({}) `{}` size mismatch: expected {expected_bytes} B, got {actual} B",
                        spec.group, spec.binding, spec.name
                    )));
                }
            }
            Ok(())
        }
        (
            BindingKind::Storage {
                read_only,
                stride_bytes,
                ..
            },
            AddressSpace::Storage { access },
            _,
        ) => {
            let is_ro = !access.contains(StorageAccess::STORE);
            if *read_only && !is_ro {
                return Err(ShaderError::ContractMismatch(format!(
                    "contract `{contract_name}` storage @group({}) @binding({}) `{}` expected read-only, got read_write",
                    spec.group, spec.binding, spec.name
                )));
            }
            if let Some(expected_stride) = stride_bytes
                && let Some(actual_stride) = storage_element_stride(module, gv.ty)
                && actual_stride != *expected_stride
            {
                return Err(ShaderError::ContractMismatch(format!(
                    "contract `{contract_name}` storage @group({}) @binding({}) `{}` element stride mismatch: expected {expected_stride} B, got {actual_stride} B",
                    spec.group, spec.binding, spec.name
                )));
            }
            Ok(())
        }
        (
            BindingKind::Texture {
                dim,
                sample,
                multisampled,
            },
            AddressSpace::Handle,
            TypeInner::Image {
                dim: actual_dim,
                arrayed,
                class,
            },
        ) => {
            let (exp_dim, exp_arr) = naga_dim(*dim);
            if *actual_dim != exp_dim || *arrayed != exp_arr {
                return Err(ShaderError::ContractMismatch(format!(
                    "contract `{contract_name}` texture @group({}) @binding({}) `{}` dimension mismatch",
                    spec.group, spec.binding, spec.name
                )));
            }
            let class_ok = match (sample, class) {
                (SampleKind::Float { .. }, ImageClass::Sampled { kind, multi }) => {
                    *kind == naga::ScalarKind::Float && *multi == *multisampled
                }
                (SampleKind::Uint, ImageClass::Sampled { kind, multi }) => {
                    *kind == naga::ScalarKind::Uint && *multi == *multisampled
                }
                (SampleKind::Sint, ImageClass::Sampled { kind, multi }) => {
                    *kind == naga::ScalarKind::Sint && *multi == *multisampled
                }
                (SampleKind::Depth, ImageClass::Depth { multi }) => *multi == *multisampled,
                _ => false,
            };
            if !class_ok {
                return Err(ShaderError::ContractMismatch(format!(
                    "contract `{contract_name}` texture @group({}) @binding({}) `{}` sample class mismatch: expected {:?}, got {:?}",
                    spec.group, spec.binding, spec.name, sample, class
                )));
            }
            Ok(())
        }
        (
            BindingKind::StorageTexture {
                dim,
                format,
                access,
            },
            AddressSpace::Handle,
            TypeInner::Image {
                dim: actual_dim,
                arrayed,
                class:
                    ImageClass::Storage {
                        format: actual_fmt,
                        access: actual_access,
                    },
            },
        ) => {
            let (exp_dim, exp_arr) = naga_dim(*dim);
            use crate::contract::StorageTextureAccess;
            let expected = match access {
                StorageTextureAccess::ReadOnly => StorageAccess::LOAD,
                StorageTextureAccess::WriteOnly => StorageAccess::STORE,
                StorageTextureAccess::ReadWrite => StorageAccess::LOAD | StorageAccess::STORE,
            };
            if *actual_access != expected
                || *actual_dim != exp_dim
                || *arrayed != exp_arr
                || *actual_fmt != naga_format(*format)
            {
                return Err(ShaderError::ContractMismatch(format!(
                    "contract `{contract_name}` storage texture @group({}) @binding({}) `{}` format/dim/access mismatch",
                    spec.group, spec.binding, spec.name
                )));
            }
            Ok(())
        }
        (BindingKind::Sampler(kind), AddressSpace::Handle, TypeInner::Sampler { comparison }) => {
            let exp_cmp = matches!(kind, SamplerKind::Comparison);
            if *comparison != exp_cmp {
                return Err(ShaderError::ContractMismatch(format!(
                    "contract `{contract_name}` sampler @group({}) @binding({}) `{}` comparison mismatch",
                    spec.group, spec.binding, spec.name
                )));
            }
            Ok(())
        }
        _ => Err(ShaderError::ContractMismatch(format!(
            "contract `{contract_name}` @group({}) @binding({}) `{}` kind mismatch: expected {:?}, got space={:?} ty={:?}",
            spec.group, spec.binding, spec.name, spec.kind, gv.space, ty.inner
        ))),
    }
}

pub fn storage_element_stride(module: &Module, ty: Handle<Type>) -> Option<u64> {
    match &module.types[ty].inner {
        TypeInner::Array { stride, .. } => Some(u64::from(*stride)),
        TypeInner::Struct { members, .. } => {
            let tail = members.last()?;
            match module.types[tail.ty].inner {
                TypeInner::Array { stride, size, .. }
                    if members.len() == 1 || size == naga::ArraySize::Dynamic =>
                {
                    Some(u64::from(stride))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

pub const fn naga_dim(dim: TextureDim) -> (ImageDimension, bool) {
    match dim {
        TextureDim::D1 => (ImageDimension::D1, false),
        TextureDim::D2 => (ImageDimension::D2, false),
        TextureDim::D2Array => (ImageDimension::D2, true),
        TextureDim::Cube => (ImageDimension::Cube, false),
        TextureDim::CubeArray => (ImageDimension::Cube, true),
        TextureDim::D3 => (ImageDimension::D3, false),
    }
}

pub const fn naga_format(fmt: StorageFormat) -> NagaStorageFormat {
    match fmt {
        StorageFormat::R32Float => NagaStorageFormat::R32Float,
        StorageFormat::R32Uint => NagaStorageFormat::R32Uint,
        StorageFormat::Rg32Uint => NagaStorageFormat::Rg32Uint,
        StorageFormat::Rgba8Unorm => NagaStorageFormat::Rgba8Unorm,
        StorageFormat::Rgba16Float => NagaStorageFormat::Rgba16Float,
        StorageFormat::Rgba32Float => NagaStorageFormat::Rgba32Float,
    }
}

/// Silence unused import lint on `Scalar` while keeping public signature helpers cleanly typed.
#[inline]
pub const fn is_atomic_scalar(s: Scalar) -> bool {
    matches!(s.kind, naga::ScalarKind::Sint | naga::ScalarKind::Uint) && s.width == 4
}
