//! GLSL (`#version 450`) preprocessor (`#include` with cycle detection and
//! `rerun-if-changed` tracking) and multi-entry-point compiler backed by `naga::front::glsl`.

use crate::{
    contract::{CompiledShader, ShaderContract, Stage},
    error::ShaderError,
    features::ShaderFeatures,
    glsl_arrays::rewrite_arrays,
    glsl_effects::{Forms, rewrite_effects},
    ir_atomic::{lower_glsl_atomic_stubs, upgrade_glsl_atomics},
    ir_atomic_parts::split_atomic_accesses,
    ir_calls::lower_partial_pointer_arguments,
    ir_link::{link_entry_modules_with_needs, normalize_glsl_ir},
    ir_shadow::reject_shadow_levels,
    ir_std140::reject_misplaced_std140,
};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fmt::Write as _,
    path::{Path, PathBuf},
};

/// GLSL `#version 450` atomic builtin declarations injected before `naga::front::glsl` parsing.
///
/// `naga 30.0.2`'s GLSL frontend does not natively parse GLSL atomic builtins (`atomicAdd`,
/// `atomicMin`, `atomicMax`, `atomicAnd`, `atomicOr`, `atomicXor`, `atomicExchange`).
/// Declaring them with `out` first parameters lets `naga::front::glsl` parse standard GLSL 450
/// atomic calls without emitting pre-call loads, and [`lower_glsl_atomic_stubs`] immediately
/// replaces every stub call + copy-out store with a direct `naga::Statement::Atomic`.
pub const GLSL_ATOMIC_STUBS: &str = "\
uint atomicAdd(out uint _vela_mem, uint _vela_val) { _vela_mem = _vela_val; return _vela_val; }
int atomicAdd(out int _vela_mem, int _vela_val) { _vela_mem = _vela_val; return _vela_val; }
uint atomicMin(out uint _vela_mem, uint _vela_val) { _vela_mem = _vela_val; return _vela_val; }
int atomicMin(out int _vela_mem, int _vela_val) { _vela_mem = _vela_val; return _vela_val; }
uint atomicMax(out uint _vela_mem, uint _vela_val) { _vela_mem = _vela_val; return _vela_val; }
int atomicMax(out int _vela_mem, int _vela_val) { _vela_mem = _vela_val; return _vela_val; }
uint atomicAnd(out uint _vela_mem, uint _vela_val) { _vela_mem = _vela_val; return _vela_val; }
int atomicAnd(out int _vela_mem, int _vela_val) { _vela_mem = _vela_val; return _vela_val; }
uint atomicOr(out uint _vela_mem, uint _vela_val) { _vela_mem = _vela_val; return _vela_val; }
int atomicOr(out int _vela_mem, int _vela_val) { _vela_mem = _vela_val; return _vela_val; }
uint atomicXor(out uint _vela_mem, uint _vela_val) { _vela_mem = _vela_val; return _vela_val; }
int atomicXor(out int _vela_mem, int _vela_val) { _vela_mem = _vela_val; return _vela_val; }
uint atomicExchange(out uint _vela_mem, uint _vela_val) { _vela_mem = _vela_val; return _vela_val; }
int atomicExchange(out int _vela_mem, int _vela_val) { _vela_mem = _vela_val; return _vela_val; }
";

/// Inject [`GLSL_ATOMIC_STUBS`] right after leading `#version` / `#extension` directives when
/// `source` mentions any `atomic` identifier. Non-atomic shaders borrow `source` with zero copy.
pub fn inject_glsl_atomic_stubs(source: &str) -> Cow<'_, str> {
    if !source.contains("atomic") {
        return Cow::Borrowed(source);
    }
    let mut insert_at = 0usize;
    let mut offset = 0usize;
    for line in source.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with("#version ")
            || trimmed.starts_with("#extension ")
        {
            offset += line.len();
            insert_at = offset;
        } else {
            break;
        }
    }
    let mut out = String::with_capacity(source.len() + GLSL_ATOMIC_STUBS.len() + 2);
    out.push_str(&source[..insert_at]);
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(GLSL_ATOMIC_STUBS);
    // The lines below keep the numbers that they have in their file.
    let next = source[..insert_at].matches('\n').count() + 1;
    if let Some((name, line)) = source_line(source, next) {
        push_line_mark(&mut out, name, line);
    }
    out.push_str(&source[insert_at..]);
    Cow::Owned(out)
}

/// Result of preprocessing a GLSL source with `#include "..."` expansion.
#[derive(Clone, Debug)]
pub struct PreprocessedGlsl {
    pub source: String,
    pub included_files: Vec<PathBuf>,
}

impl PreprocessedGlsl {
    /// Insert `#define <symbol> 1` immediately after the `#version` directive.
    pub fn define(&mut self, symbol: &str) {
        let pos = self
            .source
            .find("#version")
            .and_then(|start| self.source[start..].find('\n').map(|n| start + n))
            .unwrap_or(0);
        self.source
            .insert_str(pos, &format!("\n#define {symbol} 1"));
    }

    /// Insert `#define <symbol> 1` for every enabled flag in `defines`.
    pub fn define_enabled(&mut self, defines: &[(bool, &str)]) {
        for &(enabled, symbol) in defines {
            if enabled {
                self.define(symbol);
            }
        }
    }
}

/// Source provider for `#include "..."` directives.
pub enum IncludeSource<'a> {
    /// Resolve `#include` paths relative to the including file on disk.
    FileSystem(&'a [&'a Path]),
    /// Resolve `#include` names from an in-memory slice of `(name, source)` pairs.
    Memory(&'a [(&'a str, &'a str)]),
}

/// Stateful `#include` expander avoiding reallocations and duplicate `#pragma once` headers.
pub struct Preprocessor<'a> {
    pub source: IncludeSource<'a>,
    /// Headers with `#pragma once` that every entry point has already.
    pub once_guards: HashSet<String>,
    /// Headers with `#pragma once` first included under a condition, with the number of their guard.
    pub conditional_guards: HashMap<String, usize>,
    /// Open `#if` blocks around the current line, those of the including files too.
    pub conditions: usize,
    pub active_stack: Vec<String>,
    pub included_files: Vec<PathBuf>,
    pub output: String,
    pub version_emitted: bool,
}

impl<'a> Preprocessor<'a> {
    pub fn new(source: IncludeSource<'a>, initial_cap: usize) -> Self {
        Self {
            source,
            once_guards: HashSet::with_capacity(8),
            conditional_guards: HashMap::new(),
            conditions: 0,
            active_stack: Vec::with_capacity(8),
            included_files: Vec::with_capacity(8),
            output: String::with_capacity(initial_cap),
            version_emitted: false,
        }
    }

    pub fn process_str(
        &mut self,
        key: &str,
        base_dir: Option<&Path>,
        src: &str,
    ) -> Result<(), ShaderError> {
        if self.once_guards.contains(key) {
            return Ok(());
        }
        if self.active_stack.iter().any(|k| k == key) {
            // The guard of a header that includes itself has its macro by now.
            return if self.conditional_guards.contains_key(key) {
                Ok(())
            } else {
                Err(ShaderError::IncludeCycle(key.to_string()))
            };
        }
        self.active_stack.push(key.to_string());
        let name = Path::new(key)
            .file_name()
            .map_or(Cow::Borrowed(key), |name| name.to_string_lossy());
        let outside = self.conditions;
        let mut guarded = false;
        self.mark_line(&name, 1);

        // Naga evaluates macro conditions per entry. Only fold literal false
        // branches here, so disabled includes never touch the filesystem.
        let mut disabled = 0usize;
        let mut block_comment = false;
        let mut code = String::with_capacity(128);
        for (index, line) in src.lines().enumerate() {
            code.clear();
            let mut tail = line;
            while !tail.is_empty() {
                if block_comment {
                    let Some((_, rest)) = tail.split_once("*/") else {
                        break;
                    };
                    block_comment = false;
                    tail = rest;
                } else if let Some(i) = tail.find(['/', '"']) {
                    code.push_str(&tail[..i]);
                    tail = &tail[i..];
                    if tail.starts_with("//") {
                        break;
                    }
                    if let Some(rest) = tail.strip_prefix("/*") {
                        block_comment = true;
                        code.push(' ');
                        tail = rest;
                    } else {
                        let end = if let Some(quoted) = tail.strip_prefix('"') {
                            quoted.find('"').map_or(tail.len(), |n| n + 2)
                        } else {
                            1
                        };
                        code.push_str(&tail[..end]);
                        tail = &tail[end..];
                    }
                } else {
                    code.push_str(tail);
                    break;
                }
            }
            let trimmed = code.trim();
            let directive = trimmed.strip_prefix('#').map_or("", str::trim_start);
            if disabled != 0 {
                if directive.starts_with("if") {
                    disabled += 1;
                } else if directive.starts_with("endif") {
                    disabled -= 1;
                } else if disabled == 1 && (directive == "else" || directive.starts_with("elif")) {
                    disabled = usize::from(
                        directive
                            .strip_prefix("elif")
                            .is_some_and(|e| e.trim() == "0"),
                    );
                }
                if disabled != 0
                    && (directive.starts_with("include") || directive.starts_with("pragma"))
                {
                    self.output.push('\n');
                    continue;
                }
            } else if directive
                .strip_prefix("if")
                .is_some_and(|e| e.trim() == "0")
            {
                disabled = 1;
            }
            if directive.starts_with("if") {
                self.conditions += 1;
            } else if directive.starts_with("endif") {
                self.conditions = self.conditions.saturating_sub(1);
            }
            if directive
                .strip_prefix("pragma")
                .is_some_and(|pragma| pragma.trim() == "once")
            {
                // An entry point that skips the block of this `#include` still needs the next one.
                let next = self.conditional_guards.len();
                let guard = match self.conditional_guards.get(key) {
                    Some(&guard) => Some(guard),
                    None => (outside != 0).then_some(next),
                };
                if outside == 0 {
                    self.once_guards.insert(key.to_string());
                }
                if let Some(guard) = guard.filter(|_| !guarded) {
                    guarded = true;
                    self.conditional_guards.insert(key.to_string(), guard);
                    let _ = writeln!(
                        self.output,
                        "#ifndef VELA_ONCE_{guard}\n#define VELA_ONCE_{guard}"
                    );
                }
                self.mark_line(&name, index + 2);
                continue;
            }
            if directive.starts_with("version ") {
                if !self.version_emitted {
                    // It stays the first line, so that text can be put right after it.
                    let mut before = self.output.lines();
                    if before.all(|l| l.trim().is_empty() || l.starts_with(LINE_MARK)) {
                        self.output.clear();
                    }
                    self.output.push_str(trimmed);
                    self.output.push('\n');
                    self.version_emitted = true;
                }
                self.mark_line(&name, index + 2);
                continue;
            }
            if let Some(inc) = parse_include_directive(trimmed) {
                self.expand_include(inc, base_dir)
                    .map_err(|error| included_at(error, &name, index + 1))?;
                self.mark_line(&name, index + 2);
                continue;
            }
            self.output.push_str(&code);
            self.output.push('\n');
        }

        if guarded {
            self.output.push_str("#endif\n");
        }
        self.conditions = outside;
        self.active_stack.pop();
        Ok(())
    }

    /// Note that the next line of the output is `line` of the file `name`, for [`source_line`].
    pub fn mark_line(&mut self, name: &str, line: usize) {
        push_line_mark(&mut self.output, name, line);
    }

    pub fn expand_include(
        &mut self,
        target: &str,
        base_dir: Option<&Path>,
    ) -> Result<(), ShaderError> {
        match self.source {
            IncludeSource::FileSystem(extra_dirs) => {
                let dir = base_dir.unwrap_or_else(|| Path::new("."));
                let requested = dir.join(target);
                let path = match requested.canonicalize() {
                    Ok(path) => path,
                    Err(err) => {
                        let extra = extra_dirs
                            .iter()
                            .find_map(|d| d.join(target).canonicalize().ok());
                        if let Some(found) = extra {
                            found
                        } else {
                            // A missing bare name falls back to the shared headers shipped inside
                            // this crate, so engine crates resolve `lighting.glsl` and friends from
                            // one packaged copy on crates.io.
                            let mut components = Path::new(target).components();
                            let bare_name = matches!(
                                (components.next(), components.next()),
                                (Some(std::path::Component::Normal(_)), None)
                            );
                            let bundled = bare_name
                                .then(|| shared_include_dir().join(target).canonicalize().ok())
                                .flatten();
                            bundled.ok_or(ShaderError::Io {
                                path: requested.display().to_string(),
                                message: err.to_string(),
                            })?
                        }
                    }
                };
                let canonical_key = path.to_string_lossy().into_owned();
                if self.once_guards.contains(&canonical_key) {
                    return Ok(());
                }
                let text = std::fs::read_to_string(&path).map_err(|err| ShaderError::Io {
                    path: canonical_key.clone(),
                    message: err.to_string(),
                })?;
                if !self.included_files.iter().any(|p| p == &path) {
                    self.included_files.push(path.clone());
                }
                self.process_str(&canonical_key, path.parent(), &text)
            }
            IncludeSource::Memory(table) => {
                let Some((_, content)) = table.iter().find(|(name, _)| *name == target) else {
                    return Err(ShaderError::MissingInclude(target.to_string()));
                };
                self.process_str(target, None, content)
            }
        }
    }
}

/// Comment in an expanded source that names the file and the number of the next line.
pub const LINE_MARK: &str = "//@line ";

pub fn push_line_mark(source: &mut String, name: &str, line: usize) {
    let _ = writeln!(source, "{LINE_MARK}{line} {name}");
}

/// For each line of an expanded `source`, the file and the line in it that it comes from.
pub fn source_places(source: &str) -> impl Iterator<Item = Option<(&str, usize)>> {
    let mut next: Option<(&str, usize)> = None;
    // An error at the end of the source is on the line after the last one.
    source.lines().chain([""]).map(move |text| {
        let place = next;
        let mark = text
            .strip_prefix(LINE_MARK)
            .and_then(|mark| mark.split_once(' '));
        next = match mark {
            Some((number, name)) => number.parse().ok().map(|number| (name, number)),
            None => place.map(|(name, number)| (name, number + 1)),
        };
        place
    })
}

/// The file and the line that `line` (from 1) of an expanded `source` comes from.
pub fn source_line(source: &str, line: usize) -> Option<(&str, usize)> {
    source_places(source).nth(line.checked_sub(1)?)?
}

/// `file:line: ` of the byte `at` of an expanded `source`, or nothing when it has no files.
pub fn place_in(source: &str, at: usize) -> String {
    let line = source
        .get(..at)
        .map_or(0, |above| above.matches('\n').count() + 1);
    source_line(source, line).map_or_else(String::new, |(file, line)| format!("{file}:{line}: "))
}

/// The errors of the front end, each with its file and line, then with the text around it.
pub fn emit_glsl_errors(errors: &naga::front::glsl::ParseErrors, source: &str) -> String {
    let mut out = String::with_capacity(256);
    for error in &errors.errors {
        if let Some(at) = error.location(source)
            && let Some((name, line)) = source_line(source, at.line_number as usize)
        {
            let _ = writeln!(out, "{name}:{line}: {}", error.kind);
        }
    }
    out.push_str(&errors.emit_to_string(source));
    out
}

/// Add the line of the `#include` to the error of a header that is not there.
pub fn included_at(error: ShaderError, name: &str, line: usize) -> ShaderError {
    let from = |text: String| format!("{text}, included from {name}:{line}");
    match error {
        ShaderError::Io { path, message } => ShaderError::Io {
            path,
            message: from(message),
        },
        ShaderError::MissingInclude(path) => ShaderError::MissingInclude(from(path)),
        ShaderError::IncludeCycle(path) => ShaderError::IncludeCycle(from(path)),
        error => error,
    }
}

/// Extract `file.glsl` from `#include "file.glsl"`.
pub fn parse_include_directive(trimmed: &str) -> Option<&str> {
    let directive = trimmed.strip_prefix('#')?.trim_start();
    let rest = directive.strip_prefix("include")?.trim();
    let inner = rest.strip_prefix('"')?.strip_suffix('"')?;
    (!inner.is_empty()).then_some(inner)
}

/// Directory of the shared GLSL headers bundled with `vela-shader` (`lighting.glsl`,
/// `lod.glsl`, `material_maps.glsl`).
///
/// [`preprocess_file`] falls back to this directory for a bare `#include "name.glsl"` that is
/// not found next to the including file.
pub fn shared_include_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders")
}

/// Preprocess a GLSL file on disk, expanding `#include "..."` directives recursively.
pub fn preprocess_file(path: impl AsRef<Path>) -> Result<PreprocessedGlsl, ShaderError> {
    preprocess_file_with_includes(path, &[])
}

/// Preprocess a GLSL file on disk, searching `extra_dirs` (e.g. `vela_lighting::shader_include_dir()`)
/// for `#include "..."` directives not found adjacent to the including file.
pub fn preprocess_file_with_includes(
    path: impl AsRef<Path>,
    extra_dirs: &[&Path],
) -> Result<PreprocessedGlsl, ShaderError> {
    let path = path.as_ref();
    let path = path.canonicalize().map_err(|err| ShaderError::Io {
        path: path.display().to_string(),
        message: err.to_string(),
    })?;
    let key = path.to_string_lossy().into_owned();
    let raw = std::fs::read_to_string(&path).map_err(|err| ShaderError::Io {
        path: key.clone(),
        message: err.to_string(),
    })?;
    let mut pp = Preprocessor::new(IncludeSource::FileSystem(extra_dirs), raw.len() + 2048);
    pp.included_files.push(path.clone());
    pp.process_str(&key, path.parent(), &raw)?;
    if !pp.version_emitted {
        let mut with_ver = String::with_capacity(pp.output.len() + 16);
        with_ver.push_str("#version 450\n");
        with_ver.push_str(&pp.output);
        pp.output = with_ver;
    }
    Ok(PreprocessedGlsl {
        source: pp.output,
        included_files: pp.included_files,
    })
}

/// Preprocess an in-memory GLSL string resolving `#include "..."` from `extra_dirs` on disk
/// (plus `shared_include_dir()`).
pub fn preprocess_str_with_includes(
    source: &str,
    extra_dirs: &[&Path],
) -> Result<PreprocessedGlsl, ShaderError> {
    let mut pp = Preprocessor::new(IncludeSource::FileSystem(extra_dirs), source.len() + 2048);
    pp.process_str("<memory>", None, source)?;
    if !pp.version_emitted {
        let mut with_ver = String::with_capacity(pp.output.len() + 16);
        with_ver.push_str("#version 450\n");
        with_ver.push_str(&pp.output);
        pp.output = with_ver;
    }
    Ok(PreprocessedGlsl {
        source: pp.output,
        included_files: pp.included_files,
    })
}

/// Preprocess an in-memory GLSL source string against an optional slice of `(name, source)` headers.
pub fn preprocess_str(
    source: &str,
    includes: &[(&str, &str)],
) -> Result<PreprocessedGlsl, ShaderError> {
    let mut pp = Preprocessor::new(IncludeSource::Memory(includes), source.len() + 1024);
    pp.process_str("<memory>", None, source)?;
    if !pp.version_emitted {
        let mut with_ver = String::with_capacity(pp.output.len() + 16);
        with_ver.push_str("#version 450\n");
        with_ver.push_str(&pp.output);
        pp.output = with_ver;
    }
    Ok(PreprocessedGlsl {
        source: pp.output,
        included_files: Vec::new(),
    })
}

/// Convert [`Stage`] into `naga::ShaderStage`.
#[inline]
pub const fn naga_stage(stage: Stage) -> naga::ShaderStage {
    match stage {
        Stage::Vertex => naga::ShaderStage::Vertex,
        Stage::Fragment => naga::ShaderStage::Fragment,
        Stage::Compute(_) => naga::ShaderStage::Compute,
    }
}

/// Compile a GLSL `#version 450` file against `contract` into a validated, compacted WGSL [`CompiledShader`].
pub fn compile_glsl_file(
    path: impl AsRef<Path>,
    contract: ShaderContract,
) -> Result<CompiledShader, ShaderError> {
    let pp = preprocess_file(path)?;
    compile_preprocessed(pp, contract)
}

/// Compile an in-memory GLSL `#version 450` string against `contract` into a validated WGSL [`CompiledShader`].
pub fn compile_glsl_str(
    source: &str,
    includes: &[(&str, &str)],
    contract: ShaderContract,
) -> Result<CompiledShader, ShaderError> {
    let pp = preprocess_str(source, includes)?;
    compile_preprocessed(pp, contract)
}

/// Tokens of a source that the front end has accepted, after macros and `#if`.
pub fn glsl_tokens<'a>(
    source: &'a str,
    defines: &naga::FastHashMap<String, String>,
) -> impl Iterator<Item = pp_rs::token::Token> + 'a {
    glsl_token_results(source, defines).map_while(Result::ok)
}

/// Tokens of any source, after macros and `#if`.
pub fn glsl_token_results<'a>(
    source: &'a str,
    defines: &naga::FastHashMap<String, String>,
) -> pp_rs::pp::Preprocessor<'a> {
    let mut tokens = pp_rs::pp::Preprocessor::new(source);
    for (name, value) in defines {
        // A definition with an error has already failed in the front end.
        if tokens.add_define(name, value).is_err() {
            break;
        }
    }
    tokens
}

/// GLSL that the front end (`naga` 30) takes and that does not reach the WGSL, with a way around:
/// a declared `gl_ClipDistance` became a plain output at location 0, `early_fragment_tests` was gone.
pub const LOST_GLSL: [(&str, &str); 3] = [
    (
        "gl_ClipDistance",
        "pass the distance to the fragment shader and `discard` by it, or write WGSL with `@builtin(clip_distances)`",
    ),
    (
        "gl_CullDistance",
        "move the vertices of the primitive out of view; WGSL has nothing like it",
    ),
    (
        "early_fragment_tests",
        "leave it out if the shader has no side effects, or write WGSL with `@early_depth_test(force)`",
    ),
];

/// Refuse [`LOST_GLSL`] in an entry point of a source that the front end has accepted.
pub fn reject_lost_glsl(
    source: &str,
    defines: &naga::FastHashMap<String, String>,
    contract: &str,
    entry: &str,
) -> Result<(), ShaderError> {
    if !LOST_GLSL.iter().any(|(name, _)| source.contains(name)) {
        return Ok(());
    }
    let lost = glsl_tokens(source, defines).find_map(|token| match token.value {
        pp_rs::token::TokenValue::Ident(word) => LOST_GLSL
            .iter()
            .find(|(name, _)| *name == word)
            .map(|found| (found, token.location.start as usize)),
        _ => None,
    });
    lost.map_or(Ok(()), |((name, instead), at)| {
        let line = source.get(..at).map_or(0, |above| above.matches('\n').count() + 1);
        let place = source_line(source, line)
            .map_or_else(String::new, |(file, line)| format!("{file}:{line}: "));
        Err(ShaderError::Validation(format!(
            "{place}contract `{contract}`, entry point `{entry}`: `{name}` cannot be translated to WGSL; {instead}"
        )))
    })
}

/// Compile an already-preprocessed GLSL source for every entry point declared in `contract`,
/// upgrade GLSL atomics, copy partial `inout` arguments through temporaries, normalize depth
/// comparison & invariant position, link into one
/// unified Naga IR module, validate against `contract`, and emit WGSL.
pub fn compile_preprocessed(
    pp: PreprocessedGlsl,
    contract: ShaderContract,
) -> Result<CompiledShader, ShaderError> {
    compile_with_needs(pp, contract, ShaderFeatures::NONE).map(|(compiled, _)| compiled)
}

/// [`compile_preprocessed`], and those of `asked` that the shader cannot do without. The check
/// of the written WGSL tells, so to ask costs nothing for a shader that needs none of them.
pub fn compile_with_needs(
    pp: PreprocessedGlsl,
    contract: ShaderContract,
    asked: ShaderFeatures,
) -> Result<(CompiledShader, ShaderFeatures), ShaderError> {
    if contract.entry_points.is_empty() {
        return Err(ShaderError::ContractMismatch(format!(
            "contract `{}` declares zero entry points",
            contract.name
        )));
    }

    let source = inject_glsl_atomic_stubs(&pp.source);
    let forms = Forms::new(&source);
    let mut frontend = naga::front::glsl::Frontend::default();
    let mut parsed = Vec::with_capacity(contract.entry_points.len());

    for ep_spec in &contract.entry_points {
        let mut defines: HashMap<String, String> = HashMap::with_capacity(4);
        defines.insert(format!("ENTRY_{}", ep_spec.name), "1".to_string());
        defines.insert(ep_spec.stage.macro_name().to_string(), "1".to_string());

        let mut opts = naga::front::glsl::Options::from(naga_stage(ep_spec.stage));
        for (k, v) in defines {
            opts.defines.insert(k, v);
        }

        let mut parse = |source: &str| {
            frontend
                .parse(&opts, source)
                .map_err(|errors| ShaderError::GlslParse {
                    entry: ep_spec.name.to_string(),
                    errors: if pp.included_files.is_empty() {
                        emit_glsl_errors(&errors, source)
                    } else {
                        format!(
                            "expanded from {:?}:\n{}",
                            pp.included_files,
                            emit_glsl_errors(&errors, source)
                        )
                    },
                })
        };
        let arranged = if forms.arrays {
            rewrite_arrays(&source, &opts.defines)?
        } else {
            None
        };
        let mut module = match &arranged {
            None => parse(&source)?,
            Some(arranged) => match parse(arranged) {
                Ok(module) => module,
                // An error in the source as written has places that its author knows.
                Err(error) => return Err(parse(&source).err().unwrap_or(error)),
            },
        };
        let source = arranged.as_deref().unwrap_or(&source);
        let rewritten = rewrite_effects(&module, source, &opts.defines, &forms)?;
        if let Some(rewritten) = &rewritten {
            module = parse(rewritten)?;
        }
        let source = rewritten.as_deref().unwrap_or(source);

        reject_lost_glsl(source, &opts.defines, &contract.name, &ep_spec.name)?;
        if module.entry_points.is_empty() {
            return Err(ShaderError::ContractMismatch(format!(
                "GLSL source for contract `{}` produced no entry point for `{}`",
                contract.name, ep_spec.name
            )));
        }

        module.entry_points[0].name = ep_spec.name.to_string();
        if let Stage::Compute(wg) = ep_spec.stage {
            let parsed_wg = module.entry_points[0].workgroup_size;
            if parsed_wg != wg {
                return Err(ShaderError::ContractMismatch(format!(
                    "contract `{}` entry `{}` expects workgroup_size {:?}, GLSL declared {:?}",
                    contract.name, ep_spec.name, wg, parsed_wg
                )));
            }
        }

        reject_shadow_levels(&module, source, &opts.defines)?;
        lower_glsl_atomic_stubs(&mut module)?;
        upgrade_glsl_atomics(&mut module, &contract)?;
        split_atomic_accesses(&mut module)?;
        lower_partial_pointer_arguments(&mut module);
        normalize_glsl_ir(&mut module, ep_spec, &contract)?;
        reject_misplaced_std140(&module, source, &opts.defines)?;
        parsed.push((ep_spec, module));
    }

    let primary = pp.included_files.first().map(|p| p.display().to_string());
    let (mut compiled, needs) =
        link_entry_modules_with_needs(parsed, &contract, primary.as_deref(), asked)?;
    compiled.included_files = pp.included_files;
    Ok((compiled, needs))
}
