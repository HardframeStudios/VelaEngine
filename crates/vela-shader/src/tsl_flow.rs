//! Program-order analysis of `Var::get`: which reads need a copy in the WGSL and which can
//! keep the name of the variable, because nothing writes it before the last use.

use crate::{
    tsl::{NodeId, NodeOp, Stmt, TslArena, TslEntry},
    tsl_place::stmt_key,
    tsl_wgsl::{EntryAnalysis, visit_children},
};

/// One loop of an entry as an interval of statement positions.
#[derive(Clone, Copy, Debug)]
pub struct LoopSpan {
    pub start: u32,
    pub end: u32,
    pub parent: Option<u32>,
}

/// One `{ ... }` of an entry. Block 0 is the body of the entry and its own parent.
#[derive(Clone, Copy, Debug)]
pub struct BlockSpan {
    pub parent: u32,
    pub depth: u32,
    /// Position in the parent of the statement that holds the block.
    pub owner: u32,
    /// True for the body of a loop.
    pub repeats: bool,
    /// Runs at least once if it is reached: a `while_` up to its test, a counted loop with passes.
    pub sure: bool,
}

/// `snapshot = source` made by `Var::get` at `position`.
#[derive(Clone, Copy, Debug)]
pub struct VarCopy {
    pub snapshot: u32,
    pub source: u32,
    pub position: u32,
}

/// Statements of one entry numbered in program order, from 1. Position 0 is the top of the entry.
#[derive(Debug)]
pub struct Flow {
    pub loops: Vec<LoopSpan>,
    /// Innermost loop of every position.
    pub loop_of: Vec<Option<u32>>,
    pub blocks: Vec<BlockSpan>,
    /// Block of every position. The bound of a counted loop belongs outside of its body.
    pub block_of: Vec<u32>,
    /// The statement printed at a position, with its first position. `None` where no statement
    /// starts: the test of a `while_`, the end of a loop, the outputs of the entry.
    pub stmt_at: Vec<Option<(usize, u32)>>,
    /// `(block, position)` of every statement that may leave its block, sorted by `Flow::build`.
    pub exits: Vec<(u32, u32)>,
    /// Block that is being walked.
    pub block: u32,
    /// Expressions and the position that evaluates them.
    pub roots: Vec<(NodeId, u32)>,
    /// `(variable, position)` of every assignment, sorted by `Flow::build`.
    pub writes: Vec<(u32, u32)>,
    /// Where each variable is declared, by variable ID.
    pub declared: Vec<u32>,
    /// Block where each variable is visible, by variable ID.
    pub home: Vec<u32>,
    pub copies: Vec<VarCopy>,
}

impl Flow {
    pub fn build(arena: &TslArena, entry: &TslEntry) -> Self {
        let mut flow = Self {
            loops: Vec::with_capacity(8),
            loop_of: Vec::with_capacity(entry.stmts.len() * 2 + 2),
            blocks: Vec::with_capacity(8),
            block_of: Vec::with_capacity(entry.stmts.len() * 2 + 2),
            stmt_at: Vec::with_capacity(entry.stmts.len() * 2 + 2),
            exits: Vec::with_capacity(8),
            block: 0,
            roots: Vec::with_capacity(entry.stmts.len() * 2 + entry.outputs.len()),
            writes: Vec::with_capacity(entry.stmts.len()),
            declared: vec![0; arena.next_var_id as usize],
            home: vec![0; arena.next_var_id as usize],
            copies: Vec::with_capacity(entry.stmts.len()),
        };
        flow.blocks.push(BlockSpan {
            parent: 0,
            depth: 0,
            owner: 0,
            repeats: false,
            sure: false,
        });
        flow.step(None);
        flow.walk(arena, &entry.stmts, None);
        let end = flow.step(None);
        let outputs = entry.outputs.iter().filter_map(|io| io.value);
        flow.roots.extend(outputs.map(|value| (value, end)));
        flow.writes.sort_unstable();
        flow.exits.sort_unstable();
        flow
    }

    pub fn step(&mut self, inside: Option<u32>) -> u32 {
        let position = self.loop_of.len() as u32;
        self.loop_of.push(inside);
        self.block_of.push(self.block);
        self.stmt_at.push(None);
        position
    }

    pub fn open_block(&mut self, owner: u32, repeats: bool) {
        let parent = self.block;
        self.block = self.blocks.len() as u32;
        self.blocks.push(BlockSpan {
            parent,
            depth: self.blocks[parent as usize].depth + 1,
            owner,
            repeats,
            sure: false,
        });
    }

    pub fn close_block(&mut self) {
        self.block = self.blocks[self.block as usize].parent;
    }

    /// Record that a statement ends the pass of its loop, or the whole entry.
    pub fn exit(&mut self, mut position: u32, entry: bool) {
        let mut block = self.block;
        loop {
            self.exits.push((block, position));
            let span = self.blocks[block as usize];
            if block == 0 || (span.repeats && !entry) {
                return;
            }
            position = span.owner;
            block = span.parent;
        }
    }

    pub fn declare(&mut self, var: u32, position: u32) {
        if let Some(slot) = self.declared.get_mut(var as usize) {
            *slot = position;
            self.home[var as usize] = self.block;
        }
    }

    pub fn open_loop(&mut self, start: u32, parent: Option<u32>) -> Option<u32> {
        self.loops.push(LoopSpan {
            start,
            end: u32::MAX,
            parent,
        });
        Some(self.loops.len() as u32 - 1)
    }

    pub fn close_loop(&mut self, inside: Option<u32>) {
        let end = self.step(inside);
        if let Some(span) = inside.and_then(|l| self.loops.get_mut(l as usize)) {
            span.end = end;
        }
    }

    pub fn walk(&mut self, arena: &TslArena, stmts: &[Stmt], inside: Option<u32>) {
        let literal = |id: NodeId| arena.nodes.get(id.0 as usize).map(|node| &node.op);
        for stmt in stmts {
            let position = self.step(inside);
            let printed = Some((stmt_key(stmt), position));
            self.stmt_at[position as usize] = printed;
            match stmt {
                Stmt::DeclVar { var_id, init, .. } => {
                    self.declare(*var_id, position);
                    self.roots.push((*init, position));
                    // Only `Var::get` makes an impure `ReadVar`.
                    if let Some(node) = arena.nodes.get(init.0 as usize)
                        && let NodeOp::ReadVar(source) = node.op
                        && !node.pure
                    {
                        self.copies.push(VarCopy {
                            snapshot: *var_id,
                            source,
                            position,
                        });
                    }
                }
                Stmt::AssignVar { var_id, value } | Stmt::CompoundVar { var_id, value, .. } => {
                    self.roots.push((*value, position));
                    self.writes.push((*var_id, position));
                }
                Stmt::Store { target, value } | Stmt::AtomicStore { target, value } => {
                    self.roots.push((*target, position));
                    self.roots.push((*value, position));
                }
                Stmt::Expr(value) => self.roots.push((*value, position)),
                Stmt::Return(value) => {
                    self.roots.extend(value.map(|value| (value, position)));
                    self.exit(position, true);
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.roots.push((*cond, position));
                    for body in [then_body, else_body] {
                        self.open_block(position, false);
                        self.walk(arena, body, inside);
                        self.close_block();
                    }
                }
                Stmt::ForRange {
                    iter_var,
                    start,
                    end,
                    body,
                    ..
                } => {
                    self.roots.push((*start, position));
                    let span = self.open_loop(position, inside);
                    // WGSL evaluates the bound before every pass.
                    let header = self.step(span);
                    self.stmt_at[header as usize] = printed;
                    self.roots.push((*end, header));
                    self.open_block(position, true);
                    if let Some(NodeOp::LitU32(start)) = literal(*start)
                        && let Some(NodeOp::LitU32(end)) = literal(*end)
                        && start < end
                    {
                        self.blocks[self.block as usize].sure = true;
                    }
                    self.declare(*iter_var, header);
                    self.walk(arena, body, span);
                    self.close_loop(span);
                    self.close_block();
                }
                Stmt::While { header, cond, body } => {
                    let span = self.open_loop(position, inside);
                    self.open_block(position, true);
                    self.walk(arena, header, span);
                    let test = self.step(span);
                    self.blocks[self.block as usize].sure = true;
                    self.roots.push((*cond, test));
                    self.exit(test, false);
                    self.walk(arena, body, span);
                    self.close_loop(span);
                    self.close_block();
                }
                Stmt::Break | Stmt::Continue => self.exit(position, false),
                Stmt::Discard | Stmt::WorkgroupBarrier | Stmt::StorageBarrier => {}
            }
        }
    }

    /// Last position where each variable's value is printed, by variable ID.
    pub fn last_reads(&self, arena: &TslArena, analysis: &EntryAnalysis) -> Vec<u32> {
        let mut last = vec![0u32; arena.nodes.len()];
        let mut reads = vec![0u32; self.declared.len()];
        for &(node, position) in &self.roots {
            if let Some(slot) = last.get_mut(node.0 as usize) {
                *slot = position.max(*slot);
            }
        }
        // A hoisted node is printed once, at its `let`, wherever its own uses are.
        let mut bound = vec![None; arena.nodes.len()];
        let mut bind = |id: NodeId, position: u32| {
            if let Some(slot) = bound.get_mut(id.0 as usize) {
                *slot = Some(position);
            }
        };
        analysis.hoisted.iter().for_each(|&id| bind(id, 0));
        for (var, ids) in &analysis.after_load {
            let position = self.declared.get(*var as usize).copied().unwrap_or(0);
            ids.iter().for_each(|&id| bind(id, position));
        }
        for bindings in analysis.before.values() {
            let position = bindings.position;
            bindings.nodes.iter().for_each(|&id| bind(id, position));
        }
        for (idx, node) in arena.nodes.iter().enumerate().rev() {
            if analysis.uses[idx] == 0 {
                continue;
            }
            let position = bound[idx].unwrap_or(last[idx]);
            if let NodeOp::ReadVar(var) = node.op
                && let Some(slot) = reads.get_mut(var as usize)
            {
                *slot = position.max(*slot);
            }
            visit_children(&node.op, |id| {
                if let Some(slot) = last.get_mut(id.0 as usize) {
                    *slot = position.max(*slot);
                }
            });
        }
        reads
    }

    /// True if an assignment can run between the read and its last use. A use inside a loop that
    /// starts after the read repeats, so there every assignment of that loop counts.
    pub fn is_overwritten(&self, copy: &VarCopy, last_use: u32) -> bool {
        let mut until = last_use;
        let mut inside = self.loop_of.get(last_use as usize).copied().flatten();
        while let Some(span) = inside.and_then(|l| self.loops.get(l as usize))
            && span.start > copy.position
        {
            until = span.end;
            inside = span.parent;
        }
        let next = self
            .writes
            .partition_point(|&write| write <= (copy.source, copy.position));
        self.writes
            .get(next)
            .is_some_and(|&(var, position)| var == copy.source && position < until)
    }
}

impl EntryAnalysis {
    /// Give a snapshot the name of its variable where the two cannot differ.
    pub fn drop_redundant_copies(&mut self, arena: &TslArena, flow: &Flow) {
        if flow.copies.is_empty() {
            return;
        }
        let reads = flow.last_reads(arena, self);
        self.aliases.reserve(flow.copies.len());
        for copy in &flow.copies {
            let last_use = reads.get(copy.snapshot as usize).copied().unwrap_or(0);
            if !flow.is_overwritten(copy, last_use)
                && let Some(name) = self.var_names.get(&copy.source).cloned()
            {
                self.var_names.insert(copy.snapshot, name);
                self.aliases.insert(copy.snapshot);
            }
        }
    }
}
