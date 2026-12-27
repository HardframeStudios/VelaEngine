//! Where a shared expression is computed: in the deepest block that holds all of its uses, so a
//! branch pays for its own work only.

use crate::{
    tsl::{NodeId, NodeOp, Stmt, TslArena},
    tsl_flow::Flow,
    tsl_wgsl::{EntryAnalysis, visit_children},
};
use std::collections::HashSet;

/// A point in an entry: a block and a position in it (see [`Flow`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub block: u32,
    pub position: u32,
}

/// Shared expressions printed right before one statement.
#[derive(Clone, Debug)]
pub struct Bindings {
    pub position: u32,
    pub nodes: Vec<NodeId>,
}

/// Identity of a statement of the arena, which does not change while the arena is borrowed.
pub fn stmt_key(stmt: &Stmt) -> usize {
    std::ptr::from_ref(stmt).addr()
}

/// True for WGSL builtins with derivatives, which must run in uniform control flow.
pub fn has_derivative(name: &str) -> bool {
    matches!(
        name,
        "dpdx"
            | "dpdy"
            | "fwidth"
            | "dpdxCoarse"
            | "dpdyCoarse"
            | "fwidthCoarse"
            | "dpdxFine"
            | "dpdyFine"
            | "fwidthFine"
            | "textureSample"
            | "textureSampleBias"
            | "textureSampleCompare"
    )
}

/// Functions of the raw WGSL of a program that take derivatives, directly or in a call.
pub fn helpers_with_derivatives(arena: &TslArena) -> HashSet<&str> {
    let suspicious = |code: &str| {
        ["dpd", "fwidth", "textureSample"]
            .iter()
            .any(|&word| code.contains(word))
    };
    if !arena.decls.iter().any(|decl| suspicious(&decl.wgsl)) {
        return HashSet::new();
    }
    // Each `fn` with every word up to the next one.
    let mut functions = Vec::with_capacity(arena.decls.len() * 4);
    for decl in &arena.decls {
        let mut words = Vec::with_capacity(decl.wgsl.len() / 4);
        words.extend(
            decl.wgsl
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|word| !word.is_empty()),
        );
        while let Some(start) = words.iter().rposition(|&word| word == "fn") {
            functions.push(words.split_off(start));
        }
    }
    let mut found = HashSet::with_capacity(functions.len());
    loop {
        let before = found.len();
        for function in &functions {
            if let [_, name, body @ ..] = &function[..]
                && body
                    .iter()
                    .any(|&word| has_derivative(word) || found.contains(word))
            {
                found.insert(*name);
            }
        }
        if found.len() == before {
            return found;
        }
    }
}

impl Flow {
    pub fn common_block(&self, mut a: u32, mut b: u32) -> u32 {
        while a != b {
            let (x, y) = (&self.blocks[a as usize], &self.blocks[b as usize]);
            if x.depth >= y.depth {
                a = x.parent;
            } else {
                b = y.parent;
            }
        }
        a
    }

    /// The place that covers two uses: their common block, at the earlier one.
    pub fn join(&self, a: Place, b: Place) -> Place {
        Place {
            block: self.common_block(a.block, b.block),
            position: a.position.min(b.position),
        }
    }

    /// Move an expression from `home`, right after the last read it needs, towards its uses.
    /// Returns the statement to print it before, or `None` if it stays.
    pub fn sink(&self, home: Place, uses: Place) -> Option<(usize, Place)> {
        // Out of every loop that starts after the read: inside, it would run on each pass.
        let mut target = uses.block;
        let mut block = uses.block;
        while block != home.block {
            if block == 0 {
                return None;
            }
            let span = &self.blocks[block as usize];
            if span.repeats {
                target = span.parent;
            }
            block = span.parent;
        }
        let mut block = self.block_of[uses.position as usize];
        let mut position = uses.position;
        while block != target {
            // Needed at the read itself: the index of a loop is declared outside of its body.
            if block == 0 {
                return None;
            }
            let span = &self.blocks[block as usize];
            position = span.owner;
            block = span.parent;
        }
        if target == home.block {
            let next = self
                .exits
                .partition_point(|&exit| exit <= (target, home.position));
            let leaves = self
                .exits
                .get(next)
                .is_some_and(|&(block, exit)| block == target && exit < position);
            if !leaves {
                return None;
            }
        }
        let (stmt, position) = self.stmt_at[position as usize]?;
        let block = target;
        Some((stmt, Place { block, position }))
    }
}

impl EntryAnalysis {
    /// Move the shared expressions of the entry into the blocks that use them.
    /// `derivatives` is false for stages that have none.
    pub fn sink_shared(&mut self, arena: &TslArena, flow: &Flow, derivatives: bool) {
        let count = self.uses.len();
        let mut homes: Vec<Option<Place>> = vec![None; count];
        for id in &self.hoisted {
            homes[id.0 as usize] = Some(Place {
                block: 0,
                position: 0,
            });
        }
        for (&var, ids) in &self.after_load {
            for id in ids {
                homes[id.0 as usize] = Some(Place {
                    block: flow.home.get(var as usize).copied().unwrap_or(0),
                    position: flow.declared.get(var as usize).copied().unwrap_or(0),
                });
            }
        }
        let pinned = if derivatives {
            self.with_derivatives(arena, &homes)
        } else {
            vec![false; count]
        };

        let mut uses: Vec<Option<Place>> = vec![None; count];
        let add = |uses: &mut [Option<Place>], id: NodeId, place: Place| {
            if let Some(slot) = uses.get_mut(id.0 as usize) {
                *slot = Some(slot.map_or(place, |old| flow.join(old, place)));
            }
        };
        for &(node, position) in &flow.roots {
            let block = flow.block_of[position as usize];
            add(&mut uses, node, Place { block, position });
        }
        // Parents come after their children in the arena, so each node sees all of its uses.
        for (idx, node) in arena.nodes.iter().enumerate().rev() {
            let Some(mut place) = uses[idx] else {
                continue;
            };
            if let Some(home) = homes[idx] {
                place = home;
                if !pinned[idx]
                    && let Some(used) = uses[idx]
                    && let Some((stmt, target)) = flow.sink(home, used)
                {
                    place = target;
                    let bindings = self.before.entry(stmt).or_insert_with(|| Bindings {
                        position: target.position,
                        nodes: Vec::with_capacity(4),
                    });
                    bindings.nodes.push(NodeId(idx as u32));
                    homes[idx] = None;
                }
            }
            visit_children(&node.op, |id| add(&mut uses, id, place));
        }
        if self.before.is_empty() {
            return;
        }
        for bindings in self.before.values_mut() {
            bindings.nodes.reverse();
        }
        let stays = |id: &NodeId| homes[id.0 as usize].is_some();
        self.hoisted.retain(stays);
        self.after_load
            .values_mut()
            .for_each(|ids| ids.retain(stays));
    }

    /// Nodes that would print a derivative as a part of themselves.
    pub fn with_derivatives(&self, arena: &TslArena, homes: &[Option<Place>]) -> Vec<bool> {
        let helpers = helpers_with_derivatives(arena);
        let mut pinned = vec![false; arena.nodes.len()];
        for (idx, node) in arena.nodes.iter().enumerate() {
            if self.uses[idx] == 0 {
                continue;
            }
            let mut found = matches!(&node.op, NodeOp::Call { name, .. }
                if has_derivative(name) || helpers.contains(&name[..]));
            visit_children(&node.op, |id| {
                let child = id.0 as usize;
                found |= pinned.get(child) == Some(&true) && homes[child].is_none();
            });
            pinned[idx] = found;
        }
        pinned
    }
}
