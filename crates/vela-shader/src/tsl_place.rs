//! Where an expression is computed: a shared one in the deepest block that holds all of its uses,
//! so a branch pays for its own work only, and a heavy one outside of the loops it does not depend
//! on, so it runs once.

use crate::{
    tsl::{NodeId, NodeOp, Stmt, TslArena, TslType},
    tsl_flow::{BlockSpan, Flow},
    tsl_wgsl::{EntryAnalysis, visit_children},
};
use std::collections::HashSet;

/// A point in an entry: a block and a position in it (see [`Flow`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub block: u32,
    pub position: u32,
}

/// Expressions with a name printed right before one statement.
#[derive(Clone, Debug, Default)]
pub struct Bindings {
    pub position: u32,
    pub nodes: Vec<NodeId>,
    /// Variables of the [`EntryAnalysis::guards`] of a loop that starts here.
    pub flags: Vec<NodeId>,
}

/// A statement and its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Site {
    pub stmt: usize,
    pub place: Place,
}

/// Where an expression can be computed.
#[derive(Clone, Copy, Debug)]
pub struct Sites {
    /// Before the first statement that needs it, in the deepest block with all uses.
    pub inner: Site,
    /// The same, moved out of every loop that starts after its reads.
    pub outer: Site,
    /// The value is needed again on every pass of a loop.
    pub repeats: bool,
    /// Whoever comes to `outer` needs the value.
    pub sure: bool,
}

/// What an expression costs by itself and with the parts printed inside of it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Facts {
    pub pure: bool,
    /// Has a name already, so its uses print that.
    pub named: bool,
    /// Prints a derivative as a part of itself.
    pub derivative: bool,
    /// The last variable it reads.
    pub latest: Option<u32>,
    pub price: u32,
}

/// Price from which an expression is not computed again on every pass of a loop: a texture, a
/// function of the program, four functions like `sin`, or 16 operations.
pub const HEAVY: u32 = 16;

/// Rough price of one operation, without its arguments.
pub fn price(op: &NodeOp) -> u32 {
    match op {
        NodeOp::Unary { .. } | NodeOp::Binary { .. } | NodeOp::Select { .. } => 1,
        NodeOp::Call { name, .. } => match &name[..] {
            "f32" | "i32" | "u32" | "bool" => 0,
            name if name.starts_with("vec") || name.starts_with("mat") => 0,
            "abs" | "sign" | "floor" | "ceil" | "round" | "fract" | "min" | "max" | "clamp"
            | "saturate" | "step" | "fma" | "mix" | "dot" | "cross" | "countOneBits"
            | "firstLeadingBit" | "unpack4x8unorm" | "unpack2x16float" | "unpack2x16snorm"
            | "pack2x16snorm" | "textureDimensions" => 1,
            "sqrt" | "inverseSqrt" | "exp" | "exp2" | "log" | "log2" | "sin" | "cos" | "tan"
            | "pow" | "smoothstep" | "acos" | "atan2" | "length" | "distance" | "normalize"
            | "reflect" => 4,
            _ => HEAVY,
        },
        _ => 0,
    }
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

    /// True if a statement of `block` between two positions may leave it.
    pub fn leaves(&self, block: u32, after: u32, before: u32) -> bool {
        let next = self.exits.partition_point(|&exit| exit <= (block, after));
        self.exits
            .get(next)
            .is_some_and(|&(b, exit)| b == block && exit < before)
    }

    /// Where an expression that needs the read at `home` can be computed for `uses`. `None` if
    /// there is no statement to put it before: it stays where it is.
    pub fn sites(&self, home: Place, uses: Place) -> Option<Sites> {
        let mut block = self.block_of[uses.position as usize];
        let mut position = uses.position;
        while block != uses.block {
            // Needed at the read itself: the index of a loop is declared outside of its body.
            if block == 0 {
                return None;
            }
            let span = &self.blocks[block as usize];
            position = span.owner;
            block = span.parent;
        }
        let span = &self.blocks[block as usize];
        let (stmt, start, repeats) = match self.stmt_at[position as usize] {
            // The bound of a counted loop belongs to the loop, but runs on every pass.
            Some((stmt, start)) => (stmt, start, start != position),
            // The test of a `while_`.
            None if span.repeats && block != home.block => {
                block = span.parent;
                (self.stmt_at[span.owner as usize]?.0, span.owner, true)
            }
            None => return None,
        };
        position = start;
        let inner = Site {
            stmt,
            place: Place { block, position },
        };
        let mut sites = Sites {
            inner,
            outer: inner,
            repeats,
            sure: true,
        };
        let mut sure = true;
        while block != home.block {
            if block == 0 {
                return None;
            }
            let span = &self.blocks[block as usize];
            sure &= span.sure && !self.leaves(block, span.owner, position);
            position = span.owner;
            block = span.parent;
            if span.repeats {
                sites.outer = Site {
                    stmt: self.stmt_at[position as usize]?.0,
                    place: Place { block, position },
                };
                sites.repeats = true;
                sites.sure = sure;
            }
        }
        Some(sites)
    }
}

impl EntryAnalysis {
    /// Move the shared expressions of the entry into the blocks that use them, and heavy ones out
    /// of the loops that do not change them. A loop that may not need such a value computes it at
    /// the first use and keeps it. `derivatives` is false for stages that have none.
    pub fn place_shared(&mut self, arena: &TslArena, flow: &mut Flow, derivatives: bool) {
        let facts = self.facts(arena, derivatives, !flow.loops.is_empty());
        let mut stays = vec![true; facts.len()];
        let mut uses: Vec<Option<Place>> = vec![None; facts.len()];
        // Guards are blocks too: this is the first one.
        let guards = flow.blocks.len() as u32;
        let mut guarded = Vec::with_capacity(4);
        for i in 0..flow.roots.len() {
            let (node, position) = flow.roots[i];
            let block = flow.block_of[position as usize];
            flow.add_use(&mut uses, node, Place { block, position });
        }
        // Parents come after their children in the arena, so each node sees all of its uses.
        for (idx, node) in arena.nodes.iter().enumerate().rev() {
            let Some(used) = uses[idx] else {
                continue;
            };
            let (id, fact) = (NodeId(idx as u32), facts[idx]);
            let heavy = fact.price >= HEAVY && fact.pure;
            let mut place = used;
            if (fact.named || heavy) && !fact.derivative {
                let home = flow.home_of(fact.latest);
                if fact.named {
                    place = home;
                }
                if used.block >= guards {
                    // Only the guarded expression needs it, so it runs once as well.
                    if fact.named {
                        let owner = guarded[(used.block - guards) as usize];
                        self.guards.entry(owner).or_default().push(id);
                        stays[idx] = false;
                        place = used;
                    }
                } else if let Some(sites) = flow.sites(home, used) {
                    let Sites { inner, outer, .. } = sites;
                    let lazy = heavy && !sites.sure && node.ty != TslType::Void;
                    // Straight after its read, a shared expression has nothing to gain.
                    let settled = fact.named
                        && outer.place.block == home.block
                        && !flow.leaves(home.block, home.position, outer.place.position);
                    if lazy {
                        self.name(id);
                        self.bindings(outer).flags.push(id);
                        self.bindings(inner).nodes.push(id);
                        self.guards.insert(id, Vec::with_capacity(4));
                        guarded.push(id);
                        place = flow.add_guard(inner.place);
                        stays[idx] = false;
                    } else if fact.named && !settled || !fact.named && sites.repeats && sites.sure {
                        self.name(id);
                        self.bindings(outer).nodes.push(id);
                        place = outer.place;
                        stays[idx] = false;
                    }
                }
            } else if fact.named {
                place = flow.home_of(fact.latest);
            }
            visit_children(&node.op, |id| flow.add_use(&mut uses, id, place));
        }
        self.before.values_mut().for_each(|b| b.nodes.reverse());
        self.guards.values_mut().for_each(|ids| ids.reverse());
        let stays = |id: &NodeId| stays[id.0 as usize];
        self.hoisted.retain(stays);
        self.after_load
            .values_mut()
            .for_each(|ids| ids.retain(stays));
    }

    pub fn name(&mut self, id: NodeId) {
        let next = self.hoisted_names.len();
        self.hoisted_names
            .entry(id)
            .or_insert_with(|| format!("_t{next}"));
    }

    pub fn bindings(&mut self, site: Site) -> &mut Bindings {
        let bindings = self.before.entry(site.stmt).or_default();
        bindings.position = site.place.position;
        bindings
    }

    /// [`Facts`] of every node of the entry. Prices matter to loops only.
    pub fn facts(&self, arena: &TslArena, derivatives: bool, prices: bool) -> Vec<Facts> {
        let helpers = if derivatives {
            helpers_with_derivatives(arena)
        } else {
            HashSet::new()
        };
        let mut facts = vec![Facts::default(); arena.nodes.len()];
        for id in self
            .hoisted
            .iter()
            .chain(self.after_load.values().flatten())
        {
            facts[id.0 as usize].named = true;
        }
        for (idx, node) in arena.nodes.iter().enumerate() {
            if self.uses[idx] == 0 {
                continue;
            }
            let mut fact = Facts {
                pure: node.pure,
                price: if prices { price(&node.op) } else { 0 },
                ..facts[idx]
            };
            match &node.op {
                NodeOp::ReadVar(var) => fact.latest = Some(*var),
                NodeOp::Call { name, .. } if derivatives => {
                    fact.derivative = has_derivative(name) || helpers.contains(&name[..]);
                }
                _ => {}
            }
            visit_children(&node.op, |id| {
                let child = facts.get(id.0 as usize).copied().unwrap_or_default();
                fact.pure &= child.pure;
                fact.latest = fact.latest.max(child.latest);
                if !child.named {
                    fact.derivative |= child.derivative;
                    fact.price = fact.price.saturating_add(child.price);
                }
            });
            facts[idx] = fact;
        }
        facts
    }
}

impl Flow {
    /// The place right after a variable is declared, or the top of the entry.
    pub fn home_of(&self, var: Option<u32>) -> Place {
        let at = |of: &[u32]| var.and_then(|var| of.get(var as usize)).copied();
        Place {
            block: at(&self.home).unwrap_or(0),
            position: at(&self.declared).unwrap_or(0),
        }
    }

    pub fn add_use(&self, uses: &mut [Option<Place>], id: NodeId, place: Place) {
        if let Some(slot) = uses.get_mut(id.0 as usize) {
            *slot = Some(slot.map_or(place, |old| self.join(old, place)));
        }
    }

    /// The block of an expression that is computed once, right before the statement at `place`.
    pub fn add_guard(&mut self, place: Place) -> Place {
        self.blocks.push(BlockSpan {
            parent: place.block,
            depth: self.blocks[place.block as usize].depth + 1,
            owner: place.position,
            repeats: false,
            sure: false,
        });
        Place {
            block: self.blocks.len() as u32 - 1,
            position: place.position,
        }
    }
}
