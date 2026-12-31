//! The syntax tree: every node is 8 bytes, in one array.
//!
//! A node's children sit next to each other, so a node only stores the
//! index of its first child. Leaves store their token's span instead. See
//! <https://jhwlr.io/super-flat-ast/>.

use crate::error::{ErrorCode, Span};
use pipit_kernel::query::build_setting;

use pipit_kernel::containers::BlockList;
use pipit_kernel::memory::AllocError;
use pipit_kernel::memory::Env;

/// Explicit materialization hint on a `WITH` CTE entry (`AS [NOT] MATERIALIZED`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum CteMaterialization {
    /// No explicit hint: materialize only when referenced more than once.
    Default = 0,
    /// `AS MATERIALIZED`: always materialize as a shared CTE.
    Materialized = 1,
    /// `AS NOT MATERIALIZED`: always inline at each reference.
    NotMaterialized = 2,
}

/// Leaves come first, so `tag < Unary` tells them apart.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum Tag {
    /// A column or function name. A leaf.
    Name,
    /// An integer literal. A leaf.
    Integer,
    /// A float literal. A leaf.
    Float,
    /// A string literal. A leaf.
    String,
    /// `*`, as in `count(*)`. A leaf.
    Star,
    /// `NULL`, `TRUE` or `FALSE`, a literal written as a word. A leaf.
    Word,
    /// `operator` applied to the child at `first_child`.
    Unary,
    /// `operator` applied to the children at `first_child` and `first_child + 1`.
    Binary,
    /// A function call: `child_count` children from `first_child`, the name and
    /// then the arguments.
    Call,
    /// `CASE`: `child_count` children from `first_child`: its subject, then
    /// each `WHEN`'s condition and `THEN`'s value, then its `ELSE`'s value.
    /// A subject or `ELSE` it hasn't is a name of no letters.
    Case,
    /// `child_count` items from `first_child`, as in `SELECT a, b`.
    List,
    /// An expression and a name for it, a `Name`, from `first_child`: `a AS
    /// b` in `SELECT` and `RENAME`, and `b = a` in `SET`.
    Named,
    /// What rows are sorted by: the expression at `first_child`, and whether
    /// it descends.
    SortKey,
    /// A frontend-defined node: a 16-bit `custom_kind()` and children from
    /// `first_child`.
    Custom,
    /// A query parsed by a registered `Frontend`: its `frontend()` index, its
    /// root node at `first_child`, and optional `WITH` CTE list (`Node::empty()`
    /// if none) at `first_child + 1`.
    Query,
    /// `t.x`, a column of alias `t`: two `Name`s from `first_child`, the
    /// alias's and the column's, either of which can be quoted.
    Qualified,
    /// `f(...) OVER ([PARTITION BY ...] [ORDER BY ...])`: three children from
    /// `first_child`, the `Call`, a `List` of partition keys, and a `List` of
    /// `SortKey`s.
    Over,
}

impl Tag {
    /// The tag whose value is `value`, if any.
    pub(crate) const fn from_u8(value: u8) -> Option<Tag> {
        Some(match value {
            0 => Tag::Name,
            1 => Tag::Integer,
            2 => Tag::Float,
            3 => Tag::String,
            4 => Tag::Star,
            5 => Tag::Word,
            6 => Tag::Unary,
            7 => Tag::Binary,
            8 => Tag::Call,
            9 => Tag::Case,
            10 => Tag::List,
            11 => Tag::Named,
            12 => Tag::SortKey,
            13 => Tag::Custom,
            14 => Tag::Query,
            15 => Tag::Qualified,
            16 => Tag::Over,
            _ => return None,
        })
    }
}

// `from_u8` gives each tag for its own value.
const _: () = {
    let mut value = 0;
    while value <= u8::MAX as usize {
        #[expect(clippy::cast_possible_truncation, reason = "at most `u8::MAX`")]
        if let Some(found) = Tag::from_u8(value as u8) {
            assert!(found as usize == value);
        }
        value += 1;
    }
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Operator {
    /// `-a`.
    Negate,
    /// `NOT a`.
    Not,
    /// `a OR b`.
    Or,
    /// `a AND b`.
    And,
    /// `a = b`.
    Equal,
    /// `a != b` or `a <> b`.
    NotEqual,
    /// `a < b`.
    Less,
    /// `a <= b`.
    LessEqual,
    /// `a > b`.
    Greater,
    /// `a >= b`.
    GreaterEqual,
    /// `a + b`.
    Add,
    /// `a - b`.
    Subtract,
    /// `a * b`.
    Multiply,
    /// `a / b`.
    Divide,
    /// `a % b`.
    Modulo,
    /// `a LIKE b`.
    Like,
    /// `a IS NULL`.
    IsNull,
    /// `a IS NOT NULL`.
    IsNotNull,
    /// `a IN (1, 2)`: its second child is a `List` of literals, or a
    /// `Query`.
    In,
    /// `DISTINCT a`, as an aggregate's argument.
    Distinct,
    /// `a BETWEEN b AND c`, only while parsing: it's written to the tree as
    /// `a >= b AND a <= c`.
    Between,
    /// `EXISTS (query)`: its child is the `Query`.
    Exists,
    /// `a || b`, only while parsing: written to the tree as a call of `||`.
    Concat,
}

impl Operator {
    /// The operator whose value is `value`, if any.
    pub(crate) const fn from_u8(value: u8) -> Option<Operator> {
        Some(match value {
            0 => Operator::Negate,
            1 => Operator::Not,
            2 => Operator::Or,
            3 => Operator::And,
            4 => Operator::Equal,
            5 => Operator::NotEqual,
            6 => Operator::Less,
            7 => Operator::LessEqual,
            8 => Operator::Greater,
            9 => Operator::GreaterEqual,
            10 => Operator::Add,
            11 => Operator::Subtract,
            12 => Operator::Multiply,
            13 => Operator::Divide,
            14 => Operator::Modulo,
            15 => Operator::Like,
            16 => Operator::IsNull,
            17 => Operator::IsNotNull,
            18 => Operator::In,
            19 => Operator::Distinct,
            20 => Operator::Between,
            21 => Operator::Exists,
            22 => Operator::Concat,
            _ => return None,
        })
    }
}

// `from_u8` gives each operator for its own value.
const _: () = {
    let mut value = 0;
    while value <= u8::MAX as usize {
        #[expect(clippy::cast_possible_truncation, reason = "at most `u8::MAX`")]
        if let Some(found) = Operator::from_u8(value as u8) {
            assert!(found as usize == value);
        }
        value += 1;
    }
};

/// `data` is the operator for `Unary` and `Binary`, the child count for `Call`,
/// and the span's length for leaves. `payload` is the first child's index, or
/// the span's start.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C)]
pub struct Node {
    tag: u8,
    data: [u8; 3],
    payload: u32,
}

const _: () = assert!(size_of::<Node>() == 8);

/// The size of each block of memory holding the tree's nodes. Set at build
/// time with `PIPIT_AST_BLOCK_BYTES`.
pub const BLOCK_BYTES: usize = build_setting(option_env!("PIPIT_AST_BLOCK_BYTES"), 64 * 1024);

/// How many nodes a block holds.
pub const BLOCK_NODES: usize = BLOCK_BYTES / size_of::<Node>();

/// How many blocks a tree can use. Set at build time with
/// `PIPIT_AST_BLOCK_SLOTS`.
pub const BLOCK_SLOTS: usize = build_setting(option_env!("PIPIT_AST_BLOCK_SLOTS"), 256);

const _: () =
    assert!(BLOCK_BYTES.is_power_of_two(), "PIPIT_AST_BLOCK_BYTES must be a power of two");
const _: () = assert!(BLOCK_NODES >= 2, "PIPIT_AST_BLOCK_BYTES is too small");
const _: () = assert!(BLOCK_SLOTS >= 1, "PIPIT_AST_BLOCK_SLOTS must be at least 1");
const _: () = assert!(
    BLOCK_SLOTS <= u32::MAX as usize / BLOCK_NODES,
    "a tree can't have more than u32::MAX nodes"
);

/// The longest token a leaf can hold, and the most children a `Call` can
/// have, as both are stored in 24 bits.
pub(crate) const DATA_MAX: u32 = (1 << 24) - 1;

impl Node {
    pub fn leaf(tag: Tag, span: Span) -> Node {
        check!(span.len <= DATA_MAX);
        let [a, b, c, _] = span.len.to_le_bytes();
        Node { tag: tag as u8, data: [a, b, c], payload: span.start }
    }

    /// A placeholder, for array slots not yet filled, and what a `Case` has
    /// for an `ELSE` it hasn't: a name of no letters.
    pub const fn empty() -> Node {
        Node { tag: 0, data: [0; 3], payload: 0 }
    }

    /// Whether this is `empty()`'s.
    pub fn is_empty(self) -> bool {
        self.tag() == Tag::Name && self.span().len == 0
    }

    pub fn custom(kind: u16, first_child: u32) -> Node {
        let [a, b] = kind.to_le_bytes();
        Node { tag: Tag::Custom as u8, data: [a, b, 0], payload: first_child }
    }

    pub fn query(frontend: u16, first_child: u32) -> Node {
        let [a, b] = frontend.to_le_bytes();
        Node { tag: Tag::Query as u8, data: [a, b, 0], payload: first_child }
    }

    pub fn list(tag: Tag, child_count: u32, first_child: u32) -> Node {
        check!(child_count <= DATA_MAX);
        let [a, b, c, _] = child_count.to_le_bytes();
        Node { tag: tag as u8, data: [a, b, c], payload: first_child }
    }

    pub(crate) fn cte(materialization: CteMaterialization, first_child: u32) -> Node {
        Node { tag: Tag::Named as u8, data: [materialization as u8, 0, 0], payload: first_child }
    }

    pub(crate) fn sort_key(descending: bool, nulls_first: bool, first_child: u32) -> Node {
        Node {
            tag: Tag::SortKey as u8,
            data: [u8::from(descending), u8::from(nulls_first), 0],
            payload: first_child,
        }
    }

    pub fn operation(tag: Tag, operator: Operator, first_child: u32) -> Node {
        Node { tag: tag as u8, data: [operator as u8, 0, 0], payload: first_child }
    }

    pub fn tag(self) -> Tag {
        let Some(tag) = Tag::from_u8(self.tag) else { failed!() };
        tag
    }

    pub fn operator(self) -> Operator {
        check!(matches!(self.tag(), Tag::Unary | Tag::Binary));
        let Some(operator) = Operator::from_u8(self.data[0]) else { failed!() };
        operator
    }

    pub(crate) fn is_leaf(self) -> bool {
        self.tag() < Tag::Unary
    }

    pub fn first_child(self) -> u32 {
        check!(!self.is_leaf());
        self.payload
    }

    /// For `Call`, `Case`, and `List`.
    pub fn child_count(self) -> u32 {
        check!(matches!(self.tag(), Tag::Call | Tag::Case | Tag::List));
        self.data_u24()
    }

    /// For a `WITH` CTE `Named` node: its explicit materialization hint.
    pub(crate) fn cte_materialization(self) -> CteMaterialization {
        check!(self.tag() == Tag::Named);
        match self.data[0] {
            1 => CteMaterialization::Materialized,
            2 => CteMaterialization::NotMaterialized,
            _ => CteMaterialization::Default,
        }
    }

    /// For `SortKey`: whether it sorts descending.
    pub fn descending(self) -> bool {
        check!(self.tag() == Tag::SortKey);
        self.data[0] != 0
    }

    /// For `SortKey`: whether nulls sort first.
    pub fn nulls_first(self) -> bool {
        check!(self.tag() == Tag::SortKey);
        self.data[1] != 0
    }

    /// For `Custom`: its frontend-defined 16-bit kind.
    pub fn custom_kind(self) -> u16 {
        check!(self.tag() == Tag::Custom);
        let [a, b, _] = self.data;
        u16::from_le_bytes([a, b])
    }

    /// For `Query`: the index of the `Frontend` in the registry that parsed it.
    pub fn frontend(self) -> u16 {
        check!(self.tag() == Tag::Query);
        let [a, b, _] = self.data;
        u16::from_le_bytes([a, b])
    }

    pub fn span(self) -> Span {
        check!(self.is_leaf());
        Span { start: self.payload, len: self.data_u24() }
    }

    fn data_u24(self) -> u32 {
        let [a, b, c] = self.data;
        u32::from_le_bytes([a, b, c, 0])
    }
}

/// A parsed tree. The root is the last node.
pub struct Ast {
    nodes: Nodes,
    has_window: bool,
}

impl Ast {
    pub(crate) fn new(nodes: Nodes, has_window: bool) -> Ast {
        check!(nodes.len() > 0);
        Ast { nodes, has_window }
    }

    pub(crate) fn has_window(&self) -> bool {
        self.has_window
    }

    pub fn root(&self) -> u32 {
        self.nodes.len() - 1
    }

    pub fn node(&self, index: u32) -> Node {
        self.nodes.get(index)
    }

    pub fn node_count(&self) -> u32 {
        self.nodes.len()
    }
}

impl core::fmt::Debug for Ast {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries((0..self.nodes.len()).map(|i| self.nodes.get(i))).finish()
    }
}

/// The tree's nodes, in equal-sized blocks.
pub(crate) struct Nodes(BlockList<Node, BLOCK_NODES>);

impl Nodes {
    pub(crate) fn new(env: &Env) -> Result<Nodes, AllocError> {
        Ok(Nodes(BlockList::new(env, BLOCK_SLOTS)?))
    }

    pub(crate) fn len(&self) -> u32 {
        self.0.len()
    }

    pub(crate) fn push(&mut self, node: Node) {
        self.0.push(node);
    }

    /// Whether the block being filled just became full, so `grow` must come
    /// before the next `push`.
    pub(crate) fn needs_block(&self) -> bool {
        self.0.needs_block()
    }

    /// Allocates the next block, from `env`, which the first came from.
    #[cold]
    pub(crate) fn grow(&mut self, env: &Env) -> Result<(), ErrorCode> {
        if self.0.blocks() == BLOCK_SLOTS {
            return Err(ErrorCode::QueryTooLarge);
        }
        self.0.grow(env).map_err(|_| ErrorCode::OutOfMemory)
    }

    pub(crate) fn get(&self, index: u32) -> Node {
        self.0.get(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodes_span_blocks() {
        let env = pipit_testing::env();
        let mut nodes = Nodes::new(env).unwrap();
        let count = u32::try_from(2 * BLOCK_NODES + 1).unwrap();
        for i in 0..count {
            nodes.push(Node::leaf(Tag::Name, Span { start: i, len: 1 }));
            if nodes.needs_block() {
                nodes.grow(env).unwrap();
            }
        }
        for i in 0..count {
            assert_eq!(nodes.get(i).span().start, i);
        }
    }
}
