//! `compile`: PipeSQL text to a `LogicalPlan`, finding tables in a `Catalog`.
//! Each stage's rule compiles it, so a stage an extension adds compiles
//! the same way.

use pipit_kernel::containers::{Array, SmallVec, SpillVec};
use pipit_kernel::names::Name;
use pipit_kernel::ops::{Join, JoinKind, Joining, Scan};
pub use pipit_kernel::query::Named;
use pipit_kernel::query::{Builder, Query, Relation};
use pipit_kernel::query::{PLAN_NODES_MAX, SMALL_VEC_MAX};
use pipit_kernel::scannable::{Catalog, DynScannable};

use crate::ast::{Ast, Node, Tag};
use crate::error::{Error, ErrorCode, Span, Unsupported};
use crate::keywords::{hash, same_word};
use crate::parser::{QUERIES_NESTED_MAX, parse_query};
use crate::registry::Registry;
use pipit_kernel::env::Env;

/// What a query reads rows from, compiled: its rows, and its columns, by
/// name.
pub struct Scanned<'c> {
    pub rows: Relation,
    pub columns: SmallVec<Named>,
    pub table: Option<&'c DynScannable<'c>>,
}

/// A table alias, as `GoogleSQL`'s: a name for the columns a table had when
/// it was named, so `t.x` is that `x` whatever stages since have done to
/// the scope. Its columns are `alias_columns[start..end]`.
#[derive(Clone, Copy)]
struct TableAlias<'c> {
    name: Name,
    start: u32,
    end: u32,
    table: Option<&'c DynScannable<'c>>,
}

/// The most aliases in scope at once, one for each table joined: as many
/// as a plan has nodes.
const ALIASES_MAX: usize = PLAN_NODES_MAX;

/// How many aliases are held in place, as most queries have no more.
const ALIASES_INLINE: usize = 8;

/// A plan being compiled from a query, which each stage's rule adds to.
pub struct Compiler<'q, 'c> {
    /// The query's text, which the tree's spans are into.
    source: &'q [u8],
    /// The query, parsed.
    ast: &'q Ast,
    /// The tables `FROM` can name.
    catalog: &'c dyn Catalog,
    /// The stages' rules and the functions calls can name.
    registry: &'q Registry,
    /// What the plan's memory comes from.
    env: &'q Env,
    /// What builds the query.
    pub builder: Builder<'c>,
    /// The rows the stages so far make, once `FROM` has made some.
    rows: Option<Relation>,
    /// The columns the stages so far make, by name.
    pub scope: SmallVec<Named>,
    /// The aliases `t.x` can name columns by.
    aliases: SpillVec<'q, TableAlias<'c>, ALIASES_INLINE>,
    /// The columns of `aliases`, each alias's after the one before's.
    alias_columns: SmallVec<Named>,
    /// The first of `aliases` the query being compiled has: those before are
    /// the queries' it's within, which it can't name.
    aliases_start: usize,
    /// When true, `find_column` rejects all column references (used by
    /// [`Compiler::without_columns`]).
    scope_hidden: bool,
    /// The queries `WITH` names, as a `List` of `Named`s, if any.
    named: Option<Node>,
    /// How many of `named` a name can be: those before the one being
    /// compiled, so none reads itself.
    named_visible: u32,
    /// A bit for each of the first 64 of `named` that's been read. A query
    /// can name no more than that.
    named_read: u64,
    /// How many queries are being compiled, each within the last.
    depth: usize,
    /// How deep the expression a subquery being compiled is in nests: its
    /// own expressions nest from there, so all of them take no more stack
    /// than one expression can.
    pub(crate) expr_depth: usize,
}

impl<'q, 'c> Compiler<'q, 'c> {
    /// The rows the stages so far make, which the next stage reads.
    pub fn rows(&mut self) -> Relation {
        let Some(rows) = self.rows.take() else { failed!() };
        rows
    }

    /// Whether the stages so far make rows the next stage hasn't taken.
    pub fn has_rows(&self) -> bool {
        self.rows.is_some()
    }

    /// Makes `rows` those the stages so far make.
    pub fn set_rows(&mut self, rows: Relation) {
        self.rows = Some(rows);
    }

    pub fn node(&self, index: u32) -> Node {
        self.ast.node(index)
    }

    /// How many nodes the query's tree has.
    pub fn node_count(&self) -> u32 {
        self.ast.node_count()
    }

    /// Child `i` of `node`.
    #[inline(never)]
    pub fn child(&self, node: Node, i: u32) -> Node {
        self.ast.node(node.first_child() + i)
    }

    /// The text of a name, such as a table's or a column's: ASCII, or UTF-8
    /// in double quotes or written as an item, as the parser checks.
    pub fn text(&self, span: Span) -> &'q str {
        let Ok(text) = core::str::from_utf8(self.bytes(span)) else { failed!() };
        text
    }

    /// The bytes of `span`, such as a string literal's, which can hold any.
    pub fn bytes(&self, span: Span) -> &'q [u8] {
        let start = span.start as usize;
        at!(self.source, start..start + span.len as usize)
    }

    /// Adds the name `span` to the query's names.
    pub fn add_name(&mut self, span: Span) -> Result<Name, Error> {
        let text = self.text(span);
        Ok(self.builder.names_mut().add(text)?)
    }

    pub fn catalog(&self) -> &'c dyn Catalog {
        self.catalog
    }

    /// The bytes of `node`, if it's a string literal: as a function's
    /// binding reads a pattern.
    pub fn string_literal(&self, node: Node) -> Result<Option<SmallVec<u8>>, Error> {
        if node.tag() != Tag::String {
            return Ok(None);
        }
        Ok(Some(crate::expression::unquoted(self, node)?))
    }

    /// The stages and functions queries can use.
    pub fn registry(&self) -> &'q Registry {
        self.registry
    }

    /// What to make plan nodes with.
    pub fn env(&self) -> &'q Env {
        self.env
    }

    /// Whether two of `columns` have one name, ignoring case: a relation's
    /// columns must each have their own, as in Perfetto. Each is put in a
    /// table by its hash, so only names of one slot are compared.
    #[inline(never)]
    fn repeats_a_name(&self, columns: &[Named]) -> Result<bool, Error> {
        let names = self.builder.names();
        let mask = (columns.len() * 2).next_power_of_two() - 1;
        // Each slot holds one more than a column's index, or 0 if empty.
        let mut slots = Array::<u32>::zeroed(self.env, mask + 1)?;
        for (i, column) in (1..).zip(columns) {
            let word = names.get(column.name).as_bytes();
            let mut slot = hash(word) as usize;
            loop {
                let held = at_mut!(slots, slot & mask);
                if *held == 0 {
                    *held = i;
                    break;
                }
                if same_word(names.get(at!(columns, *held as usize - 1).name).as_bytes(), word) {
                    return Ok(true);
                }
                slot += 1;
            }
        }
        Ok(false)
    }

    /// Runs `f` with the current columns and table aliases hidden, so any
    /// column reference fails with `UnknownColumn` while uncorrelated scalar
    /// subqueries can still join onto the current rows.
    pub fn without_columns<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let hidden = core::mem::replace(&mut self.scope_hidden, true);
        let result = f(self);
        self.scope_hidden = hidden;
        result
    }

    /// The column in scope that `name`, a `Name` node, names, ignoring ASCII
    /// case, as SQL does. Two columns may share a name, as after `SELECT a,
    /// a`, but then the name can't be used, as in Perfetto.
    #[inline(never)]
    pub fn find_column(&self, name: Node) -> Result<Named, Error> {
        if self.scope_hidden {
            return Err(Error::new(ErrorCode::UnknownColumn, self.name_span(name)));
        }
        if name.tag() != Tag::Qualified {
            return self.find_named(&self.scope, self.bytes(name.span()), name.span());
        }
        let (wanted, column) = (self.child(name, 0).span(), self.child(name, 1).span());
        let mut found = at!(self.aliases, self.aliases_start..)
            .iter()
            .filter(|a| same_word(self.builder.names().get(a.name).as_bytes(), self.bytes(wanted)));
        let Some(alias) = found.next() else {
            return Err(Error::new(ErrorCode::UnknownColumn, self.name_span(name)));
        };
        if found.next().is_some() {
            return Err(Error::new(ErrorCode::AmbiguousColumn, self.name_span(name)));
        }
        let columns = at!(self.alias_columns, alias.start as usize..alias.end as usize);
        self.find_named(columns, self.bytes(column), self.name_span(name))
    }

    /// Where `name`, a `Name` or a `Qualified`, is written, from its alias
    /// to its column.
    pub fn name_span(&self, name: Node) -> Span {
        if name.tag() != Tag::Qualified {
            return name.span();
        }
        let (alias, column) = (self.child(name, 0).span(), self.child(name, 1).span());
        Span { start: alias.start, len: column.start + column.len - alias.start }
    }

    /// The one column of `columns` that `name` names, ignoring case.
    pub fn find_in(&self, columns: &[Named], name: Node) -> Result<Named, Error> {
        self.find_named(columns, self.bytes(name.span()), name.span())
    }

    /// The one column of `columns` named `text`, ignoring case, for `span`.
    fn find_named(&self, columns: &[Named], text: &[u8], span: Span) -> Result<Named, Error> {
        let named =
            |column: &&Named| same_word(self.builder.names().get(column.name).as_bytes(), text);
        let mut found = columns.iter().filter(named);
        let Some(&column) = found.next() else {
            return Err(self.unknown_column(text, span));
        };
        if found.next().is_some() {
            return Err(Error::new(ErrorCode::AmbiguousColumn, span));
        }
        Ok(column)
    }

    /// `UnreadableColumn` if a table in scope skipped a column named `text`,
    /// or `UnknownColumn` otherwise.
    #[cold]
    #[inline(never)]
    pub(crate) fn unknown_column(&self, text: &[u8], span: Span) -> Error {
        for alias in self.aliases.get(self.aliases_start..).unwrap_or(&[]) {
            let Some(table) = alias.table else { continue };
            let mut i = 0;
            while let Some((name, kind)) = table.unreadable_column(i) {
                if same_word(name.as_bytes(), text) {
                    return Error { code: ErrorCode::UnreadableColumn, detail: kind as u16, span };
                }
                i += 1;
            }
        }
        Error::new(ErrorCode::UnknownColumn, span)
    }

    /// The relation `source` reads: a query in parentheses, compiled; or a
    /// name, of a query `WITH` named, compiled where it's read, or else of a
    /// table in the catalog, scanned. Every source of rows is compiled
    /// through this, as Perfetto's pipe sources are.
    #[inline]
    pub fn compile_relation(&mut self, source: Node) -> Result<Scanned<'c>, Error> {
        if source.tag() == Tag::Query {
            return self.compile_subquery(source);
        }
        let span = source.span();
        if let Some((at, query)) = self.named_query(span) {
            if self.named_read >> at & 1 != 0 {
                return Err(Error::unsupported(Unsupported::ReadTwice, span));
            }
            self.named_read |= 1 << at;
            // It reads only the queries named before it.
            let visible = core::mem::replace(&mut self.named_visible, at);
            let relation = self.compile_subquery(query);
            self.named_visible = visible;
            return relation;
        }
        let Some(table) = self.catalog.find(self.text(span)) else {
            return Err(Error::new(ErrorCode::UnknownTable, span));
        };
        let (relation, made) = self.builder.scan(table)?;
        let mut columns = SmallVec::new(self.env, SMALL_VEC_MAX)?;
        for (i, column) in (0..).zip(made.iter()) {
            columns.push(Named {
                name: self.builder.names_mut().add(table.column_name(i))?,
                column,
            })?;
        }
        if self.repeats_a_name(&columns)? {
            return Err(Error::new(ErrorCode::DuplicateColumn, span));
        }
        Ok(Scanned { rows: relation, columns, table: Some(table) })
    }

    /// The query `WITH` named as `span`'s text, ignoring case, if one before
    /// the one being compiled is: its place among them, and its `Query`.
    fn named_query(&self, span: Span) -> Option<(u32, Node)> {
        let named = self.named?;
        let text = self.bytes(span);
        (0..self.named_visible).find_map(|at| {
            let named = self.child(named, at);
            let [query, name] = [0, 1].map(|i| self.child(named, i));
            same_word(self.bytes(name.span()), text).then_some((at, query))
        })
    }

    /// The query `query`, a `Query`, compiled into the plan in a scope of its
    /// own, as Perfetto's `CompileSubpipeline` does: its root and its columns.
    #[inline(never)]
    pub(crate) fn compile_subquery(&mut self, query: Node) -> Result<Scanned<'c>, Error> {
        if self.depth == QUERIES_NESTED_MAX {
            return Err(Error::new(ErrorCode::NestingTooDeep, self.span(query)));
        }
        let rows = self.rows.take();
        let scope = core::mem::replace(&mut self.scope, SmallVec::new(self.env, SMALL_VEC_MAX)?);
        // Its aliases go after the ones in scope, which it can't see, and
        // are dropped once it's compiled.
        let start = core::mem::replace(&mut self.aliases_start, self.aliases.len());
        let hidden = core::mem::replace(&mut self.scope_hidden, false);
        self.depth += 1;
        let compiled = self.compile_query(query);
        self.depth -= 1;
        self.scope_hidden = hidden;
        self.clear_aliases();
        self.aliases_start = start;
        let columns = core::mem::replace(&mut self.scope, scope);
        let made = core::mem::replace(&mut self.rows, rows);
        compiled?;
        if self.repeats_a_name(&columns)? {
            return Err(Error::new(ErrorCode::DuplicateColumn, self.span(query)));
        }
        let Some(made) = made else { failed!() };
        Ok(Scanned { rows: made, columns, table: None })
    }

    /// Compiles each stage of `query`, a `Query`, by its rule.
    fn compile_query(&mut self, query: Node) -> Result<(), Error> {
        for i in 0..query.child_count() {
            let stage = self.child(query, i);
            (self.registry.rule(stage.rule()).compile)(self, stage)?;
        }
        Ok(())
    }

    /// Starts a join by `kind` of the rows so far, of every column they
    /// have, named or not, such as a subquery's value or a sort key, with
    /// `rows`, whose columns are `columns`.
    #[inline(never)]
    pub fn join_rows(
        &mut self,
        kind: JoinKind,
        rows: Relation,
        columns: &[Named],
    ) -> Result<Joining, Error> {
        let so_far = self.rows();
        let carried = self.builder.columns(&so_far)?;
        let build = (rows, columns.iter().map(|named| named.column));
        Ok(self.builder.join(kind, (so_far, carried.iter().copied()), build)?)
    }

    /// Adds the alias `name`, a name, for `columns` (and `table`, if scanned).
    pub fn add_alias(
        &mut self,
        name: Node,
        columns: &[Named],
        table: Option<&'c DynScannable<'c>>,
    ) -> Result<(), Error> {
        let name = self.add_name(name.span())?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
        let start = self.alias_columns.len() as u32;
        self.alias_columns.extend_from_slice(columns)?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
        let end = self.alias_columns.len() as u32;
        Ok(self.aliases.push(TableAlias { name, start, end, table })?)
    }

    /// Drops every alias of the query being compiled, as a stage that makes a
    /// new scope does.
    pub fn clear_aliases(&mut self) {
        let columns = self
            .aliases
            .get(self.aliases_start)
            .map_or(self.alias_columns.len(), |a| a.start as usize);
        self.aliases.truncate(self.aliases_start);
        self.alias_columns.truncate(columns);
    }

    /// The value of `node`, an `Integer`.
    pub fn integer(&self, node: Node) -> Result<u64, Error> {
        check!(node.tag() == Tag::Integer);
        // The lexer's integers are digits, so the only error is size.
        let mut value = 0_u64;
        for &digit in self.bytes(node.span()) {
            let next = value.checked_mul(10).and_then(|v| v.checked_add(u64::from(digit - b'0')));
            let Some(next) = next else {
                return Err(Error::new(ErrorCode::NumberTooLarge, node.span()));
            };
            value = next;
        }
        Ok(value)
    }

    /// The kernel's `error`, about `node`.
    #[inline(never)]
    pub fn at(&self, error: pipit_kernel::error::Error, node: Node) -> Error {
        Error::from(error).at(self.span(node))
    }

    /// Where `node` starts, for errors about it: its leftmost leaf, past an
    /// empty one, as a `CASE` without a subject has.
    pub fn span(&self, mut node: Node) -> Span {
        while !node.is_leaf() {
            let empty = self.child(node, 0).is_empty();
            node = self.child(node, u32::from(empty));
        }
        node.span()
    }
}

/// Parses `source` with the stages in `registry`, and compiles it into a
/// query with memory from `env`, finding tables in `catalog`. The query's
/// result is the last stage's columns.
pub fn compile<'e>(
    env: &'e Env,
    registry: &Registry,
    catalog: &'e dyn Catalog,
    source: &[u8],
) -> Result<Query<'e>, Error> {
    let ast = parse_query(env, registry, source)?;
    let root = ast.node(ast.root());
    let (named, query) = match root.tag() {
        Tag::With => (Some(ast.node(root.first_child())), ast.node(root.first_child() + 1)),
        _ => (None, root),
    };
    // One bit each for whether it's been read.
    if let Some(named) = named.filter(|named| named.child_count() > 64) {
        let past = ast.node(named.first_child() + 64);
        return Err(Error::new(ErrorCode::ListTooLong, ast.node(past.first_child() + 1).span()));
    }
    let mut compiler = Compiler {
        source,
        ast: &ast,
        catalog,
        registry,
        builder: Builder::new(env)?,
        rows: None,
        scope: SmallVec::new(env, SMALL_VEC_MAX)?,
        aliases: SpillVec::new(env, ALIASES_MAX),
        alias_columns: SmallVec::new(env, SMALL_VEC_MAX)?,
        aliases_start: 0,
        scope_hidden: false,
        named,
        named_visible: named.map_or(0, Node::child_count),
        named_read: 0,
        depth: 0,
        expr_depth: 0,
        env,
    };
    compiler.compile_query(query)?;
    let rows = compiler.rows();
    let Compiler { builder, scope, .. } = compiler;
    Ok(builder.finish(rows, scope)?)
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::format;
    use std::vec::Vec as StdVec;

    use pipit_kernel::buffer::Buffer;
    use pipit_kernel::column::{ColumnView, DataType};
    use pipit_kernel::context::Context;

    use pipit_kernel::scannable::DynScannable;
    use pipit_kernel::selection::Kept;
    use pipit_kernel::session::{Prepared, Session};
    use pipit_kernel::table::Table;

    use super::*;
    use pipit_kernel::function::validity_of;
    use pipit_kernel::function::{DynFunction, Function};

    use crate::choices::CHOICES;
    use crate::error::ErrorCode;
    use crate::expression::{Bind, call_bound};
    use crate::registry::FunctionRule;
    use crate::stages::{AGGREGATION, JOINS, RELATIONAL};

    static REGISTRY: Registry =
        Registry::new(&[RELATIONAL, AGGREGATION, JOINS]).with_functions(&[CHOICES, HALF, TOTAL]);

    /// `half(x)`, as a crate would add a function.
    const HALF: &[FunctionRule] = &[FunctionRule {
        name: "half",
        compile: |compiler, node, depth| {
            let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Half)?);
            let signature = (&[DataType::Float64][..], DataType::Float64);
            call_bound(compiler, (node, depth), signature, bind)
        },
    }];

    struct Half;

    impl Function for Half {
        fn run(
            &self,
            context: &mut Context,
            arguments: &[&ColumnView],
        ) -> Result<ColumnView, pipit_kernel::error::Error> {
            let validity = validity_of(context, arguments)?;
            let x = arguments[0].float64s();
            let mut values = context.values::<f64>(x.len())?;
            values.extend(x.iter().map(|x| x / 2.0));
            Ok(ColumnView::new(context, DataType::Float64, values.finish(), validity)?)
        }
    }

    /// `total(x1, ..., x20)`: more arguments than a call holds in place.
    const TOTAL: &[FunctionRule] = &[FunctionRule {
        name: "total",
        compile: |compiler, node, depth| {
            let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Total)?);
            let signature = (&[DataType::Float64; 20][..], DataType::Float64);
            call_bound(compiler, (node, depth), signature, bind)
        },
    }];

    struct Total;

    impl Function for Total {
        fn run(
            &self,
            context: &mut Context,
            arguments: &[&ColumnView],
        ) -> Result<ColumnView, pipit_kernel::error::Error> {
            let validity = validity_of(context, arguments)?;
            let rows = arguments[0].float64s().len();
            let mut values = context.values::<f64>(rows)?;
            values.fill(0.0);
            for argument in arguments {
                for (o, &x) in values.written_mut().iter_mut().zip(argument.float64s()) {
                    *o += x;
                }
            }
            Ok(ColumnView::new(context, DataType::Float64, values.finish(), validity)?)
        }
    }

    /// Table `t`: `a` is 1 and 2, `b` is 10 and 20, `f` is 0.5 and 2.5, `s`
    /// is `it's` and the empty string. And `dup`, of `a` and `A`.
    struct Tables(
        DynScannable<'static>,
        DynScannable<'static>,
        DynScannable<'static>,
        DynScannable<'static>,
    );

    impl Catalog for Tables {
        fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
            match name {
                "t" => Some(&self.0),
                "dup" => Some(&self.1),
                "n" => Some(&self.2),
                "ids" => Some(&self.3),
                _ => None,
            }
        }
    }

    fn catalog() -> Tables {
        let column = |data_type, values: [i64; 2]| {
            let mut buffer = Buffer::allocate(pipit_testing::env(), 16).unwrap();
            buffer.as_mut_slice::<i64>().copy_from_slice(&values);
            ColumnView::new(&mut Context::new(pipit_testing::env(), None), data_type, buffer, None)
                .unwrap()
        };
        let floats = [0.5_f64.to_bits().cast_signed(), 2.5_f64.to_bits().cast_signed()];
        let values: [&[u8]; 2] = [b"it's", b""];
        let strings =
            ColumnView::from_strings(&mut Context::new(pipit_testing::env(), None), 2, |i| {
                Some(values[i])
            })
            .unwrap();
        let columns = [
            column(DataType::Int64, [1, 2]),
            column(DataType::Int64, [10, 20]),
            column(DataType::Float64, floats),
            strings,
        ];
        let schema = [
            ("a", DataType::Int64),
            ("b", DataType::Int64),
            ("f", DataType::Float64),
            ("s", DataType::String),
        ];
        let table = Table::new(pipit_testing::env(), &schema, &[&columns]).unwrap();
        let same = [column(DataType::Int64, [1, 2]), column(DataType::Int64, [3, 4])];
        let same_names = [("a", DataType::Int64), ("A", DataType::Int64)];
        let same = Table::new(pipit_testing::env(), &same_names, &[&same]).unwrap();
        // `x` is 1 and null.
        let mut values = Buffer::allocate(pipit_testing::env(), 16).unwrap();
        values.as_mut_slice::<i64>().copy_from_slice(&[1, 0]);
        let mut validity = Buffer::allocate(pipit_testing::env(), 8).unwrap();
        validity.as_mut_slice::<u8>().copy_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0]);
        let x = ColumnView::new(
            &mut Context::new(pipit_testing::env(), None),
            DataType::Int64,
            values,
            Some(validity),
        );
        let nulls =
            Table::new(pipit_testing::env(), &[("x", DataType::Int64)], &[&[x.unwrap()]]).unwrap();
        let scannable = |table| DynScannable::new(pipit_testing::env(), table).unwrap();
        // `id` is 10, 11 and 12, stored as a sequence, and `v` 1, 2 and 3.
        let id =
            ColumnView::sequence(&mut Context::new(pipit_testing::env(), None), 10, 3).unwrap();
        let mut values = Buffer::allocate(pipit_testing::env(), 24).unwrap();
        values.as_mut_slice::<i64>().copy_from_slice(&[1, 2, 3]);
        let v = ColumnView::new(
            &mut Context::new(pipit_testing::env(), None),
            DataType::Int64,
            values,
            None,
        )
        .unwrap();
        let schema = [("id", DataType::Int64), ("v", DataType::Int64)];
        let ids = Table::new(pipit_testing::env(), &schema, &[&[id, v]]).unwrap();
        Tables(scannable(table), scannable(same), scannable(nulls), scannable(ids))
    }

    /// `query` over `catalog`, compiled and prepared in `session`.
    fn prepare<'e>(session: &Session<'e>, catalog: &'e Tables, query: &[u8]) -> Prepared<'e> {
        let query = compile(pipit_testing::env(), &REGISTRY, catalog, query).unwrap();
        session.prepare(query).unwrap()
    }

    /// Runs `query`, returning each result column's name and the values of
    /// the rows kept, as floats.
    fn run(query: &str) -> StdVec<(StdVec<u8>, StdVec<f64>)> {
        let catalog = catalog();
        let mut session = Session::new(pipit_testing::env());
        let prepared = prepare(&session, &catalog, query.as_bytes());
        let mut rows = prepared.run(&mut session).unwrap();
        let mut columns: StdVec<_> =
            prepared.columns().iter().map(|&c| (prepared.name(c).into(), StdVec::new())).collect();
        while let Some(batch) = rows.next().unwrap() {
            let rows: StdVec<usize> = match batch.selection().kept() {
                Kept::Prefix => (0..batch.selection().len() as usize).collect(),
                Kept::None => StdVec::new(),
                Kept::Select(rows) => rows.iter().map(|&row| usize::from(row)).collect(),
            };
            for (&c, (_, values)) in prepared.columns().iter().zip(&mut columns) {
                let column = batch.column(c.position);
                values.extend(rows.iter().map(|&row| match column.data_type() {
                    // A null, which no test value is.
                    #[expect(clippy::cast_possible_truncation, reason = "a batch's row")]
                    _ if column.is_null(row as u32) => f64::NEG_INFINITY,
                    #[expect(clippy::cast_precision_loss, reason = "small test values")]
                    DataType::Int64 => column.int64s()[row] as f64,
                    DataType::Float64 => column.float64s()[row],
                    // A string's length, as the tests only need to tell
                    // them apart.
                    #[expect(clippy::cast_precision_loss, reason = "small test values")]
                    DataType::String => column.string_values().get(row).len() as f64,
                }));
            }
        }
        columns
    }

    /// `query`'s values of its one result column.
    fn kept(query: &str) -> StdVec<f64> {
        run(query).remove(0).1
    }

    fn error(query: &str) -> (ErrorCode, u32) {
        let catalog = catalog();
        let error =
            compile(pipit_testing::env(), &REGISTRY, &catalog, query.as_bytes()).err().unwrap();
        (error.code, error.span.start)
    }

    #[test]
    fn runs_only_in_the_session_it_was_prepared_in() {
        let catalog = catalog();
        let (mut first, mut second) =
            (Session::new(pipit_testing::env()), Session::new(pipit_testing::env()));
        let prepared = prepare(&first, &catalog, b"FROM t");
        assert_eq!(prepared.run(&mut second).err(), Some(pipit_kernel::error::Error::WrongSession));
        assert!(prepared.run(&mut first).unwrap().next().unwrap().is_some());
    }

    #[test]
    fn keeps_the_top_rows_by_a_computed_column() {
        // The key isn't the scan's, so the scan can't skip by it.
        let query = "FROM t |> EXTEND a + b AS c |> ORDER BY c DESC |> LIMIT 1 |> SELECT c";
        assert_eq!(kept(query), [22.0]);
    }

    #[test]
    fn bounds_the_scan_under_a_top_k_through_joins_and_projections() {
        let explained = |query: &str| {
            let (catalog, session) = (catalog(), Session::new(pipit_testing::env()));
            let prepared = prepare(&session, &catalog, query.as_bytes());
            let mut explained = std::string::String::new();
            prepared.explain(&mut explained).unwrap();
            explained
        };
        let joined = "FROM t |> JOIN ids ON t.a = ids.v |> EXTEND t.b * 2 AS d \
                      |> ORDER BY t.b DESC |> LIMIT 1 |> SELECT d";
        assert_eq!(kept(joined), [40.0]);
        // A join's probe side is bounded by its build side's keys.
        let counted = "FROM ids |> JOIN t ON ids.v = t.a |> AGGREGATE count(*) AS n |> SELECT n";
        assert_eq!(kept(counted), [2.0]);
        // A double key is bounded too.
        let doubles = "FROM t |> ORDER BY f DESC |> LIMIT 1 |> SELECT f";
        assert_eq!(kept(doubles), [2.5]);
        assert_eq!(explained(doubles), "Scan | TopK / Served");
    }

    #[test]
    fn explains_how_a_query_runs() {
        let (catalog, session) = (catalog(), Session::new(pipit_testing::env()));
        let prepared = prepare(&session, &catalog, b"FROM t |> ORDER BY a |> LIMIT 1");
        let mut explained = std::string::String::new();
        prepared.explain(&mut explained).unwrap();
        // A table in memory reads no column lazily, so dropping rows past the
        // `TopK`'s bound early saves nothing: no filter is added.
        assert_eq!(explained, "Scan | TopK / Served");
    }

    #[test]
    fn runs_from_and_select() {
        let a = (b"a".to_vec(), [1.0, 2.0].to_vec());
        let b = (b"b".to_vec(), [10.0, 20.0].to_vec());
        let f = (b"f".to_vec(), [0.5, 2.5].to_vec());
        let s = (b"s".to_vec(), [4.0, 0.0].to_vec());
        assert_eq!(run("FROM t"), [a.clone(), b.clone(), f, s]);
        assert_eq!(run("FROM t |> SELECT b, a"), [b.clone(), a.clone()]);
        assert_eq!(run("FROM t |> SELECT b |> SELECT b"), core::slice::from_ref(&b));
        // Names match ignoring case, and keep the case they were made with.
        assert_eq!(run("FROM t |> SELECT B"), [b]);
    }

    #[test]
    fn joins_tables() {
        let joined = |query| {
            let mut columns = run(query).into_iter().map(|(_, values)| values);
            (columns.next().unwrap(), columns.next().unwrap())
        };
        assert_eq!(
            joined("FROM t |> JOIN ids ON b = id |> SELECT a, v"),
            ([1.0].into(), [1.0].into())
        );
        // Pairs come out a row of the joined table at a time.
        let less = ([1.0, 1.0, 2.0].into(), [2.0, 3.0, 3.0].into());
        assert_eq!(joined("FROM t |> INNER JOIN ids ON a < v |> SELECT a, v"), less);
        assert_eq!(kept("FROM t |> JOIN ids ON b = id AND a = v |> SELECT a"), [1.0]);
        assert_eq!(kept("FROM t |> JOIN ids ON b = id AND a = 2 |> SELECT a"), []);
        // Conditions that aren't comparisons, which have no keys. The
        // optimizer picks the sides, so the order isn't fixed.
        let mut all = kept("FROM t |> JOIN ids ON a |> SELECT a");
        all.sort_by(f64::total_cmp);
        assert_eq!(all, [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
        assert_eq!(kept("FROM t |> JOIN ids ON s LIKE 'it%' |> SELECT v"), [1.0, 2.0, 3.0]);
        let null = f64::NEG_INFINITY;
        let left = ([10.0, 11.0, 12.0].into(), [1.0, null, null].into());
        assert_eq!(joined("FROM ids |> LEFT JOIN t ON id = b |> SELECT id, a"), left);
        assert_eq!(joined("FROM ids |> left outer join t ON id = b |> SELECT id, a"), left);
        assert_eq!(
            kept("FROM ids |> LEFT JOIN t ON id = b |> WHERE a IS NULL |> SELECT id"),
            [11.0, 12.0]
        );
        // A condition never true for nulls makes the join inner.
        assert_eq!(kept("FROM ids |> LEFT JOIN t ON id = b |> WHERE a > 0 |> SELECT id"), [10.0]);
        // The optimizer picks a cross join's sides, so its rows' order isn't
        // fixed.
        let (a, id) = joined("FROM t |> CROSS JOIN ids |> SELECT a, id");
        let mut product: StdVec<(f64, f64)> = a.into_iter().zip(id).collect();
        product.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
        let pairs = [(1.0, 10.0), (1.0, 11.0), (1.0, 12.0), (2.0, 10.0), (2.0, 11.0), (2.0, 12.0)];
        assert_eq!(product, pairs);
        // Of only the rows so far's columns, so no column of `ids` is held.
        let mut a = kept("FROM t |> CROSS JOIN ids |> SELECT a");
        a.sort_by(f64::total_cmp);
        assert_eq!(a, [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
        // Comma-separated sources in `FROM` cross-join, with optional aliases.
        let (a, id) = joined("FROM t, ids |> SELECT t.a, ids.id");
        let mut comma: StdVec<(f64, f64)> = a.into_iter().zip(id).collect();
        comma.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
        assert_eq!(comma, pairs);
        assert_eq!(kept("FROM t AS x, t AS y |> WHERE x.a < y.a |> SELECT y.b"), [20.0]);
    }

    #[test]
    fn computes_over_a_sort_of_no_rows() {
        // A sort of no rows serves a batch of none, which no step is given.
        assert_eq!(
            kept("FROM t |> WHERE a < 0 |> ORDER BY b |> EXTEND a + 1 AS c |> SELECT c"),
            []
        );
    }

    #[test]
    fn joins_a_column_of_two_names() {
        // Two names of one column, before a join whose rows a left join then
        // builds: each name's values come out, and every column after them.
        let query =
            "FROM ids |> EXTEND id AS i |> JOIN t ON b = id |> LEFT JOIN ids AS o ON o.id = b";
        let columns = run(query);
        let names: StdVec<_> = columns.iter().map(|(name, _)| name.as_slice()).collect();
        assert_eq!(names, [&b"id"[..], b"v", b"i", b"a", b"b", b"f", b"s", b"id", b"v"]);
        assert_eq!(columns[0].1, columns[2].1);
    }

    #[test]
    fn joins_using_columns() {
        let names = |query| run(query).into_iter().map(|(name, _)| name).collect::<StdVec<_>>();
        // The column joined on once, first, then the rest of each side's.
        let joined = names("FROM t |> RENAME b AS id |> JOIN ids USING (id)");
        assert_eq!(joined, [&b"id"[..], b"a", b"f", b"s", b"v"]);
        // A second copy of a column stays.
        let twice = names("FROM t |> RENAME b AS id |> EXTEND a |> JOIN ids USING (id)");
        assert_eq!(twice, [&b"id"[..], b"a", b"f", b"s", b"a", b"v"]);
        assert_eq!(kept("FROM t |> RENAME b AS id |> JOIN ids USING (id) |> SELECT v"), [1.0]);
        // A left join's comes from the rows so far, so is never null.
        let null = f64::NEG_INFINITY;
        let left = run("FROM ids |> RENAME v AS a |> LEFT JOIN t USING (a) |> SELECT a, id, b");
        let values: StdVec<_> = left.into_iter().map(|(_, values)| values).collect();
        assert_eq!(values, [[1.0, 2.0, 3.0], [10.0, 11.0, 12.0], [10.0, 20.0, null]]);
        let two = "FROM t |> RENAME b AS id |> EXTEND a AS v |> JOIN ids USING (id, v) |> SELECT a";
        assert_eq!(kept(two), [1.0]);
        assert_eq!(
            kept("FROM t |> RENAME b AS id, a AS v |> JOIN ids USING (v, id) |> SELECT v"),
            [1.0]
        );
    }

    #[test]
    fn reads_queries_as_sources() {
        // A query in parentheses is read as a table is, by `FROM` or a join.
        assert_eq!(kept("FROM (FROM t |> WHERE a = 2) |> SELECT b"), [20.0]);
        let counted = "FROM (FROM t |> AGGREGATE count(*) AS n GROUP BY b) AS c";
        assert_eq!(
            kept(&format!("FROM ids |> JOIN {} ON id = c.b |> SELECT v", &counted[5..])),
            [1.0]
        );
        // Its aliases stay in it, and it has one only if given one.
        assert_eq!(error("FROM (FROM t AS x) |> SELECT x.a").0, ErrorCode::UnknownColumn);
        assert_eq!(kept("FROM (FROM t AS x |> SELECT x.a) AS y |> SELECT y.a"), [1.0, 2.0]);
        // As a table's, its columns must each have their own name.
        assert_eq!(error("FROM (FROM t |> SELECT a, a)"), (ErrorCode::DuplicateColumn, 11));
        let deep =
            format!("{}t{}", "FROM (".repeat(QUERIES_NESTED_MAX), ")".repeat(QUERIES_NESTED_MAX));
        assert_eq!(error(&deep).0, ErrorCode::NestingTooDeep);
    }

    #[test]
    fn reads_queries_with_names() {
        let small = "WITH small AS (FROM t |> WHERE a = 1)";
        assert_eq!(kept(&format!("{small} FROM small |> SELECT b")), [10.0]);
        // A query reads those named before it, not itself or those after.
        assert_eq!(
            kept("WITH x AS (FROM t), y AS (FROM x |> WHERE a = 2) FROM y |> SELECT a"),
            [2.0]
        );
        assert_eq!(
            error("WITH x AS (FROM y), y AS (FROM t) FROM x"),
            (ErrorCode::UnknownTable, 16)
        );
        assert_eq!(error("WITH x AS (FROM x) FROM x"), (ErrorCode::UnknownTable, 16));
        assert_eq!(error("WITH x (FROM t) FROM x").0, ErrorCode::ExpectedAs);
        let many: StdVec<_> = (0..65).map(|i| format!("q{i} AS (FROM t)")).collect();
        assert_eq!(error(&format!("WITH {} FROM q0", many.join(", "))).0, ErrorCode::ListTooLong);
        // Each is read at most once, by the query or another named one, until
        // one read twice can be built once for every read.
        let joined = "FROM small |> JOIN small AS other ON small.b = other.b";
        assert_eq!(error(&format!("{small} {joined}")), (ErrorCode::Unsupported, 57));
        let shared =
            "WITH x AS (FROM t), y AS (FROM x |> WHERE a = 1), z AS (FROM x |> WHERE a = 2)";
        assert_eq!(
            error(&format!("{shared} FROM y |> CROSS JOIN z")),
            (ErrorCode::Unsupported, 61)
        );
    }

    #[test]
    fn names_columns_by_table_aliases() {
        // A table's name is its alias, and a column keeps its own name.
        assert_eq!(run("FROM t |> SELECT t.a"), [(b"a".to_vec(), [1.0, 2.0].to_vec())]);
        assert_eq!(kept("FROM t AS x |> WHERE x.a > 1 |> SELECT x.a"), [2.0]);
        // `AS` names what a stage made.
        assert_eq!(kept("FROM t |> SELECT a + 1 AS a |> AS s |> SELECT s.a"), [2.0, 3.0]);
        // An alias names the columns its table had, whatever their names now.
        assert_eq!(kept("FROM t |> RENAME a AS z |> SELECT t.a"), [1.0, 2.0]);
        // `SELECT` makes a new table, which no alias names.
        assert_eq!(error("FROM t |> SELECT a |> SELECT t.a"), (ErrorCode::UnknownColumn, 29));
        assert_eq!(error("FROM t |> SELECT u.a"), (ErrorCode::UnknownColumn, 17));
        assert_eq!(error("FROM t AS x |> SELECT t.a"), (ErrorCode::UnknownColumn, 22));
    }

    #[test]
    fn names_joined_columns_by_table_aliases() {
        let values =
            |query| run(query).into_iter().map(|(_, values)| values).collect::<StdVec<_>>();
        // A table joined to itself, told apart by aliases.
        let selfjoin = values("FROM t AS x |> JOIN t AS y ON x.a < y.a |> SELECT x.a, y.b");
        assert_eq!(selfjoin, [[1.0], [20.0]]);
        let named = run("FROM t |> JOIN ids ON t.b = ids.id |> SELECT t.a, ids.v");
        assert_eq!(named, [(b"a".to_vec(), [1.0].to_vec()), (b"v".to_vec(), [1.0].to_vec())]);
        let renamed =
            values("FROM t |> SELECT a + 1 AS a |> AS s |> JOIN t ON s.a = t.a |> SELECT s.a, t.b");
        assert_eq!(renamed, [[2.0], [20.0]]);
        let joined =
            "FROM t AS x |> JOIN t AS y ON x.a < y.a |> WHERE x.b + y.b = 30 |> SELECT x.a";
        assert_eq!(kept(joined), [1.0]);
        assert_eq!(error("FROM t |> JOIN t ON t.a = 1"), (ErrorCode::AmbiguousColumn, 20));
        // More keys than the 4 a join hashed by.
        let keys = "x.a = y.a AND x.b = y.b AND x.s = y.s AND y.a = x.a AND y.b = x.b";
        let joined = format!("FROM t AS x |> JOIN t AS y ON {keys} |> SELECT y.b");
        assert_eq!(values(&joined), [[10.0, 20.0]]);
        // More tables than the 64 aliases there were room for, unless plans
        // are built shallower: each join is a level.
        let tables = 70.min(pipit_kernel::settings::PLAN_DEPTH_MAX - 6);
        let many: StdVec<_> =
            (1..tables).map(|i| format!(" |> JOIN ids AS a{i} ON a0.id = a{i}.id")).collect();
        let last = tables - 1;
        let many = format!("FROM ids AS a0{} |> SELECT a0.v, a{last}.v", many.concat());
        assert_eq!(values(&many).len(), 2);
    }

    #[test]
    fn rejects_joins_it_cant_run() {
        assert_eq!(error("FROM t |> JOIN ids"), (ErrorCode::ExpectedWord, 15));
        assert_eq!(error("FROM t |> JOIN ids USING (id)"), (ErrorCode::UnknownColumn, 26));
        assert_eq!(
            error("FROM t |> RENAME b AS id |> JOIN ids USING (id, id)"),
            (ErrorCode::ListedTwice, 48)
        );
        assert_eq!(
            error("FROM t |> RENAME b AS id |> JOIN ids USING id"),
            (ErrorCode::ExpectedToken, 43)
        );
        let both = error("FROM t |> RENAME b AS id |> JOIN ids ON a = v USING (id)");
        assert_eq!(both, (ErrorCode::UnexpectedToken, 53));
        // `s` is a string, and `id` an integer.
        let types = error("FROM t |> RENAME s AS id |> JOIN ids USING (id)");
        assert_eq!(types, (ErrorCode::ExpectedOneKind, 44));
        assert_eq!(error("FROM t |> CROSS JOIN ids ON a = id"), (ErrorCode::UnexpectedToken, 25));
        assert_eq!(error("FROM t |> LEFT JOIN ids, n ON a = id"), (ErrorCode::UnexpectedToken, 25));
        assert_eq!(error("FROM t |> LEFT ids"), (ErrorCode::ExpectedWord, 15));
        // Both tables have `a`.
        assert_eq!(error("FROM t |> JOIN t ON a = 1"), (ErrorCode::AmbiguousColumn, 20));
        assert_eq!(error("FROM t |> JOIN ids ON s"), (ErrorCode::NumberCondition, 22));
        assert_eq!(kept("FROM t |> JOIN ids ON a + 9 = id AND f |> SELECT a"), [1.0, 2.0]);
    }

    #[test]
    fn computes_logic() {
        // `AND`, `OR` and `NOT`, null only where unknown: `x` is 1, then null.
        let null = f64::NEG_INFINITY;
        assert_eq!(kept("FROM n |> SELECT x = 1 AND x = 1 AS y"), [1.0, null]);
        assert_eq!(kept("FROM n |> SELECT x = 2 AND x = 1 AS y"), [0.0, null]);
        assert_eq!(kept("FROM n |> SELECT x = 1 OR x IS NULL AS y"), [1.0, 1.0]);
        assert_eq!(kept("FROM n |> SELECT x = 2 OR x = 1 AS y"), [1.0, null]);
        assert_eq!(kept("FROM n |> SELECT x IS NULL AND x = 1 AS y"), [0.0, null]);
        assert_eq!(kept("FROM n |> SELECT NOT x = 1 AS y"), [0.0, null]);
        assert_eq!(error("FROM t |> SELECT s AND a = 1 AS y"), (ErrorCode::NumberCondition, 17));
    }

    #[test]
    fn computes_in_lists() {
        let null = f64::NEG_INFINITY;
        assert_eq!(kept("FROM t |> SELECT a IN (2, 3) AS y"), [0.0, 1.0]);
        assert_eq!(kept("FROM t |> SELECT a + 1 IN (2, -5) AS y"), [1.0, 0.0]);
        assert_eq!(kept("FROM t |> SELECT s IN ('it''s', 'x') AS y"), [1.0, 0.0]);
        assert_eq!(kept("FROM n |> SELECT x IN (1) AS y"), [1.0, null]);
        // More than a filter scans, so looked up in a set.
        assert_eq!(
            kept(
                "FROM t |> SELECT b IN (30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 20) AS y"
            ),
            [0.0, 1.0]
        );
        assert_eq!(kept("FROM t |> WHERE a * 10 IN (20) |> SELECT a"), [2.0]);
        assert_eq!(error("FROM t |> SELECT a IN (1, 'x') AS y"), (ErrorCode::ExpectedOneKind, 26));
        assert_eq!(error("FROM t |> SELECT s IN (1) AS y"), (ErrorCode::ExpectedOneKind, 17));
    }

    #[test]
    fn filters_by_computed_conditions() {
        // What a predicate can't test is computed.
        assert_eq!(kept("FROM t |> WHERE a < b |> SELECT a"), [1.0, 2.0]);
        assert_eq!(kept("FROM t |> WHERE a * 10 = b AND a > 1 |> SELECT a"), [2.0]);
        assert_eq!(kept("FROM n |> WHERE x = x |> SELECT x"), [1.0]);
        assert_eq!(error("FROM t |> WHERE s"), (ErrorCode::NumberCondition, 16));
        // Decimals are read exactly, up to what a double holds exactly.
        assert_eq!(kept("FROM t |> WHERE f > 1.5 |> SELECT f"), [2.5]);
        assert_eq!(kept("FROM t |> WHERE f = 0.5 OR a = 2 |> SELECT f + 0.25 AS x"), [0.75, 2.75]);
        assert_eq!(kept("FROM t |> SELECT -0.1 + a AS x"), [0.9, 1.9]);
        assert_eq!(kept("FROM t |> WHERE a > 1.5 |> SELECT a"), [2.0]);
        assert_eq!(kept("FROM t |> SELECT 0.1 + 0.2 AS x |> LIMIT 1"), [0.1 + 0.2]);
        let precise = "FROM t |> SELECT 0.12345678901234567 AS x";
        assert_eq!(error(precise), (ErrorCode::Unsupported, 17));
        // With a NULL, a list is true or null, never false, so its NOT is
        // false or null.
        assert_eq!(kept("FROM t |> SELECT a IN (2, NULL) AS x"), [f64::NEG_INFINITY, 1.0]);
        assert_eq!(kept("FROM t |> WHERE NOT a IN (2, NULL) |> SELECT a"), []);
        assert_eq!(kept("FROM t |> WHERE a IN (2, NULL) |> SELECT a"), [2.0]);
        assert_eq!(kept("FROM t |> SELECT a IN (NULL) AS x"), [f64::NEG_INFINITY; 2]);
        // A list of decimals, and of integers with them, is of doubles.
        assert_eq!(kept("FROM t |> WHERE f IN (2.5, 7) |> SELECT f"), [2.5]);
        assert_eq!(kept("FROM t |> WHERE a IN (2.0, 0.5) |> SELECT a"), [2.0]);
        assert_eq!(kept("FROM t |> WHERE f * -1 IN (-0.5, 1) |> SELECT f"), [0.5]);
        assert_eq!(kept("FROM t |> WHERE NOT f IN (2.5, 3.5) |> SELECT f"), [0.5]);
        // A double is true unless it's 0, as an integer is.
        assert_eq!(kept("FROM t |> WHERE f * 2 - 1 |> SELECT f"), [2.5]);
        assert_eq!(kept("FROM t |> WHERE NOT f * 2 - 1 |> SELECT f"), [0.5]);
        assert_eq!(kept("FROM t |> WHERE a = 1 AND f OR f * 2 - 1 |> SELECT f"), [0.5, 2.5]);
    }

    #[test]
    fn filters_with_where() {
        assert_eq!(kept("FROM t |> WHERE a > 1 |> SELECT b"), [20.0]);
        assert_eq!(kept("FROM t |> WHERE 15 < b AND NOT a = 1 |> SELECT b"), [20.0]);
        assert_eq!(kept("FROM t |> WHERE (a = 1 OR b >= 20) |> SELECT a"), [1.0, 2.0]);
        assert_eq!(kept("FROM t |> WHERE a > -9223372036854775808 |> SELECT a"), [1.0, 2.0]);
        assert_eq!(kept("FROM t |> WHERE a > 5 |> SELECT a"), []);
        // An integer compared with a float column, which holds it exactly.
        assert_eq!(kept("FROM t |> WHERE f > 1 AND f < 3 |> SELECT f"), [2.5]);
        assert_eq!(kept("FROM t |> WHERE a IN (-1, 2) |> SELECT b"), [20.0]);
        // Long enough to be kept in a set.
        let long = (2..100).map(|i| format!("{i}")).collect::<StdVec<_>>().join(", ");
        assert_eq!(kept(&format!("FROM t |> WHERE a IN ({long}) |> SELECT b")), [20.0]);
        // As in SQL, a null is in no list, and not out of one either.
        assert_eq!(kept("FROM n |> WHERE NOT x IN (2, 3) |> SELECT x"), [1.0]);
    }

    #[test]
    fn filters_strings_with_where() {
        // `''` in a string is a quote.
        assert_eq!(kept("FROM t |> WHERE s = 'it''s' |> SELECT a"), [1.0]);
        assert_eq!(kept("FROM t |> WHERE s LIKE '%t''%' |> SELECT a"), [1.0]);
        assert_eq!(kept("FROM n |> WHERE x IS NULL |> SELECT x").len(), 1);
        assert_eq!(kept("FROM n |> WHERE x is not null |> SELECT x"), [1.0]);
        assert_eq!(kept("FROM n |> WHERE x IS NULL OR x = 1 |> SELECT x").len(), 2);
        assert_eq!(kept("FROM t |> WHERE NOT s like 'i_%' |> SELECT a"), [2.0]);
        assert_eq!(kept("FROM t |> WHERE s <> '' |> SELECT a"), [1.0]);
        // Either way round, and byte by byte: `i` is after `I`.
        assert_eq!(kept("FROM t |> WHERE 'I' < s |> SELECT a"), [1.0]);
        assert_eq!(kept("FROM t |> WHERE s >= '' AND NOT s > 'it' |> SELECT a"), [2.0]);
        assert_eq!(kept("FROM t |> WHERE s IN ('it''s', 'x') |> SELECT a"), [1.0]);
        let long = (0..100).map(|i| format!("'{i}'")).collect::<StdVec<_>>().join(", ");
        assert_eq!(kept(&format!("FROM t |> WHERE NOT s IN ({long}, '') |> SELECT a")), [1.0]);
    }

    #[test]
    fn names_and_drops_columns() {
        let names = |query| -> StdVec<StdVec<u8>> { run(query).into_iter().map(|c| c.0).collect() };
        assert_eq!(kept("FROM t |> SELECT b AS c |> SELECT c"), [10.0, 20.0]);
        assert_eq!(names("FROM t |> EXTEND b AS c, a |> DROP f, s, A"), [b"b", b"c"]);
        // Renames happen at once, and values are set from the scope before.
        assert_eq!(kept("FROM t |> RENAME a AS b, b AS a |> SELECT a"), [10.0, 20.0]);
        assert_eq!(kept("FROM t |> SET a = b, b = a |> SELECT b"), [1.0, 2.0]);
    }

    /// A `CASE` without a subject is placed at its first condition, not at
    /// the query's start.
    #[test]
    fn places_errors_in_a_case() {
        let case = "FROM t |> SELECT CASE WHEN a > 1 THEN 's' ELSE 1 END AS x";
        assert_eq!(error(case), (ErrorCode::ChoicesOfOneType, 27));
    }

    /// A name in double quotes can hold spaces, be a keyword, or be one a
    /// stage made.
    #[test]
    fn names_columns_in_double_quotes() {
        assert_eq!(
            kept(r#"FROM t |> SELECT a AS "my col" |> SELECT "my col" + 1 AS x"#),
            [2.0, 3.0]
        );
        assert_eq!(kept(r#"FROM t |> SELECT a AS "end" |> WHERE "end" > 1"#), [2.0]);
        assert_eq!(kept(r#"FROM t |> SELECT a AS "null" |> WHERE "null" > 1"#), [2.0]);
        assert_eq!(kept(r#"FROM t |> AGGREGATE count(*) |> SELECT "count(*)""#), [2.0]);
        assert_eq!(error(r#"FROM t |> SELECT "a"#), (ErrorCode::UnterminatedString, 17));
    }

    /// An aggregate named as written takes its name from the query's text,
    /// comments and all: the parser checks it's UTF-8, as `text` needs.
    #[test]
    fn fails_on_a_name_that_is_not_utf8() {
        let catalog = catalog();
        let query = b"FROM t |> AGGREGATE count(* -- \xff\n)";
        let error = compile(pipit_testing::env(), &REGISTRY, &catalog, query).err().unwrap();
        assert_eq!((error.code, error.span.start), (ErrorCode::ExpectedName, 20));
    }

    /// A column of an alias, named in DROP, RENAME and SET as in expressions.
    #[test]
    fn takes_an_aliass_column_in_lists() {
        assert_eq!(kept("FROM t AS x |> DROP x.a |> SELECT b"), [10.0, 20.0]);
        assert_eq!(kept("FROM t AS x |> RENAME x.a AS z |> SELECT z"), [1.0, 2.0]);
        assert_eq!(kept("FROM t AS x |> SET x.a = a * 3 |> SELECT a"), [3.0, 6.0]);
        assert_eq!(error("FROM t AS x |> DROP a |> SET x.a = 1"), (ErrorCode::UnknownColumn, 29));
    }

    /// `TRUE` and `FALSE` are 1 and 0, as comparisons make them.
    #[test]
    fn takes_true_and_false() {
        assert_eq!(kept("FROM t |> WHERE (a > 1) = TRUE |> SELECT a"), [2.0]);
        assert_eq!(kept("FROM t |> SELECT iif(FALSE, a, b) AS x"), [10.0, 20.0]);
    }

    #[test]
    fn computes_columns() {
        assert_eq!(kept("FROM t |> SELECT a + b AS c"), [11.0, 22.0]);
        assert_eq!(kept("FROM t |> EXTEND b - a * 2 AS c |> SELECT c"), [8.0, 16.0]);
        // Every item sees the scope before the stage.
        assert_eq!(kept("FROM t |> SET a = a * 10, b = a |> SELECT b"), [1.0, 2.0]);
        assert_eq!(kept("FROM t |> SET a = a * 10 |> SELECT a"), [10.0, 20.0]);
        // Integers widen to meet floats.
        assert_eq!(kept("FROM t |> SELECT f / a AS x"), [0.5, 1.25]);
        assert_eq!(kept("FROM t |> SELECT -a AS x, 7 AS y"), [-1.0, -2.0]);
        // `%` binds as `*` does, and takes the sign of its left side, as in SQLite.
        assert_eq!(kept("FROM t |> SELECT a + b % 3 AS x"), [2.0, 4.0]);
        assert_eq!(kept("FROM t |> SELECT -b % 3 AS x"), [-1.0, -2.0]);
        let smallest = kept("FROM t |> SELECT -9223372036854775808 AS x");
        assert_eq!(smallest, [-9_223_372_036_854_775_808.0; 2]);
        // Dividing by zero, or by NULL, is NULL.
        assert_eq!(kept("FROM t |> EXTEND b / (a - 1) AS x |> WHERE x IS NULL |> SELECT a"), [1.0]);
        assert_eq!(kept("FROM t |> EXTEND b % (a - 1) AS x |> WHERE x IS NULL |> SELECT a"), [1.0]);
        assert_eq!(kept("FROM t |> EXTEND a + NULL AS x |> WHERE x IS NULL |> SELECT a").len(), 2);
        // Comparisons, as 0 or 1, with a literal on either side, an integer
        // literal compared with a double as one, and NULL where either is.
        assert_eq!(kept("FROM t |> SELECT a > 1 AS x"), [0.0, 1.0]);
        assert_eq!(kept("FROM t |> SELECT 1 >= a AS x"), [1.0, 0.0]);
        assert_eq!(kept("FROM t |> SELECT b != a * 10 AS x"), [0.0, 0.0]);
        assert_eq!(kept("FROM t |> SELECT f > 2 AS x"), [0.0, 1.0]);
        assert_eq!(kept("FROM t |> SELECT 1 < f AS x"), [0.0, 1.0]);
        assert_eq!(kept("FROM t |> SELECT s < 'j' AS x"), [1.0, 1.0]);
        assert_eq!(kept("FROM t |> SELECT s = '' AS x"), [0.0, 1.0]);
        assert_eq!(kept("FROM n |> EXTEND x = 1 AS y |> WHERE y IS NULL |> SELECT x").len(), 1);
        assert_eq!(kept("FROM t |> EXTEND a > 1 AS big |> WHERE big = 1 |> SELECT a"), [2.0]);
        // Null tests, never null, and `LIKE`, null where its string is.
        assert_eq!(kept("FROM n |> SELECT x IS NULL AS y"), [0.0, 1.0]);
        assert_eq!(kept("FROM n |> SELECT x IS NOT NULL AS y"), [1.0, 0.0]);
        assert_eq!(kept("FROM t |> SELECT s LIKE 'it%' AS x"), [1.0, 0.0]);
        assert_eq!(kept("FROM t |> SELECT s LIKE '%' AS x"), [1.0, 1.0]);
        assert_eq!(kept("FROM t |> SELECT s LIKE '%t''s%' AS x"), [1.0, 0.0]);
        assert_eq!(kept("FROM t |> EXTEND s LIKE '%s' AS m |> WHERE m = 1 |> SELECT a"), [1.0]);
        let null = "FROM t |> EXTEND NULL LIKE 'x' AS y |> WHERE y IS NULL |> SELECT a";
        assert_eq!(kept(null).len(), 2);
        // `iif` and `coalesce`, of integers and strings, with conditions which
        // are doubles or null.
        assert_eq!(kept("FROM t |> SELECT iif(a > 1, b, a) AS x"), [1.0, 20.0]);
        assert_eq!(kept("FROM t |> SELECT iif(a = 1, s, '') AS x"), [4.0, 0.0]);
        assert_eq!(kept("FROM t |> SELECT iif(a = 2, s, 'xyz') AS x"), [3.0, 0.0]);
        assert_eq!(kept("FROM t |> SELECT iif(f, 1, 0) AS x"), [1.0, 1.0]);
        assert_eq!(kept("FROM n |> SELECT iif(x = 1, 1, 0) AS y"), [1.0, 0.0]);
        assert_eq!(kept("FROM n |> SELECT coalesce(x, 7) AS y"), [1.0, 7.0]);
        assert_eq!(kept("FROM n |> SELECT coalesce(x, NULL, 3) AS y"), [1.0, 3.0]);
        assert_eq!(kept("FROM n |> SELECT ifnull(x, 0) AS y"), [1.0, 0.0]);
        assert_eq!(kept("FROM t |> SELECT coalesce(a * 2, 0) AS x"), [2.0, 4.0]);
        // A double tested against a list of integers.
        assert_eq!(kept("FROM t |> EXTEND f * 2 AS d |> WHERE d IN (1, 3) |> SELECT a"), [1.0]);
        assert_eq!(kept("FROM t |> SELECT f * 2 IN (5) AS x"), [0.0, 1.0]);
        // An integer met with a double is taken as a double, as arithmetic
        // takes it.
        assert_eq!(kept("FROM t |> SELECT coalesce(f, 0) AS x"), [0.5, 2.5]);
        assert_eq!(kept("FROM t |> SELECT iif(a > 1, f, 0) AS x"), [0.0, 2.5]);
        assert_eq!(kept("FROM t |> SELECT f > a AS x"), [0.0, 1.0]);
        assert_eq!(kept("FROM t |> WHERE a < f |> SELECT a"), [2.0]);
        let groups = "FROM t |> EXTEND iif(a > 1, 'big', 'small') AS k |> AGGREGATE count(*) AS c GROUP BY k |> SELECT c";
        assert_eq!(kept(groups), [1.0, 1.0]);
        // `CASE`, as `iif`s.
        assert_eq!(kept("FROM t |> SELECT CASE WHEN a > 1 THEN b ELSE a END AS x"), [1.0, 20.0]);
        let no_else =
            "FROM t |> EXTEND CASE WHEN a > 1 THEN b END AS x |> WHERE x IS NULL |> SELECT a";
        assert_eq!(kept(no_else), [1.0]);
        let whens =
            "FROM t |> SELECT CASE WHEN a = 1 THEN 'one' WHEN a = 2 THEN 'three' ELSE '' END AS x";
        assert_eq!(kept(whens), [3.0, 5.0]);
        let subject = "FROM t |> SELECT CASE a WHEN 1 THEN 10 WHEN 2 THEN 20 END AS x";
        assert_eq!(kept(subject), [10.0, 20.0]);
        let nested = "FROM t |> SELECT CASE WHEN a = 1 THEN CASE WHEN b = 10 THEN s ELSE 'x' END ELSE 'yy' END AS x";
        assert_eq!(kept(nested), [4.0, 2.0]);
        assert_eq!(kept("FROM t |> SELECT case when a > 1 then 1 else 0 end AS x"), [0.0, 1.0]);
        // String literals, as lengths here, which later stages read.
        assert_eq!(kept("FROM t |> SELECT 'it''s' AS x"), [4.0, 4.0]);
        assert_eq!(kept("FROM t |> SELECT '' AS x"), [0.0, 0.0]);
        let grouped = "FROM t |> EXTEND 'ab' AS k |> WHERE k = 'ab' |> AGGREGATE count(*) AS c GROUP BY k |> SELECT c";
        assert_eq!(kept(grouped), [2.0]);
    }

    #[test]
    fn computes_arithmetic_in_branches() {
        // Integer arithmetic can be in any branch. An overflow fails the
        // query, though which branches are computed for which rows is
        // unspecified, so one may fail for a row that doesn't take it.
        let fails = |query: &str| {
            let catalog = catalog();
            let mut session = Session::new(pipit_testing::env());
            let prepared = prepare(&session, &catalog, query.as_bytes());
            prepared.run(&mut session).unwrap().next().err()
        };
        let overflow = Some(pipit_kernel::error::Error::Overflow);
        assert_eq!(fails("FROM t |> SELECT -(-9223372036854775808) AS x"), overflow);
        assert_eq!(kept("FROM t |> SELECT iif(a > 1, b * 2, 0) AS y"), [0.0, 40.0]);
        let second = "FROM t |> SELECT CASE WHEN a = 2 THEN 0 WHEN a + 1 > 2 THEN 1 END AS y";
        assert_eq!(kept(second), [f64::NEG_INFINITY, 0.0]);
        assert_eq!(kept("FROM t |> SELECT coalesce(a, a * 2) AS y"), [1.0, 2.0]);
        assert_eq!(fails("FROM t |> SELECT iif(a > 1, a * 9223372036854775807, 0) AS y"), overflow);
    }

    /// Found by fuzzing: three keys and no aggregate read leave records with
    /// no payload.
    #[test]
    fn groups_with_no_aggregate_read() {
        let query = "FROM t |> AGGREGATE count(*) AS g GROUP BY 1 AS x, 2 AS y, 3 AS z |> SELECT x";
        assert_eq!(kept(query), [1.0]);
    }

    #[test]
    fn limits_rows() {
        assert_eq!(kept("FROM t |> LIMIT 1 |> SELECT b"), [10.0]);
        assert_eq!(kept("FROM t |> LIMIT 5 OFFSET 1 |> SELECT b"), [20.0]);
        assert_eq!(kept("FROM t |> WHERE a > 1 |> LIMIT 0 |> SELECT b"), []);
    }

    #[test]
    fn aggregates_with_and_without_keys() {
        let count = (b"count(*)".to_vec(), [2.0].to_vec());
        let sum = (b"sum(b)".to_vec(), [30.0].to_vec());
        let least = (b"min(a)".to_vec(), [1.0].to_vec());
        assert_eq!(run("FROM t |> AGGREGATE count(*), SUM(b), min(a)"), [count, sum, least]);
        assert_eq!(run("FROM t |> AGGREGATE avg(b)"), [(b"avg(b)".to_vec(), [15.0].to_vec())]);
        // Doubles, of 0.5 and 2.5, without keys and in a group each.
        let doubles = "FROM t |> AGGREGATE sum(f), avg(f), min(f), max(f)";
        let values: StdVec<StdVec<f64>> = run(doubles).into_iter().map(|(_, v)| v).collect();
        assert_eq!(values, [[3.0], [1.5], [0.5], [2.5]]);
        let mut grouped = kept("FROM t |> AGGREGATE sum(f) AS x GROUP BY a |> SELECT x");
        grouped.sort_by(f64::total_cmp);
        assert_eq!(grouped, [0.5, 2.5]);
        // Of expressions, and by one, as if computed by an `EXTEND` first.
        let expressions = run("FROM t |> AGGREGATE sum(a + 1) AS x, max(f * 2) AS y");
        assert_eq!(expressions, [(b"x".to_vec(), [5.0].to_vec()), (b"y".to_vec(), [5.0].to_vec())]);
        let mut by = run("FROM t |> AGGREGATE sum(b) AS total GROUP BY a * 10 AS k");
        assert_eq!(by.remove(0).0, b"k");
        let mut totals = by.remove(0).1;
        totals.sort_by(f64::total_cmp);
        assert_eq!(totals, [10.0, 20.0]);
        let distinct = (b"count(DISTINCT a)".to_vec(), [2.0].to_vec());
        assert_eq!(run("FROM t |> AGGREGATE count(DISTINCT a)"), [distinct]);
        // Each `a` is a group, of one row; the keys come first.
        let mut groups = run("FROM t |> WHERE b > 10 |> AGGREGATE max(b) GROUP BY a");
        assert_eq!(groups.remove(0), (b"a".to_vec(), [2.0].to_vec()));
        assert_eq!(groups, [(b"max(b)".to_vec(), [20.0].to_vec())]);
        let aliased = run("FROM t |> AGGREGATE count(*) AS n, sum(b) AS total GROUP BY a AS k");
        let names: StdVec<&[u8]> = aliased.iter().map(|(name, _)| name.as_slice()).collect();
        assert_eq!(names, [b"k".as_slice(), b"n", b"total"]);
        let mut keys = kept("FROM t |> AGGREGATE count(*) GROUP BY a |> SELECT a");
        keys.sort_by(f64::total_cmp);
        assert_eq!(keys, [1.0, 2.0]);
        // Counts of any type, distinct or not.
        let counts =
            run("FROM t |> AGGREGATE count(s), count(DISTINCT s), count(f), count(DISTINCT f)");
        assert!(counts.iter().all(|(_, values)| values == &[2.0]));
        assert_eq!(
            kept(
                "FROM t |> SELECT s, a |> CROSS JOIN (FROM t |> SELECT s AS u) |> AGGREGATE count(DISTINCT u) AS n GROUP BY a |> SELECT n"
            ),
            [2.0, 2.0]
        );
        let doubles = run("FROM t |> AGGREGATE count(*) GROUP BY f");
        assert_eq!(doubles[0], (b"f".to_vec(), [0.5, 2.5].to_vec()));
        // Only keys, which leaves each key's distinct values.
        assert_eq!(
            kept("FROM t |> CROSS JOIN (FROM t |> SELECT a AS x) |> AGGREGATE GROUP BY a"),
            [1.0, 2.0]
        );
        // A computed key or argument is named as it's written.
        let computed = run("FROM t |> AGGREGATE sum(a + 1) GROUP BY b * 2");
        assert_eq!(computed[0], (b"b * 2".to_vec(), [20.0, 40.0].to_vec()));
        assert_eq!(computed[1], (b"sum(a + 1)".to_vec(), [2.0, 3.0].to_vec()));
        let nested =
            run("FROM t |> AGGREGATE sum((a + 1) * 2), count(DISTINCT a % 2) GROUP BY a + b, b");
        let names: StdVec<&[u8]> = nested.iter().map(|(name, _)| name.as_slice()).collect();
        assert_eq!(
            names,
            [b"a + b".as_slice(), b"b", b"sum((a + 1) * 2)", b"count(DISTINCT a % 2)"]
        );
        // Comments and parentheses around it are its own; one after it isn't.
        let case = "FROM t |> AGGREGATE COUNT(*) GROUP BY (CASE WHEN a > 1 THEN 1 ELSE 0 END) -- k";
        let names: StdVec<_> = run(case).into_iter().map(|(name, _)| name).collect();
        assert_eq!(names, [b"(CASE WHEN a > 1 THEN 1 ELSE 0 END)".to_vec(), b"count(*)".to_vec()]);
        // A string key, shown as its length.
        let strings = run("FROM t |> AGGREGATE count(*) GROUP BY s");
        let s = (b"s".to_vec(), [4.0, 0.0].to_vec());
        assert_eq!(strings, [s, (b"count(*)".to_vec(), [1.0, 1.0].to_vec())]);
        // The empty string is the least.
        let extremes = run("FROM t |> AGGREGATE min(s), max(DISTINCT s)");
        let least = (b"min(s)".to_vec(), [0.0].to_vec());
        assert_eq!(extremes, [least, (b"max(DISTINCT s)".to_vec(), [4.0].to_vec())]);
    }

    #[test]
    fn calls_functions_from_the_registry() {
        assert_eq!(kept("FROM t |> SELECT half(f) AS x"), [0.25, 1.25]);
        assert_eq!(kept("FROM t |> SELECT half(a) AS x"), [0.5, 1.0]);
        let total = format!("FROM t |> SELECT total({}) AS x", ["f"; 20].join(", "));
        assert_eq!(kept(&total), [10.0, 50.0]);
        let null = "FROM t |> EXTEND half(NULL) AS x |> WHERE x IS NULL |> SELECT a";
        assert_eq!(kept(null), [1.0, 2.0]);
    }

    #[test]
    fn reads_id_columns_stored_as_sequences() {
        // A filter takes the sequence; everything else, flat values.
        assert_eq!(kept("FROM ids |> WHERE id > 10 |> SELECT v"), [2.0, 3.0]);
        assert_eq!(kept("FROM ids |> WHERE id = 11 OR id IS NULL |> SELECT id"), [11.0]);
        // An `OR` whose first side keeps most, as a range of the sequence.
        assert_eq!(kept("FROM ids |> WHERE id < 12 OR v = 3 |> SELECT id"), [10.0, 11.0, 12.0]);
        assert_eq!(kept("FROM ids |> SELECT id + 1 AS x"), [11.0, 12.0, 13.0]);
        assert_eq!(kept("FROM ids |> AGGREGATE sum(id)"), [33.0]);
    }

    #[test]
    fn orders_rows() {
        assert_eq!(kept("FROM t |> ORDER BY a DESC |> SELECT b"), [20.0, 10.0]);
        assert_eq!(kept("FROM t |> ORDER BY f |> SELECT s"), [4.0, 0.0]);
        assert_eq!(kept("FROM t |> ORDER BY s |> SELECT a"), [2.0, 1.0]);
        // `ids`' bounds of `id`, known without reading it.
        let extremes = run("FROM ids |> AGGREGATE min(id), max(id)");
        assert_eq!((extremes[0].1[0], extremes[1].1[0]), (10.0, 12.0));
        // `ids`' `id`s, a sequence, are tested by the rows of those listed,
        // or with more listed than rows, each row's in the list's set.
        assert_eq!(kept("FROM ids |> WHERE id IN (11, 99, -5) |> SELECT id"), [11.0]);
        assert_eq!(kept("FROM ids |> WHERE NOT id IN (11, 12) |> SELECT id"), [10.0]);
        let many = (20..36).map(|i: i32| format!("{i}")).collect::<StdVec<_>>().join(", ");
        let many = format!("FROM ids |> WHERE id IN (12, {many}) |> SELECT id");
        assert_eq!(kept(&many), [12.0]);
        // `ids` is in order of `id`, which needs no sort, but still can be.
        assert_eq!(kept("FROM ids |> ORDER BY id |> SELECT id"), [10.0, 11.0, 12.0]);
        assert_eq!(kept("FROM ids |> ORDER BY id DESC |> LIMIT 2 |> SELECT id"), [12.0, 11.0]);
        // A key computed, which isn't output.
        assert_eq!(kept("FROM t |> ORDER BY -a |> SELECT a"), [2.0, 1.0]);
        assert_eq!(kept("FROM t |> ORDER BY b - a DESC, a |> SELECT a"), [2.0, 1.0]);
        assert_eq!(run("FROM t |> ORDER BY a * 2 DESC").len(), 4);
        assert_eq!(kept("FROM t |> ORDER BY 1 DESC |> SELECT b"), [20.0, 10.0]);
        assert_eq!(kept("FROM t |> SELECT b, a |> ORDER BY 2 DESC |> SELECT a"), [2.0, 1.0]);
        let top = "FROM t |> AGGREGATE count(*) AS n GROUP BY b |> ORDER BY b DESC |> LIMIT 1";
        assert_eq!(run(top)[0].1, [20.0]);
        // `NULLS FIRST` and `NULLS LAST`, for both full sort and top-k.
        let nullable = "FROM ids |> EXTEND CASE WHEN id = 11 THEN NULL ELSE id END AS x";
        assert_eq!(
            kept(&format!("{nullable} |> ORDER BY x ASC NULLS FIRST |> SELECT id")),
            [11.0, 10.0, 12.0]
        );
        assert_eq!(
            kept(&format!("{nullable} |> ORDER BY x ASC NULLS LAST |> SELECT id")),
            [10.0, 12.0, 11.0]
        );
        assert_eq!(
            kept(&format!("{nullable} |> ORDER BY x DESC NULLS FIRST |> SELECT id")),
            [11.0, 12.0, 10.0]
        );
        assert_eq!(
            kept(&format!("{nullable} |> ORDER BY x DESC NULLS LAST |> SELECT id")),
            [12.0, 10.0, 11.0]
        );
        assert_eq!(
            kept(&format!("{nullable} |> ORDER BY x ASC NULLS LAST |> LIMIT 2 |> SELECT id")),
            [10.0, 12.0]
        );
        assert_eq!(
            kept(&format!("{nullable} |> ORDER BY x DESC NULLS FIRST |> LIMIT 2 |> SELECT id")),
            [11.0, 12.0]
        );
        let nullable_s = "FROM ids |> EXTEND CASE WHEN id = 11 THEN NULL WHEN id = 10 THEN 'a' ELSE 'b' END AS x";
        assert_eq!(
            kept(&format!("{nullable_s} |> ORDER BY x ASC NULLS LAST |> LIMIT 2 |> SELECT id")),
            [10.0, 12.0]
        );
        assert_eq!(
            kept(&format!("{nullable_s} |> ORDER BY x DESC NULLS FIRST |> LIMIT 2 |> SELECT id")),
            [11.0, 12.0]
        );
    }

    #[test]
    fn reports_what_expressions_cant_compute() {
        assert_eq!(
            error("FROM t |> SELECT CASE WHEN a THEN 1 AS x"),
            (ErrorCode::ExpectedWord, 36)
        );
        assert_eq!(error("FROM t |> SELECT CASE END AS x"), (ErrorCode::ExpectedExpression, 22));
        assert_eq!(error("FROM t |> SELECT CASE a THEN 1 END AS x"), (ErrorCode::ExpectedWord, 24));
        assert_eq!(error("FROM t |> SELECT s = 1 AS x"), (ErrorCode::ExpectedOneKind, 17));
        assert_eq!(error("FROM t |> SELECT a LIKE 'x' AS y"), (ErrorCode::ExpectedString, 17));
        assert_eq!(error("FROM t |> SELECT iif(a, 1) AS y"), (ErrorCode::ArgumentCount, 17));
        assert_eq!(error("FROM t |> SELECT coalesce(a) AS y"), (ErrorCode::ArgumentCount, 17));
        assert_eq!(error("FROM t |> SELECT iif(s, 1, 0) AS y"), (ErrorCode::NumberCondition, 17));
        assert_eq!(error("FROM t |> SELECT reverse(s) AS y"), (ErrorCode::UnknownFunction, 17));
        assert_eq!(error("FROM t |> SELECT half(s) AS y"), (ErrorCode::ArgumentType, 17));
        assert_eq!(error("FROM t |> SELECT half(a, b) AS y"), (ErrorCode::ArgumentCount, 17));
        assert_eq!(error("FROM t |> SELECT s LIKE s AS y"), (ErrorCode::Unsupported, 24));
        let inexact = "FROM t |> SELECT f = 9007199254740993 AS x";
        assert_eq!(error(inexact), (ErrorCode::Unsupported, 17));
    }

    #[test]
    fn runs_long_chains_of_stages() {
        // A filter can't move below a limit, so each stays a node.
        let limits = |n: usize| format!("FROM t{}", " |> LIMIT 9 |> WHERE a > 1".repeat(n));
        // Two nodes a stage pair, under a projection and over a scan.
        let deepest = (pipit_kernel::settings::PLAN_DEPTH_MAX - 2) / 2;
        assert_eq!(kept(&format!("{} |> SELECT a", limits(deepest))), [2.0]);
        let deep = limits(pipit_kernel::settings::PLAN_DEPTH_MAX);
        let catalog = catalog();
        let query = compile(pipit_testing::env(), &REGISTRY, &catalog, deep.as_bytes()).unwrap();
        let prepared = Session::new(pipit_testing::env()).prepare(query);
        assert_eq!(prepared.err(), Some(pipit_kernel::error::Error::TooDeep));
    }

    #[test]
    fn reports_what_it_cant_compile() {
        assert_eq!(error("FROM u"), (ErrorCode::UnknownTable, 5));
        // Conditions a predicate can't test are typed as expressions.
        assert_eq!(error("FROM t |> WHERE a = 'x'"), (ErrorCode::ExpectedOneKind, 16));
        assert_eq!(error("FROM t |> WHERE s > 1"), (ErrorCode::ExpectedOneKind, 16));
        assert_eq!(error("FROM t |> WHERE a LIKE 'x'"), (ErrorCode::ExpectedString, 16));
        assert_eq!(kept("FROM t |> WHERE a + 1 IS NULL |> SELECT a"), []);
        assert_eq!(error("FROM t |> SELECT c"), (ErrorCode::UnknownColumn, 17));
        assert_eq!(run("FROM t |> SELECT a, b, a").len(), 3);
        assert_eq!(error("FROM t |> SELECT a, b, a |> SELECT A"), (ErrorCode::AmbiguousColumn, 35));
        assert_eq!(error("FROM dup"), (ErrorCode::DuplicateColumn, 5));
        assert_eq!(error("FROM t |> DROP a, A"), (ErrorCode::ListedTwice, 18));
        assert_eq!(error("FROM t |> DROP c"), (ErrorCode::UnknownColumn, 15));
        assert_eq!(error("FROM t |> DROP a, b, f, s"), (ErrorCode::NoColumnsLeft, 15));
        assert_eq!(error("FROM t |> RENAME a AS b, A AS c"), (ErrorCode::ListedTwice, 25));
        assert_eq!(error("FROM t |> SET a = s + 1"), (ErrorCode::ExpectedNumber, 18));
        assert_eq!(error("FROM t |> EXTEND a |> SELECT a"), (ErrorCode::AmbiguousColumn, 29));
        assert_eq!(error("FROM t |> LIMIT a"), (ErrorCode::UnknownColumn, 16));
        assert_eq!(error("FROM t |> LIMIT 1 OFFSET 1, 2"), (ErrorCode::Unsupported, 28));
        assert_eq!(error("FROM t |> SELECT b |> SELECT a"), (ErrorCode::UnknownColumn, 29));
        assert_eq!(error("FROM t |> SELECT a + 1"), (ErrorCode::ExpectedName, 17));
        assert_eq!(error("FROM t |> EXTEND NULL - s AS x"), (ErrorCode::ExpectedNumber, 17));
        assert_eq!(error("FROM t |> EXTEND f % 2 AS x"), (ErrorCode::ExpectedInteger, 17));
        assert_eq!(error("FROM t |> SELECT count(a) AS x"), (ErrorCode::Unsupported, 17));
        assert_eq!(
            error("FROM t |> SELECT coalesce(a, s) AS y"),
            (ErrorCode::ChoicesOfOneType, 17)
        );
        assert_eq!(error("FROM t |> SELECT 'x' + 1 AS x"), (ErrorCode::ExpectedNumber, 17));
        assert_eq!(error("FROM t |> SELECT -'x' AS x"), (ErrorCode::ExpectedNumber, 18));
        assert_eq!(
            error("FROM t |> WHERE f IN (0.5, 9007199254740993)"),
            (ErrorCode::Unsupported, 27)
        );
        assert_eq!(
            error("FROM t |> SELECT 9223372036854775808 AS x"),
            (ErrorCode::NumberTooLarge, 17)
        );
        // A chain of operators is as deep as it is long.
        let chain = |n| format!("FROM t |> SELECT a{} AS x", " + a".repeat(n));
        let deepest = chain(crate::parser::NESTING_MAX - 1);
        assert!(compile(pipit_testing::env(), &REGISTRY, &catalog(), deepest.as_bytes()).is_ok());
        assert_eq!(error(&chain(crate::parser::NESTING_MAX)), (ErrorCode::NestingTooDeep, 17));
        assert_eq!(error("FROM t |> WHERE c > 1"), (ErrorCode::UnknownColumn, 16));
        // Computed, as a predicate can't test them.
        assert_eq!(kept("FROM t |> WHERE a > b |> SELECT a"), []);
        assert_eq!(kept("FROM t |> WHERE a + 1 > 2 |> SELECT a"), [2.0]);
        assert_eq!(kept("FROM t |> WHERE a |> SELECT a"), [1.0, 2.0]);
        assert_eq!(error("FROM t |> WHERE f > 9007199254740993"), (ErrorCode::Unsupported, 16));
        assert_eq!(
            error("FROM t |> WHERE a > 9223372036854775808"),
            (ErrorCode::NumberTooLarge, 20)
        );
        // As wide as nesting and the tree allow: an `OR` of comparisons nests
        // as deep as it has terms, of four nodes each.
        let room = crate::ast::BLOCK_NODES * crate::ast::BLOCK_SLOTS / 8;
        let terms = (crate::parser::NESTING_MAX - 1).min(room);
        let wide = (0..terms).map(|i| format!("a = {i}")).collect::<StdVec<_>>().join(" OR ");
        assert_eq!(kept(&format!("FROM t |> WHERE {wide} |> SELECT a")), [1.0, 2.0]);
        // As `a = 'a'` is.
        assert_eq!(error("FROM t |> WHERE s IN ('a', 1)"), (ErrorCode::ExpectedOneKind, 27));
        assert_eq!(error("FROM t |> WHERE a IN ('a')"), (ErrorCode::ExpectedOneKind, 16));
        assert_eq!(error("FROM t |> AGGREGATE median(a)"), (ErrorCode::UnknownFunction, 20));
        assert_eq!(error("FROM t |> ORDER BY 0"), (ErrorCode::UnknownColumn, 19));
        assert_eq!(error("FROM t |> ORDER BY 5"), (ErrorCode::UnknownColumn, 19));
        assert_eq!(error("FROM t |> AGGREGATE sum(s)"), (ErrorCode::Unsupported, 20));
        assert_eq!(error("FROM t |> AGGREGATE count(DISTINCT *)"), (ErrorCode::Unsupported, 20));
        assert_eq!(error("FROM t |> WHERE DISTINCT a"), (ErrorCode::ExpectedExpression, 16));
    }

    /// How many columns `query`'s batches have once optimized, and its
    /// result column's values.
    fn optimized(query: &str) -> (u32, StdVec<i64>) {
        let catalog = catalog();
        let mut session = Session::new(pipit_testing::env());
        let prepared = prepare(&session, &catalog, query.as_bytes());
        let mut rows = prepared.run(&mut session).unwrap();
        let batch = rows.next().unwrap().unwrap();
        let values = batch.column(prepared.columns()[0].position).int64s().to_vec();
        (batch.column_count(), values)
    }

    #[test]
    fn reads_only_the_columns_selected() {
        assert_eq!(optimized("FROM t |> SELECT b"), (1, [10, 20].to_vec()));
        // Only `b` is read, and only `d` computed.
        let computed = "FROM t |> EXTEND a + 1 AS c, b * 2 AS d |> SELECT d";
        assert_eq!(optimized(computed), (2, [20, 40].to_vec()));
    }

    #[test]
    fn select_star_keeps_every_column() {
        let catalog = catalog();
        let session = Session::new(pipit_testing::env());
        let prepared = prepare(&session, &catalog, b"FROM t |> SELECT *");
        let names: StdVec<&str> = prepared.columns().iter().map(|&c| prepared.name(c)).collect();
        assert_eq!(names, ["a", "b", "f", "s"]);
        let prepared = prepare(&session, &catalog, b"FROM t |> SELECT *, a + 1 AS c");
        let names: StdVec<&str> = prepared.columns().iter().map(|&c| prepared.name(c)).collect();
        assert_eq!(names, ["a", "b", "f", "s", "c"]);
        assert_eq!(error("FROM t |> SELECT * AS x"), (ErrorCode::Unsupported, 17));
        assert_eq!(error("FROM t |> EXTEND *"), (ErrorCode::ExpectedName, 17));
    }

    #[test]
    fn limits_by_constant_expressions() {
        let kept = |query: &str| {
            let catalog = catalog();
            let mut session = Session::new(pipit_testing::env());
            let prepared = prepare(&session, &catalog, query.as_bytes());
            let mut rows = prepared.run(&mut session).unwrap();
            let mut out = StdVec::new();
            while let Some(batch) = rows.next().unwrap() {
                let col = batch.column(prepared.columns()[0].position);
                for i in 0..batch.selection().len() {
                    out.push(col.int64s()[batch.selection().kept().row(i) as usize]);
                }
            }
            out
        };
        let run_err = |query: &str| {
            let catalog = catalog();
            let mut session = Session::new(pipit_testing::env());
            let prepared = prepare(&session, &catalog, query.as_bytes());
            let mut rows = prepared.run(&mut session).unwrap();
            loop {
                match rows.next() {
                    Ok(Some(_)) => {}
                    Ok(None) => return None,
                    Err(e) => return Some(e),
                }
            }
        };

        assert_eq!(kept("FROM t |> LIMIT 1 + 0 |> SELECT a"), [1]);
        assert_eq!(kept("FROM t |> LIMIT 1 + 1 OFFSET 2 - 1 |> SELECT a"), [2]);
        assert_eq!(kept("FROM t |> LIMIT 1 - 1 |> SELECT a"), []);
        // NULL limit keeps all rows; NULL offset skips 0 rows (matches DuckDB).
        assert_eq!(kept("FROM t |> LIMIT NULL |> SELECT a"), [1, 2]);
        assert_eq!(kept("FROM t |> LIMIT 1 OFFSET NULL |> SELECT a"), [1]);
        // Uncorrelated scalar subquery in LIMIT (and empty subquery -> NULL -> all rows).
        assert_eq!(
            kept("FROM t |> LIMIT (FROM t |> AGGREGATE count(*) AS n) - 1 |> SELECT a"),
            [1]
        );
        assert_eq!(
            kept("FROM t |> LIMIT (FROM t |> WHERE a > 99 |> SELECT a) |> SELECT a"),
            [1, 2],
        );
        // Negative limit/offset fails with NegativeLimit.
        assert_eq!(
            run_err("FROM t |> LIMIT -1 |> SELECT a"),
            Some(pipit_kernel::error::Error::NegativeLimit),
        );
        assert_eq!(
            run_err("FROM t |> WHERE a > 99 |> LIMIT -1 |> SELECT a"),
            Some(pipit_kernel::error::Error::NegativeLimit),
        );
        assert_eq!(
            run_err("FROM t |> LIMIT 1 OFFSET -1 |> SELECT a"),
            Some(pipit_kernel::error::Error::NegativeLimit),
        );
        // Naming an outer column or non-integer expression is rejected at compile time.
        assert_eq!(error("FROM t |> LIMIT a"), (ErrorCode::UnknownColumn, 16));
        assert_eq!(error("FROM t |> LIMIT 'x'"), (ErrorCode::ExpectedInteger, 16));
    }

    #[test]
    fn unions_rows() {
        let kept = |query: &str| {
            let catalog = catalog();
            let mut session = Session::new(pipit_testing::env());
            let prepared = prepare(&session, &catalog, query.as_bytes());
            let mut rows = prepared.run(&mut session).unwrap();
            let mut out = StdVec::new();
            while let Some(batch) = rows.next().unwrap() {
                let col = batch.column(prepared.columns()[0].position);
                for i in 0..batch.selection().len() {
                    out.push(col.int64s()[batch.selection().kept().row(i) as usize]);
                }
            }
            out
        };
        assert_eq!(kept("FROM t |> SELECT a |> UNION ALL (FROM t |> SELECT b)"), [1, 2, 10, 20]);
        assert_eq!(
            kept(
                "FROM t |> SELECT a |> UNION ALL (FROM t |> SELECT b), (FROM t |> SELECT a + 100 AS x)"
            ),
            [1, 2, 10, 20, 101, 102],
        );
        // Output keeps left column name; downstream WHERE/ORDER BY/LIMIT/AGGREGATE work.
        assert_eq!(
            kept(
                "FROM t |> SELECT a |> UNION ALL (FROM t |> SELECT b) |> WHERE a >= 2 |> ORDER BY a DESC |> LIMIT 2"
            ),
            [20, 10],
        );
        // Empty branch + 0-column count(*) pruning + join inside a branch.
        assert_eq!(
            kept(
                "FROM t |> SELECT a |> UNION ALL (FROM t |> WHERE a > 99 |> SELECT a) |> AGGREGATE count(*) AS n"
            ),
            [2],
        );
        assert_eq!(
            kept(
                "FROM t |> SELECT a |> UNION ALL (FROM t |> JOIN t AS u ON t.a = u.a |> SELECT t.b)"
            ),
            [1, 2, 10, 20],
        );
        // Mixed Int64 and Float64 promotes to Float64.
        let catalog = catalog();
        let mut session = Session::new(pipit_testing::env());
        let prepared =
            prepare(&session, &catalog, b"FROM t |> SELECT a |> UNION ALL (FROM t |> SELECT f)");
        assert!(prepared.columns()[0].data_type == DataType::Float64);
        assert_eq!(prepared.name(prepared.columns()[0]), "a");
        let mut rows = prepared.run(&mut session).unwrap();
        let mut floats = StdVec::new();
        while let Some(batch) = rows.next().unwrap() {
            let col = batch.column(prepared.columns()[0].position);
            for i in 0..batch.selection().len() {
                floats.push(col.float64s()[batch.selection().kept().row(i) as usize]);
            }
        }
        assert_eq!(floats, [1.0, 2.0, 0.5, 2.5]);
        // Errors: column count mismatch, incompatible types, unparenthesized source.
        assert_eq!(
            error("FROM t |> SELECT a |> UNION ALL (FROM t |> SELECT a, b)"),
            (ErrorCode::ColumnCount, 38),
        );
        assert_eq!(
            error("FROM t |> SELECT a |> UNION ALL (FROM t |> SELECT s)"),
            (ErrorCode::ExpectedOneKind, 38),
        );
        assert_eq!(error("FROM t |> UNION ALL t"), (ErrorCode::ExpectedToken, 20));
    }

    #[test]
    fn set_ops_distinct() {
        let kept = |query: &str| {
            let catalog = catalog();
            let mut session = Session::new(pipit_testing::env());
            let prepared = prepare(&session, &catalog, query.as_bytes());
            let mut rows = prepared.run(&mut session).unwrap();
            let mut out = StdVec::new();
            while let Some(batch) = rows.next().unwrap() {
                let col = batch.column(prepared.columns()[0].position);
                for i in 0..batch.selection().len() {
                    out.push(col.int64s()[batch.selection().kept().row(i) as usize]);
                }
            }
            out
        };
        assert_eq!(
            kept(
                "FROM t |> SELECT a |> UNION DISTINCT (FROM t |> SELECT a), (FROM t |> SELECT b) |> ORDER BY a"
            ),
            [1, 2, 10, 20],
        );
        assert_eq!(
            kept(
                "FROM t |> SELECT a |> INTERSECT DISTINCT (FROM t |> WHERE a = 2 |> SELECT a) |> ORDER BY a"
            ),
            [2],
        );
        assert_eq!(
            kept(
                "FROM t |> SELECT a |> EXCEPT DISTINCT (FROM t |> WHERE a = 1 |> SELECT a) |> ORDER BY a"
            ),
            [2],
        );
        // NULL equals NULL in INTERSECT DISTINCT and EXCEPT DISTINCT.
        assert_eq!(
            kept(
                "FROM t |> SELECT NULL AS a |> INTERSECT DISTINCT (FROM t |> SELECT NULL AS a) |> AGGREGATE count(*) AS n"
            ),
            [1],
        );
        assert_eq!(
            kept(
                "FROM t |> SELECT NULL AS a |> EXCEPT DISTINCT (FROM t |> SELECT NULL AS a) |> AGGREGATE count(*) AS n"
            ),
            [0],
        );
        assert_eq!(error("FROM t |> UNION (FROM t)"), (ErrorCode::UnexpectedToken, 16));
    }
}
