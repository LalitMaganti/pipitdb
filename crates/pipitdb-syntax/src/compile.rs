//! `compile`: PipeSQL text to a `LogicalPlan`, finding tables in a `Catalog`.
//! Each stage's rule compiles it, so a stage an extension adds compiles
//! the same way.

use pipit_kernel::batch::{ColumnView, DataType, EvalContext, Selection};
use pipit_kernel::containers::Name;
use pipit_kernel::containers::{SmallVec, SpillVec};
use pipit_kernel::function::{Aggregate, AggregateInfo, DynAggregate, DynFunction, Function};
use pipit_kernel::memory::AllocError;
use pipit_kernel::memory::Env;
use pipit_kernel::memory::ScopedAllocator;
pub use pipit_kernel::query::Named;
use pipit_kernel::query::{
    Binary, Builder, Column, CteId, Expr, Extension, JoinKind, Joining, Nulls, Order,
    PLAN_NODES_MAX, Query, Relation, SMALL_VEC_MAX,
};
use pipit_kernel::table::{Catalog, DynScannable};

pub use crate::aggregate::{
    GroupKey, aggregate, collect_post_agg, compile_aggregate_call, compute_group_key,
    count_aggregates, has_aggregate,
};
use crate::ast::{Ast, CteMaterialization, Node, Tag};
use crate::error::{Error, ErrorCode, Span};
use crate::expression::{compile_expr, finish_expr};
use crate::keywords::{hash, same_word};
use crate::parser::{QUERIES_NESTED_MAX, parse_next_query, parse_query};
use crate::registry::Registry;
pub use crate::window::compile_windows;

/// Which set operation combines two relations.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SetOp {
    /// Concatenates rows from both sides without deduplication.
    UnionAll,
    /// Keeps distinct rows present on both sides.
    Intersect,
    /// Keeps distinct rows present only on the left side.
    Except,
}

/// What a query reads rows from, compiled: its rows, and its columns, by
/// name.
pub struct Scanned<'q, 'c> {
    pub rows: Relation,
    pub columns: &'q mut SmallVec<Named>,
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

/// The most `WITH` entries a query can define across all scopes.
const CTES_MAX: usize = 64;

/// One `WITH` entry in a [`CteStack`].
struct CteEntry {
    /// The CTE's name node.
    name: Node,
    /// The CTE's `Query` body.
    query: Node,
    /// Index of the previous CTE visible in this CTE's lexical scope.
    prev: Option<u32>,
    /// Whether the CTE is referenced more than once.
    shared: bool,
    /// Explicit `AS [NOT] MATERIALIZED` hint, if any.
    materialization: CteMaterialization,
    /// Once materialized as a shared CTE: `(cte_id, name_start, name_len)`.
    compiled: Option<(CteId, usize, usize)>,
}

/// Lexically scoped `WITH` entries, forming a parent-linked active stack so
/// lazily compiled outer CTEs see only the entries defined before them.
struct CteStack<'q> {
    /// All entries pushed so far.
    entries: &'q mut SmallVec<CteEntry>,
    /// Innermost entry currently in scope, if any.
    active: Option<u32>,
    /// Column names of materialized shared CTEs, concatenated.
    names: &'q mut SmallVec<Name>,
}

impl<'q> CteStack<'q> {
    fn new(scoped: &'q ScopedAllocator<'q>) -> Result<CteStack<'q>, AllocError> {
        Ok(CteStack {
            entries: SmallVec::new_in(scoped, CTES_MAX)?,
            active: None,
            names: SmallVec::new_in(scoped, SMALL_VEC_MAX)?,
        })
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn mark(&self) -> Option<u32> {
        self.active
    }

    fn restore(&mut self, mark: Option<u32>) {
        self.active = mark;
    }

    /// Switches the active scope to the entries defined before `idx`, returning
    /// the previous active mark to restore afterwards.
    fn enter(&mut self, idx: u32) -> Option<u32> {
        let prev = at!(self.entries, idx as usize).prev;
        core::mem::replace(&mut self.active, prev)
    }

    fn push(
        &mut self,
        name: Node,
        query: Node,
        shared: bool,
        materialization: CteMaterialization,
    ) -> Result<(), AllocError> {
        #[expect(clippy::cast_possible_truncation, reason = "at most `CTES_MAX`")]
        let idx = self.entries.len() as u32;
        self.entries.push(CteEntry {
            name,
            query,
            prev: self.active,
            shared,
            materialization,
            compiled: None,
        })?;
        self.active = Some(idx);
        Ok(())
    }

    fn find(&self, source: &[u8], text: &[u8]) -> Option<u32> {
        let mut cur = self.active;
        while let Some(idx) = cur {
            let entry = at!(self.entries, idx as usize);
            let span = entry.name.span();
            let entry_text = at!(source, span.start as usize..(span.start + span.len) as usize);
            if same_word(entry_text, text) {
                return Some(idx);
            }
            cur = entry.prev;
        }
        None
    }

    fn entry(&self, idx: u32) -> &CteEntry {
        at!(self.entries, idx as usize)
    }

    fn record_compiled(
        &mut self,
        idx: u32,
        cte_id: CteId,
        columns: &[Named],
    ) -> Result<(CteId, usize, usize), AllocError> {
        let name_start = self.names.len();
        for &named in columns {
            self.names.push(named.name)?;
        }
        let compiled = (cte_id, name_start, columns.len());
        at_mut!(self.entries, idx as usize).compiled = Some(compiled);
        Ok(compiled)
    }

    fn names(&self, start: usize, len: usize) -> &[Name] {
        at!(self.names, start..start + len)
    }
}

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
    /// Temporary planning allocations, freed when compilation finishes.
    scoped: &'q ScopedAllocator<'q>,
    /// What builds the query.
    pub builder: Builder<'c>,
    /// The rows the stages so far make, once `FROM` has made some.
    rows: Option<Relation>,
    /// The columns the stages so far make, by name.
    pub scope: &'q mut SmallVec<Named>,
    /// The aliases `t.x` can name columns by.
    aliases: SpillVec<'q, TableAlias<'c>, ALIASES_INLINE>,
    /// The columns of `aliases`, each alias's after the one before's.
    alias_columns: &'q mut SmallVec<Named>,
    /// The first of `aliases` the query being compiled has: those before are
    /// the queries' it's within, which it can't name.
    aliases_start: usize,
    /// When true, `find_column` rejects all column references (used by
    /// [`Compiler::without_columns`]).
    scope_hidden: bool,
    /// When true, `JOIN ... USING (...)` keeps left columns in their original
    /// order (SQL semantics) rather than moving joined keys first (PipeSQL).
    pub using_preserve_left: bool,
    /// Lexically scoped `WITH` entries.
    ctes: CteStack<'q>,
    /// How many queries are being compiled, each within the last.
    depth: usize,
    /// How deep the expression a subquery being compiled is in nests: its
    /// own expressions nest from there, so all of them take no more stack
    /// than one expression can.
    pub(crate) expr_depth: usize,
    /// AST nodes mapped directly to pre-computed columns (such as aggregates
    /// and group keys during post-aggregate compilation).
    pub substitutions: &'q mut SmallVec<(Node, Column)>,
}

impl<'q, 'c> Compiler<'q, 'c> {
    /// Whether the parsed AST contains any `OVER (...)` window expression.
    pub(crate) fn has_window(&self) -> bool {
        self.ast.has_window()
    }

    /// The rows the stages so far make, which the next stage reads.
    pub fn rows(&mut self) -> Relation {
        let Some(rows) = self.rows.take() else { failed!() };
        rows
    }

    /// What query-lifetime allocations (such as bound functions) allocate from.
    pub fn env(&self) -> &'q Env {
        self.env
    }

    /// Whether the stages so far make rows the next stage hasn't taken.
    pub(crate) fn has_rows(&self) -> bool {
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
    pub fn string_literal(&self, node: Node) -> Result<Option<&'q [u8]>, Error> {
        if node.tag() != Tag::String {
            return Ok(None);
        }
        Ok(Some(crate::expression::unquoted(self, node)?))
    }

    /// The stages and functions queries can use.
    pub fn registry(&self) -> &'q Registry {
        self.registry
    }

    /// Allocates a function instance that lives with the compiled query.
    pub fn function<F: Function + 'static>(&self, function: F) -> Result<DynFunction, AllocError> {
        DynFunction::new(self.env, function)
    }

    /// Copies `bytes` into an owned buffer that lives with the compiled query
    /// (for function bindings such as regex replacements).
    pub fn copy_bytes(&self, bytes: &[u8]) -> Result<SmallVec<u8>, AllocError> {
        SmallVec::from_slice(self.env, bytes)
    }

    /// Temporary planning allocations, freed when compilation finishes.
    pub fn scoped(&self) -> &'q ScopedAllocator<'q> {
        self.scoped
    }

    /// Whether two of `columns` have one name, ignoring case: a relation's
    /// columns must each have their own, as in Perfetto. Each is put in a
    /// table by its hash, so only names of one slot are compared.
    #[inline(never)]
    fn repeats_a_name(&self, columns: &[Named]) -> Result<bool, Error> {
        let names = self.builder.names();
        let mask = (columns.len() * 2).next_power_of_two() - 1;
        // Each slot holds one more than a column's index, or 0 if empty.
        let slots = self.scoped.slice_zeroed::<u32>(mask + 1)?;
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

    /// The columns of table alias `name`, ignoring case, for `t.x` and `t.*`.
    pub fn alias_columns(&self, name: Node, span: Span) -> Result<&[Named], Error> {
        let wanted = name.span();
        let mut found = at!(self.aliases, self.aliases_start..)
            .iter()
            .filter(|a| same_word(self.builder.names().get(a.name).as_bytes(), self.bytes(wanted)));
        let Some(alias) = found.next() else {
            return Err(Error::new(ErrorCode::UnknownColumn, span));
        };
        if found.next().is_some() {
            return Err(Error::new(ErrorCode::AmbiguousColumn, span));
        }
        Ok(at!(self.alias_columns, alias.start as usize..alias.end as usize))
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
            return self.find_named(self.scope, self.bytes(name.span()), name.span());
        }
        let span = self.name_span(name);
        let column = self.child(name, 1);
        if column.tag() == Tag::Star {
            return Err(Error::new(ErrorCode::UnknownColumn, span));
        }
        let columns = self.alias_columns(self.child(name, 0), span)?;
        self.find_named(columns, self.bytes(column.span()), span)
    }

    /// The pre-computed column substituted for `node`, if any.
    pub fn substitute(&self, node: Node) -> Option<Column> {
        self.substitutions.iter().find(|&&(n, _)| n == node).map(|&(_, col)| col)
    }

    /// Deduplicates the current rows by grouping on `columns`.
    pub fn apply_distinct(&mut self, columns: &[Named]) -> Result<(), Error> {
        let rows = self.rows();
        let rows = Self::distinct_on(&mut self.builder, rows, columns)?;
        self.set_rows(rows);
        Ok(())
    }

    /// Deduplicates the current rows by grouping on every column in scope.
    pub fn apply_distinct_scope(&mut self) -> Result<(), Error> {
        let rows = self.rows();
        let rows = Self::distinct_on(&mut self.builder, rows, self.scope)?;
        self.set_rows(rows);
        Ok(())
    }

    #[inline(never)]
    fn distinct_on(
        builder: &mut Builder<'c>,
        rows: Relation,
        columns: &[Named],
    ) -> Result<Relation, Error> {
        let mut grouping = builder.group(columns.len(), 0)?;
        for named in columns {
            builder.group_by(&mut grouping, named.column)?;
        }
        Ok(builder.grouped(rows, grouping)?)
    }

    /// Combines the current rows and `right` with `kind` (`UNION ALL`,
    /// `UNION DISTINCT`, `INTERSECT`, or `EXCEPT`), keeping the left side's
    /// column names.
    #[inline(never)]
    pub fn apply_set_op(
        &mut self,
        right: Scanned<'_, '_>,
        kind: SetOp,
        span_node: Node,
    ) -> Result<(), Error> {
        let n = self.scope.len();
        if n != right.columns.len() {
            return Err(Error::new(ErrorCode::ColumnCount, self.span(span_node)));
        }
        let tagged = matches!(kind, SetOp::Intersect | SetOp::Except);
        let stride = n + usize::from(tagged);
        let cols = SmallVec::new_in(self.scoped, SMALL_VEC_MAX)?;
        let (mut left_rows, mut right_rows) = (self.rows(), right.rows);
        for named in self.scope.iter() {
            cols.push(named.column)?;
        }
        if tagged {
            let (rel, col) = self.tag_column(left_rows, 1)?;
            left_rows = rel;
            cols.push(col)?;
        }
        for named in right.columns.iter() {
            cols.push(named.column)?;
        }
        if tagged {
            let (rel, col) = self.tag_column(right_rows, 0)?;
            right_rows = rel;
            cols.push(col)?;
        }
        let Some((left_cols, right_cols)) = cols.split_at_mut_checked(stride) else {
            pipit_kernel::failed!()
        };
        let mut rows = self
            .builder
            .union_all(left_rows, left_cols, right_rows, right_cols)
            .map_err(|e| self.at(e, span_node))?;
        if tagged {
            rows = self.filter_tagged(
                rows,
                at!(left_cols, ..n),
                *at!(left_cols, n),
                kind == SetOp::Intersect,
            )?;
        }
        self.set_rows(rows);
        self.clear_aliases();
        for (named, &column) in self.scope.iter_mut().zip(at!(left_cols, ..n)) {
            named.column = column;
        }
        Ok(())
    }

    #[inline(never)]
    fn tag_column(&mut self, relation: Relation, tag: i64) -> Result<(Relation, Column), Error> {
        self.builder.int(tag)?;
        let expr = self.builder.expr()?;
        let mut ext = self.builder.extend(1)?;
        let col = self.builder.compute(&mut ext, expr)?;
        Ok((self.builder.extended(relation, ext)?, col))
    }

    fn filter_tagged(
        &mut self,
        rows: Relation,
        keys: &[Column],
        tag: Column,
        intersect: bool,
    ) -> Result<Relation, Error> {
        let mut grouping = self.builder.group(keys.len(), 1)?;
        for &k in keys {
            self.builder.group_by(&mut grouping, k)?;
        }
        let mask = self.builder.aggregate(
            &mut grouping,
            DynAggregate::new(self.env, TagMask)?,
            Some(tag),
            false,
        )?;
        let rows = self.builder.grouped(rows, grouping)?;
        let mask_val = self.builder.column_value(mask)?;
        // Right rows have tag 0 (bit 0 = 1), left rows have tag 1 (bit 1 = 2).
        let wanted = self.builder.int(if intersect { 3 } else { 2 })?;
        self.builder.binary(Binary::Equal, mask_val, wanted)?;
        let cond = self.builder.expr()?;
        Ok(self.builder.filter(rows, cond)?)
    }

    /// Compiles `ORDER BY` over `list` of `Tag::SortKey` nodes. When
    /// `output_scope` is `Some`, 1-based ordinals and bare output names
    /// resolve against it before falling back to `self.scope`. When a bare
    /// name is ambiguous in the output scope, `output_aliases` (explicit
    /// `SELECT` aliases) disambiguates it before reporting ambiguity.
    #[inline(never)]
    pub fn apply_order_by(
        &mut self,
        list: Node,
        output_scope: Option<&[Named]>,
        output_aliases: &[Named],
    ) -> Result<(), Error> {
        let count = list.child_count() as usize;
        let mut sorting = self.builder.sort(count)?;
        let mut extension = self.builder.extend(count)?;
        for i in 0..list.child_count() {
            let key = self.child(list, i);
            let value = self.child(key, 0);
            let ord_scope = output_scope.unwrap_or(self.scope);
            let column = if value.tag() == Tag::Integer {
                let pos = self.integer(value)?;
                let Some(named) = pos
                    .checked_sub(1)
                    .and_then(|idx| usize::try_from(idx).ok())
                    .and_then(|idx| ord_scope.get(idx))
                else {
                    return Err(Error::new(ErrorCode::UnknownColumn, self.span(value)));
                };
                named.column
            } else if value.tag() == Tag::Name {
                match self.find_in(ord_scope, value) {
                    Ok(found) => found.column,
                    Err(e) if e.code == ErrorCode::AmbiguousColumn => {
                        self.find_in(output_aliases, value).map_err(|_| e)?.column
                    }
                    Err(_) => self.compile_column(value, &mut extension)?,
                }
            } else {
                self.compile_column(value, &mut extension)?
            };
            let order = if key.descending() { Order::Descending } else { Order::Ascending };
            let nulls = if key.nulls_first() { Nulls::First } else { Nulls::Last };
            sorting.by_nulls(column, order, nulls)?;
        }
        let rows = self.rows();
        let rows = self.builder.extended(rows, extension)?;
        let rows = self.builder.sorted(rows, sorting)?;
        self.set_rows(rows);
        Ok(())
    }

    /// Compiles `LIMIT count [OFFSET offset]` with outer columns hidden.
    pub fn apply_limit(
        &mut self,
        count_node: Node,
        offset_node: Option<Node>,
    ) -> Result<(), Error> {
        let count = self.compile_count_expr(count_node)?;
        let offset = match offset_node {
            Some(n) => Some(self.compile_count_expr(n)?),
            None => None,
        };
        let rows = self.rows();
        let rows = self.builder.limit(rows, count, offset)?;
        self.set_rows(rows);
        Ok(())
    }

    /// Compiles `source` as the initial `FROM` relation, setting `scope`,
    /// `rows`, and its table alias (if any).
    pub fn apply_from(&mut self, source: Node) -> Result<(), Error> {
        let (relation, alias) = self.compile_source(source)?;
        if let Some(alias) = alias {
            self.add_alias(alias, relation.columns, relation.table)?;
        }
        self.scope = relation.columns;
        self.set_rows(relation.rows);
        Ok(())
    }

    /// Compiles a `FROM` or `JOIN` source (table, subquery, `Named`, or
    /// `List(Named, col_aliases)`), applying any column alias list in place.
    fn compile_source(&mut self, source: Node) -> Result<(Scanned<'q, 'c>, Option<Node>), Error> {
        let (inner, col_aliases) = if source.tag() == Tag::List {
            (self.child(source, 0), Some(self.child(source, 1)))
        } else {
            (source, None)
        };
        let (table, alias) = self.source_of(inner);
        let relation = self.compile_relation(table)?;
        if let Some(cols) = col_aliases {
            let n = cols.child_count() as usize;
            if n > relation.columns.len() {
                return Err(Error::new(ErrorCode::ColumnCount, self.span(cols)));
            }
            for i in 0..n {
                #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
                let name = self.child(cols, i as u32);
                at_mut!(relation.columns, i).name = self.add_name(name.span())?;
            }
        }
        Ok((relation, alias))
    }

    /// Compiles a projected item (`expr [AS name]` or column) into a `Named`
    /// column, reusing an existing column when `value` is a bare/qualified
    /// name or computing it into `extension`.
    pub fn compile_named(&mut self, item: Node, extension: &mut Extension) -> Result<Named, Error> {
        let (value, alias) = self.unalias(item);
        let name = alias.map(|a| self.add_name(a.span())).transpose()?;
        if matches!(value.tag(), Tag::Name | Tag::Qualified) {
            let column = self.find_column(value)?;
            return Ok(Named { name: name.unwrap_or(column.name), column: column.column });
        }
        let Some(name) = name else {
            return Err(Error::new(ErrorCode::ExpectedName, self.span(value)));
        };
        let expr = compile_expr(self, value)?;
        let column = self.builder.compute(extension, expr)?;
        Ok(Named { name, column })
    }

    /// Filters the current rows by condition `node`.
    pub fn apply_filter(&mut self, node: Node) -> Result<(), Error> {
        let condition = compile_expr(self, node)?;
        let rows = self.rows();
        let rows = self.builder.filter(rows, condition).map_err(|e| self.at(e, node))?;
        self.set_rows(rows);
        Ok(())
    }

    /// Applies `extension` to the current rows.
    pub fn apply_extension(&mut self, extension: Extension) -> Result<(), Error> {
        let rows = self.rows();
        let rows = self.builder.extended(rows, extension)?;
        self.set_rows(rows);
        Ok(())
    }

    /// Joins the current rows to `source` with `kind` (swapping probe and build
    /// for `RIGHT` joins when `right_outer` is true) and optional `on`
    /// expression or `using` column list.
    #[inline(never)]
    pub fn apply_join(
        &mut self,
        kind: JoinKind,
        right_outer: bool,
        source: Node,
        on: Node,
        using: Node,
    ) -> Result<(), Error> {
        let (build, alias) = self.compile_source(source)?;
        let prev_aliases = self.aliases.len();
        let prev_scope = if matches!(kind, JoinKind::Semi | JoinKind::Anti) && !right_outer {
            let saved = SmallVec::new_in(self.scoped, SMALL_VEC_MAX)?;
            saved.extend_from_slice(self.scope)?;
            Some(saved)
        } else {
            None
        };
        if let Some(alias) = alias {
            self.add_alias(alias, build.columns, build.table)?;
        }
        let joining = if right_outer {
            let so_far = self.rows();
            let carried = self.builder.columns(&so_far)?;
            let probe = (build.rows, build.columns.iter().map(|n| n.column));
            let swapped_kind = if kind == JoinKind::Inner { JoinKind::Left } else { kind };
            self.builder.join(swapped_kind, probe, (so_far, carried.iter().copied()))?
        } else {
            self.join_rows(kind, build.rows, build.columns)?
        };
        let (condition, node) = if !using.is_empty() && using.child_count() > 0 {
            (Some(self.compile_using(build.columns, using, right_outer)?), using)
        } else if !on.is_empty() {
            self.scope.extend_from_slice(build.columns)?;
            (Some(compile_expr(self, on)?), on)
        } else {
            self.scope.extend_from_slice(build.columns)?;
            (None, source)
        };
        let joined = self.builder.joined(joining, condition).map_err(|e| self.at(e, node))?;
        self.set_rows(joined);
        if matches!(kind, JoinKind::Semi | JoinKind::Anti) {
            if right_outer {
                self.clear_aliases();
                if let Some(alias) = alias {
                    self.add_alias(alias, build.columns, build.table)?;
                }
                self.scope = build.columns;
            } else {
                if let Some(prev) = prev_scope {
                    self.scope = prev;
                }
                self.aliases.truncate(prev_aliases);
            }
        } else if kind == JoinKind::Full && !using.is_empty() && using.child_count() > 0 {
            let mut ext = self.builder.extend(using.child_count() as usize)?;
            for i in 0..using.child_count() {
                let name = self.child(using, i);
                let left = self.find_column(name)?;
                let right = self.find_in(build.columns, name)?;
                let a = self.builder.column_value(left.column)?;
                let b = self.builder.column_value(right.column)?;
                let _ = self.builder.case(&[(None, a)], b)?;
                let expr = finish_expr(self, using)?;
                let col = self.builder.compute(&mut ext, expr)?;
                if let Some(slot) = self.scope.iter_mut().find(|n| n.column == left.column) {
                    slot.column = col;
                }
            }
            self.apply_extension(ext)?;
        }
        Ok(())
    }

    /// Unpacks a table/subquery source node into `(source, alias)`: the `AS`
    /// name if `Named`, the table name itself if `Name`, or `None` for an
    /// unaliased subquery.
    pub(crate) fn source_of(&self, node: Node) -> (Node, Option<Node>) {
        match node.tag() {
            Tag::Named => (self.child(node, 0), Some(self.child(node, 1))),
            Tag::Name => (node, Some(node)),
            _ => (node, None),
        }
    }

    /// Unwraps `Named(expr, alias)` into `(expr, Some(alias))`, or
    /// `(node, None)`.
    pub fn unalias(&self, node: Node) -> (Node, Option<Node>) {
        if node.tag() == Tag::Named {
            (self.child(node, 0), Some(self.child(node, 1)))
        } else {
            (node, None)
        }
    }

    /// Resolves `node` to an existing column (via `substitutions` or scope)
    /// or computes it into `extension`.
    #[inline(never)]
    pub fn compile_column(
        &mut self,
        node: Node,
        extension: &mut Extension,
    ) -> Result<Column, Error> {
        if let Some(col) = self.substitute(node) {
            return Ok(col);
        }
        if matches!(node.tag(), Tag::Name | Tag::Qualified) {
            return Ok(self.find_column(node)?.column);
        }
        let expr = compile_expr(self, node)?;
        Ok(self.builder.compute(extension, expr)?)
    }

    /// Compiles an `Int64` count/offset expression with outer columns hidden.
    #[inline(never)]
    pub fn compile_count_expr(&mut self, node: Node) -> Result<Expr, Error> {
        let hidden = core::mem::replace(&mut self.scope_hidden, true);
        let result = compile_expr(self, node);
        self.scope_hidden = hidden;
        let expr = result?;
        if expr.data_type() != DataType::Int64 {
            return Err(Error::new(ErrorCode::ExpectedInteger, self.span(node)));
        }
        Ok(expr)
    }

    /// Compiles `JOIN ... USING (k1, ...)` against `build`, updating
    /// `self.scope` (preserving left column order when
    /// `self.using_preserve_left` is set, else placing joined keys first).
    #[inline(never)]
    pub(crate) fn compile_using(
        &mut self,
        build: &[Named],
        using: Node,
        right_outer: bool,
    ) -> Result<Expr, Error> {
        let preserve_left = self.using_preserve_left;
        let scope = SmallVec::new_in(self.scoped, SMALL_VEC_MAX)?;
        let joined_left = SmallVec::new_in(self.scoped, SMALL_VEC_MAX)?;
        let joined_right = SmallVec::new_in(self.scoped, SMALL_VEC_MAX)?;
        let mut before = None;
        for i in 0..using.child_count() {
            let name = self.child(using, i);
            let text = self.bytes(self.name_span(name));
            if (0..i).any(|j| same_word(self.bytes(self.name_span(self.child(using, j))), text)) {
                return Err(Error::new(ErrorCode::ListedTwice, self.name_span(name)));
            }
            let (left, right) = (self.find_column(name)?, self.find_in(build, name)?);
            let a = self.builder.column_value(left.column)?;
            let b = self.builder.column_value(right.column)?;
            let mut equal = self.builder.binary(Binary::Equal, a, b)?;
            if let Some(prev) = before {
                equal = self.builder.binary(Binary::And, prev, equal)?;
            }
            before = Some(equal);
            if !preserve_left {
                scope.push(if right_outer { right } else { left })?;
            }
            joined_left.push(left)?;
            joined_right.push(right.column)?;
        }
        for column in self.scope.iter() {
            let out = match joined_left.iter().position(|j| j == column) {
                Some(_) if !preserve_left => continue,
                Some(idx) if right_outer => {
                    Named { name: column.name, column: *at!(joined_right, idx) }
                }
                _ => *column,
            };
            scope.push(out)?;
        }
        for column in build {
            if !joined_right.contains(&column.column) {
                scope.push(*column)?;
            }
        }
        let expr = finish_expr(self, using)?;
        self.scope = scope;
        Ok(expr)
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
    pub(crate) fn find_in(&self, columns: &[Named], name: Node) -> Result<Named, Error> {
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
    pub fn unknown_column(&self, text: &[u8], span: Span) -> Error {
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

    /// Adds the `Named` `(query, name)` entries of `list` to the current
    /// lexical CTE scope, in order, so each sees those before it.
    pub fn push_ctes(&mut self, list: Node) -> Result<(), Error> {
        let n = list.child_count();
        if self.ctes.len() + n as usize > CTES_MAX {
            let past_index = CTES_MAX.saturating_sub(self.ctes.len());
            #[expect(clippy::cast_possible_truncation, reason = "at most `CTES_MAX`")]
            let past = self.child(list, past_index as u32);
            return Err(Error::new(ErrorCode::ListTooLong, self.child(past, 1).span()));
        }
        let shared_mask = shared_ctes(self.ast, self.source, list);
        for i in 0..n {
            let named = self.child(list, i);
            let [query, name] = [0, 1].map(|j| self.child(named, j));
            let text = self.bytes(name.span());
            if (0..i)
                .any(|j| same_word(self.bytes(self.child(self.child(list, j), 1).span()), text))
            {
                return Err(Error::new(ErrorCode::ListedTwice, name.span()));
            }
            let shared = (shared_mask >> i) & 1 != 0;
            self.ctes.push(name, query, shared, named.cte_materialization())?;
        }
        Ok(())
    }

    /// The relation `source` reads: a query in parentheses, compiled; or a
    /// name, of a query `WITH` named, compiled where it's read, or else of a
    /// table in the catalog, scanned. Every source of rows is compiled
    /// through this, as Perfetto's pipe sources are.
    pub(crate) fn compile_relation(&mut self, source: Node) -> Result<Scanned<'q, 'c>, Error> {
        if source.tag() == Tag::Query {
            return self.compile_subquery(source);
        }
        let span = source.span();
        if let Some(idx) = self.ctes.find(self.source, self.bytes(span)) {
            let (query, shared, materialization, compiled) = {
                let entry = self.ctes.entry(idx);
                (entry.query, entry.shared, entry.materialization, entry.compiled)
            };
            let materialize = match materialization {
                CteMaterialization::Materialized => true,
                CteMaterialization::NotMaterialized => false,
                CteMaterialization::Default => shared,
            };
            if !materialize {
                let mark = self.ctes.enter(idx);
                let relation = self.compile_subquery(query);
                self.ctes.restore(mark);
                return relation;
            }
            let (cte_id, name_start, name_len) = if let Some(entry) = compiled {
                entry
            } else {
                // It reads only the queries named before it.
                let mark = self.ctes.enter(idx);
                let compiled = self.compile_subquery(query);
                self.ctes.restore(mark);
                let scanned = compiled?;
                let cols = SmallVec::new_in(self.scoped, SMALL_VEC_MAX)?;
                for &named in scanned.columns.iter() {
                    cols.push(named.column)?;
                }
                let cte_id = self.builder.define_cte(scanned.rows, cols)?;
                self.ctes.record_compiled(idx, cte_id, scanned.columns)?
            };
            let (relation, made) = self.builder.read_cte(cte_id)?;
            let columns = SmallVec::new_in(self.scoped, SMALL_VEC_MAX)?;
            for (&name, column) in self.ctes.names(name_start, name_len).iter().zip(made.iter()) {
                columns.push(Named { name, column })?;
            }
            return Ok(Scanned { rows: relation, columns, table: None });
        }
        let Some(table) = self.catalog.find(self.text(span)) else {
            return Err(Error::new(ErrorCode::UnknownTable, span));
        };
        let (relation, made) = self.builder.scan(table)?;
        let columns = SmallVec::new_in(self.scoped, SMALL_VEC_MAX)?;
        for (i, column) in (0..).zip(made.iter()) {
            columns.push(Named {
                name: self.builder.names_mut().add(table.column_name(i))?,
                column,
            })?;
        }
        if self.repeats_a_name(columns)? {
            return Err(Error::new(ErrorCode::DuplicateColumn, span));
        }
        Ok(Scanned { rows: relation, columns, table: Some(table) })
    }

    /// The query `query`, a `Query`, compiled into the plan in a scope of its
    /// own, as Perfetto's `CompileSubpipeline` does: its root and its columns.
    #[inline(never)]
    pub fn compile_subquery(&mut self, query: Node) -> Result<Scanned<'q, 'c>, Error> {
        if self.depth == QUERIES_NESTED_MAX {
            return Err(Error::new(ErrorCode::NestingTooDeep, self.span(query)));
        }
        let rows = self.rows.take();
        let scope =
            core::mem::replace(&mut self.scope, SmallVec::new_in(self.scoped, SMALL_VEC_MAX)?);
        // Its aliases go after the ones in scope, which it can't see, and
        // are dropped once it's compiled.
        let start = core::mem::replace(&mut self.aliases_start, self.aliases.len());
        let hidden = core::mem::replace(&mut self.scope_hidden, false);
        let preserve_left = core::mem::replace(&mut self.using_preserve_left, false);
        let subs = core::mem::replace(
            &mut self.substitutions,
            SmallVec::new_in(self.scoped, SMALL_VEC_MAX)?,
        );
        self.depth += 1;
        let compiled = self.compile_query(query);
        self.depth -= 1;
        self.substitutions = subs;
        self.using_preserve_left = preserve_left;
        self.scope_hidden = hidden;
        self.clear_aliases();
        self.aliases_start = start;
        let columns = core::mem::replace(&mut self.scope, scope);
        let made = core::mem::replace(&mut self.rows, rows);
        compiled?;
        if self.repeats_a_name(columns)? {
            return Err(Error::new(ErrorCode::DuplicateColumn, self.span(query)));
        }
        let Some(made) = made else { failed!() };
        Ok(Scanned { rows: made, columns, table: None })
    }

    /// Compiles `query`, a `Tag::Query`, pushing any leading `WITH` CTEs,
    /// running the `Frontend` that parsed it, and restoring the CTE scope
    /// afterwards so `WITH` and `|> WITH` stay local to it.
    fn compile_query(&mut self, query: Node) -> Result<(), Error> {
        let mark = self.ctes.mark();
        let result = self.compile_query_body(query);
        self.ctes.restore(mark);
        result
    }

    fn compile_query_body(&mut self, query: Node) -> Result<(), Error> {
        let with = self.child(query, 1);
        if !with.is_empty() {
            self.push_ctes(with)?;
        }
        self.registry.frontend(query.frontend()).compile(self, self.child(query, 0))
    }

    /// Starts a join by `kind` of the rows so far, of every column they
    /// have, named or not, such as a subquery's value or a sort key, with
    /// `rows`, whose columns are `columns`.
    #[inline(never)]
    pub(crate) fn join_rows(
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
    pub fn at(&self, error: pipit_kernel::Error, node: Node) -> Error {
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

/// Bitmask of `WITH` entries in `list` referenced more than once.
///
/// Counts `Name` leaves matching each CTE name and subtracts occurrences in
/// non-relation positions (`Qualified`, `Named` aliases/definitions, and
/// `Call` targets).
fn shared_ctes(ast: &Ast, source: &[u8], list: Node) -> u64 {
    let n = list.child_count();
    let mut counts = [0_i32; 64];
    let mut adjust = |node: Node, delta: i32| {
        if node.tag() != Tag::Name {
            return;
        }
        let span = node.span();
        let text = at!(source, span.start as usize..(span.start + span.len) as usize);
        for at in 0..n {
            let entry = ast.node(list.first_child() + at);
            let name = ast.node(entry.first_child() + 1).span();
            let entry_text = at!(source, name.start as usize..(name.start + name.len) as usize);
            if same_word(entry_text, text) {
                *at_mut!(counts, at as usize) += delta;
            }
        }
    };
    for i in 0..ast.node_count() {
        let node = ast.node(i);
        match node.tag() {
            Tag::Name => adjust(node, 1),
            Tag::Qualified => {
                adjust(ast.node(node.first_child()), -1);
                adjust(ast.node(node.first_child() + 1), -1);
            }
            Tag::Named => adjust(ast.node(node.first_child() + 1), -1),
            Tag::Call => adjust(ast.node(node.first_child()), -1),
            _ => {}
        }
    }
    let mut mask = 0_u64;
    for at in 0..n {
        if *at!(counts, at as usize) > 1 {
            mask |= 1_u64 << at;
        }
    }
    mask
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
    compile_ast(env, registry, catalog, source, &ast)
}

/// Parses and compiles the next semicolon-delimited query in `source`
/// starting at byte `offset`, skipping empty statements. Returns `Ok(None)`
/// when no statements remain, or `Ok(Some((query, next_offset)))` with all
/// error spans relative to the full `source`.
pub fn compile_next<'e>(
    env: &'e Env,
    registry: &Registry,
    catalog: &'e dyn Catalog,
    source: &[u8],
    offset: u32,
) -> Result<Option<(Query<'e>, u32)>, Error> {
    let Some((ast, next_offset)) = parse_next_query(env, registry, source, offset)? else {
        return Ok(None);
    };
    let query = compile_ast(env, registry, catalog, source, &ast)?;
    Ok(Some((query, next_offset)))
}

fn compile_ast<'e>(
    env: &'e Env,
    registry: &Registry,
    catalog: &'e dyn Catalog,
    source: &[u8],
    ast: &Ast,
) -> Result<Query<'e>, Error> {
    let root = ast.node(ast.root());
    let scoped = ScopedAllocator::new(env);
    let mut compiler = Compiler {
        source,
        ast,
        catalog,
        registry,
        env,
        scoped: &scoped,
        builder: Builder::new(env)?,
        rows: None,
        scope: SmallVec::new_in(&scoped, SMALL_VEC_MAX)?,
        aliases: SpillVec::new(env, ALIASES_MAX),
        alias_columns: SmallVec::new_in(&scoped, SMALL_VEC_MAX)?,
        aliases_start: 0,
        scope_hidden: false,
        using_preserve_left: false,
        ctes: CteStack::new(&scoped)?,
        depth: 0,
        expr_depth: 0,
        substitutions: SmallVec::new_in(&scoped, SMALL_VEC_MAX)?,
    };
    compiler.compile_query(root)?;
    let rows = compiler.rows();
    let Compiler { builder, scope, .. } = compiler;
    let output = SmallVec::from_slice(env, scope)?;
    Ok(builder.finish(rows, output)?)
}

/// Internal 2-bit presence mask over `0`/`1` tags for `INTERSECT` and `EXCEPT`.
struct TagMask;

impl Aggregate for TagMask {
    type State = SmallVec<u8>;

    fn info(&self) -> AggregateInfo {
        AggregateInfo {
            output: DataType::Int64,
            nullable: false,
            ignores_distinct: true,
            from_summary: None,
        }
    }

    fn open(&self, env: &Env) -> Result<SmallVec<u8>, AllocError> {
        SmallVec::new(env, 1 << 28)
    }

    fn update(
        &self,
        _: &mut EvalContext,
        masks: &mut SmallVec<u8>,
        group_count: u32,
        groups: Option<&[u32]>,
        selection: &Selection,
        arguments: &[&ColumnView],
    ) -> Result<(), pipit_kernel::Error> {
        let Some(&col) = arguments.first() else { pipit_kernel::failed!() };
        let need = group_count as usize;
        if masks.len() < need {
            masks.extend_zeroed(need - masks.len())?;
        }
        let words = col.int64s();
        let kept = selection.kept();
        let masks: &mut [u8] = masks;
        for i in 0..selection.len() {
            let g = groups.map_or(0, |gs| *at!(gs, i as usize) as usize);
            *at_mut!(masks, g) |= 1_u8 << (*at!(words, kept.row(i) as usize) & 1);
        }
        Ok(())
    }

    fn finalize(
        &self,
        context: &mut EvalContext,
        masks: &mut SmallVec<u8>,
        groups: &[u32],
    ) -> Result<ColumnView, pipit_kernel::Error> {
        let mut out = context.values::<i64>(groups.len())?;
        for &g in groups {
            let m = masks.get(g as usize).copied().unwrap_or(0);
            out.push(i64::from(m));
        }
        Ok(ColumnView::new(context, DataType::Int64, out.finish(), None)?)
    }
}
