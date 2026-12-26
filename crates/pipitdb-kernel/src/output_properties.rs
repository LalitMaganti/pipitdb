//! `OutputProperties`: what is known of the batches a plan node outputs, as
//! Perfetto's, and planning: before a plan is lowered, each node says what it
//! needs of its inputs' rows, the steps that meet those needs are chosen, and
//! the node derives what it outputs from that.

use crate::allocator::AllocError;
use crate::column::DataType;
use crate::containers::{SMALL_VEC_MAX, SmallVec};
use crate::expression::Exprs;
use crate::lower::LowerError;
use crate::plan::{ColumnId, LogicalPlan, PlanNodeId, SortKey};
use crate::scoped_allocator::ScopedAllocator;

/// A layout known to hold for rows: grouped by the columns of its first
/// `grouped` keys, none meaning one group, and each group sorted by the
/// `sorted` keys after them. Rows sorted by (a, b) are also grouped by a, and
/// sorted by b within each group.
#[derive(Clone, Copy)]
struct Arrangement {
    grouped: u8,
    sorted: u8,
    keys: [SortKey; ARRANGEMENT_KEYS_MAX],
}

impl Arrangement {
    const NONE: Arrangement = Arrangement {
        grouped: 0,
        sorted: 0,
        keys: [SortKey { column: 0, descending: false, nulls_first: false }; ARRANGEMENT_KEYS_MAX],
    };

    fn grouped_by(&self) -> impl Iterator<Item = ColumnId> + '_ {
        at!(self.keys, ..usize::from(self.grouped)).iter().map(|key| key.column)
    }

    fn sorted_by(&self) -> &[SortKey] {
        let start = usize::from(self.grouped);
        at!(self.keys, start..start + usize::from(self.sorted))
    }
}

/// The most keys an arrangement has: one with more isn't kept, as knowing
/// less of the order is always safe.
pub(crate) const ARRANGEMENT_KEYS_MAX: usize = 8;

/// The most arrangements rows are known to have at once.
const ARRANGEMENTS_MAX: usize = 1 << 4;

/// Every layout known to hold, the first `len` of these.
#[derive(Clone, Copy)]
pub struct Arrangements {
    list: [Arrangement; ARRANGEMENTS_MAX],
    len: usize,
}

impl Arrangements {
    pub const NONE: Arrangements =
        Arrangements { list: [Arrangement::NONE; ARRANGEMENTS_MAX], len: 0 };

    fn known(&self) -> &[Arrangement] {
        at!(self.list, ..self.len)
    }

    /// Adds that rows are grouped by `keys`, and each group sorted by
    /// `sorted_by`. What there isn't room for is forgotten, which is safe:
    /// sort keys past the room left are dropped, as rows sorted by keys are
    /// sorted by their start too.
    pub fn push(&mut self, keys: &[ColumnId], sorted_by: &[SortKey]) {
        let Some(room) = ARRANGEMENT_KEYS_MAX.checked_sub(keys.len()) else {
            return;
        };
        let sorted_by = at!(sorted_by, ..sorted_by.len().min(room));
        let (Ok(grouped), Ok(sorted)) = (u8::try_from(keys.len()), u8::try_from(sorted_by.len()))
        else {
            return;
        };
        let mut arrangement = Arrangement { grouped, sorted, ..Arrangement::NONE };
        for (i, &column) in keys.iter().enumerate() {
            *at_mut!(arrangement.keys, i) =
                SortKey { column, descending: false, nulls_first: true };
        }
        at_mut!(arrangement.keys, keys.len()..keys.len() + sorted_by.len())
            .copy_from_slice(sorted_by);
        if let Some(slot) = self.list.get_mut(self.len) {
            *slot = arrangement;
            self.len += 1;
        }
    }
}

/// A column of a batch, and what it holds here.
#[derive(Clone, Copy)]
pub struct Column {
    /// Which column it is.
    pub id: ColumnId,
    /// What type its values are.
    pub data_type: DataType,
    /// Whether it can hold a null.
    pub nullable: bool,
}

/// The most recent sort, while nothing has read its order: it can still be
/// undone. What was known before it is kept in its step.
#[derive(Clone, Copy)]
pub struct OpenSort {
    pub node: PlanNodeId,
    pub input: u32,
}

/// Whether `cols` contains `column`. Out of line so `slice::contains` isn't
/// repeated at every call site in `is_arranged`.
#[inline(never)]
fn has_col(cols: &[ColumnId], column: ColumnId) -> bool {
    cols.contains(&column)
}

/// Whether `a` holds the same columns as `b`, as often each.
fn is_permutation(a: &[ColumnId], b: &[ColumnId]) -> bool {
    let count = |list: &[ColumnId], column| list.iter().filter(|&&c| c == column).count();
    a.len() == b.len() && b.iter().all(|&column| count(a, column) == count(b, column))
}

/// What is known about the batches a node outputs: their columns and types,
/// and how the rows are arranged. Planning compares it with what each node
/// needs.
pub struct OutputProperties<'p> {
    /// The columns of a batch, in order.
    columns: &'p mut SmallVec<Column>,
    /// Whether `columns` are in order of their ids, as a scan's are, so a
    /// column is found by halving.
    sorted: bool,
    /// Every layout known to hold.
    pub arrangements: Arrangements,
    /// Set while a sort can still be undone.
    pub open_sort: Option<OpenSort>,
    /// The scan the rows are of, if each is one of its rows, kept or dropped
    /// by its own values alone, as a filter does. An op that keeps rows by
    /// where they are, as LIMIT does, clears it.
    pub scan: Option<PlanNodeId>,
}

impl<'p> OutputProperties<'p> {
    /// No columns, and nothing known.
    pub fn none(scoped: &'p ScopedAllocator<'_>) -> Result<OutputProperties<'p>, AllocError> {
        let columns = SmallVec::new_in(scoped, SMALL_VEC_MAX)?;
        let (arrangements, sorted) = (Arrangements::NONE, true);
        Ok(OutputProperties { columns, sorted, arrangements, open_sort: None, scan: None })
    }

    /// A copy, its columns in memory from `scoped`.
    pub fn try_clone<'q>(
        &self,
        scoped: &'q ScopedAllocator<'_>,
    ) -> Result<OutputProperties<'q>, AllocError> {
        let columns = SmallVec::new_in(scoped, SMALL_VEC_MAX)?;
        columns.extend_from_slice(self.columns)?;
        Ok(OutputProperties {
            columns,
            sorted: self.sorted,
            arrangements: self.arrangements,
            open_sort: self.open_sort,
            scan: self.scan,
        })
    }

    /// Adds `column` at the next position in batches.
    pub fn push_column(&mut self, column: Column) -> Result<(), LowerError> {
        self.sorted &= self.columns.last().is_none_or(|last| last.id < column.id);
        Ok(self.columns.push(column)?)
    }

    pub(crate) fn columns(&self) -> &[Column] {
        self.columns
    }

    /// Makes every column one that can hold a null.
    pub(crate) fn make_nullable(&mut self) {
        for column in self.columns.iter_mut() {
            column.nullable = true;
        }
    }

    /// The types of a batch's columns, in order.
    pub(crate) fn types(&self) -> impl Iterator<Item = DataType> + '_ {
        self.columns().iter().map(|column| column.data_type)
    }

    /// How many columns a batch has.
    pub fn column_count(&self) -> u32 {
        #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
        let count = self.columns().len() as u32;
        count
    }

    /// The position of `column` in a batch, if it has one.
    pub fn position_of(&self, column: ColumnId) -> Option<u32> {
        let columns = self.columns();
        let found = if self.sorted {
            columns.binary_search_by_key(&column, |c| c.id).ok()
        } else {
            columns.iter().position(|c| c.id == column)
        };
        #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
        found.map(|position| position as u32)
    }

    /// The type of `column`, which the batches must have.
    pub fn type_of(&self, column: ColumnId) -> DataType {
        let Some(position) = self.position_of(column) else { failed!() };
        at!(self.columns(), position as usize).data_type
    }

    /// Whether `column` can hold a null.
    pub fn nullable_of(&self, column: ColumnId) -> bool {
        let Some(position) = self.position_of(column) else { failed!() };
        at!(self.columns(), position as usize).nullable
    }

    /// Whether the rows are grouped by `keys`, and each group sorted by
    /// `sorted_by`. Sorting by some keys first also groups by them, and a
    /// sort key on a grouped column is the same within a group, so means
    /// nothing.
    pub fn is_arranged(&self, grouped: usize, all_keys: &[SortKey]) -> bool {
        let grouped_keys = at!(all_keys, ..grouped);
        let sorted_by = at!(all_keys, grouped..);
        if all_keys.is_empty() {
            return true;
        }
        let has_group = |col: ColumnId| grouped_keys.iter().any(|k| k.column == col);
        'arrangements: for arrangement in self.arrangements.known() {
            let mut missing = [0; ARRANGEMENT_KEYS_MAX];
            let mut len = 0;
            for column in arrangement.grouped_by() {
                if !has_group(column) {
                    continue 'arrangements;
                }
                (*at_mut!(missing, len), len) = (column, len + 1);
            }
            let sorted = arrangement.sorted_by();
            let mut si = 0;
            let next_sorted = |si: &mut usize| -> Option<&SortKey> {
                while *si < sorted.len() {
                    let key = at!(sorted, *si);
                    *si += 1;
                    if !arrangement.grouped_by().any(|by| by == key.column) {
                        return Some(key);
                    }
                }
                None
            };
            let mut next = next_sorted(&mut si);
            while let Some(key) = next
                && has_group(key.column)
            {
                (*at_mut!(missing, len), len) = (key.column, len + 1);
                next = next_sorted(&mut si);
            }
            let mut gcols = [0; ARRANGEMENT_KEYS_MAX];
            let glen = grouped_keys.len().min(ARRANGEMENT_KEYS_MAX);
            for (dst, k) in at_mut!(gcols, ..glen).iter_mut().zip(grouped_keys.iter()) {
                *dst = k.column;
            }
            if grouped_keys.len() > ARRANGEMENT_KEYS_MAX
                || !is_permutation(at!(missing, ..len), at!(gcols, ..glen))
            {
                continue;
            }
            for want in sorted_by {
                if has_group(want.column) {
                    continue;
                }
                if next != Some(want) {
                    continue 'arrangements;
                }
                next = next_sorted(&mut si);
            }
            return true;
        }
        false
    }

    /// The longest start of a known sort of all rows that uses only
    /// `allowed`.
    pub fn sorted_by(&self, allowed: &[ColumnId]) -> &[SortKey] {
        let mut longest: &[SortKey] = &[];
        for arrangement in self.arrangements.known().iter().filter(|a| a.grouped == 0) {
            let keys = arrangement.sorted_by();
            let len = keys.iter().take_while(|key| has_col(allowed, key.column)).count();
            if len > longest.len() {
                longest = at!(keys, ..len);
            }
        }
        longest
    }

    /// Some rows were dropped by a step reading their order. Rows kept stay
    /// in order.
    pub fn drop_rows(&mut self) {
        self.open_sort = None;
    }
}

/// A column to hold a type.
#[derive(Clone, Copy)]
pub struct Type {
    pub column: ColumnId,
    pub data_type: DataType,
}

/// Grouped by `keys[..grouped]` and sorted by `keys[grouped..]` within each group.
#[derive(Clone, Copy)]
pub struct Arranged<'a> {
    pub grouped: usize,
    pub keys: &'a [SortKey],
    /// The slot a `TopK` sorting them, if one does, publishes a `Bound` on
    /// the first key in, for a filter below.
    pub publish: Option<u32>,
}

/// What a node needs of the rows of one of its inputs. All of it is
/// optional, and it is met in the order of these fields.
#[derive(Clone, Copy)]
pub struct InputNeeds<'a> {
    pub arranged: Option<Arranged<'a>>,
    pub types_then: &'a [Type],
}

impl InputNeeds<'_> {
    /// Nothing.
    pub const NONE: InputNeeds<'static> = InputNeeds { arranged: None, types_then: &[] };
}

/// A sort an input's rows go through before a node reads them, to meet its
/// needs.
pub struct InputSort<'p> {
    /// What the rows are sorted by.
    pub keys: &'p mut SmallVec<SortKey>,
    /// How many of the first rows in order are read, if not all.
    pub keep: Option<u32>,
    /// With `keep`, the slot a `Bound` on the first key is published in, for
    /// a filter below.
    pub publish: Option<u32>,
    /// What was known of the rows' order before the sort, to undo it.
    pub unsorted: Arrangements,
    /// What was known of the rows' scan before the sort, to undo it.
    pub scan: Option<PlanNodeId>,
}

/// One input of a node, once planned.
pub struct PlannedInput<'p> {
    /// What sorts the input before the node reads it, if anything does.
    pub sort: Option<InputSort<'p>>,
    /// What is known of the rows after `sort`.
    pub rows: OutputProperties<'p>,
}

/// What is decided about a node before it is lowered.
pub struct PlannedNode<'p> {
    /// Each input's steps, and what is known of its rows after them.
    pub inputs: &'p mut SmallVec<PlannedInput<'p>>,
    /// What is known of the rows it outputs.
    pub output: OutputProperties<'p>,
}

/// By node, what's decided about it.
pub type Planned<'p> = SmallVec<PlannedNode<'p>>;

/// What an op derives its output from.
pub struct DeriveContext<'p, 'a, 'c> {
    scoped: &'p ScopedAllocator<'p>,
    plan: &'a LogicalPlan<'c>,
    planned: &'a mut Planned<'p>,
    self_: PlanNodeId,
}

impl<'p> DeriveContext<'p, '_, '_> {
    /// What deriving allocates from.
    pub fn scoped(&self) -> &'p ScopedAllocator<'p> {
        self.scoped
    }

    /// The plan's expressions.
    pub fn exprs(&self) -> &Exprs {
        &self.plan.exprs
    }

    /// The id of the node being derived.
    pub fn node(&self) -> PlanNodeId {
        self.self_
    }

    /// How many inputs the node being derived has.
    pub(crate) fn input_count(&self) -> usize {
        at!(self.planned, self.self_ as usize).inputs.len()
    }

    /// What is known of input `i` once its needs are met.
    pub fn input(&self, i: u32) -> &OutputProperties<'p> {
        &at!(at!(self.planned, self.self_ as usize).inputs, i as usize).rows
    }

    /// `id` as a column of the output: as it is in an input which has it,
    /// else as the plan says.
    pub fn column_of(&self, id: ColumnId) -> Column {
        for input in at!(self.planned, self.self_ as usize).inputs.iter() {
            if input.rows.position_of(id).is_some() {
                let (data_type, nullable) = (input.rows.type_of(id), input.rows.nullable_of(id));
                return Column { id, data_type, nullable };
            }
        }
        let column = at!(self.plan.columns, id as usize);
        Column { id, data_type: column.data_type, nullable: column.nullable }
    }

    /// Makes the open sort `sort` output only its first `rows` rows, so it
    /// is lowered as a `TopK`, which publishes a bound in its slot if it has
    /// one.
    pub fn limit_sort(&mut self, sort: OpenSort, rows: u32) {
        let Some(InputSort { keep, .. }) = self.open_sort(sort) else { failed!() };
        *keep = Some(rows);
    }

    /// The open sort `sort`.
    fn open_sort(&mut self, sort: OpenSort) -> &mut Option<InputSort<'p>> {
        let node = at_mut!(self.planned, sort.node as usize);
        &mut at_mut!(node.inputs, sort.input as usize).sort
    }
}

/// Works out how one input of a node meets the node's needs.
struct InputPlanner<'p, 'a> {
    scoped: &'p ScopedAllocator<'p>,
    node: PlanNodeId,
    input: u32,
    out: &'a mut PlannedInput<'p>,
}

impl<'p> InputPlanner<'p, '_> {
    fn meet(&mut self, planned: &mut Planned<'p>, needs: &InputNeeds) -> Result<(), LowerError> {
        if let Some(arranged) = needs.arranged {
            self.arrange(planned, arranged.grouped, arranged.keys, arranged.publish)?;
        }
        self.types(needs.types_then)
    }

    fn types(&self, types: &[Type]) -> Result<(), LowerError> {
        for need in types {
            self.require_type(need.column, need.data_type)?;
        }
        Ok(())
    }

    fn require_type(&self, column: ColumnId, data_type: DataType) -> Result<(), LowerError> {
        if self.out.rows.type_of(column) != data_type {
            return Err(LowerError::WrongType(column));
        }
        Ok(())
    }

    fn arrange(
        &mut self,
        planned: &mut Planned<'p>,
        grouped: usize,
        keys: &[SortKey],
        publish: Option<u32>,
    ) -> Result<(), AllocError> {
        if self.out.rows.is_arranged(grouped, keys)
            || (self.drop_open_sort(planned) && self.out.rows.is_arranged(grouped, keys))
        {
            return Ok(());
        }
        self.sort(keys, publish)
    }

    fn drop_open_sort(&mut self, planned: &mut Planned<'p>) -> bool {
        let rows = &mut self.out.rows;
        let Some(sort) = rows.open_sort.take() else { return false };
        // What was planned between the sort and here still says it's open, as
        // in Perfetto: only a LIMIT reads that, and it drops the open sort.
        let node = at_mut!(planned, sort.node as usize);
        let input = &mut at_mut!(node.inputs, sort.input as usize).sort;
        let Some(InputSort { unsorted, scan, .. }) = input.take() else { failed!() };
        (rows.arrangements, rows.scan) = (unsorted, scan);
        true
    }

    fn sort(&mut self, keys: &[SortKey], publish: Option<u32>) -> Result<(), AllocError> {
        let rows = &mut self.out.rows;
        // Only one sort fits, as a full list fails.
        if self.out.sort.is_some() {
            return Err(AllocError);
        }
        let sort = OpenSort { node: self.node, input: self.input };
        let keys_copy = SmallVec::fixed_in(self.scoped, keys.len())?;
        keys_copy.extend_from_slice(keys)?;
        let unsorted = rows.arrangements;
        rows.arrangements = Arrangements::NONE;
        rows.arrangements.push(&[], keys_copy);
        rows.open_sort = Some(sort);
        self.out.sort = Some(InputSort {
            keys: keys_copy,
            keep: None,
            publish,
            unsorted,
            scan: rows.scan.take(),
        });
        Ok(())
    }
}

/// Plans each node of `plan`, by id, as Perfetto's `RunBoundPasses` does.
/// A node's inputs come before it, so each is planned after them.
pub fn plan_nodes<'p>(
    scoped: &'p ScopedAllocator<'p>,
    plan: &LogicalPlan<'_>,
) -> Result<&'p mut Planned<'p>, LowerError> {
    let planned = SmallVec::fixed_in(scoped, plan.nodes.len())?;
    for id in 0..plan.nodes.len() {
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
        plan_node_inputs(scoped, plan, planned, id as PlanNodeId)?;
    }
    Ok(planned)
}

/// Plans how each input of node `id` meets its needs, and derives its
/// output. Everything below `id` must already be planned.
fn plan_node_inputs<'p>(
    scoped: &'p ScopedAllocator<'p>,
    plan: &LogicalPlan<'_>,
    planned: &mut Planned<'p>,
    id: PlanNodeId,
) -> Result<(), LowerError> {
    let node = at!(plan.nodes, id as usize);
    let inputs = SmallVec::fixed_in(scoped, node.children.len())?;
    for &child in node.children.iter() {
        check!(child < id);
        let rows = at!(planned, child as usize).output.try_clone(scoped)?;
        inputs.push(PlannedInput { sort: None, rows })?;
    }
    for (i, out) in (0..).zip(inputs.iter_mut()) {
        let mut input = InputPlanner { scoped, node: id, input: i, out };
        input.meet(planned, &node.op.needs(i))?;
    }
    planned.push(PlannedNode { inputs, output: OutputProperties::none(scoped)? })?;
    let mut derive = DeriveContext { scoped, plan, planned, self_: id };
    let output = node.op.derive(&mut derive)?;
    at_mut!(planned, id as usize).output = output;
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::env::Env;

    #[test]
    fn keeps_the_start_of_sorts_too_long_to_hold() {
        let scoped = ScopedAllocator::new(Env::current());
        let mut rows = OutputProperties::none(&scoped).unwrap();
        let key = |column| SortKey { column, descending: false, nulls_first: true };
        let sorted_by: Vec<SortKey> = (0..10).map(key).collect();
        rows.arrangements.push(&[10], &sorted_by);
        let mut ask: Vec<SortKey> = Vec::with_capacity(9);
        ask.push(key(10));
        ask.extend_from_slice(&sorted_by[..8]);
        assert!(rows.is_arranged(1, &ask[..8]));
        assert!(!rows.is_arranged(1, &ask[..9]));
        // Grouping by too many keys says nothing of grouping by fewer.
        let keys: Vec<ColumnId> = (0..9).collect();
        let key_sorts: Vec<SortKey> = (0..9).map(key).collect();
        rows.arrangements.push(&keys, &[]);
        assert!(!rows.is_arranged(8, &key_sorts[..8]));
    }

    #[test]
    fn groups_only_by_the_keys_asked_for() {
        let scoped = ScopedAllocator::new(Env::current());
        let mut rows = OutputProperties::none(&scoped).unwrap();
        let key = |column| SortKey { column, descending: false, nulls_first: true };
        // Two keys on one column group by it once, not by two columns.
        rows.arrangements.push(&[], &[key(0), key(0)]);
        assert!(!rows.is_arranged(2, &[key(0), key(1)]));
    }
}
