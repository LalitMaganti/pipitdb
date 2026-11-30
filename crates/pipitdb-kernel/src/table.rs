//! `Table`: named columns in row groups, the shape of a Parquet file's
//! footer, held in memory, which queries can scan.

use crate::allocator::AllocError;
use crate::column::{Bounds, ColumnView, DataType, Form, Forms};
use crate::containers::SmallVec;
use crate::context::Context;
use crate::error::Error;
use crate::ready::Ready;
use crate::row_batch::{BATCH_ROWS_MAX, RowBatch};
use crate::scannable::{Key, Scannable, Summary};

use crate::env::Env;
use crate::names::{Name, Names};

/// Each column has a name, a type, and the forms its row groups store it
/// in, which, with flat, are the forms a scan can make it in.
pub struct Table {
    names: Names,
    columns: SmallVec<(Name, DataType, Forms)>,
    row_groups: SmallVec<RowGroup>,
    orders: SmallVec<&'static [(u32, bool)]>,
}

/// How many of a table's first columns can say its rows are sorted by them.
const ORDERED_MAX: usize = 64;

/// Each of the first `ORDERED_MAX` columns' ascending order, as `sorted_by`
/// gives them.
static ORDERS: [[(u32, bool); 1]; ORDERED_MAX] = orders();

const fn orders() -> [[(u32, bool); 1]; ORDERED_MAX] {
    let mut orders = [[(0, false)]; ORDERED_MAX];
    let mut column = 0;
    while column < ORDERED_MAX {
        #[expect(clippy::cast_possible_truncation, reason = "below `ORDERED_MAX`")]
        let id = column as u32;
        orders[column] = [(id, false)];
        column += 1;
    }
    orders
}

/// Rows stored together, at most a batch's: a column of each of the
/// table's types. A scan reads each as one batch.
pub struct RowGroup {
    row_count: u32,
    columns: SmallVec<ColumnView>,
}

impl Table {
    /// A table with a column for each of `columns`' names and types, in
    /// `row_groups` of a column each, with the same number of rows, at most
    /// `BATCH_ROWS_MAX`. The columns' buffers are shared, not copied.
    pub fn new(
        env: &Env,
        columns: &[(&str, DataType)],
        row_groups: &[&[ColumnView]],
    ) -> Result<Table, AllocError> {
        check!(u32::try_from(columns.len()).is_ok());
        let mut groups = SmallVec::fixed(env, row_groups.len())?;
        for &views in row_groups {
            check!(views.len() == columns.len());
            let row_count = views.first().map_or(0, ColumnView::row_count);
            check!(row_count <= BATCH_ROWS_MAX);
            for (view, &(_, data_type)) in views.iter().zip(columns) {
                check!(view.data_type() == data_type && view.row_count() == row_count);
            }
            let views = SmallVec::fixed_from(env, views.iter().cloned())?;
            groups.push(RowGroup { row_count, columns: views })?;
        }
        let name_bytes = columns.iter().map(|(name, _)| name.len()).sum();
        let mut names = Names::fixed(env, name_bytes)?;
        let mut schema = SmallVec::fixed(env, columns.len())?;
        for (i, &(name, data_type)) in columns.iter().enumerate() {
            let stored = groups.iter().map(|group| at!(group.columns, i).forms());
            schema.push((names.add(name)?, data_type, stored.fold(Forms::FLAT, Forms::union)))?;
        }
        let orders = SmallVec::new(env, ORDERED_MAX)?;
        let mut table = Table { names, columns: schema, row_groups: groups, orders };
        // Rows are in order of each column that's an id, which ascends.
        for (column, order) in (0..table.column_count()).zip(&ORDERS) {
            if table.column_key(column) == Key::Id {
                table.orders.push(order)?;
            }
        }
        Ok(table)
    }

    /// The column called `name`, if any.
    #[expect(clippy::cast_possible_truncation, reason = "checked by `new`")]
    pub fn find_column(&self, name: &str) -> Option<u32> {
        let found = self.columns.iter().position(|&(column, ..)| self.names.get(column) == name);
        found.map(|i| i as u32)
    }

    pub fn row_groups(&self) -> &[RowGroup] {
        &self.row_groups
    }
}

impl RowGroup {
    pub fn row_count(&self) -> u32 {
        self.row_count
    }

    pub fn columns(&self) -> &[ColumnView] {
        &self.columns
    }
}

/// Where a scan of a table is.
pub struct ScanState<'s> {
    /// The columns read, in order, each checked to be one of the table's.
    columns: &'s [(u32, Forms)],
    /// Whether each column read is stored only in forms allowed, so all are
    /// lent as they are; known when opened.
    lend: bool,
    /// The next row group.
    row_group: usize,
}

/// Reads each row group as one batch. Nothing is copied, and the batch
/// borrows the table's views, so nothing is counted.
impl Scannable for Table {
    type State<'s> = ScanState<'s>;
    type Loader<'s>
        = ()
    where
        Self: 's;

    #[expect(clippy::cast_possible_truncation, reason = "checked by `new`")]
    fn column_count(&self) -> u32 {
        self.columns.len() as u32
    }

    fn column_name(&self, column: u32) -> &str {
        self.names.get(at!(self.columns, column as usize).0)
    }

    fn column_type(&self, column: u32) -> DataType {
        at!(self.columns, column as usize).1
    }

    fn column_nullable(&self, column: u32) -> bool {
        let views = self.row_groups.iter().map(|group| at!(group.columns, column as usize));
        // A view of any form holds a null if its values, or itself, can. A
        // sequence has no values, and no nulls.
        let nullable = |view: &ColumnView| {
            !view.is_in(Forms::SEQUENCE) && (view.has_nulls() || view.values().validity().is_some())
        };
        views.into_iter().any(nullable)
    }

    fn forms(&self, column: u32) -> Forms {
        at!(self.columns, column as usize).2
    }

    /// By each of its first columns that's an id.
    fn sorted_by(&self) -> &[&[(u32, bool)]] {
        &self.orders
    }

    /// Its rows, which it knows, and an id's bounds, from its first and
    /// last; not another column's, which it would have to read every value
    /// for.
    fn summary(&self, column: Option<u32>) -> Option<Summary> {
        let rows: i64 = self.row_groups.iter().map(|group| i64::from(group.row_count)).sum();
        let Some(column) = column else { return Some(Summary { rows, bounds: None }) };
        if rows == 0 || self.column_key(column) != Key::Id {
            return None;
        }
        let Some(group) = self.row_groups.first() else { failed!() };
        let Form::Sequence(first) = at!(group.columns, column as usize).form() else { failed!() };
        let bounds = Bounds { min: first, max: first.checked_add(rows - 1)? };
        Some(Summary { rows, bounds: Some(bounds) })
    }

    /// An id, if every row group stores the column as a sequence, each
    /// continuing where the previous one ended.
    fn column_key(&self, column: u32) -> Key {
        let mut next = None;
        for group in self.row_groups.iter() {
            let Form::Sequence(first) = at!(group.columns, column as usize).form() else {
                return Key::None;
            };
            if next.is_some_and(|next| next != first) {
                return Key::None;
            }
            next = first.checked_add(i64::from(group.row_count));
        }
        Key::Id
    }

    fn open<'s>(
        &'s self,
        _: &mut Context,
        columns: &'s [(u32, Forms)],
    ) -> Result<ScanState<'s>, Error> {
        check!(columns.iter().all(|&(column, _)| column < self.column_count()));
        let lend = columns.iter().all(|&(column, forms)| forms.contains(self.forms(column)));
        Ok(ScanState { columns, lend, row_group: 0 })
    }

    fn next<'s>(
        &'s self,
        context: &mut Context,
        at: &mut ScanState<'s>,
        batch: &mut RowBatch<'s>,
    ) -> Result<Ready<bool>, Error> {
        loop {
            let Some(row_group) = self.row_groups.get(at.row_group) else {
                return Ok(Ready::Now(false));
            };
            at.row_group += 1;
            // A batch with no rows would be dropped anyway.
            if row_group.row_count == 0 {
                continue;
            }
            batch.reset(row_group.row_count);
            if at.lend {
                // Borrowed: the table outlives the batch.
                let views: &[ColumnView] = &row_group.columns;
                batch.push_borrowed(
                    context.env(),
                    at.columns.iter().map(|&(i, _)| at!(views, i as usize)),
                )?;
                return Ok(Ready::Now(true));
            }
            for &(i, forms) in at.columns {
                let view = at!(row_group.columns, i as usize);
                if view.is_in(forms) {
                    // Borrowed: the table outlives the batch.
                    batch.push_borrowed(context.env(), [view])?;
                } else {
                    // A form `forms` rules out: a flat copy instead.
                    let mut flat = view.clone();
                    flat.make_in(context, forms)?;
                    batch.push_column(context.env(), flat)?;
                }
            }
            return Ok(Ready::Now(true));
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::vec;
    use std::vec::Vec;

    use crate::buffer::Buffer;
    use crate::column::Form;

    use super::*;
    use crate::step::ExpectReady;

    fn int64s(values: impl Iterator<Item = i64>) -> ColumnView {
        let values: Vec<i64> = values.collect();
        let mut buffer = Buffer::allocate(Env::current(), values.len() * 8).unwrap();
        buffer.as_mut_slice::<i64>().copy_from_slice(&values);
        ColumnView::new(&mut Context::new(Env::current(), None), DataType::Int64, buffer, None)
            .unwrap()
    }

    /// Each batch's row count, and its first row.
    fn scan(table: &Table, columns: &[u32]) -> Vec<(u32, Vec<i64>)> {
        let mut context = Context::new(Env::current(), None);
        let columns: Vec<_> = columns.iter().map(|&column| (column, Forms::FLAT)).collect();
        let mut state = table.open(&mut context, &columns).unwrap();
        let mut batch = RowBatch::new();
        let mut batches = Vec::new();
        while table.next(&mut context, &mut state, &mut batch).expect_ready().unwrap() {
            let first = (0..batch.column_count()).map(|i| batch.column(i).int64s()[0]);
            batches.push((batch.row_count(), first.collect()));
        }
        batches
    }

    #[test]
    fn reads_each_row_group_as_a_batch() {
        let first = [int64s(0..2048), int64s((0..2048).map(|i| -i))];
        let empty = [int64s(0..0), int64s(0..0)];
        let second = [int64s(2048..2548), int64s((2048..2548).map(|i| -i))];
        let columns = [("a", DataType::Int64), ("b", DataType::Int64)];
        let table = Table::new(Env::current(), &columns, &[&first, &empty, &second]).unwrap();

        let expected = [(2048, vec![0, 0]), (500, vec![-2048, 2048])];
        assert_eq!(scan(&table, &[1, 0]), expected);
    }

    #[test]
    fn counts_rows_without_columns() {
        let (first, second) = ([int64s(0..2048)], [int64s(0..904)]);
        let table =
            Table::new(Env::current(), &[("a", DataType::Int64)], &[&first, &second]).unwrap();
        let counts: Vec<u32> = scan(&table, &[]).iter().map(|(rows, _)| *rows).collect();
        assert_eq!(counts, [2048, 904]);
    }

    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "BATCH_ROWS_MAX"))]
    #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
    fn checks_row_groups_fit_in_a_batch() {
        let columns = [int64s(0..2049)];
        let _ = Table::new(Env::current(), &[("a", DataType::Int64)], &[&columns]);
    }

    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "data_type"))]
    #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
    fn checks_column_types() {
        let columns = [int64s(0..1)];
        let _ = Table::new(Env::current(), &[("a", DataType::Float64)], &[&columns]);
    }

    #[test]
    fn finds_columns_by_name() {
        let columns = [int64s(0..1), int64s(0..1)];
        let schema = [("ts", DataType::Int64), ("dur", DataType::Int64)];
        let table = Table::new(Env::current(), &schema, &[&columns]).unwrap();
        assert_eq!((table.find_column("dur"), table.find_column("name")), (Some(1), None));
        assert_eq!(table.column_name(0), "ts");
    }

    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "column_count"))]
    #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
    fn checks_columns_read_when_opened() {
        let table =
            Table::new(Env::current(), &[("a", DataType::Int64)], &[&[int64s(0..1)]]).unwrap();
        let _ = table.open(&mut Context::new(Env::current(), None), &[(1, Forms::FLAT)]);
    }

    #[test]
    fn knows_ids_stored_as_one_sequence() {
        let mut context = Context::new(Env::current(), None);
        let mut sequence = |first, rows| ColumnView::sequence(&mut context, first, rows).unwrap();
        let schema = [("id", DataType::Int64)];
        // Its key, and whether its rows are said to be sorted by it.
        let key = |groups: &[&[ColumnView]]| {
            let table = Table::new(Env::current(), &schema, groups).unwrap();
            (table.column_key(0), table.sorted_by() == [&[(0, false)][..]])
        };
        let (first, next, gap) = (sequence(0, 4), sequence(4, 2), sequence(7, 2));
        assert_eq!(key(&[core::slice::from_ref(&first), &[next]]), (Key::Id, true));
        assert_eq!(key(&[&[first], &[gap]]), (Key::None, false));
        assert_eq!(key(&[&[int64s(0..4)]]), (Key::None, false));
        // An id's bounds are its first and last.
        let groups: [&[ColumnView]; 2] = [&[sequence(3, 4)], &[sequence(7, 2)]];
        let table = Table::new(Env::current(), &schema, &groups).unwrap();
        let bounds = table.summary(Some(0)).and_then(|summary| summary.bounds);
        assert_eq!(bounds.map(|bounds| (bounds.min, bounds.max)), Some((3, 8)));
    }

    #[test]
    fn keeps_stored_forms_only_where_allowed() {
        let mut context = Context::new(Env::current(), None);
        let mut indices = Buffer::allocate(Env::current(), 3 * 4).unwrap();
        indices.as_mut_slice::<u32>().copy_from_slice(&[1, 0, 1]);
        let dictionary = ColumnView::dictionary(&mut context, &int64s(5..7), indices).unwrap();
        let table =
            Table::new(Env::current(), &[("a", DataType::Int64)], &[&[dictionary]]).unwrap();
        // Its dictionary's entries hold no nulls.
        assert!(!table.column_nullable(0));
        for forms in [Forms::FLAT | Forms::DICTIONARY, Forms::FLAT] {
            let read = [(0, forms)];
            let mut state = table.open(&mut context, &read).unwrap();
            let mut batch = RowBatch::new();
            assert!(table.next(&mut context, &mut state, &mut batch).expect_ready().unwrap());
            let mut column = batch.column(0).clone();
            let kept = matches!(column.form(), Form::Dictionary(_));
            assert_eq!(kept, forms.contains(Forms::DICTIONARY));
            column.make_in(&mut context, Forms::FLAT).unwrap();
            assert_eq!(column.int64s(), [6, 5, 6]);
        }
    }
}
