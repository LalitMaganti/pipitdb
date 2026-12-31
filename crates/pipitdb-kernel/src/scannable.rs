//! `Scannable`: data a pipeline can read, such as a table, and `DynScannable`,
//! the form a `Catalog` hands out.
//!
//! A scannable can write some columns lazily, with a handle saying where
//! their values are, and load them later, for the rows still kept, when
//! something reads them. The optimizer says which, and where they're loaded.

use core::marker::PhantomData;

use crate::allocator::AllocError;
use crate::column::{Bounds, ColumnView, DataType, Forms};
use crate::condition::{CONDITIONS_MAX, Condition};
use crate::containers::SmallVec;
use crate::context::ScanContext;
use crate::env::Env;
use crate::erase::{
    Columns, Erased, LazyColumns, Opaque, Reads, ScannableTable, SourceTable, StateInfo,
    TransformTable, ValueRef,
};
use crate::error::Error;
use crate::row_batch::RowBatch;
use crate::selection::Selection;
use crate::step::{DynSource, DynTransform, Name};

/// Named, typed columns, read into batches. Where a read is lives in
/// `State`, which each run opens, as for a step.
pub trait Scannable {
    /// Where a read is, such as a row group and a row in it. It borrows the
    /// scannable and the columns it was opened with, for `'s`.
    type State<'s>
    where
        Self: 's;

    /// What loading lazy columns keeps between batches, such as a reader for
    /// each column and what it has read. It borrows the scannable, for `'s`.
    /// A scannable none of whose columns can be lazy has `()`.
    type Loader<'s>
    where
        Self: 's;

    /// How many columns there are, numbered from 0.
    fn column_count(&self) -> u32;

    /// What frontends call `column`, such as in `SELECT`.
    fn column_name(&self, column: u32) -> &str;

    /// What `column` holds. Every batch's `column` has this type.
    fn column_type(&self, column: u32) -> DataType;

    /// Whether `column` can hold a null. A scannable that can't tell says it
    /// can.
    fn column_nullable(&self, _column: u32) -> bool {
        true
    }

    /// What kind of key `column` is known to be, if any. By default, none.
    fn column_key(&self, _column: u32) -> Key {
        Key::None
    }

    /// The `index`-th column left out of this scannable because its type
    /// can't be read yet, or `None` once past the last.
    fn unreadable_column(&self, _index: u32) -> Option<(&str, Unreadable)> {
        None
    }

    /// A read of `columns`, in that order, from the first row, each with
    /// the forms it may be written in, some of those `forms` says it can
    /// write it in. What depends only on which columns are read
    /// is worked out here, once, not for each batch. The caller keeps
    /// `columns`, and passes them to each `next`.
    fn open<'s>(
        &'s self,
        context: &mut ScanContext,
        columns: &[(u32, Forms)],
    ) -> Result<Self::State<'s>, Error>;

    /// Resets `batch`, which holds the last batch, and fills it with the
    /// next rows of `columns`, which `state` was opened with, or returns
    /// false when no rows are left. Its columns may view what the scannable
    /// holds.
    fn next<'s>(
        &'s self,
        context: &mut ScanContext,
        columns: &[(u32, Forms)],
        state: &mut Self::State<'s>,
        batch: &mut RowBatch<'s>,
    ) -> Result<bool, Error>;

    /// Opens a scan of `columns` that may skip rows failing `conditions`,
    /// which the plan pushed down from filters (some of them `Bound`s steps
    /// publish as the run goes on). Filters still test every row. By default,
    /// ignores `conditions` and calls `open`.
    fn open_within<'s>(
        &'s self,
        context: &mut ScanContext,
        columns: &[(u32, Forms)],
        conditions: &[Condition],
    ) -> Result<Self::State<'s>, Error> {
        let _ = conditions;
        self.open(context, columns)
    }

    /// How many rows it has, and with `column`, the least and greatest of
    /// that column's values, if they're known exactly without reading them,
    /// as from a file's statistics. By default, `None`.
    fn summary(&self, column: Option<u32>) -> Option<Summary> {
        let _ = column;
        None
    }

    /// The forms `column` can be written in. By default, flat only.
    fn forms(&self, column: u32) -> Forms {
        let _ = column;
        Forms::FLAT
    }

    /// The orders its rows are known to be in, as a scan of it reads them:
    /// each the columns they're sorted by, in order, each with whether it
    /// descends. By default, none.
    fn sorted_by(&self) -> &[&[(u32, bool)]] {
        &[]
    }

    /// A loader, made for each run that loads columns. Only called if
    /// `forms` says a column can be lazy.
    fn new_loader<'s>(&'s self, context: &mut ScanContext) -> Result<Self::Loader<'s>, Error> {
        let _ = context;
        failed!()
    }

    /// The values of `lazy`, which this wrote, for the rows `selection`
    /// keeps: a column of as many rows, in one of `forms`. The rows
    /// it doesn't keep hold any values. Only called if `forms` says a column
    /// can be lazy.
    fn load<'s>(
        &'s self,
        context: &mut ScanContext,
        loader: &mut Self::Loader<'s>,
        lazy: &ColumnView,
        selection: &Selection,
        forms: Forms,
    ) -> Result<ColumnView, Error> {
        let _ = (context, loader, lazy, selection, forms);
        failed!()
    }
}

/// What's known of a scannable's rows without reading them: how many there
/// are, and the least and greatest of a column's values, `None` if it has
/// none that aren't null.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Summary {
    pub rows: i64,
    pub bounds: Option<Bounds>,
}

/// Why a column a table skipped can't be read yet.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u16)]
pub enum Unreadable {
    /// A Parquet `INT96` column.
    Int96 = 1,
    /// A Parquet `FIXED_LEN_BYTE_ARRAY` column.
    FixedLenByteArray = 2,
    /// A Parquet unsigned 64-bit integer column.
    Uint64 = 3,
    /// A Parquet `DECIMAL` column.
    Decimal = 4,
    /// A Parquet nested column (struct, list, or map).
    Nested = 5,
    /// A Parquet repeated column.
    Repeated = 6,
}

impl Unreadable {
    /// The kind whose value is `value`, if any.
    pub const fn from_u16(value: u16) -> Option<Unreadable> {
        Some(match value {
            1 => Unreadable::Int96,
            2 => Unreadable::FixedLenByteArray,
            3 => Unreadable::Uint64,
            4 => Unreadable::Decimal,
            5 => Unreadable::Nested,
            6 => Unreadable::Repeated,
            _ => return None,
        })
    }
}

/// What kind of key a column is known to be, from least to most known, as
/// Perfetto's dataframe columns record. Each kind implies the ones before
/// it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Key {
    /// Not known to be a key.
    None,
    /// No two rows have the same value: Perfetto's `kNoDuplicates`.
    Unique,
    /// Each row's value is one more than the previous row's, as a table's
    /// id is: Perfetto's `Id` storage. Finding a value's row is then simple
    /// arithmetic.
    Id,
}

/// The tables a frontend can read, provided by the embedder.
pub trait Catalog {
    /// What's registered as `name`, if anything.
    fn find(&self, name: &str) -> Option<&DynScannable<'_>>;
}

/// A `Scannable` of any type that lives for `'a`, owned in memory from an
/// `Env`, and its type's functions.
pub struct DynScannable<'a>(Erased<'a, ScannableTable<'static, Opaque>>);

/// Holds `T`'s tables: its own, and those of the steps that scan it and
/// load its lazy columns.
struct Functions<'a, T>(PhantomData<(&'a (), T)>);

impl<'a, T: Scannable + 'a> Functions<'a, T> {
    const TABLE: ScannableTable<'a, T> = ScannableTable {
        column_count: |scannable| scannable.column_count(),
        column_name: |scannable, column| ValueRef::get(scannable).column_name(column),
        column_type: |scannable, column| scannable.column_type(column),
        column_nullable: |scannable, column| scannable.column_nullable(column),
        column_key: |scannable, column| scannable.column_key(column),
        unreadable_column: |scannable, index| ValueRef::get(scannable).unreadable_column(index),
        forms: |scannable, column| scannable.forms(column),
        summary: |scannable, column| scannable.summary(column),
        sorted_by: |scannable| ValueRef::get(scannable).sorted_by(),
        scan: SourceTable::of_reads(&Self::SCAN),
        materialize: TransformTable::of_reads(&Self::MATERIALIZE),
    };

    /// A `Scan`'s: a source of the columns it reads.
    const SCAN: SourceTable<'a, Reads<'a, T, Columns>, T::State<'a>> = SourceTable {
        name: Name::new("Scan"),
        state: StateInfo::new(),
        new_state: |scan, context, state| {
            let scan = ValueRef::get(scan);
            let (columns, conditions) = scan.extra();
            let opened = if conditions.is_empty() {
                scan.value().open(context.scan(), columns)?
            } else {
                scan.value().open_within(context.scan(), columns, conditions)?
            };
            Ok(state.write(opened))
        },
        next: |scan, context, mut state, batch| {
            let scan = ValueRef::get(scan);
            scan.value().next(context.scan(), &scan.extra().0, &mut state, batch)
        },
    };

    /// A `Materialize`'s: a transform that loads the lazy columns it wrote.
    const MATERIALIZE: TransformTable<Reads<'a, T, LazyColumns>, T::Loader<'a>> = TransformTable {
        name: Name::new("Materialize"),
        state: StateInfo::new(),
        new_state: |materialize, context, loader| {
            Ok(loader.write(ValueRef::get(materialize).value().new_loader(context.scan())?))
        },
        process: |materialize, context, mut loader, batch| {
            let materialize = ValueRef::get(materialize);
            let scannable = materialize.value();
            load_lazy(
                materialize.extra(),
                context.scan(),
                batch,
                &mut |context, lazy, selection, forms| {
                    scannable.load(context, &mut loader, lazy, selection, forms)
                },
            )
        },
    };
}

impl<'a> DynScannable<'a> {
    pub fn new<T: Scannable + 'a>(env: &Env, scannable: T) -> Result<DynScannable<'a>, AllocError> {
        Ok(DynScannable(Erased::with_table(env, scannable, &Functions::<'a, T>::TABLE)?))
    }

    pub fn column_count(&self) -> u32 {
        self.0.column_count()
    }

    pub fn column_name(&self, column: u32) -> &str {
        self.0.column_name(column)
    }

    pub fn column_type(&self, column: u32) -> DataType {
        self.0.column_type(column)
    }

    pub fn column_nullable(&self, column: u32) -> bool {
        self.0.column_nullable(column)
    }

    pub fn column_key(&self, column: u32) -> Key {
        self.0.column_key(column)
    }

    pub fn unreadable_column(&self, index: u32) -> Option<(&str, Unreadable)> {
        self.0.unreadable_column(index)
    }

    /// The forms `column` can be written in.
    pub fn summary(&self, column: Option<u32>) -> Option<Summary> {
        self.0.summary(column)
    }

    pub fn forms(&self, column: u32) -> Forms {
        self.0.forms(column)
    }

    /// The orders its rows are known to be in.
    pub fn sorted_by(&self) -> &[&[(u32, bool)]] {
        self.0.sorted_by()
    }

    /// A source of `columns` of this, in that order, each written in one of
    /// the forms with it, maybe skipping rows failing `conditions`, on those
    /// columns.
    pub(crate) fn scan(
        &self,
        env: &Env,
        columns: impl ExactSizeIterator<Item = (u32, Forms)>,
        conditions: SmallVec<Condition>,
    ) -> Result<DynSource<'_>, AllocError> {
        let columns = SmallVec::fixed_from(env, columns)?;
        let column_count = self.column_count();
        // Each set holds flat, which every scannable can write, so checked
        // here, once, not for every column of every batch.
        let allowed = |&(c, f): &(u32, Forms)| {
            c < column_count && f.contains(Forms::FLAT) && self.forms(c).contains(f)
        };
        check!(columns.iter().all(allowed));
        check!(conditions.len() <= CONDITIONS_MAX);
        let read = |condition: &Condition| columns.iter().any(|&(c, _)| c == condition.column());
        check!(conditions.iter().all(read));
        self.0.scan(env, (columns, conditions))
    }

    /// A transform that loads the lazy columns at `positions` in batches,
    /// which this wrote, for the rows each batch keeps, each in one of its
    /// `forms`.
    pub(crate) fn materialize(
        &self,
        env: &Env,
        positions: SmallVec<u32>,
        forms: SmallVec<Forms>,
    ) -> Result<DynTransform<'_>, AllocError> {
        check!(forms.len() == positions.len() && forms.iter().all(|f| f.contains(Forms::FLAT)));
        self.0.materialize(env, (positions, forms))
    }
}

/// Loads a lazy column: the scannable's `load`, with its loader.
type Load<'l> =
    dyn FnMut(&mut ScanContext, &ColumnView, &Selection, Forms) -> Result<ColumnView, Error> + 'l;

/// Loads `batch`'s lazy columns at `positions` with `load`, each in one of
/// its `forms`.
fn load_lazy(
    (positions, forms): &LazyColumns,
    context: &mut ScanContext,
    batch: &mut RowBatch,
    load: &mut Load<'_>,
) -> Result<(), Error> {
    for (&position, &forms) in positions.iter().zip(forms.iter()) {
        let lazy = batch.column(position);
        // A scannable may read a column it could have left lazy.
        if !lazy.is_lazy() {
            continue;
        }
        let column = load(context, lazy, batch.selection(), forms)?;
        check!(!column.is_lazy() && column.row_count() == batch.row_count());
        batch.set_column(position, column);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec as StdVec;
    use core::cell::RefCell;

    use super::*;

    use crate::buffer::Buffer;
    use crate::column::ColumnView;
    use crate::context::Context;
    use crate::context::ScanContext;
    use crate::env::Env;
    use crate::pipeline::Pipeline;
    use crate::selection::Kept;
    use crate::step::{Step, Transform};

    /// One batch, with column `i` holding `i` and `i + 10`.
    struct Columns;

    impl Scannable for Columns {
        type State<'s>
            = bool
        where
            Self: 's;
        type Loader<'s>
            = ()
        where
            Self: 's;

        fn column_count(&self) -> u32 {
            3
        }

        fn column_name(&self, column: u32) -> &str {
            ["a", "b", "c"][column as usize]
        }

        fn column_type(&self, _: u32) -> DataType {
            DataType::Int64
        }

        fn open(&self, _: &mut ScanContext, _: &[(u32, Forms)]) -> Result<bool, Error> {
            Ok(false)
        }

        fn next(
            &self,
            _: &mut ScanContext,
            columns: &[(u32, Forms)],
            done: &mut bool,
            batch: &mut RowBatch,
        ) -> Result<bool, Error> {
            let env = Env::current();
            if *done {
                return Ok(false);
            }
            batch.reset(2);
            for &(column, _) in columns {
                let mut values = Buffer::allocate(env, 16).unwrap();
                let value = i64::from(column);
                values.as_mut_slice::<i64>().copy_from_slice(&[value, value + 10]);
                assert!(
                    batch
                        .push_column(
                            env,
                            ColumnView::new(
                                &mut crate::context::EvalContext::new(env),
                                DataType::Int64,
                                values,
                                None
                            )
                            .unwrap()
                        )
                        .is_ok()
                );
            }
            *done = true;
            Ok(true)
        }
    }

    #[test]
    fn describes_its_columns() {
        let env = Env::current();
        let scannable = DynScannable::new(env, Columns).unwrap();
        assert_eq!(scannable.column_count(), 3);
        assert_eq!(scannable.column_name(1), "b");
        assert!(scannable.column_type(2) == DataType::Int64);
    }

    #[test]
    fn scans_chosen_columns_through_a_pipeline() {
        let env = Env::current();
        let scannable = DynScannable::new(env, Columns).unwrap();
        let columns = [(2, Forms::FLAT), (0, Forms::FLAT)].into_iter();
        let pipeline = Pipeline::with_dependencies(
            scannable.scan(env, columns, SmallVec::fixed(env, 0).unwrap()).unwrap(),
            SmallVec::new(env, 1).unwrap(),
            SmallVec::fixed(env, 0).unwrap(),
        );
        let query = Env::current();
        let mut execution = pipeline.start(query, None).unwrap();
        let mut batch = RowBatch::new();
        assert!(execution.next(&mut batch).unwrap());
        let rows: StdVec<&[i64]> = (0..2).map(|i| batch.column(i).int64s()).collect();
        assert_eq!(rows, [[2, 12], [0, 10]]);
        assert!(!execution.next(&mut batch).unwrap());
    }

    /// Two batches of four rows, of one column, `10 * batch + row`, which can
    /// be lazy, with the batch as its handle. Notes each load: its batch
    /// and the rows it keeps.
    struct Counted<'a> {
        loads: &'a RefCell<StdVec<(u8, StdVec<u16>)>>,
    }

    impl Scannable for Counted<'_> {
        type State<'s>
            = u8
        where
            Self: 's;
        type Loader<'s>
            = ()
        where
            Self: 's;

        fn column_count(&self) -> u32 {
            1
        }

        fn column_name(&self, _: u32) -> &'static str {
            "a"
        }

        fn column_type(&self, _: u32) -> DataType {
            DataType::Int64
        }

        fn open(&self, _: &mut ScanContext, _: &[(u32, Forms)]) -> Result<u8, Error> {
            Ok(0)
        }

        fn next(
            &self,
            context: &mut ScanContext,
            columns: &[(u32, Forms)],
            batches: &mut u8,
            batch: &mut RowBatch,
        ) -> Result<bool, Error> {
            if *batches == 2 {
                return Ok(false);
            }
            assert!(columns[0].1.contains(Forms::LAZY));
            batch.reset(4);
            let column = ColumnView::lazy(context.eval(), DataType::Int64, &[*batches], 4).unwrap();
            assert!(batch.push_column(context.env(), column).is_ok());
            *batches += 1;
            Ok(true)
        }

        fn forms(&self, _: u32) -> Forms {
            Forms::FLAT | Forms::LAZY
        }

        fn new_loader(&self, _: &mut ScanContext) -> Result<(), Error> {
            Ok(())
        }

        fn load(
            &self,
            context: &mut ScanContext,
            (): &mut (),
            lazy: &ColumnView,
            selection: &Selection,
            _: Forms,
        ) -> Result<ColumnView, Error> {
            let (handle, _) = lazy.handle();
            let rows: StdVec<u16> = match selection.kept() {
                Kept::Prefix => (0..4).collect(),
                Kept::None => StdVec::new(),
                Kept::Select(rows) => rows.into(),
            };
            let values = (0..4).map(|row: i32| Some(10 * i64::from(handle[0]) + i64::from(row)));
            self.loads.borrow_mut().push((handle[0], rows));
            Ok(ColumnView::from_int64s(context.eval(), values)?)
        }
    }

    /// Keeps a batch's odd rows.
    struct KeepOdd;

    impl Transform for KeepOdd {
        const NAME: &'static str = "KeepOdd";
        type State = ();

        fn new_state(&self, _: &mut Context) -> Result<(), Error> {
            Ok(())
        }

        fn process(&self, _: &mut Context, (): &mut (), batch: &mut RowBatch) -> Result<(), Error> {
            batch.selection_mut().retain(|row| row % 2 == 1);
            Ok(())
        }
    }

    #[test]
    fn writes_lazy_columns_and_loads_them_for_the_rows_kept() {
        let env = Env::current();
        let loads = RefCell::new(StdVec::new());
        let scannable = DynScannable::new(env, Counted { loads: &loads }).unwrap();
        let source = scannable
            .scan(
                env,
                [(0, Forms::FLAT | Forms::LAZY)].into_iter(),
                SmallVec::fixed(env, 0).unwrap(),
            )
            .unwrap();
        let keep = Step::Transform(DynTransform::new(env, KeepOdd).unwrap());
        let positions = SmallVec::fixed_from(env, [0].into_iter()).unwrap();
        let flat = SmallVec::fixed_from(env, [Forms::FLAT].into_iter()).unwrap();
        let load = Step::Transform(scannable.materialize(env, positions, flat).unwrap());
        let pipeline = Pipeline::with_dependencies(
            source,
            SmallVec::fixed_from(env, [keep, load].into_iter()).unwrap(),
            SmallVec::fixed(env, 0).unwrap(),
        );
        let query = Env::current();
        let mut execution = pipeline.start(query, None).unwrap();
        let mut batch = RowBatch::new();
        let mut kept = StdVec::new();
        while execution.next(&mut batch).unwrap() {
            let column = batch.column(0);
            assert!(!column.is_lazy());
            let Kept::Select(rows) = batch.selection().kept() else { panic!() };
            kept.extend(rows.iter().map(|&row| column.int64s()[usize::from(row)]));
        }
        assert_eq!(kept, [1, 3, 11, 13]);
        // Each batch is loaded once, for the rows it keeps.
        assert_eq!(*loads.borrow(), [(0, vec![1, 3]), (1, vec![1, 3])]);
    }
}
