//! TODO(#1087)

use core::marker::PhantomData;

use crate::allocator::AllocError;
use crate::column::{Bounds, ColumnView, DataType, Forms};
use crate::condition::{CONDITIONS_MAX, Condition};
use crate::containers::SmallVec;
use crate::context::Context;
use crate::env::Env;
use crate::erase::{
    Columns, Erased, LazyColumns, Opaque, Reads, ScannableTable, SourceTable, StateInfo,
    TransformTable, ValueRef,
};
use crate::error::Error;
use crate::row_batch::RowBatch;
use crate::selection::Selection;
use crate::step::{DynSource, DynTransform, Name};

/// TODO(#1087)
pub trait Scannable {
    /// TODO(#1087)
    type State<'s>
    where
        Self: 's;

    /// TODO(#1087)
    type Loader<'s>
    where
        Self: 's;

    /// TODO(#1087)
    fn column_count(&self) -> u32;

    /// TODO(#1087)
    fn column_name(&self, column: u32) -> &str;

    /// TODO(#1087)
    fn column_type(&self, column: u32) -> DataType;

    /// TODO(#1087)
    fn column_nullable(&self, _column: u32) -> bool {
        true
    }

    /// TODO(#1087)
    fn column_key(&self, _column: u32) -> Key {
        Key::None
    }

    /// TODO(#1087)
    fn unreadable_column(&self, _index: u32) -> Option<(&str, Unreadable)> {
        None
    }

    /// TODO(#1087)
    fn open<'s>(
        &'s self,
        context: &mut Context,
        columns: &[(u32, Forms)],
    ) -> Result<Self::State<'s>, Error>;

    /// TODO(#1087)
    fn next<'s>(
        &'s self,
        context: &mut Context,
        columns: &[(u32, Forms)],
        state: &mut Self::State<'s>,
        batch: &mut RowBatch<'s>,
    ) -> Result<bool, Error>;

    /// TODO(#1087)
    fn scan_within<'s>(
        &'s self,
        env: &Env,
        columns: &[(u32, Forms)],
        conditions: &[Condition],
    ) -> Result<Option<DynSource<'s>>, AllocError> {
        let _ = (env, columns, conditions);
        Ok(None)
    }

    /// TODO(#1087)
    fn summary(&self, column: Option<u32>) -> Option<Summary> {
        let _ = column;
        None
    }

    /// TODO(#1087)
    fn forms(&self, column: u32) -> Forms {
        let _ = column;
        Forms::FLAT
    }

    /// TODO(#1087)
    fn sorted_by(&self) -> &[&[(u32, bool)]] {
        &[]
    }

    /// TODO(#1087)
    fn new_loader<'s>(&'s self, context: &mut Context) -> Result<Self::Loader<'s>, Error> {
        let _ = context;
        failed!()
    }

    /// TODO(#1087)
    fn load<'s>(
        &'s self,
        context: &mut Context,
        loader: &mut Self::Loader<'s>,
        lazy: &ColumnView,
        selection: &Selection,
        forms: Forms,
    ) -> Result<ColumnView, Error> {
        let _ = (context, loader, lazy, selection, forms);
        failed!()
    }
}

/// TODO(#1087)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Summary {
    pub rows: i64,
    pub bounds: Option<Bounds>,
}

/// TODO(#1087)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u16)]
pub enum Unreadable {
    /// TODO(#1087)
    Int96 = 1,
    /// TODO(#1087)
    FixedLenByteArray = 2,
    /// TODO(#1087)
    Uint64 = 3,
    /// TODO(#1087)
    Decimal = 4,
    /// TODO(#1087)
    Nested = 5,
    /// TODO(#1087)
    Repeated = 6,
}

impl Unreadable {
    /// TODO(#1087)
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

/// TODO(#1087)
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Key {
    /// TODO(#1087)
    None,
    /// TODO(#1087)
    Unique,
    /// TODO(#1087)
    Id,
}

/// TODO(#1087)
pub trait Catalog {
    /// TODO(#1087)
    fn find(&self, name: &str) -> Option<&DynScannable<'_>>;
}

/// TODO(#1087)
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
        scan_within: |scannable, env, columns, conditions| {
            ValueRef::get(scannable).scan_within(env, columns, conditions)
        },
        scan: SourceTable::of_reads(&Self::SCAN),
        materialize: TransformTable::of_reads(&Self::MATERIALIZE),
    };

    /// A `Scan`'s: a source of the columns it reads.
    const SCAN: SourceTable<'a, Reads<'a, T, Columns>, T::State<'a>> = SourceTable {
        name: Name::new("Scan"),
        state: StateInfo::new(),
        new_state: |scan, context, state| {
            let scan = ValueRef::get(scan);
            Ok(state.write(scan.value().open(context, scan.extra())?))
        },
        next: |scan, context, mut state, batch| {
            let scan = ValueRef::get(scan);
            scan.value().next(context, scan.extra(), &mut state, batch)
        },
    };

    /// A `Materialize`'s: a transform that loads the lazy columns it wrote.
    const MATERIALIZE: TransformTable<Reads<'a, T, LazyColumns>, T::Loader<'a>> = TransformTable {
        name: Name::new("Materialize"),
        state: StateInfo::new(),
        new_state: |materialize, context, loader| {
            Ok(loader.write(ValueRef::get(materialize).value().new_loader(context)?))
        },
        process: |materialize, context, mut loader, batch| {
            let materialize = ValueRef::get(materialize);
            let scannable = materialize.value();
            load_lazy(
                materialize.extra(),
                context,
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

    /// TODO(#1087)
    pub fn summary(&self, column: Option<u32>) -> Option<Summary> {
        self.0.summary(column)
    }

    pub fn forms(&self, column: u32) -> Forms {
        self.0.forms(column)
    }

    /// TODO(#1087)
    pub fn sorted_by(&self) -> &[&[(u32, bool)]] {
        self.0.sorted_by()
    }

    /// TODO(#1087)
    pub fn scan(
        &self,
        env: &Env,
        columns: impl ExactSizeIterator<Item = (u32, Forms)>,
        conditions: &[Condition],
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
        if !conditions.is_empty()
            && let Some(source) = self.0.scan_within(env, &columns, conditions)?
        {
            return Ok(source);
        }
        self.0.scan(env, columns)
    }

    /// TODO(#1087)
    pub fn materialize(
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
    dyn FnMut(&mut Context, &ColumnView, &Selection, Forms) -> Result<ColumnView, Error> + 'l;

/// Loads `batch`'s lazy columns at `positions` with `load`, each in one of
/// its `forms`.
fn load_lazy(
    (positions, forms): &LazyColumns,
    context: &mut Context,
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

        fn open(&self, _: &mut Context, _: &[(u32, Forms)]) -> Result<bool, Error> {
            Ok(false)
        }

        fn next(
            &self,
            _: &mut Context,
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
                                &mut Context::new(env, None),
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
        let pipeline = Pipeline::new(
            scannable.scan(env, columns, &[]).unwrap(),
            SmallVec::new(env, 1).unwrap(),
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

        fn open(&self, _: &mut Context, _: &[(u32, Forms)]) -> Result<u8, Error> {
            Ok(0)
        }

        fn next(
            &self,
            context: &mut Context,
            columns: &[(u32, Forms)],
            batches: &mut u8,
            batch: &mut RowBatch,
        ) -> Result<bool, Error> {
            if *batches == 2 {
                return Ok(false);
            }
            assert!(columns[0].1.contains(Forms::LAZY));
            batch.reset(4);
            let column = ColumnView::lazy(context, DataType::Int64, &[*batches], 4).unwrap();
            assert!(batch.push_column(context.env(), column).is_ok());
            *batches += 1;
            Ok(true)
        }

        fn forms(&self, _: u32) -> Forms {
            Forms::FLAT | Forms::LAZY
        }

        fn new_loader(&self, _: &mut Context) -> Result<(), Error> {
            Ok(())
        }

        fn load(
            &self,
            context: &mut Context,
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
            Ok(ColumnView::from_int64s(context, values)?)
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
        let source =
            scannable.scan(env, [(0, Forms::FLAT | Forms::LAZY)].into_iter(), &[]).unwrap();
        let keep = Step::Transform(DynTransform::new(env, KeepOdd).unwrap());
        let positions = SmallVec::fixed_from(env, [0].into_iter()).unwrap();
        let flat = SmallVec::fixed_from(env, [Forms::FLAT].into_iter()).unwrap();
        let load = Step::Transform(scannable.materialize(env, positions, flat).unwrap());
        let pipeline =
            Pipeline::new(source, SmallVec::fixed_from(env, [keep, load].into_iter()).unwrap());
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
