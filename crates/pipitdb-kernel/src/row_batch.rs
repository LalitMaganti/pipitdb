//! TODO(#1087)

use core::marker::PhantomData;

use crate::allocator::AllocError;
use crate::column::ColumnView;
use crate::containers::SmallVec;
use crate::env::Env;
use crate::selection::Selection;

pub const BATCH_ROWS_MAX: u32 = 2048;

/// The most columns a batch can have.
const COLUMNS_MAX: usize = 1 << 31;

/// How many columns a batch has room for once it has any, so most never
/// grow.
const COLUMNS_FIRST: usize = 16;

/// TODO(#1087)
pub struct RowBatch<'a> {
    /// How many rows each column has.
    row_count: u32,
    /// Its columns, once it has had any.
    columns: Option<SmallVec<ColumnView>>,
    /// A bit for each of the first 64 columns, set if it's lent: a copy of
    /// one that outlives the batch, as a table's are. Those after count as
    /// the batch's own, which only means they're copied where they could be
    /// shared.
    lent: u64,
    /// Which of the rows are kept.
    selection: Selection,
    /// What the columns it's lent borrow from, and for how long.
    borrows: PhantomData<&'a ColumnView>,
}

impl<'a> RowBatch<'a> {
    /// TODO(#1087)
    pub fn new() -> RowBatch<'a> {
        RowBatch {
            row_count: 0,
            columns: None,
            lent: 0,
            selection: Selection::all(0),
            borrows: PhantomData,
        }
    }

    /// TODO(#1087)
    #[inline]
    pub fn reset(&mut self, row_count: u32) {
        check!(row_count <= BATCH_ROWS_MAX);
        self.drop_columns();
        self.row_count = row_count;
        self.selection.reset(row_count);
    }

    /// TODO(#1087)
    pub fn selection(&self) -> &Selection {
        &self.selection
    }

    pub fn selection_mut(&mut self) -> &mut Selection {
        &mut self.selection
    }

    /// TODO(#1087)
    pub fn columns_and_selection(&mut self) -> (&[ColumnView], &mut Selection) {
        let columns = self.columns.as_deref().unwrap_or_default();
        (columns, &mut self.selection)
    }

    /// TODO(#1087)
    pub fn copy_from(&mut self, env: &Env, other: &RowBatch) -> Result<(), AllocError> {
        self.reset(other.row_count());
        for i in 0..other.column_count() {
            self.push_column(env, other.column(i).clone())?;
        }
        self.selection_mut().clone_from(other.selection());
        Ok(())
    }

    /// Replaces the batch's columns with `columns`, clearing borrowed bits.
    pub(crate) fn replace_columns(&mut self, columns: SmallVec<ColumnView>) {
        self.columns = Some(columns);
        self.lent = 0;
    }

    /// TODO(#1087)
    pub fn push_column(&mut self, env: &Env, column: ColumnView) -> Result<(), AllocError> {
        check!(column.row_count() == self.row_count);
        self.room(env, 1)?.push(column)
    }

    /// Marks every column currently in the batch as borrowed.
    pub(crate) fn mark_all_borrowed(&mut self) {
        let n = self.column_count() as usize;
        self.lent = if n >= 64 { u64::MAX } else { (1 << n) - 1 };
    }

    /// TODO(#1087)
    #[inline]
    pub fn push_borrowed<I>(&mut self, env: &Env, columns: I) -> Result<(), AllocError>
    where
        I: IntoIterator<Item = &'a ColumnView>,
        I::IntoIter: ExactSizeIterator,
    {
        let columns = columns.into_iter();
        let (added, rows) = (columns.len(), self.row_count);
        let views = self.room(env, added)?;
        let start = views.len();
        views.extend_within(columns.map(|column| {
            check!(column.row_count() == rows);
            column.clone()
        }));
        check!(views.len() == start + added);
        // Bits `start` to `start + added`, of those there are.
        let all = |n: usize| if n >= 64 { u64::MAX } else { (1 << n) - 1 };
        self.lent |= all(start + added) & !all(start);
        Ok(())
    }

    /// The columns, with room for `additional` more.
    #[inline]
    fn room(
        &mut self,
        env: &Env,
        additional: usize,
    ) -> Result<&mut SmallVec<ColumnView>, AllocError> {
        if self.columns.is_none() {
            self.columns = Some(SmallVec::new(env, COLUMNS_MAX)?);
        }
        let Some(views) = &mut self.columns else { failed!() };
        views.reserve(additional.max(COLUMNS_FIRST - views.len().min(COLUMNS_FIRST)))?;
        Ok(views)
    }

    pub fn row_count(&self) -> u32 {
        self.row_count
    }

    pub fn column_count(&self) -> u32 {
        #[expect(clippy::cast_possible_truncation, reason = "at most `COLUMNS_MAX`")]
        self.columns.as_ref().map_or(0, |views| views.len() as u32)
    }

    /// Whether column `index` is lent to the batch by something that
    /// outlives it.
    pub(crate) fn is_borrowed(&self, index: u32) -> bool {
        check!(index < self.column_count());
        index < 64 && self.lent >> index & 1 != 0
    }

    pub fn column(&self, index: u32) -> &ColumnView {
        let Some(views) = &self.columns else { failed!() };
        at!(views, index as usize)
    }

    /// TODO(#1087)
    pub fn pop_column(&mut self) {
        let Some(views) = &mut self.columns else { failed!() };
        let Some(_) = views.pop() else { failed!() };
        let last = views.len();
        self.forget(last);
    }

    /// TODO(#1087)
    pub fn set_column(&mut self, index: u32, column: ColumnView) {
        check!(column.row_count() == self.row_count);
        let Some(views) = &mut self.columns else { failed!() };
        *at_mut!(views, index as usize) = column;
        self.forget(index as usize);
    }

    /// Makes column `index` the batch's own, not lent.
    fn forget(&mut self, index: usize) {
        if index < 64 {
            self.lent &= !(1 << index);
        }
    }

    /// Drops the columns, keeping their memory.
    #[inline(never)]
    fn drop_columns(&mut self) {
        if let Some(views) = &mut self.columns {
            views.clear();
        }
        self.lent = 0;
    }
}

impl Default for RowBatch<'_> {
    fn default() -> Self {
        RowBatch::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::buffer::Buffer;
    use crate::column::DataType;
    use crate::context::Context;
    use crate::env::Env;

    #[test]
    fn holds_columns_of_the_same_length() {
        let env = Env::current();
        let mut values = Buffer::allocate(env, 3 * 8).unwrap();
        values.as_mut_slice::<i64>().copy_from_slice(&[1, 2, 3]);
        let column =
            ColumnView::new(&mut Context::new(env, None), DataType::Int64, values, None).unwrap();

        let mut batch = RowBatch::new();
        batch.reset(3);
        assert!(batch.push_column(env, column.clone()).is_ok());
        assert!(batch.push_column(env, column).is_ok());
        assert_eq!(batch.column(1).int64s(), [1, 2, 3]);

        batch.reset(0);
        assert_eq!(batch.column_count(), 0);
    }
}
