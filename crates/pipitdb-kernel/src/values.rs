//! `Values`: a source of one row of given values, such as an aggregate's,
//! known without reading any rows; and `Empty`, of none.

use crate::column::{ColumnView, DataType};
use crate::containers::SmallVec;
use crate::context::Context;
use crate::error::Error;
use crate::row_batch::RowBatch;
use crate::step::Source;

/// Outputs one row: each column's `Int64`.
pub struct Values {
    pub values: SmallVec<i64>,
}

impl Source for Values {
    const NAME: &'static str = "Values";
    /// Whether the row was output.
    type State = bool;

    fn new_state(&self, _: &mut Context) -> Result<bool, Error> {
        Ok(false)
    }

    fn next(
        &self,
        context: &mut Context,
        done: &mut bool,
        batch: &mut RowBatch,
    ) -> Result<bool, Error> {
        if core::mem::replace(done, true) {
            return Ok(false);
        }
        batch.reset(1);
        for &value in self.values.iter() {
            let mut values = context.values_buffer(8)?;
            *at_mut!(values.as_mut_slice::<i64>(), 0) = value;
            let column = ColumnView::new(context, DataType::Int64, values, None)?;
            batch.push_column(context.env(), column)?;
        }
        Ok(true)
    }
}

/// Outputs no rows.
pub struct Empty;

impl Source for Empty {
    const NAME: &'static str = "Empty";
    type State = ();

    fn new_state(&self, _: &mut Context) -> Result<(), Error> {
        Ok(())
    }

    fn next(&self, _: &mut Context, (): &mut (), _: &mut RowBatch) -> Result<bool, Error> {
        Ok(false)
    }
}
