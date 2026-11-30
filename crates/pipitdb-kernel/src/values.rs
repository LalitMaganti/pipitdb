//! `Values`: a source of one row of given values, such as an aggregate's,
//! known without reading any rows.

use crate::column::{ColumnView, DataType};
use crate::containers::SmallVec;
use crate::context::Context;
use crate::error::Error;
use crate::ready::Ready;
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
    ) -> Result<Ready<bool>, Error> {
        if core::mem::replace(done, true) {
            return Ok(Ready::Now(false));
        }
        batch.reset(1);
        for &value in self.values.iter() {
            let mut values = context.values_buffer(8)?;
            *at_mut!(values.as_mut_slice::<i64>(), 0) = value;
            let column = ColumnView::new(context, DataType::Int64, values, None)?;
            batch.push_column(context.env(), column)?;
        }
        Ok(Ready::Now(true))
    }
}
