//! Window functions over partitioned, ordered rows.

use crate::containers::SmallVec;
use crate::error::Error;
use crate::ops::{Nulls, Order, count_spec};
use crate::plan::{DynOp, SortKey};
use crate::query::{Builder, Column, Expr, Relation};
pub use crate::window::DynWindowFunction;
use crate::window::WindowOp;

/// A window specification (`PARTITION BY`, `ORDER BY`, and function inputs),
/// built before [`Window::windowed`].
pub struct Windowing {
    keys: SmallVec<SortKey>,
    partition_count: u16,
    function: DynWindowFunction,
    inputs: [Option<Column>; 2],
    offset: Option<Expr>,
}

impl Windowing {
    /// Partitions by `column`. Must be called before any [`Windowing::order_by`].
    pub fn partition_by(&mut self, column: Column) -> Result<(), Error> {
        check!(self.keys.len() == self.partition_count as usize);
        self.keys.push(SortKey { column: column.0, descending: false, nulls_first: true })?;
        self.partition_count += 1;
        Ok(())
    }

    /// Orders each partition by `column`, in `order` with `nulls`.
    pub fn order_by(&mut self, column: Column, order: Order, nulls: Nulls) -> Result<(), Error> {
        let descending = order == Order::Descending;
        let nulls_first = nulls == Nulls::First;
        Ok(self.keys.push(SortKey { column: column.0, descending, nulls_first })?)
    }

    /// Sets the window function's primary input column.
    pub fn input(&mut self, column: Column) {
        self.inputs[0] = Some(column);
    }

    /// Sets the window function's default/fallback column (for `LAG` / `LEAD`).
    pub fn default(&mut self, column: Column) {
        self.inputs[1] = Some(column);
    }

    /// Sets the window function's column-free `Int64` offset expression.
    pub fn offset(&mut self, expr: Expr) {
        self.offset = Some(expr);
    }
}

/// Evaluates window functions over a relation.
pub trait Window {
    /// Begins a window specification for `function` with up to `keys`
    /// partition and order keys.
    fn window(
        &mut self,
        keys: usize,
        function: impl Into<DynWindowFunction>,
    ) -> Result<Windowing, Error>;

    /// Evaluates `windowing` over `relation`, returning the extended relation
    /// and the new output column.
    fn windowed(
        &mut self,
        relation: Relation,
        windowing: Windowing,
    ) -> Result<(Relation, Column), Error>;
}

impl Window for Builder<'_> {
    fn window(
        &mut self,
        keys: usize,
        function: impl Into<DynWindowFunction>,
    ) -> Result<Windowing, Error> {
        Ok(Windowing {
            keys: SmallVec::fixed(self.env, keys)?,
            partition_count: 0,
            function: function.into(),
            inputs: [None; 2],
            offset: None,
        })
    }

    #[inline(never)]
    fn windowed(
        &mut self,
        relation: Relation,
        windowing: Windowing,
    ) -> Result<(Relation, Column), Error> {
        let Windowing { keys, partition_count, function, inputs, offset } = windowing;
        let (relation, scalar) = match offset {
            Some(expr) => {
                let (rel, spec) = count_spec(self, relation, &expr)?;
                (rel, Some(spec))
            }
            None => (relation, None),
        };
        let info = function.info();
        let output = self.add_column(info.output, info.nullable)?;
        let op = WindowOp {
            keys,
            partition_count,
            function,
            inputs: [inputs[0].map(|c| c.0), inputs[1].map(|c| c.0)],
            scalar,
            output: output.0,
        };
        let relation = self.add(DynOp::new(self.env, op)?, [relation])?;
        Ok((relation, output))
    }
}
