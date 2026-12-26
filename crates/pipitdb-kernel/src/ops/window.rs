//! Window functions over partitioned, ordered rows.

use crate::error::Error;
use crate::ops::{Sorting, count_spec};
use crate::plan::DynOp;
use crate::query::{Builder, Column, Expr, Relation};
pub use crate::window::DynWindowFunction;
use crate::window::WindowOp;

/// Adds a window function to a relation.
pub trait Window {
    /// Evaluates `function` over `relation`, partitioned by the first
    /// `partitions` keys of `keys` and ordered by the rest, reading up to 2
    /// `inputs` and an optional column-free `Int64` `scalar` count/offset.
    fn window(
        &mut self,
        relation: Relation,
        partitions: u16,
        keys: Sorting,
        function: DynWindowFunction,
        inputs: [Option<Column>; 2],
        scalar: Option<Expr>,
    ) -> Result<(Relation, Column), Error>;
}

impl Window for Builder<'_> {
    #[inline(never)]
    fn window(
        &mut self,
        relation: Relation,
        partitions: u16,
        keys: Sorting,
        function: DynWindowFunction,
        inputs: [Option<Column>; 2],
        scalar: Option<Expr>,
    ) -> Result<(Relation, Column), Error> {
        let (relation, scalar) = match scalar {
            Some(expr) => {
                let (rel, spec) = count_spec(self, relation, &expr)?;
                (rel, Some(spec))
            }
            None => (relation, None),
        };
        let info = function.info();
        let output = self.add_column(info.output, info.nullable)?;
        let op = WindowOp {
            keys: keys.keys,
            partition_count: partitions,
            function,
            inputs: [inputs[0].map(|c| c.0), inputs[1].map(|c| c.0)],
            scalar,
            output: output.0,
        };
        let relation = self.add(DynOp::new(self.env, op)?, [relation])?;
        Ok((relation, output))
    }
}
