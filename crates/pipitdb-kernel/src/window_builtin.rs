//! The built-in window functions: `RowNumber`, `Rank`, `DenseRank`, `Lag`,
//! `Lead`, and `WindowAggregate` (lifting any `AggregateFunction` into a
//! window function).

use crate::aggregate::{Accumulators, AggregateCall, DynAggregate};
use crate::column::{ColumnView, DataType};
use crate::context::Context;
use crate::error::Error;
use crate::row_batch::RowBatch;
use crate::window::{WindowArgs, WindowFunction, WindowInfo, WindowPartition, build_column};

#[derive(Clone, Copy)]
enum RankKind {
    RowNumber,
    Rank,
    DenseRank,
}

/// Shared implementation of `ROW_NUMBER()`, `RANK()`, and `DENSE_RANK()`.
#[derive(Clone, Copy)]
pub struct Ranking {
    kind: RankKind,
}

pub struct RowNumber;
impl RowNumber {
    #[must_use]
    #[expect(
        clippy::new_ret_no_self,
        reason = "RowNumber, Rank, DenseRank share one Ranking vtable"
    )]
    pub const fn new() -> Ranking {
        Ranking { kind: RankKind::RowNumber }
    }
}

pub struct Rank;
impl Rank {
    #[must_use]
    #[expect(
        clippy::new_ret_no_self,
        reason = "RowNumber, Rank, DenseRank share one Ranking vtable"
    )]
    pub const fn new() -> Ranking {
        Ranking { kind: RankKind::Rank }
    }
}

pub struct DenseRank;
impl DenseRank {
    #[must_use]
    #[expect(
        clippy::new_ret_no_self,
        reason = "RowNumber, Rank, DenseRank share one Ranking vtable"
    )]
    pub const fn new() -> Ranking {
        Ranking { kind: RankKind::DenseRank }
    }
}

impl WindowFunction for Ranking {
    fn info(&self) -> WindowInfo {
        WindowInfo {
            output: DataType::Int64,
            nullable: false,
            needs_ties: !matches!(self.kind, RankKind::RowNumber),
            accumulator_words: 0,
        }
    }

    fn emit(
        &self,
        context: &mut Context,
        partition: &WindowPartition<'_>,
        _: WindowArgs<'_>,
    ) -> Result<ColumnView, Error> {
        let first = partition.first() as usize;
        let count = partition.count() as usize;
        let mut out = context.values::<i64>(count)?;
        let ties = partition.ties();
        let mut start = first;
        let mut cur_tie = if matches!(self.kind, RankKind::Rank) {
            let t = *at!(ties, start);
            while start > 0 && *at!(ties, start - 1) == t {
                start -= 1;
            }
            t
        } else {
            0
        };
        for i in 0..count {
            #[expect(clippy::cast_possible_wrap, reason = "row index fits in u32")]
            let v = match self.kind {
                RankKind::RowNumber => (first + i) as i64 + 1,
                RankKind::Rank => {
                    let t = *at!(ties, first + i);
                    if t != cur_tie {
                        cur_tie = t;
                        start = first + i;
                    }
                    start as i64 + 1
                }
                RankKind::DenseRank => i64::from(*at!(ties, first + i)) + 1,
            };
            out.push(v);
        }
        Ok(ColumnView::new(context, DataType::Int64, out.finish(), None)?)
    }
}

/// `LAG(value, [offset], [default])` or `LEAD(value, [offset], [default])`.
#[derive(Clone, Copy)]
pub struct Shift {
    data_type: DataType,
    lead: bool,
}

pub struct Lag;
impl Lag {
    #[must_use]
    #[expect(clippy::new_ret_no_self, reason = "Lag and Lead share Shift")]
    pub fn new(data_type: DataType) -> Shift {
        Shift { data_type, lead: false }
    }
}

pub struct Lead;
impl Lead {
    #[must_use]
    #[expect(clippy::new_ret_no_self, reason = "Lag and Lead share Shift")]
    pub fn new(data_type: DataType) -> Shift {
        Shift { data_type, lead: true }
    }
}

impl WindowFunction for Shift {
    fn info(&self) -> WindowInfo {
        WindowInfo {
            output: self.data_type,
            nullable: true,
            needs_ties: false,
            accumulator_words: 0,
        }
    }

    fn emit(
        &self,
        context: &mut Context,
        partition: &WindowPartition<'_>,
        args: WindowArgs<'_>,
    ) -> Result<ColumnView, Error> {
        let Some(input) = args.input(0) else { failed!() };
        let default = args.input(1);
        let step = args.offset(context, 1, u64::MAX)?;
        let count = partition.count() as usize;
        let first = partition.first();
        let total = u64::from(partition.total());

        let resolve = |i: usize| -> Option<(&ColumnView, u32)> {
            #[expect(clippy::cast_possible_truncation, reason = "within batch")]
            let row = first + i as u32;
            let target = if self.lead {
                u64::from(row).checked_add(step).filter(|&t| t < total)
            } else {
                u64::from(row).checked_sub(step)
            };
            if let Some(t) = target {
                #[expect(clippy::cast_possible_truncation, reason = "below `total: u32`")]
                Some(partition.cell(input, t as u32))
            } else if step != u64::MAX
                && let Some(def) = default
            {
                Some(partition.cell(def, row))
            } else {
                None
            }
        };

        build_column(context, self.data_type, count, &resolve)
    }
}

/// Lifts any [`AggregateFunction`](crate::aggregate::AggregateFunction) into a
/// [`WindowFunction`].
#[derive(Clone, Copy)]
pub struct WindowAggregate {
    function: DynAggregate,
}

impl WindowAggregate {
    #[must_use]
    pub fn new(function: impl Into<DynAggregate>) -> WindowAggregate {
        WindowAggregate { function: function.into() }
    }
}

impl WindowFunction for WindowAggregate {
    fn info(&self) -> WindowInfo {
        let info = self.function.info();
        WindowInfo {
            output: info.output,
            nullable: info.nullable,
            needs_ties: true,
            accumulator_words: info.accumulator_words,
        }
    }

    fn update(
        &self,
        context: &mut Context,
        batch: &mut RowBatch,
        inputs: &[u32],
        ties: &[u32],
        prev_ties: u32,
        mut accumulators: Accumulators,
    ) -> Result<(), Error> {
        let call = AggregateCall {
            function: self.function,
            input: inputs.first().copied(),
            distinct: false,
            binding: 0,
        };
        let row_count = batch.row_count();
        let mut run_start = 0usize;
        let mut seen_ties = prev_ties;
        while run_start < ties.len() {
            let t = *at!(ties, run_start);
            let mut run_end = run_start + 1;
            while run_end < ties.len() && *at!(ties, run_end) == t {
                run_end += 1;
            }
            if t >= seen_ties {
                if t > 0 {
                    accumulators.words.copy_within(t as usize - 1, t as usize);
                }
                seen_ties = t + 1;
            }
            batch.selection_mut().reset(row_count);
            #[expect(clippy::cast_possible_truncation, reason = "within batch")]
            batch.selection_mut().keep_range(run_start as u32, (run_end - run_start) as u32);
            let acc = Accumulators { words: accumulators.words.reborrow(), tracking: true };
            call.update(context, batch, Some(at!(ties, run_start..run_end)), None, acc)?;
            run_start = run_end;
        }
        batch.selection_mut().reset(row_count);
        Ok(())
    }

    fn emit(
        &self,
        context: &mut Context,
        partition: &WindowPartition<'_>,
        mut args: WindowArgs<'_>,
    ) -> Result<ColumnView, Error> {
        let Some(accumulators) = args.accumulators() else { failed!() };
        let first = partition.first() as usize;
        let count = partition.count() as usize;
        self.function.finalize(context, accumulators, at!(partition.ties(), first..first + count))
    }
}
