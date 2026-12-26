//! `sort`: the breaker that stably sorts rows by their keys, as Perfetto's
//! `core/exec/sort` does. Nulls sort as in SQLite: first ascending, last
//! descending.

use crate::containers::SmallVec;
use crate::context::Context;
use crate::error::Error;
use crate::row_batch::RowBatch;
use crate::step::Breaker;
pub(crate) use order_by::OrderByOp;
pub use sorted_rows::SortKey;
use sorted_rows::SortedRows;

/// The breaker that sorts rows by `keys`, the first first, which must be
/// columns of numbers.
pub struct Sort {
    keys: SmallVec<SortKey>,
}

impl Sort {
    pub fn new(keys: SmallVec<SortKey>) -> Sort {
        Sort { keys }
    }
}

impl Breaker for Sort {
    const NAME: &'static str = "Sort";
    type State = SortedRows;

    fn new_state(&self, context: &mut Context) -> Result<SortedRows, Error> {
        Ok(SortedRows::new(context.env())?)
    }

    fn consume(
        &self,
        context: &mut Context,
        rows: &mut SortedRows,
        input: &RowBatch,
    ) -> Result<(), Error> {
        rows.append(context, input, &self.keys)
    }

    fn finalize(&self, context: &mut Context, rows: &mut SortedRows) -> Result<(), Error> {
        rows.sort(context)?;
        rows.scatter(context)
    }

    fn serve(
        &self,
        context: &mut Context,
        rows: &mut SortedRows,
        output: &mut RowBatch,
    ) -> Result<bool, Error> {
        rows.serve(context, output)
    }
}

#[cfg(test)]
mod tests {
    use crate::containers::BitSlice;
    use crate::pipeline::tests::after_breaker;
    use alloc::vec::Vec;

    use super::*;

    use crate::buffer::Buffer;
    use crate::column::{ColumnView, DataType};
    use crate::env::Env;
    use crate::pipeline::Pipeline;
    use crate::selection::Kept;
    use crate::step::{DynSource, Source};
    use crate::top_k::TopK;

    /// Rows of a key, maybe null, a value and a name.
    type Row = (Option<i64>, i64, &'static str);

    fn batch_of(rows: &[Row], batch: &mut RowBatch) {
        let n = rows.len();
        batch.reset(u32::try_from(n).unwrap());
        let env = Env::current();
        let mut context = Context::new(env, None);
        let mut keys = Buffer::allocate(env, n * 8).unwrap();
        let mut bits = Buffer::allocate(env, BitSlice::<u8>::words_for(n)).unwrap();
        let mut values = Buffer::allocate(env, n * 8).unwrap();
        for (i, &(key, value, _)) in rows.iter().enumerate() {
            keys.as_mut_slice::<i64>()[i] = key.unwrap_or(0);
            BitSlice::of_mut(bits.as_mut_slice::<u8>()).set_if(i, key.is_some());
            values.as_mut_slice::<i64>()[i] = value;
        }
        let keys = ColumnView::new(&mut context, DataType::Int64, keys, Some(bits)).unwrap();
        let values = ColumnView::new(&mut context, DataType::Int64, values, None).unwrap();
        let name = |i: usize| Some(rows[i].2.as_bytes());
        let names = ColumnView::from_strings(&mut context, n, name).unwrap();
        for column in [keys, values, names] {
            assert!(batch.push_column(context.env(), column).is_ok());
        }
    }

    /// Batches of rows, keeping all but every `drop`th, if any.
    struct Rows {
        batches: Vec<Vec<Row>>,
        drop: Option<u16>,
    }

    impl Source for Rows {
        const NAME: &'static str = "Rows";
        type State = usize;

        fn new_state(&self, _: &mut Context) -> Result<usize, Error> {
            Ok(0)
        }

        fn next(
            &self,
            _: &mut Context,
            i: &mut usize,
            batch: &mut RowBatch,
        ) -> Result<bool, Error> {
            let Some(rows) = self.batches.get(*i) else { return Ok(false) };
            *i += 1;
            batch_of(rows, batch);
            if let Some(drop) = self.drop {
                batch.selection_mut().retain(|row| row % drop != 0);
            }
            Ok(true)
        }
    }

    /// Keys of `(column, descending)`.
    fn by(keys: &[(u32, bool)]) -> SmallVec<SortKey> {
        let env = Env::current();
        let keys = keys.iter().map(|&(column, descending)| SortKey {
            column,
            descending,
            nulls_first: !descending,
        });
        SmallVec::fixed_from(env, keys).unwrap()
    }

    /// By the key ascending, then the value descending.
    const KEY_THEN_VALUE: &[(u32, bool)] = &[(0, false), (1, true)];

    /// Each row out of `breaker`, in order.
    fn run<B: Breaker + 'static>(rows: Rows, breaker: B) -> Vec<(Option<i64>, i64, Vec<u8>)> {
        let env = Env::current();
        let input =
            Pipeline::new(DynSource::new(env, rows).unwrap(), SmallVec::new(env, 1).unwrap());
        let (sinks, pipeline) = after_breaker(input, breaker, []);
        let mut execution = pipeline.start_with_sinks(env, None, &sinks, None, &[]).unwrap();
        let mut batch = RowBatch::new();
        let mut out = Vec::new();
        while execution.next(&mut batch).unwrap() {
            assert!(matches!(batch.selection().kept(), Kept::Prefix));
            let (keys, values, names) = (batch.column(0), batch.column(1), batch.column(2));
            for row in 0..batch.row_count() {
                let key = (!keys.is_null(row)).then(|| keys.int64s()[row as usize]);
                let name = names.string_values().get(row as usize).to_vec();
                out.push((key, values.int64s()[row as usize], name));
            }
        }
        out
    }

    #[test]
    fn sorts_by_keys_with_nulls_first() {
        let rows = Rows {
            batches: alloc::vec![
                alloc::vec![(Some(2), 1, "a"), (None, 5, "n"), (Some(1), 1, "b")],
                alloc::vec![(Some(2), 9, "c"), (None, 3, "m"), (Some(1), 1, "e")],
            ],
            drop: None,
        };
        let sorted = run(rows, Sort::new(by(KEY_THEN_VALUE)));
        let names: Vec<Vec<u8>> = sorted.into_iter().map(|row| row.2).collect();
        // Nulls first, `5` before `3`; `b` and `e` tie and stay in order.
        assert_eq!(
            names,
            [
                b"n".to_vec(),
                b"m".to_vec(),
                b"b".to_vec(),
                b"e".to_vec(),
                b"c".to_vec(),
                b"a".to_vec()
            ]
        );
    }

    /// Doubles and each one's row, in one batch.
    struct Doubles(&'static [f64]);

    impl Source for Doubles {
        const NAME: &'static str = "Doubles";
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
            let (env, n) = (context.env(), self.0.len());
            batch.reset(u32::try_from(n).unwrap());
            let mut doubles = Buffer::allocate(env, n * 8)?;
            doubles.as_mut_slice::<f64>().copy_from_slice(self.0);
            let mut rows = Buffer::allocate(env, n * 8)?;
            for (row, out) in (0..).zip(rows.as_mut_slice::<i64>()) {
                *out = row;
            }
            batch.push_column(env, ColumnView::new(context, DataType::Float64, doubles, None)?)?;
            batch.push_column(env, ColumnView::new(context, DataType::Int64, rows, None)?)?;
            Ok(true)
        }
    }

    /// Doubles sort as filters compare them, every NaN above every number, its
    /// sign aside, and -0 tied with 0, but stay as they are.
    #[test]
    fn sorts_doubles_as_filters_compare_them() {
        let env = Env::current();
        let doubles = &[f64::NAN, -f64::NAN, -0.0, 1.0, -1.0, 0.0];
        let input = Pipeline::new(
            DynSource::new(env, Doubles(doubles)).unwrap(),
            SmallVec::new(env, 1).unwrap(),
        );
        // By the double, then by row, descending, to break ties.
        let (sinks, pipeline) = after_breaker(input, Sort::new(by(&[(0, false), (1, true)])), []);
        let mut execution = pipeline.start_with_sinks(env, None, &sinks, None, &[]).unwrap();
        let mut batch = RowBatch::new();
        let (mut rows, mut zero) = (Vec::new(), None);
        while execution.next(&mut batch).unwrap() {
            for (i, &row) in batch.column(1).int64s().iter().enumerate() {
                rows.push(row);
                if row == 2 {
                    zero = Some(batch.column(0).float64s()[i].to_bits());
                }
            }
        }
        assert_eq!(rows, [4, 5, 2, 3, 1, 0]);
        assert_eq!(zero, Some((-0.0_f64).to_bits()));
    }

    #[test]
    fn fails_if_a_key_changes_type() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let keys = [SortKey { column: 0, descending: false, nulls_first: true }];
        let mut held = SortedRows::new(env).unwrap();
        let mut batch = RowBatch::new();
        batch_of(&[(Some(1), 1, "a")], &mut batch);
        assert!(held.append(&mut context, &batch, &keys).is_ok());
        let mut floats = RowBatch::new();
        floats.reset(1);
        let mut values = Buffer::allocate(env, 8).unwrap();
        values.as_mut_slice::<f64>()[0] = 1.0;
        let column = ColumnView::new(&mut context, DataType::Float64, values, None).unwrap();
        assert!(floats.push_column(context.env(), column).is_ok());
        assert!(matches!(held.append(&mut context, &floats, &keys), Err(Error::Unsupported)));
    }

    #[test]
    fn sorts_strings_that_share_long_prefixes() {
        const NAMES: [&str; 6] = ["", "http://a/", "http://a/b", "http://a/ba", "http://b", "zz"];
        // Enough rows that they're sorted by their bytes, not one by one.
        let rows: Vec<Row> =
            (0..60).map(|i| (None, i, NAMES[usize::try_from(i * 5 % 6).unwrap()])).collect();
        let rows = Rows { batches: alloc::vec![rows], drop: None };
        let sorted = run(rows, Sort::new(by(&[(2, false)])));
        // By name, then in the order rows came, as their values are.
        assert!(sorted.windows(2).all(|w| (&w[0].2, w[0].1) < (&w[1].2, w[1].1)));
    }

    #[test]
    fn top_k_keeps_the_first_rows_a_sort_would() {
        // Names that tie, share prefixes, and include the empty one.
        const NAMES: [&str; 7] = ["", "a", "ab", "abc", "b", "ba", "\u{e9}"];
        // Keys at random, ascending and descending, with ties and nulls, over
        // sparse batches; sorted by both keys, and by the first alone, so
        // ties must keep their order.
        let shapes: [fn(i64) -> i64; 3] = [|i| (i * 7919) % 1000, |i| i / 3, |i| -(i / 3)];
        for shape in shapes {
            let rows: Vec<Row> = (0..9000)
                .map(|i| {
                    (
                        (i % 97 != 5).then(|| shape(i)),
                        i,
                        NAMES[usize::try_from(i * 31 % 7).unwrap()],
                    )
                })
                .collect();
            let batches: Vec<Vec<Row>> = rows.chunks(2048).map(<[Row]>::to_vec).collect();
            let rows = || Rows { batches: batches.clone(), drop: Some(5) };
            let sorted = run(rows(), Sort::new(by(KEY_THEN_VALUE)));
            assert!(sorted.windows(2).all(|w| (w[0].0, -w[0].1) <= (w[1].0, -w[1].1)));
            let sorted = run(rows(), Sort::new(by(&[(2, false)])));
            // By name, then in the order rows came, as their values are.
            assert!(sorted.windows(2).all(|w| (&w[0].2, w[0].1) < (&w[1].2, w[1].1)));
            for keys in [KEY_THEN_VALUE, &[(0, false)], &[(2, false)], &[(2, true), (0, false)]] {
                let all = run(rows(), Sort::new(by(keys)));
                for count in [0, 1, 100, 3000, u32::MAX] {
                    let top = run(rows(), TopK::new(by(keys), count, None));
                    assert_eq!(top, all[..all.len().min(count as usize)], "{count}");
                }
            }
        }
    }
}

/// `OrderByOp`: its child's rows sorted by keys, as `ORDER BY` does.
mod order_by {
    use crate::containers::SmallVec;
    use crate::error::Error;
    use crate::expression::Exprs;
    use crate::lower::{LowerError, Lowering};
    use crate::optimize::{Needed, Pruned};
    use crate::output_properties::{Arranged, DeriveContext, InputNeeds, OutputProperties};
    use crate::plan::{Bounded, ColumnId, Op, PlanNode, Scope, SortKey};

    /// Outputs its child's rows, with the same columns, sorted stably by `keys`,
    /// the first first. It needs its input sorted, which planning does only if
    /// it isn't known to be, and only for as many rows as a LIMIT just above
    /// reads. It reads every column, so each is made flat before it's held.
    pub struct OrderByOp {
        pub keys: SmallVec<SortKey>,
        /// The slot a `TopK` it becomes publishes a `Bound` on its first key in,
        /// if planning gave it one.
        pub publish: Option<u32>,
    }

    impl<'c> Op<'c> for OrderByOp {
        /// A condition can be applied before the sort: sorting doesn't change
        /// which rows pass.
        fn moves_condition(&self, _: ColumnId) -> Option<u32> {
            Some(0)
        }

        /// Its first key, which a `TopK` it becomes publishes a bound on once
        /// it holds enough rows.
        fn give_bound(
            &mut self,
            _: &Exprs,
            slot: u32,
            bounded: Bounded<'_>,
        ) -> Option<(u32, ColumnId)> {
            let first = self.keys.first()?.column;
            bounded(first).then(|| {
                self.publish = Some(slot);
                (0, first)
            })
        }

        /// Its input's columns.
        fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
            for key in self.keys.iter() {
                scope.read(0, key.column)?;
            }
            scope.pass(0);
            Ok(())
        }

        /// Makes no columns, and needs its keys.
        fn prune(&mut self, needed: &mut Needed) -> Pruned {
            for key in self.keys.iter() {
                needed.need(key.column);
            }
            Pruned::Keep
        }

        fn needs(&self, _: u32) -> InputNeeds<'_> {
            let arranged = Some(Arranged { grouped: 0, keys: &self.keys, publish: self.publish });
            InputNeeds { arranged }
        }

        fn derive<'p>(
            &self,
            c: &mut DeriveContext<'p, '_, 'c>,
        ) -> Result<OutputProperties<'p>, LowerError> {
            Ok(c.input(0).try_clone(c.scoped())?)
        }

        fn lower(
            &self,
            node: &PlanNode<'c>,
            lowering: &mut Lowering<'_, '_, 'c>,
        ) -> Result<(), LowerError> {
            check!(node.children.len() == 1);
            lowering.lower_input(node, 0)
        }
    }
}

/// `RowBlocks`: rows of a fixed number of bytes, appended in blocks the
/// size of a batch's column of values, so a block let go of serves the next
/// column buffer taken, and rows that are done with can be let go of a
/// block at a time.
mod row_blocks {
    use crate::buffer::Buffer;
    use crate::containers::SmallVec;
    use crate::context::Context;
    use crate::error::Error;
    use crate::row_batch::BATCH_ROWS_MAX;

    /// How many bytes a block holds.
    const BLOCK_BYTES: usize = BATCH_ROWS_MAX as usize * 8;

    pub(crate) struct RowBlocks {
        /// How many bytes a row has.
        stride: usize,
        /// How many rows a block holds.
        block_rows: u32,
        /// `block_rows`' reciprocal, to divide by it with a multiply.
        reciprocal: u64,
        /// Each block, its rows below `len` written; `None` once let go of.
        blocks: SmallVec<Option<Buffer>>,
        /// The first block not let go of.
        kept: usize,
        /// How many rows there are.
        len: u32,
    }

    impl RowBlocks {
        pub(crate) fn new(context: &Context, stride: usize) -> Result<RowBlocks, Error> {
            check!(stride > 0 && stride <= BLOCK_BYTES);
            #[expect(clippy::cast_possible_truncation, reason = "at most `BLOCK_BYTES`")]
            let block_rows = (BLOCK_BYTES / stride) as u32;
            let reciprocal = u64::MAX / u64::from(block_rows) + 1;
            let blocks = SmallVec::new(context.env(), 1 << 24)?;
            Ok(RowBlocks { stride, block_rows, reciprocal, blocks, kept: 0, len: 0 })
        }

        pub(crate) fn len(&self) -> u32 {
            self.len
        }

        pub(crate) fn stride(&self) -> usize {
            self.stride
        }

        /// The block row `row` is in, and which of its rows it is.
        #[inline]
        fn locate(&self, row: u32) -> (usize, usize) {
            #[expect(clippy::cast_possible_truncation, reason = "the high word")]
            let block = ((u128::from(self.reciprocal) * u128::from(row)) >> 64) as u32;
            (block as usize, ((row - block * self.block_rows) as usize) * self.stride)
        }

        /// The bytes of row `row`, which mustn't be let go of.
        #[inline]
        pub(crate) fn get(&self, row: u32) -> &[u8] {
            check!(row < self.len);
            let (block, at) = self.locate(row);
            let Some(block) = at!(self.blocks, block) else { failed!() };
            at!(block.as_slice::<u8>(), at..at + self.stride)
        }

        /// Appends `count` rows, which `write` writes into the bytes given, whole
        /// rows one after another, each call's first its row's number.
        pub(crate) fn extend(
            &mut self,
            context: &mut Context,
            count: u32,
            mut write: impl FnMut(u32, &mut [u8]),
        ) -> Result<(), Error> {
            let end = self.len.checked_add(count).ok_or(Error::OutOfMemory)?;
            while self.len < end {
                let (block, at) = self.locate(self.len);
                if block == self.blocks.len() {
                    // Zeroed, as `write` is given whole rows to write in place.
                    let mut bytes = context.values::<u8>(BLOCK_BYTES)?;
                    bytes.fill(0);
                    self.blocks.push(Some(bytes.finish()))?;
                }
                let take =
                    (self.block_rows as usize - at / self.stride).min((end - self.len) as usize);
                let Some(buffer) = at_mut!(self.blocks, block) else { failed!() };
                write(self.len, at_mut!(buffer.as_mut_slice::<u8>(), at..at + take * self.stride));
                #[expect(clippy::cast_possible_truncation, reason = "at most a block's")]
                let take = take as u32;
                self.len += take;
            }
            Ok(())
        }

        /// Calls `write` with the rows of each block, and its first row's
        /// number.
        pub(crate) fn for_each_block_mut(&mut self, mut write: impl FnMut(u32, &mut [u8])) {
            let mut first = 0;
            for block in self.blocks.iter_mut() {
                let rows = self.block_rows.min(self.len - first);
                let Some(block) = block else { failed!() };
                write(first, at_mut!(block.as_mut_slice::<u8>(), ..rows as usize * self.stride));
                first += rows;
            }
        }

        /// Lets go of the blocks whose rows are all below `row`, and if
        /// `discard`, of their pages too, as they won't be reused soon.
        pub(crate) fn let_go_below(&mut self, row: u32, discard: bool) {
            let (block, _) = self.locate(row.min(self.len));
            for block in at_mut!(self.blocks, self.kept.min(block)..block) {
                match block.take() {
                    Some(block) if discard => block.discard(),
                    _ => {}
                }
            }
            self.kept = self.kept.max(block);
        }

        /// Lets go of every block.
        pub(crate) fn free(&mut self) {
            for block in self.blocks.iter_mut() {
                if let Some(block) = block.take() {
                    block.discard();
                }
            }
            self.kept = self.blocks.len();
        }
    }
}

/// `RowLayout`: rows laid out in fixed-width slots whose bytes compare as
/// their values do, as Perfetto's `core/common/row_layout.h` lays them out.
/// After Arrow's row format:
/// <https://arrow.apache.org/blog/2022/11/07/multi-column-sorts-in-arrow-rust-part-2/>
pub(crate) mod row_layout {
    use crate::allocator::AllocError;
    use crate::containers::SmallVec;
    use crate::env::Env;
    use crate::ordered::{float_key, key_if, key_value};

    /// What a slot holds.
    #[derive(Clone, Copy)]
    pub(crate) enum Type {
        /// A string's rank among the strings sorted.
        Uint32,
        /// An integer.
        Int64,
        /// A float.
        Float64,
    }

    /// A column to lay out.
    #[derive(Clone, Copy)]
    pub(crate) struct Column {
        pub(crate) data_type: Type,
        pub(crate) descending: bool,
        pub(crate) nulls_first: bool,
    }

    /// Where a column is in each row. Small enough to pass in a register:
    /// `write` takes it by value, so its fields stay in registers while row
    /// bytes are written.
    #[derive(Clone, Copy)]
    pub(crate) struct Slot {
        pub(crate) offset: u16,
        pub(crate) stride: u16,
        pub(crate) descending: bool,
        pub(crate) nulls_first: bool,
    }

    /// A slot for each column, one after another in each row. Each slot starts
    /// with 0xFF if the row has a value and 0 if not, inverted when nulls sort
    /// last; a descending slot's value bits are inverted.
    pub(crate) struct RowLayout {
        slots: SmallVec<Slot>,
        stride: u32,
    }

    impl RowLayout {
        pub(crate) fn new(
            env: &Env,
            columns: impl ExactSizeIterator<Item = Column>,
        ) -> Result<RowLayout, AllocError> {
            let mut slots = SmallVec::fixed(env, columns.len())?;
            let mut stride = 0_u32;
            for column in columns {
                let Ok(offset) = u16::try_from(stride) else { return Err(AllocError) };
                let (descending, nulls_first) = (column.descending, column.nulls_first);
                slots.push(Slot { offset, stride: 0, descending, nulls_first })?;
                stride += 1 + value_size(column.data_type);
            }
            let Ok(slot_stride) = u16::try_from(stride) else { return Err(AllocError) };
            for slot in slots.iter_mut() {
                slot.stride = slot_stride;
            }
            Ok(RowLayout { slots, stride })
        }

        pub(crate) fn stride(&self) -> u32 {
            self.stride
        }

        pub(crate) fn slot(&self, column: usize) -> Slot {
            *at!(self.slots, column)
        }

        /// Writes `slot` of the first `count` rows of `rows`, each row `i`'s
        /// value `get(i)`, `None` if it has none.
        #[inline]
        pub(crate) fn write<T: Encode>(
            slot: Slot,
            count: u32,
            get: impl Fn(u32) -> Option<T>,
            rows: &mut [u8],
        ) {
            let (offset, stride) = (usize::from(slot.offset), usize::from(slot.stride));
            check!(count as usize * stride <= rows.len());
            for i in 0..count {
                let to = at_mut!(rows, i as usize * stride + offset..);
                let (flag, bits) = encode_nullable(slot, get(i));
                *at_mut!(to, 0) = flag;
                let bits = bits.to_be_bytes();
                at_mut!(to, 1..=T::SIZE).copy_from_slice(at!(bits, 8 - T::SIZE..));
            }
        }
    }

    /// The flag and value bits `write` lays out in `slot` for `value`: as a
    /// pair, they order as the bytes do.
    pub(crate) fn encode_nullable<T: Encode>(slot: Slot, value: Option<T>) -> (u8, u64) {
        let invert = if slot.descending { u64::MAX } else { 0 };
        let flag_invert = if slot.nulls_first { 0 } else { u8::MAX };
        let flag = u8::from(value.is_some()).wrapping_neg() ^ flag_invert;
        (flag, value.map_or(0, |value| value.encode() ^ invert))
    }

    /// The integer `write` laid out in `slot` of `row`; `None` if it has none.
    /// A double's isn't decoded: its key is of its canonical value.
    pub(crate) fn decode(slot: Slot, row: &[u8]) -> Option<i64> {
        let at = usize::from(slot.offset);
        let flag_invert = if slot.nulls_first { 0 } else { u8::MAX };
        if *at!(row, at) ^ flag_invert == 0 {
            return None;
        }
        Some(decode_value(slot, at!(row, at + 1..at + 9)))
    }

    /// The word `write` laid out in `slot` of a row from its value's `bytes`,
    /// after any flag.
    #[inline]
    pub(crate) fn decode_value(slot: Slot, bytes: &[u8]) -> i64 {
        let invert = if slot.descending { u64::MAX } else { 0 };
        let mut be = [0; 8];
        be.copy_from_slice(bytes);
        key_value(u64::from_be_bytes(be), invert)
    }

    fn value_size(data_type: Type) -> u32 {
        match data_type {
            Type::Uint32 => 4,
            Type::Int64 | Type::Float64 => 8,
        }
    }

    /// A value as bits whose unsigned order is the value's, in the low `SIZE`
    /// bytes.
    pub(crate) trait Encode: Copy {
        const SIZE: usize;
        fn encode(self) -> u64;
    }

    impl Encode for u32 {
        const SIZE: usize = 4;
        fn encode(self) -> u64 {
            u64::from(self)
        }
    }

    impl Encode for i64 {
        const SIZE: usize = 8;
        fn encode(self) -> u64 {
            (self ^ i64::MIN).cast_unsigned()
        }
    }

    /// An integer, or a float's bits, as a column of either holds it.
    #[derive(Clone, Copy)]
    pub(crate) struct Word {
        pub(crate) bits: i64,
        pub(crate) float: bool,
    }

    impl Encode for Word {
        const SIZE: usize = 8;
        /// As `f64`'s if a float, and `i64`'s if not.
        fn encode(self) -> u64 {
            key_if(self.bits, self.float).encode()
        }
    }

    impl Encode for f64 {
        const SIZE: usize = 8;
        /// As `float_key`'s.
        fn encode(self) -> u64 {
            float_key(self).encode()
        }
    }

    #[cfg(test)]
    mod tests {
        use alloc::vec::Vec;
        use core::cmp::Ordering;

        use super::*;

        fn expect_ordered<T: Encode>(data_type: Type, ascending: &[Option<T>]) {
            let env = Env::current();
            let count = u32::try_from(ascending.len()).unwrap();
            for (descending, expected) in [(false, Ordering::Less), (true, Ordering::Greater)] {
                let layout = RowLayout::new(
                    env,
                    [Column { data_type, descending, nulls_first: !descending }].into_iter(),
                )
                .unwrap();
                let mut rows = alloc::vec![0; layout.stride() as usize * ascending.len()];
                RowLayout::write(layout.slot(0), count, |i| ascending[i as usize], &mut rows);
                let rows: Vec<_> = rows.chunks(layout.stride() as usize).collect();
                for (i, pair) in rows.windows(2).enumerate() {
                    assert_eq!(pair[0].cmp(pair[1]), expected, "{i}");
                }
            }
        }

        #[test]
        fn bytes_sort_as_values() {
            let ints = [i64::MIN, -(1 << 40), -1, 0, 1, 1 << 40, i64::MAX];
            expect_ordered(Type::Int64, &ints.map(Some));
            let floats = [f64::NEG_INFINITY, -1e300, -1.5, -0.0, 1e-300, 1.5, 1e300, f64::INFINITY];
            expect_ordered(Type::Float64, &floats.map(Some));
            expect_ordered(Type::Uint32, &[0, 1, 255, 256, u32::MAX].map(Some));
            // Nulls sort first.
            expect_ordered(Type::Int64, &[None, Some(i64::MIN), Some(0)]);
        }

        #[test]
        fn slots_sit_one_after_another() {
            let env = Env::current();
            let columns = [
                Column { data_type: Type::Int64, descending: false, nulls_first: true },
                Column { data_type: Type::Float64, descending: false, nulls_first: true },
                Column { data_type: Type::Int64, descending: true, nulls_first: false },
            ];
            let layout = RowLayout::new(env, columns.into_iter()).unwrap();
            assert_eq!(layout.slot(0).offset, 0);
            assert_eq!(layout.slot(1).offset, 9);
            assert_eq!(layout.slot(2).offset, 18);
            assert_eq!(layout.stride(), 27);
            assert_eq!(layout.slot(1).stride, 27);
        }

        #[test]
        fn decodes_what_it_lays_out() {
            let env = Env::current();
            let values = [Some(-3), None, Some(0), Some(i64::MAX), Some(i64::MIN)];
            for descending in [false, true] {
                for nulls_first in [false, true] {
                    let column = Column { data_type: Type::Int64, descending, nulls_first };
                    let layout = RowLayout::new(env, [column].into_iter()).unwrap();
                    let stride = layout.stride() as usize;
                    let get = |i: u32| values[i as usize].map(|bits| Word { bits, float: false });
                    let mut rows = alloc::vec![0; stride * values.len()];
                    RowLayout::write(layout.slot(0), 5, get, &mut rows);
                    for (i, row) in (0..).zip(rows.chunks(stride)) {
                        assert_eq!(decode(layout.slot(0), row), values[i as usize], "{i}");
                        let (flag, value) = encode_nullable(layout.slot(0), get(i));
                        assert_eq!((row[0], &row[1..]), (flag, &value.to_be_bytes()[..]), "{i}");
                    }
                }
            }
        }
    }
}

/// `sort_row_layout`: stably sorts rows laid out by a `RowLayout`, as
/// Perfetto's `core/util/row_layout_sort.cc` does. It sorts on the bytes
/// which differ between rows, as many as fit packed above the row's number
/// in one word, so that sorting doesn't read the rows again. Rows which
/// agree on those bytes are then sorted on the next, and so on, with the
/// same sort.
mod row_layout_sort {
    use core::cmp::Ordering;

    use super::row_blocks::RowBlocks;
    use super::row_layout::Slot;
    use crate::allocator::AllocError;
    use crate::buffer::Unwritten;
    use crate::containers::{Array, SmallVec};
    use crate::env::Env;
    use crate::ordered::key_value;
    use crate::radix_sort::{Scratch, sort_words};
    use crate::row_batch::BATCH_ROWS_MAX;

    /// Rows of `stride` bytes each.
    #[derive(Clone, Copy)]
    struct Rows<'a> {
        blocks: &'a RowBlocks,
        stride: usize,
        count: u32,
    }

    impl<'a> Rows<'a> {
        fn get(self, row: u32) -> &'a [u8] {
            self.blocks.get(row)
        }
    }

    /// The order rows are already in, as far as it helps.
    struct ExistingOrder {
        /// Whether the rows are sorted already.
        sorted: bool,
        /// Whether each row sorts before the one before it.
        strictly_descending: bool,
    }

    /// Stops as soon as the rows are neither sorted nor strictly descending,
    /// which for most input is within a few rows.
    fn find_existing_order(rows: Rows) -> ExistingOrder {
        let (mut sorted, mut descending) = (true, true);
        let mut r = 1;
        while r < rows.count && (sorted || descending) {
            let cmp = rows.get(r - 1).cmp(rows.get(r));
            sorted &= cmp != Ordering::Greater;
            descending &= cmp == Ordering::Greater;
            r += 1;
        }
        ExistingOrder { sorted, strictly_descending: descending }
    }

    /// The positions of the bytes which differ between any two rows.
    fn find_varying_bytes(
        scoped: &crate::allocator::ScopedAllocator<'_>,
        env: &Env,
        rows: Rows,
    ) -> Result<SmallVec<u32>, AllocError> {
        let stride = rows.stride;
        let differs = scoped.slice_zeroed::<u8>(stride)?;
        let first = rows.get(0);
        for r in 1..rows.count {
            for (diff, (&byte, &first)) in differs.iter_mut().zip(rows.get(r).iter().zip(first)) {
                *diff |= byte ^ first;
            }
        }
        let count = differs.iter().filter(|&&d| d != 0).count();
        let mut varying = SmallVec::fixed(env, count)?;
        for (b, &d) in differs.iter().enumerate() {
            if d != 0 {
                #[expect(clippy::cast_possible_truncation, reason = "a stride is at most 65,535")]
                varying.push(b as u32)?;
            }
        }
        Ok(varying)
    }

    /// Packs the bytes of `row` at `varying`, most significant first, into an
    /// integer which orders as they do.
    fn pack_key(row: &[u8], varying: &[u32]) -> u64 {
        varying.iter().fold(0, |key, &b| (key << 8) | u64::from(*at!(row, b as usize)))
    }

    /// How a row's bytes and number are packed into a word.
    #[derive(Clone, Copy)]
    pub(crate) struct Words {
        /// The low bits, which hold the row's number.
        row_bits: u32,
        /// How many of its varying bytes a word holds above them.
        key_bytes: usize,
    }

    impl Words {
        /// For at least 2 rows.
        fn of(count: u32) -> Words {
            let row_bits = u32::BITS - (count - 1).leading_zeros();
            Words { row_bits, key_bytes: ((u64::BITS - row_bits) / 8) as usize }
        }

        /// The word of row `r`, `row`, holding its bytes at `varying`, at most
        /// `key_bytes`.
        fn word(self, row: &[u8], varying: &[u32], r: u32) -> u64 {
            pack_key(row, varying) << self.row_bits | u64::from(r)
        }

        fn key(self, word: u64) -> u64 {
            word >> self.row_bits
        }

        pub(crate) fn row(self, word: u64) -> u32 {
            #[expect(clippy::cast_possible_truncation, reason = "at most 31 bits")]
            let row = (word & ((1 << self.row_bits) - 1)) as u32;
            row
        }
    }

    /// Sorts each run of words with equal keys on the varying bytes from
    /// `from` on, as many at a time as a word holds, with the same sort.
    fn sort_ties(
        words: &mut [u64],
        rows: Rows,
        varying: &[u32],
        from: usize,
        packing: Words,
        scratch: &mut Scratch,
    ) {
        let next = at!(varying, from..(from + packing.key_bytes).min(varying.len()));
        let mut i = 0;
        while i < words.len() {
            let mut j = i + 1;
            while j < words.len() && packing.key(*at!(words, j)) == packing.key(*at!(words, i)) {
                j += 1;
            }
            if j - i > 1 {
                let tied = at_mut!(words, i..j);
                for word in tied.iter_mut() {
                    let r = packing.row(*word);
                    *word = packing.word(rows.get(r), next, r);
                }
                sort_words(tied, scratch);
                if varying.len() > from + packing.key_bytes {
                    let from = from + packing.key_bytes;
                    sort_ties(tied, rows, varying, from, packing, scratch);
                }
            }
            i = j;
        }
    }

    /// Rows in order.
    pub(crate) enum Sorted {
        /// The `count` rows in the order they're held, or reversed.
        Held { reverse: bool, count: u32 },
        /// Each row's word, in order. If they hold every byte that varies, at
        /// `varying`, `fixed` is the bytes of the first row, as every other byte
        /// is in every row.
        Words {
            words: Array<u64>,
            packing: Words,
            varying: SmallVec<u32>,
            fixed: Option<SmallVec<u8>>,
        },
    }

    impl Sorted {
        /// The row `i`th in order.
        pub(crate) fn row(&self, i: u32) -> u32 {
            match self {
                Sorted::Held { reverse: false, .. } => i,
                Sorted::Held { reverse: true, count } => count - 1 - i,
                Sorted::Words { words, packing, .. } => packing.row(*at!(words, i as usize)),
            }
        }

        /// The words, and how to read `slot`, of 8-byte integers, from them, if
        /// they hold every key.
        pub(crate) fn slot_in_words(&self, slot: Slot) -> Option<(&[u64], SlotInWords)> {
            let Sorted::Words { words, packing, varying, fixed: Some(fixed) } = self else {
                return None;
            };
            Some((words, SlotInWords::new(*packing, varying, fixed, slot)))
        }
    }

    /// How to read a slot of 8-byte values from the words of rows whose every
    /// key they hold: its bytes are `fixed`'s, but for those the word's key
    /// holds.
    pub(crate) struct SlotInWords {
        /// How the varying bytes of each row are packed in its words.
        packing: Words,
        /// The slot it reads.
        slot: Slot,
        /// The value's bytes, big-endian, where the key doesn't hold them.
        value: u64,
        /// The flag's byte, where the key doesn't hold it.
        flag: u8,
        /// Where the flag is in the key: none if it doesn't vary.
        flag_shift: u32,
        /// The flag's bits at `flag_shift`: none if it doesn't vary.
        flag_mask: u8,
        /// Each run of the value's bytes the key holds: where it is in the key,
        /// where in the value, and its bits.
        runs: [(u32, u32, u64); 8],
        /// How many of `runs` there are.
        len: usize,
    }

    impl SlotInWords {
        pub(crate) fn new(
            packing: Words,
            varying: &[u32],
            fixed: &[u8],
            slot: Slot,
        ) -> SlotInWords {
            let flag_at = usize::from(slot.offset);
            let start = flag_at + 1;
            let mut bytes = [0; 8];
            bytes.copy_from_slice(at!(fixed, start..start + 8));
            let (mut value, flag) = (u64::from_be_bytes(bytes), *at!(fixed, flag_at));
            let runs = [(0, 0, 0); 8];
            let (flag_shift, flag_mask) = (0, 0);
            let mut in_words =
                SlotInWords { packing, slot, value: 0, flag, flag_shift, flag_mask, runs, len: 0 };
            #[expect(clippy::cast_possible_truncation, reason = "at most 8 bytes")]
            let count = varying.len() as u32;
            for (v, &b) in (0_u32..).zip(varying) {
                let (b, from) = (b as usize, (count - 1 - v) * 8);
                if b == flag_at {
                    (in_words.flag_shift, in_words.flag_mask) = (from, 0xff);
                }
                if !(start..start + 8).contains(&b) {
                    continue;
                }
                #[expect(clippy::cast_possible_truncation, reason = "within a value")]
                let to = (7 - (b - start) as u32) * 8;
                value &= !(0xff << to);
                // A byte after the last of a run, in both, extends it.
                let last = in_words.len.checked_sub(1).map(|r| at_mut!(in_words.runs, r));
                match last {
                    Some((run_from, run_to, mask))
                        if *run_from == from + 8 && *run_to == to + 8 =>
                    {
                        (*run_from, *run_to, *mask) = (from, to, *mask << 8 | 0xff);
                    }
                    _ => {
                        *at_mut!(in_words.runs, in_words.len) = (from, to, 0xff);
                        in_words.len += 1;
                    }
                }
            }
            in_words.value = value;
            in_words
        }

        /// Writes the value of each of `words`' rows into `out`, if none is null
        /// and their bytes are one run in the key, returning whether it did.
        pub(crate) fn decode_all(&self, words: &[u64], out: &mut Unwritten<i64>) -> bool {
            let invert = if self.slot.descending { u64::MAX } else { 0 };
            let flag_invert = if self.slot.nulls_first { 0 } else { u8::MAX };
            let present = self.flag ^ flag_invert != 0;
            if self.flag_mask != 0 || !present || self.len != 1 {
                return false;
            }
            let (from, to, mask) = *at!(self.runs, 0);
            out.extend(words.iter().map(|&word| {
                let value = self.value | (self.packing.key(word) >> from & mask) << to;
                key_value(value, invert)
            }));
            true
        }

        /// The value `word`'s row has in the slot, an integer or a float's
        /// bits; `None` if none.
        pub(crate) fn decode(&self, word: u64) -> Option<i64> {
            let key = self.packing.key(word);
            let mut value = self.value;
            for &(from, to, mask) in at!(self.runs, ..self.len) {
                value |= (key >> from & mask) << to;
            }
            #[expect(clippy::cast_possible_truncation, reason = "a byte")]
            let flag =
                self.flag & !self.flag_mask | (key >> self.flag_shift) as u8 & self.flag_mask;
            let invert = if self.slot.descending { u64::MAX } else { 0 };
            let flag_invert = if self.slot.nulls_first { 0 } else { u8::MAX };
            if flag ^ flag_invert == 0 {
                return None;
            }
            Some(key_value(value, invert))
        }
    }

    /// Stably sorts the rows laid out in `row_layout`. Frees them once sorting
    /// no longer needs them, before the memory the rest of the sort takes.
    pub(crate) fn sort_row_layout(
        scoped: &crate::allocator::ScopedAllocator<'_>,
        env: &Env,
        row_layout: &mut RowBlocks,
    ) -> Result<Sorted, AllocError> {
        let count = row_layout.len();
        let rows = Rows { blocks: row_layout, stride: row_layout.stride(), count };
        // 1. Reuse the order the rows are already in, where it helps.
        let existing = find_existing_order(rows);
        if count <= 1 || existing.sorted || existing.strictly_descending {
            // No two rows are equal when strictly descending, so reversing keeps
            // ties in order.
            return Ok(Sorted::Held { reverse: existing.strictly_descending, count });
        }
        // 2. Pack the varying bytes a word holds above each row's number, so
        // sorting them doesn't read rows through their offsets again and again,
        // and the words of rows with equal bytes are in order.
        let varying = find_varying_bytes(scoped, env, rows)?;
        let packing = Words::of(count);
        let first = at!(varying, ..varying.len().min(packing.key_bytes));
        // If every byte that orders the rows is in their words, the rows aren't
        // read again: each block is let go of once its words are written.
        let in_words = varying.len() <= packing.key_bytes;
        let mut fixed = None;
        if in_words {
            fixed = Some(SmallVec::from_slice(env, rows.get(0))?);
        }
        let mut words = Array::from_fn(env, count as usize, |i| {
            #[expect(clippy::cast_possible_truncation, reason = "below `count`")]
            let r = i as u32;
            let word = packing.word(row_layout.get(r), first, r);
            // A batch's rows at a time, as a block holds a batch's column.
            if in_words && (r + 1).is_multiple_of(BATCH_ROWS_MAX) {
                row_layout.let_go_below(r + 1, true);
            }
            word
        })?;
        if in_words {
            row_layout.free();
        }
        let mut scratch = Scratch::new(scoped, count as usize)?;
        // 3. Sort.
        sort_words(&mut words, &mut scratch);
        // 4. If the words left out varying bytes, equal keys may still be
        // different rows: sort each tied group on the bytes after them.
        if varying.len() > packing.key_bytes {
            let rows = Rows { blocks: row_layout, stride: row_layout.stride(), count };
            sort_ties(&mut words, rows, &varying, packing.key_bytes, packing, &mut scratch);
        }
        Ok(Sorted::Words { words, packing, varying, fixed })
    }

    #[cfg(test)]
    mod tests {
        use alloc::vec::Vec;

        use super::*;

        use crate::context::Context;

        /// `count` rows of `stride` bytes, of a few values so many tie, with
        /// `fixed` bytes the same in every row.
        fn rows(count: u32, stride: usize, fixed: &[usize]) -> Vec<u8> {
            let mut seed = 0x2545_f491_4f6c_dd1d_u64;
            let mut rows = Vec::new();
            for _ in 0..count {
                for b in 0..stride {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    rows.push(if fixed.contains(&b) { 7 } else { (seed % 3) as u8 });
                }
            }
            rows
        }

        fn expect_sorted(rows: &[u8], stride: usize) {
            let count = u32::try_from(rows.len() / stride).unwrap();
            let row = |i: u32| &rows[i as usize * stride..(i as usize + 1) * stride];
            let env = Env::current();
            let mut context = Context::new(env, None);
            let mut row_layout = RowBlocks::new(&context, stride).unwrap();
            row_layout
                .extend(&mut context, count, |first, bytes| {
                    let at = first as usize * stride;
                    bytes.copy_from_slice(&rows[at..at + bytes.len()]);
                })
                .unwrap();
            let scoped = crate::allocator::ScopedAllocator::new(env);
            let sorted = sort_row_layout(&scoped, env, &mut row_layout).unwrap();
            let indices: Vec<u32> = (0..count).map(|i| sorted.row(i)).collect();
            let mut expected: Vec<u32> = (0..count).collect();
            expected.sort_by(|&a, &b| row(a).cmp(row(b)));
            assert_eq!(indices, expected, "{count} rows of {stride} bytes");
        }

        #[test]
        fn sorts_rows_stably() {
            // Short and long rows, rows needing ties sorted on later bytes, few
            // rows, and many, sorted by radix.
            for (count, stride, fixed) in [
                (40, 3, &[][..]),
                (40, 9, &[0, 4]),
                (500, 21, &[1, 2, 3, 20]),
                (5000, 9, &[]),
                (2, 8, &[]),
            ] {
                expect_sorted(&rows(count, stride, fixed), stride);
            }
        }

        #[test]
        fn uses_the_order_rows_are_in() {
            // Sorted, strictly descending, and a few ascending runs to merge.
            let ascending: Vec<u8> = (0..=255).collect();
            expect_sorted(&ascending, 1);
            let descending: Vec<u8> = (0..=255).rev().collect();
            expect_sorted(&descending, 1);
            let mut runs: Vec<u8> = Vec::new();
            for run in 0..3_u8 {
                runs.extend((0..=255_u8).map(|i| i / 2 + run));
            }
            expect_sorted(&runs, 1);
        }
    }
}

/// `SortedRows`: rows held so a breaker can output them in another order, as
/// Perfetto's `core/exec/sorted_rows` holds them. Key values are laid out as
/// rows arrive, the output order is a list of row numbers sorted by them,
/// and rows are copied out once, in that order.
pub(crate) mod sorted_rows {
    use super::row_blocks::RowBlocks;
    use super::row_layout::{self, RowLayout, Word};
    use super::row_layout_sort::{SlotInWords, Sorted, sort_row_layout};
    use crate::allocator::AllocError;
    use crate::allocator::ScopedAllocator;
    use crate::column::{ColumnView, DataType, StringRef};
    use crate::containers::{BitSlice, SmallVec};
    use crate::context::Context;
    use crate::env::Env;
    use crate::error::Error;
    use crate::radix_sort::msd_radix_sort;
    use crate::row_batch::{BATCH_ROWS_MAX, RowBatch};
    use crate::row_store::RowStore;
    use crate::selection::Selection;

    /// A column to sort by, its direction, and where nulls go.
    #[derive(Clone, Copy)]
    pub struct SortKey {
        pub column: u32,
        pub descending: bool,
        pub nulls_first: bool,
    }

    /// A key's column, as the first batch has it.
    #[derive(Clone, Copy)]
    pub(crate) struct KeyColumn {
        /// Its number in each batch.
        column: u32,
        /// Its type, which every batch's must match.
        data_type: DataType,
    }

    impl KeyColumn {
        /// Its number if it's a string column, whose ranks among the rows'
        /// strings are laid out only once all are in.
        pub(crate) fn string(self) -> Option<u32> {
            (self.data_type == DataType::String).then_some(self.column)
        }
    }

    pub struct SortedRows {
        /// How each row's keys are laid out in `keys`, once the first batch says
        /// their types.
        layout: Option<RowLayout>,
        /// Each key's column, once the first batch says.
        columns: SmallVec<KeyColumn>,
        /// Each row's keys, until they're sorted and nothing is decoded from
        /// them, once the first batch says how long they are.
        keys: Option<RowBlocks>,
        /// The rows themselves, but for the columns `decoded`.
        rows: RowStore,
        /// A bit for each key column not held, as its first key holds its
        /// values.
        decoded: u64,
        /// The rows in output order: the first `order_len`.
        order: Sorted,
        /// How many of `order` there are.
        order_len: u32,
        /// How many rows of the order `serve` has output.
        served: u32,
    }

    impl SortedRows {
        #[inline(never)]
        pub(crate) fn new(env: &Env) -> Result<SortedRows, AllocError> {
            Ok(SortedRows {
                layout: None,
                columns: SmallVec::new(env, 1 << 6)?,
                keys: None,
                rows: RowStore::new(env)?,
                decoded: 0,
                order: Sorted::Held { reverse: false, count: 0 },
                order_len: 0,
                served: 0,
            })
        }

        pub(crate) fn len(&self) -> u32 {
            self.rows.len()
        }

        /// Holds the rows `batch` keeps and their values for `keys`, which must
        /// be the same for every batch. Fails if a key's type isn't the one it
        /// had in the first batch.
        pub(crate) fn append(
            &mut self,
            context: &mut Context,
            batch: &RowBatch,
            keys: &[SortKey],
        ) -> Result<(), Error> {
            self.store(context, batch, keys, None)
        }

        /// As `append`, with the rows' keys at `laid_out` as `lay_out_keys_from`
        /// lays them out, which saves doing so again.
        pub(crate) fn append_laid_out(
            &mut self,
            context: &mut Context,
            batch: &RowBatch,
            keys: &[SortKey],
            laid_out: &[u8],
        ) -> Result<(), Error> {
            self.store(context, batch, keys, Some(laid_out))
        }

        fn store(
            &mut self,
            context: &mut Context,
            batch: &RowBatch,
            keys: &[SortKey],
            laid_out: Option<&[u8]>,
        ) -> Result<(), Error> {
            let count = batch.selection().len();
            if count == 0 {
                return Ok(());
            }
            let stride = self.check_keys(context.env(), batch, keys)?.stride() as usize;
            if self.rows.len() == 0 {
                for (k, key) in keys.iter().enumerate() {
                    let data_type = at!(self.columns, k).data_type;
                    let decoded = self.decoded >> key.column.min(63) & 1 != 0;
                    // Integers are decoded from their keys; a double's key is of
                    // its canonical value, so -0 is held to stay -0.
                    if data_type == DataType::Int64 && !decoded && key.column < 63 {
                        self.rows.drop_column(context, key.column, data_type)?;
                        self.decoded |= 1 << key.column;
                    }
                }
            }
            if stride > 0 {
                if self.keys.is_none() {
                    self.keys = Some(RowBlocks::new(context, stride)?);
                }
                let (Some(rows), Some(layout)) = (&mut self.keys, &self.layout) else { failed!() };
                // Rows can't be added once their keys are sorted.
                let first = rows.len();
                check!(first == self.rows.len());
                rows.extend(context, count, |row, bytes| {
                    let from = row - first;
                    match laid_out {
                        Some(laid_out) => {
                            let at = from as usize * stride;
                            bytes.copy_from_slice(at!(laid_out, at..at + bytes.len()));
                        }
                        None => lay_out_keys_from(layout, batch, keys, from, bytes),
                    }
                })?;
            }
            self.rows.append(context, batch)
        }

        /// How keys are laid out, fixed by the first batch's keys' types, which
        /// every batch's must match, as Perfetto checks.
        pub(crate) fn check_keys(
            &mut self,
            env: &Env,
            batch: &RowBatch,
            keys: &[SortKey],
        ) -> Result<&RowLayout, Error> {
            let data_type = |key: &SortKey| batch.column(key.column).data_type();
            if self.layout.is_none() {
                // Every key is laid out as nullable, as whether a column has nulls
                // can change from batch to batch.
                for key in keys {
                    self.columns
                        .push(KeyColumn { column: key.column, data_type: data_type(key) })?;
                }
                let columns = keys.iter().map(|key| {
                    let data_type = match data_type(key) {
                        DataType::Int64 => row_layout::Type::Int64,
                        DataType::Float64 => row_layout::Type::Float64,
                        DataType::String => row_layout::Type::Uint32,
                    };
                    row_layout::Column {
                        data_type,
                        descending: key.descending,
                        nulls_first: key.nulls_first,
                    }
                });
                self.layout = Some(RowLayout::new(env, columns)?);
            }
            if keys.iter().zip(self.columns.iter()).any(|(key, c)| data_type(key) != c.data_type) {
                return Err(Error::Unsupported);
            }
            Ok(self.layout())
        }

        /// How keys are laid out, once the first batch's are checked.
        pub(crate) fn layout(&self) -> &RowLayout {
            let Some(layout) = &self.layout else { failed!() };
            layout
        }

        /// Each key's column, once the first batch says.
        pub(crate) fn key_columns(&self) -> &[KeyColumn] {
            &self.columns
        }

        /// Holds the rows packed so far, so `string` can read every row.
        pub(crate) fn flush(&mut self, context: &mut Context) -> Result<(), Error> {
            self.rows.flush(context)
        }

        /// The string of the held row `row` in column `column`, a string column,
        /// if not null. Rows must be flushed first.
        pub(crate) fn string(&self, column: u32, row: u32) -> Option<&[u8]> {
            self.rows.string(column, row)
        }

        /// The keys of the held row `row`, laid out.
        pub(crate) fn keys_of(&self, row: u32) -> &[u8] {
            let Some(keys) = &self.keys else { failed!() };
            keys.get(row)
        }

        /// How many rows the order has.
        /// Keeps only the first `count` rows of the order.
        pub(crate) fn truncate_order(&mut self, count: u32) {
            self.order_len = self.order_len.min(count);
        }

        /// Resets the order to the order rows came in, then sorts it stably by
        /// the keys. Nulls sort as in SQLite: first ascending, last descending.
        /// Strings sort by their bytes.
        pub(crate) fn sort(&mut self, context: &mut Context) -> Result<(), Error> {
            let env = context.env();
            self.order = Sorted::Held { reverse: false, count: self.rows.len() };
            self.order_len = self.rows.len();
            let (Some(layout), Some(keys)) = (&self.layout, &mut self.keys) else { return Ok(()) };
            self.rows.flush(context)?;
            let scoped = ScopedAllocator::new(env);
            let stride = layout.stride() as usize;
            for (k, column) in self.columns.iter().enumerate() {
                let Some(column) = column.string() else { continue };
                let ranks = rank_strings(&scoped, &self.rows, column)?;
                keys.for_each_block_mut(|first, bytes| {
                    let get = |i: u32| {
                        Some(*at!(ranks, (first + i) as usize)).filter(|&r| r != NULL_RANK)
                    };
                    #[expect(clippy::cast_possible_truncation, reason = "a block's rows")]
                    let count = (bytes.len() / stride) as u32;
                    RowLayout::write(layout.slot(k), count, get, bytes);
                });
            }
            self.order = sort_row_layout(&scoped, env, keys)?;
            if self.decoded == 0 {
                keys.free();
            }
            Ok(())
        }

        /// Copies up to a batch's worth of rows into `out`, from position `at` in
        /// the order, returning how many.
        /// Fills `out` with the next rows of the order, returning whether any
        /// are left after them.
        pub(crate) fn serve(
            &mut self,
            context: &mut Context,
            out: &mut RowBatch,
        ) -> Result<bool, Error> {
            self.served += self.gather(context, out, self.served)?;
            Ok(self.served < self.order_len)
        }

        pub(crate) fn gather(
            &mut self,
            context: &mut Context,
            out: &mut RowBatch,
            at: u32,
        ) -> Result<u32, Error> {
            let end = self.order_len.min(at.saturating_add(BATCH_ROWS_MAX));
            let start = at.min(end);
            let mut rows = [0; BATCH_ROWS_MAX as usize];
            for (row, i) in rows.iter_mut().zip(start..end) {
                *row = self.order.row(i);
            }
            let rows = at!(rows, ..(end - start) as usize);
            let (order, keys, columns) = (&self.order, &self.keys, &self.columns);
            let mut nullable = 0_u64;
            for column in bits(self.decoded) {
                nullable |= u64::from(self.rows.has_nulls(column)) << column;
            }
            let given = |context: &mut Context, column: u32| {
                let k = first_key(columns, column);
                let Some(layout) = &self.layout else { failed!() };
                let (slot, data_type) = (layout.slot(k), at!(columns, k).data_type);
                let in_words = order.slot_in_words(slot);
                let range = start as usize..end as usize;
                let mut values = context.values::<i64>(rows.len())?;
                let validity = if let Some((words, in_words)) = &in_words
                    && in_words.decode_all(at!(words, range.clone()), &mut values)
                {
                    None
                } else {
                    let Some(keys) = keys else { failed!() };
                    if in_words.is_none() && nullable >> column & 1 == 0 {
                        let value_at = usize::from(slot.offset) + 1;
                        values.extend(rows.iter().map(|&row| {
                            let value = at!(keys.get(row), value_at..value_at + 8);
                            row_layout::decode_value(slot, value)
                        }));
                        None
                    } else {
                        let mut validity =
                            context.small::<u8>(BitSlice::<u8>::words_for(rows.len()))?;
                        validity.fill(0);
                        let bits = validity.written_mut();
                        let mut nulls = false;
                        let mut put = |r: usize, value: Option<i64>| {
                            values.push(value.unwrap_or(0));
                            BitSlice::of_mut(&mut *bits).set_if(r, value.is_some());
                            nulls |= value.is_none();
                        };
                        if let Some((words, in_words)) = &in_words {
                            for (r, &word) in (0..).zip(at!(words, range)) {
                                put(r, in_words.decode(word));
                            }
                        } else {
                            for (r, &row) in (0..).zip(rows) {
                                put(r, row_layout::decode(slot, keys.get(row)));
                            }
                        }
                        nulls.then(|| validity.finish())
                    }
                };
                Ok(ColumnView::new(context, data_type, values.finish(), validity)?)
            };
            #[expect(clippy::cast_possible_truncation, reason = "at most a batch's")]
            let all = Selection::all(rows.len().min(BATCH_ROWS_MAX as usize) as u32);
            let mut given = given;
            self.rows.gather(context, out, (rows, &all), at, Some(&mut given))
        }

        /// Copies the columns `RowStore::scatter` can into the order, once
        /// sorted, so gathering them only views them. Rows still in the order
        /// they're held are viewed where they are anyway.
        pub(crate) fn scatter(&mut self, context: &mut Context) -> Result<(), Error> {
            let Sorted::Words { words, packing, varying, fixed } = &mut self.order else {
                return Ok(());
            };
            let packing = *packing;
            let words = at_mut!(words, ..self.order_len as usize);
            // Decoded columns are decoded from the words before scatter uses
            // their bits, if their keys are only there, or else from the keys,
            // each block let go of as soon as scatter is past its rows.
            let mut decode = None;
            if let (Some(layout), true) = (&self.layout, self.decoded != 0) {
                let mut slots = SmallVec::fixed(context.env(), self.decoded.count_ones() as usize)?;
                for column in bits(self.decoded) {
                    let k = first_key(&self.columns, column);
                    let slot = layout.slot(k);
                    let in_words =
                        fixed.as_ref().map(|f| SlotInWords::new(packing, varying, f, slot));
                    slots.push((column, slot, in_words))?;
                }
                let keys = &mut self.keys;
                decode = Some(move |column: usize, word_or_row: u64| {
                    let Some((_, slot, in_words)) =
                        slots.iter().find(|(c, ..)| *c as usize == column)
                    else {
                        failed!()
                    };
                    if let Some(in_words) = in_words {
                        return in_words.decode(word_or_row).unwrap_or(0);
                    }
                    let Some(keys) = keys.as_mut() else { failed!() };
                    #[expect(clippy::cast_possible_truncation, reason = "a row held")]
                    let row = word_or_row as u32;
                    if row.is_multiple_of(BATCH_ROWS_MAX) {
                        keys.let_go_below(row, false);
                    }
                    let at = usize::from(slot.offset) + 1;
                    row_layout::decode_value(*slot, at!(keys.get(row), at..at + 8))
                });
            }
            let by_word = fixed.is_some();
            self.rows.scatter(context, words, |word| packing.row(word), (by_word, decode))?;
            if bits(self.decoded).all(|column| self.rows.is_scattered(column))
                && let Some(keys) = &mut self.keys
            {
                keys.free();
            }
            Ok(())
        }
    }

    /// The bits set in `mask`, lowest first.
    fn bits(mut mask: u64) -> impl Iterator<Item = u32> {
        core::iter::from_fn(move || {
            let bit = (mask != 0).then(|| mask.trailing_zeros());
            mask &= mask.wrapping_sub(1);
            bit
        })
    }

    /// The first of `columns` that is `column`.
    fn first_key(columns: &[KeyColumn], column: u32) -> usize {
        let Some(k) = columns.iter().position(|c| c.column == column) else { failed!() };
        k
    }

    /// A null row's rank.
    const NULL_RANK: u32 = u32::MAX;

    /// Each held row's rank among the strings of `column`, a string column, of
    /// the rows held: equal strings rank equally. Null rows rank `NULL_RANK`.
    fn rank_strings<'p>(
        scoped: &'p ScopedAllocator<'_>,
        rows: &RowStore,
        column: u32,
    ) -> Result<&'p [u32], Error> {
        let count = rows.len() as usize;
        // Each row's string, found once: sorting reads it again at every byte.
        let found = SmallVec::fixed_in(scoped, count)?;
        found.extend_within((0..rows.len()).map(|row| rows.string_ref(column, row)));
        let string = |row: &u32| at!(found, *row as usize).map(StringRef::get);
        let order = scoped.slice_zeroed::<u32>(count)?;
        for (i, slot) in order.iter_mut().enumerate() {
            #[expect(clippy::cast_possible_truncation, reason = "a row held")]
            {
                *slot = i as u32;
            }
        }
        let ranks = scoped.slice_zeroed::<u32>(count)?;
        msd_radix_sort(scoped, order, ranks, |row| string(row).unwrap_or_default())?;
        // The sort is done with its scratch, so the ranks go there.
        let (mut rank, mut last) = (0, None);
        for row in order.iter() {
            let string = string(row);
            let value = string.unwrap_or_default();
            rank += u32::from(last.is_some_and(|last| last != value));
            last = Some(value);
            *at_mut!(ranks, *row as usize) = if string.is_some() { rank } else { NULL_RANK };
        }
        Ok(ranks)
    }

    /// Lays out at `rows` the keys of the rows `batch` keeps, by `layout`, from
    /// the `from`th, as many as `rows` holds.
    pub(crate) fn lay_out_keys_from(
        layout: &RowLayout,
        batch: &RowBatch,
        keys: &[SortKey],
        from: u32,
        rows: &mut [u8],
    ) {
        #[expect(clippy::cast_possible_truncation, reason = "at most a batch's")]
        let count = (rows.len() / layout.stride().max(1) as usize) as u32;
        let kept = batch.selection().kept();
        let row = |i: u32| kept.row(from + i);
        for (k, key) in keys.iter().enumerate() {
            let column = batch.column(key.column);
            let slot = layout.slot(k);
            // Laid out by `sort`, once every string is in and ranked.
            if column.data_type() == DataType::String {
                continue;
            }
            // Integers and floats as words, so one loop lays out both.
            let (values, float) = (column.values(), column.data_type() == DataType::Float64);
            let words = values.words();
            let get = |i| {
                let row = row(i);
                (!values.is_null(row)).then(|| Word { bits: *at!(words, row as usize), float })
            };
            RowLayout::write(slot, count, get, rows);
        }
    }
}
