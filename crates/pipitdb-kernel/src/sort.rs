//! `sort`: the breaker that stably sorts rows by their keys, as Perfetto's
//! `core/exec/sort` does. Nulls sort as in SQLite: first ascending, last
//! descending.

use crate::containers::SmallVec;
use crate::context::Context;
use crate::error::Error;
use crate::row_batch::RowBatch;
pub use crate::sorted_rows::SortKey;
use crate::sorted_rows::SortedRows;
use crate::step::Breaker;

/// The breaker that sorts rows by `keys`, the first first, which must be
/// columns of numbers.
pub fn sort(keys: SmallVec<SortKey>) -> Sort {
    Sort { keys }
}

pub struct Sort {
    keys: SmallVec<SortKey>,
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
    use crate::ready::Ready;
    use crate::step::ExpectReady;

    use crate::buffer::Buffer;
    use crate::column::{ColumnView, DataType};
    use crate::env::Env;
    use crate::pipeline::Pipeline;
    use crate::selection::Kept;
    use crate::step::{DynSource, Source};
    use crate::top_k::top_k;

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
        ) -> Result<Ready<bool>, Error> {
            let Some(rows) = self.batches.get(*i) else { return Ok(Ready::Now(false)) };
            *i += 1;
            batch_of(rows, batch);
            if let Some(drop) = self.drop {
                batch.selection_mut().retain(|row| row % drop != 0);
            }
            Ok(Ready::Now(true))
        }
    }

    /// Keys of `(column, descending)`.
    fn by(keys: &[(u32, bool)]) -> SmallVec<SortKey> {
        let env = Env::current();
        let keys = keys.iter().map(|&(column, descending)| SortKey { column, descending });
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
        let mut execution = pipeline.start_with_sinks(env, None, &sinks, None).unwrap();
        let mut batch = RowBatch::new();
        let mut out = Vec::new();
        while execution.next(&mut batch).expect_ready().unwrap() {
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
        let sorted = run(rows, sort(by(KEY_THEN_VALUE)));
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
        ) -> Result<Ready<bool>, Error> {
            if core::mem::replace(done, true) {
                return Ok(Ready::Now(false));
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
            Ok(Ready::Now(true))
        }
    }

    /// Found by fuzzing: doubles sort as filters compare them, every NaN
    /// above every number, its sign aside, and -0 tied with 0, but stay as
    /// they are.
    #[test]
    fn sorts_doubles_as_filters_compare_them() {
        let env = Env::current();
        let doubles = &[f64::NAN, -f64::NAN, -0.0, 1.0, -1.0, 0.0];
        let input = Pipeline::new(
            DynSource::new(env, Doubles(doubles)).unwrap(),
            SmallVec::new(env, 1).unwrap(),
        );
        // By the double, then by row, descending, to break ties.
        let (sinks, pipeline) = after_breaker(input, sort(by(&[(0, false), (1, true)])), []);
        let mut execution = pipeline.start_with_sinks(env, None, &sinks, None).unwrap();
        let mut batch = RowBatch::new();
        let (mut rows, mut zero) = (Vec::new(), None);
        while execution.next(&mut batch).expect_ready().unwrap() {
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
        let keys = [SortKey { column: 0, descending: false }];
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
        let sorted = run(rows, sort(by(&[(2, false)])));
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
            let sorted = run(rows(), sort(by(KEY_THEN_VALUE)));
            assert!(sorted.windows(2).all(|w| (w[0].0, -w[0].1) <= (w[1].0, -w[1].1)));
            let sorted = run(rows(), sort(by(&[(2, false)])));
            // By name, then in the order rows came, as their values are.
            assert!(sorted.windows(2).all(|w| (&w[0].2, w[0].1) < (&w[1].2, w[1].1)));
            for keys in [KEY_THEN_VALUE, &[(0, false)], &[(2, false)], &[(2, true), (0, false)]] {
                let all = run(rows(), sort(by(keys)));
                for count in [0, 1, 100, 3000, u32::MAX] {
                    let top = run(rows(), top_k(by(keys), count, None));
                    assert_eq!(top, all[..all.len().min(count as usize)], "{count}");
                }
            }
        }
    }
}
