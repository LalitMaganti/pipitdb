//! `RowStore`: the rows a breaker holds on to, to hand back later in any
//! order, as Perfetto's `core/exec/row_store` holds them.

use crate::algorithms::ordered::float_key;
use crate::allocator::AllocError;
use crate::buffer::Buffer;
use crate::column::{
    ColumnView, DataType, Form, GatherSource, Packed, StringRef, copied_strings, shared_strings,
    zeroed,
};
use crate::containers::RowIndices;
use crate::containers::{Array, BitSlice, SMALL_VEC_MAX, SmallVec};
use crate::context::{Context, EvalContext};
use crate::env::Env;
use crate::error::Error;
use crate::row_batch::{BATCH_ROWS_MAX, RowBatch};
use crate::selection::{Kept, Selection};
use core::ops::Range;

/// The bits of a row's place that say which row of its batch it is. A
/// dense row's place is its index, so a full batch must be `1 << ROW_BITS`
/// rows.
const ROW_BITS: u32 = BATCH_ROWS_MAX.trailing_zeros();
const _: () = assert!(BATCH_ROWS_MAX.is_power_of_two());

/// Keeps the bits of a row's place that say which row of its batch it is.
const ROW_MASK: u32 = (1 << ROW_BITS) - 1;

/// The most batches a store holds, as a place is 32 bits: with full
/// batches, about 4 billion rows.
const BATCHES_MAX: usize = 1 << (32 - ROW_BITS);

/// `scatter` puts this many output rows in order at a time, so a column's
/// values for them stay in cache.
const REGION_BITS: u32 = 16;

/// `scatter` copies only between these many rows, the most whose numbers
/// fit the bits of a word below `POSITION_SHIFT`, and only once it can copy
/// this many columns.
const SCATTER_ROWS: Range<usize> = 1 << 16..1 << POSITION_SHIFT;
const SCATTER_COLUMNS_MIN: usize = 3;

/// Where `scatter` keeps, in each row's word, where that row goes, and in
/// each slot's word, where in its region the value that arrived in the slot
/// goes.
const POSITION_SHIFT: u32 = 24;
const OFFSET_SHIFT: u32 = 48;
const POSITION_MASK: u64 = (1 << POSITION_SHIFT) - 1;

/// Rows are numbered from 0, in the order they were appended. Every column
/// appended must be flat, as planning makes the columns a breaker holds.
///
/// Holding rows never costs much more than the rows themselves. A batch
/// which keeps at least half a batch's worth of rows, or whose columns all
/// borrow what they view, is held by sharing its buffers: nothing is
/// copied. The rows any other batch keeps are packed, a full batch at a
/// time, into buffers from the run's `Context`, so a few rows never keep
/// whole buffers alive.
pub(crate) struct RowStore {
    /// Each batch held, by its columns.
    held: Held,
    /// How many batches are held.
    batches: u32,
    /// How many columns each batch held has.
    width: u32,
    /// How many rows, from the first, are in batches held whole: each full
    /// but maybe the last, and keeping every row. A row's place is its number.
    dense: u32,
    /// Where each row held after the `dense` ones is: its batch, shifted up
    /// `ROW_BITS`, and its row in it.
    places: SmallVec<u32>,
    /// By column, the rows being packed, until there are a batch's worth or a
    /// batch is shared after them.
    packing: SmallVec<Packing>,
    /// How many rows are being packed.
    packed: u32,
    /// By column, a bit for whether any batch held has nulls in it; the
    /// last bit is for every column from there on.
    nullable: u64,
    /// By column, a bit for whether it isn't held, as whoever gathers it
    /// gives its values.
    dropped: u64,
    /// By column dropped, a batch's worth of words never read, held in its
    /// place.
    placeholders: SmallVec<ColumnView>,
    /// By column, a bit for whether `scatter` copied it.
    scattered: u64,
    /// The columns `scatter` copied, in output order: by column copied, a
    /// view of each batch's worth.
    copies: SmallVec<ColumnView>,
    /// By column, its words from the last gather, reused once nothing else
    /// holds them, so they needn't be written again.
    spares: SmallVec<Option<Buffer>>,
    /// By row of a batch gathered, its place: made zeroed on the first
    /// gather, and only read where a gather wrote it, so not zeroed again.
    found: Option<Array<u32>>,
}

/// Where one gathered cell comes from when gathering a single column.
#[derive(Clone, Copy)]
pub enum GatheredRow {
    /// Row `row` of the primary column.
    Primary(u32),
    /// Row `row` of the fallback column.
    Fallback(u32),
    /// Null.
    Null,
}

impl RowStore {
    pub(crate) fn new(env: &Env) -> Result<RowStore, AllocError> {
        Ok(RowStore {
            held: Held::new(env)?,
            batches: 0,
            width: 0,
            dense: 0,
            places: SmallVec::new(env, 1 << 31)?,
            packing: SmallVec::new(env, SMALL_VEC_MAX)?,
            packed: 0,
            nullable: 0,
            dropped: 0,
            placeholders: SmallVec::new(env, SMALL_VEC_MAX)?,
            scattered: 0,
            copies: SmallVec::new(env, 1 << 24)?,
            spares: SmallVec::new(env, SMALL_VEC_MAX)?,
            found: None,
        })
    }

    /// Drops all held rows without freeing the backing buffers.
    pub(crate) fn clear(&mut self) {
        self.held.sources.clear();
        self.held.stride = 0;
        self.held.batches = 0;
        self.batches = 0;
        self.width = 0;
        self.dense = 0;
        self.places.truncate(0);
        self.packing.clear();
        self.packed = 0;
        self.nullable = 0;
        self.copies.clear();
    }

    fn source_row<'a>(&self, sources: &'a [GatherSource], row: u32) -> (&'a GatherSource, u32) {
        let place = self.place(row);
        (at!(sources, (place >> ROW_BITS) as usize), place & ROW_MASK)
    }

    /// Gathers one column of `count` rows (at most `BATCH_ROWS_MAX`), reading
    /// each row from `column`, `fallback`, or null as `pick(i)` says. The
    /// store must already be flushed (as by `gather_range`).
    #[inline(never)]
    pub(crate) fn gather_column(
        &mut self,
        context: &mut EvalContext,
        column: u32,
        fallback: Option<u32>,
        count: u32,
        pick: &dyn Fn(u32) -> GatheredRow,
    ) -> Result<ColumnView, Error> {
        check!(count <= BATCH_ROWS_MAX);
        check!(self.packed == 0);
        let rows = count as usize;
        let primary = self.held.column(column as usize);
        let fb = fallback.map(|c| self.held.column(c as usize));
        let data_type = self.held.source(0, column as usize).view().data_type();
        let cell = |i: u32| match pick(i) {
            GatheredRow::Primary(row) => Some(self.source_row(primary, row)),
            GatheredRow::Fallback(row) => fb.map(|s| self.source_row(s, row)),
            GatheredRow::Null => None,
        };
        let mut bits = context.small::<u8>(BitSlice::<u8>::words_for(rows))?;
        bits.fill(0);
        let mut nulls = false;
        if data_type.has_bytes() {
            let mut total = 4 + 4 * u64::from(count);
            for i in 0..count {
                if let Some((source, row)) = cell(i)
                    && source.is_valid(row)
                {
                    BitSlice::of_mut(bits.written_mut()).set(i as usize);
                    let s = source.string(source.word(row).cast_unsigned());
                    total += s.len() as u64;
                } else {
                    nulls = true;
                }
            }
            let Ok(total) = u32::try_from(total) else { return Err(Error::OutOfMemory) };
            let mut every = RowIndices::new(count);
            let all = Selection::all(count);
            let kept = all.kept_rows(&mut every);
            let strings = || {
                (0..count).map(|i| match cell(i) {
                    Some((source, row)) if source.is_valid(row) => {
                        source.string(source.word(row).cast_unsigned())
                    }
                    _ => &[][..],
                })
            };
            let validity = nulls.then(|| bits.finish());
            return Ok(copied_strings(context, (rows, kept), (strings, total), validity)?);
        }
        let mut values = context.values::<i64>(rows)?;
        for i in 0..count {
            if let Some((source, row)) = cell(i)
                && source.is_valid(row)
            {
                BitSlice::of_mut(bits.written_mut()).set(i as usize);
                values.push(source.word(row));
            } else {
                nulls = true;
                values.push(0);
            }
        }
        let validity = nulls.then(|| bits.finish());
        Ok(ColumnView::new(context, data_type, values.finish(), validity)?)
    }

    /// How many rows are held.
    #[inline(never)]
    pub(crate) fn len(&self) -> u32 {
        #[expect(clippy::cast_possible_truncation, reason = "at most 2^31")]
        let len = self.dense + self.places.len() as u32 + self.packed;
        len
    }

    /// Holds the rows `batch` keeps. Every batch must have the same columns.
    pub(crate) fn append(
        &mut self,
        context: &mut EvalContext,
        batch: &RowBatch,
    ) -> Result<(), Error> {
        let count = batch.selection().len();
        if count == 0 {
            return Ok(());
        }
        check!((0..batch.column_count()).all(|c| matches!(batch.column(c).form(), Form::Flat)));
        if self.len().checked_add(count).is_none_or(|len| len > 1 << 31) {
            return Err(Error::OutOfMemory);
        }
        if shares(batch) {
            // Rows packed before come first.
            self.flush(context)?;
            return self.hold(batch);
        }
        let columns = (0..batch.column_count()).map(|c| batch.column(c));
        let kept = batch.selection().kept();
        let mut done = 0;
        while done < count {
            let take = (count - done).min(BATCH_ROWS_MAX - self.packed);
            if self.packing.is_empty() {
                for column in columns.clone() {
                    self.packing.push(Packing::new(context, column.data_type())?)?;
                }
            }
            for (packing, column) in self.packing.iter_mut().zip(columns.clone()) {
                packing.append(column, kept, done..done + take)?;
            }
            (self.packed, done) = (self.packed + take, done + take);
            if self.packed == BATCH_ROWS_MAX {
                self.flush(context)?;
            }
        }
        Ok(())
    }

    /// Stops holding column `column` of the rows appended from now on, which
    /// must be all of them: gathering it needs its values given.
    pub(crate) fn drop_column(
        &mut self,
        context: &mut Context,
        column: u32,
        data_type: DataType,
    ) -> Result<(), Error> {
        check!(column < 63 && self.len() == 0 && self.dropped >> column & 1 == 0);
        // Never read, but of the column's type, which `scatter` decodes it as;
        // one with bytes is never decoded.
        let data_type = if data_type.has_bytes() { DataType::Int64 } else { data_type };
        self.placeholders.push(nothing(context, data_type)?)?;
        self.dropped |= 1 << column;
        // In order of the columns, as `dropped` finds them, not as dropped.
        let Some(k) = self.dropped(column as usize) else { failed!() };
        at_mut!(self.placeholders, k..).rotate_right(1);
        Ok(())
    }

    /// Whether any row held in column `column` is null.
    pub(crate) fn has_nulls(&self, column: u32) -> bool {
        self.nullable >> column.min(63) & 1 != 0
    }

    /// Whether column `column` is in output order.
    pub(crate) fn is_scattered(&self, column: u32) -> bool {
        column < 63 && self.scattered >> column & 1 != 0
    }

    /// Which column dropped column `column` is, if it is.
    fn dropped(&self, column: usize) -> Option<usize> {
        bit_rank(self.dropped, column)
    }

    /// Holds `batch` as it is, sharing its buffers.
    fn hold(&mut self, batch: &RowBatch) -> Result<(), Error> {
        let held = self.batches;
        if held as usize == BATCHES_MAX {
            return Err(Error::OutOfMemory);
        }
        self.width = batch.column_count();
        for c in 0..batch.column_count() {
            let column = batch.column(c);
            let placeholder = self.dropped(c as usize).map(|k| at!(self.placeholders, k));
            let source = GatherSource::of(placeholder.unwrap_or(column));
            self.held.push(self.width as usize, c as usize, source)?;
            self.nullable |= u64::from(column.has_nulls()) << c.min(63);
        }
        self.held.batches += 1;
        let kept = batch.selection().kept();
        let whole = self.dense.is_multiple_of(BATCH_ROWS_MAX) && matches!(kept, Kept::Prefix);
        if whole && self.places.is_empty() {
            self.dense += batch.selection().len();
        } else {
            for i in 0..batch.selection().len() {
                self.places.push(held << ROW_BITS | kept.row(i))?;
            }
        }
        self.batches += 1;
        Ok(())
    }

    /// Holds the rows packed so far as one batch, so every row held is in a
    /// batch.
    pub(crate) fn flush(&mut self, context: &mut EvalContext) -> Result<(), Error> {
        if self.packed == 0 {
            return Ok(());
        }
        let mut batch = RowBatch::new();
        batch.reset(self.packed);
        for packing in self.packing.iter_mut() {
            batch.push_column(context.env(), packing.take(context)?)?;
        }
        self.packing.clear();
        self.packed = 0;
        self.hold(&batch)
    }

    /// The string of the held row `row` in column `column`, a string column,
    /// if not null. Rows packed must be flushed first.
    pub(crate) fn string(&self, column: u32, row: u32) -> Option<&[u8]> {
        self.string_ref(column, row).map(StringRef::get)
    }

    /// As `string`, as a `StringRef`, a word, for holding many.
    pub(crate) fn string_ref(&self, column: u32, row: u32) -> Option<StringRef<'_>> {
        check!(self.packed == 0);
        let place = self.place(row);
        let source = self.held.source((place >> ROW_BITS) as usize, column as usize);
        let row = place & ROW_MASK;
        source.is_valid(row).then(|| source.string_ref(source.word(row).cast_unsigned()))
    }

    /// Comparable cell value of held row `row` in `column`.
    #[inline(never)]
    pub(crate) fn cell(&self, column: u32, row: u32) -> CellValue<'_> {
        check!(self.packed == 0);
        let place = self.place(row);
        let source = self.held.source((place >> ROW_BITS) as usize, column as usize);
        let row = place & ROW_MASK;
        if !source.is_valid(row) {
            return CellValue::Null;
        }
        let word = source.word(row);
        match source.view().data_type() {
            DataType::Int64 => CellValue::Word(word),
            DataType::Float64 => CellValue::Word(float_key(f64::from_bits(word.cast_unsigned()))),
            DataType::String => CellValue::Bytes(source.string(word.cast_unsigned())),
        }
    }
}

/// Comparable cell value for equality checks (`NaN == NaN`, `-0.0 == 0.0`,
/// `NULL == NULL`).
#[derive(PartialEq, Eq)]
pub(crate) enum CellValue<'a> {
    Null,
    Word(i64),
    Bytes(&'a [u8]),
}

impl CellValue<'_> {
    /// Reads cell `(column, row)` from a flat `RowBatch`.
    #[inline(never)]
    pub(crate) fn from_batch<'a>(batch: &'a RowBatch<'_>, column: u32, row: u32) -> CellValue<'a> {
        let col = batch.column(column);
        if col.is_null(row) {
            return CellValue::Null;
        }
        match col.data_type() {
            DataType::Int64 => CellValue::Word(*at!(col.int64s(), row as usize)),
            DataType::Float64 => CellValue::Word(float_key(*at!(col.float64s(), row as usize))),
            DataType::String => CellValue::Bytes(col.string_values().get(row as usize)),
        }
    }
}

impl RowStore {
    /// Gathers the contiguous range `first..first + count` into `out` without
    /// requiring the caller to materialize an index buffer.
    pub(crate) fn gather_range(
        &mut self,
        context: &mut Context,
        out: &mut RowBatch,
        first: u32,
        count: u32,
    ) -> Result<u32, Error> {
        check!(count <= BATCH_ROWS_MAX);
        let mut rows = context.indices::<u32>(count as usize)?;
        for i in 0..count {
            rows.push(first + i);
        }
        let all = Selection::all(count);
        self.gather(context, out, (rows.written(), &all), first, None)
    }

    /// Fills `out` with up to a batch's worth of `rows`, in that order and
    /// repeats included, returning how many. Only the rows `kept` keeps are
    /// read and written, but a string not kept is empty. Rows held one
    /// after another in one batch are viewed where they are held; any
    /// others are copied into buffers from `context`. `at` is where `rows`
    /// start in the order `scatter` was given, if it was.
    /// `given(context, column)` makes a dropped column's values when any
    /// column was dropped.
    pub(crate) fn gather(
        &mut self,
        context: &mut Context,
        out: &mut RowBatch,
        (rows, selection): (&[u32], &Selection),
        at: u32,
        mut given: Option<Given<'_>>,
    ) -> Result<u32, Error> {
        let count = selection.rows();
        let rows = at!(rows, ..count as usize);
        out.reset(count);
        let Some(&first) = rows.first() else { return Ok(0) };
        self.flush(context.eval())?;
        let width = self.width as usize;
        while self.spares.len() < width {
            self.spares.push(None)?;
        }
        // The rows kept, by their place in `rows`, each below `count`.
        let mut every = RowIndices::new(count);
        let kept = selection.kept_rows(&mut every);
        // Found once for every column, by row: a row held whole is its own
        // place.
        let places = if self.places.is_empty() {
            rows
        } else {
            self.find_places(context, rows, kept)?;
            let Some(found) = &self.found else { failed!() };
            at!(found, ..count as usize)
        };
        // A run's first, or any held, as rows not kept may be of none.
        let first_place = kept.cells(places).next().map_or(0, |(_, place)| place);
        let (batch, start) = (first_place >> ROW_BITS, first_place & ROW_MASK);
        // Every row, from `start` on in one batch, not running past its last.
        let run = kept.as_slice().len() == count as usize
            && start + count <= 1 << ROW_BITS
            && (0..count)
                .zip(rows.iter().zip(places))
                .all(|(r, (&row, &place))| row == first + r && place == first_place + r);
        for c in 0..width {
            let column = match self.copied(c, at, count) {
                Some(column) => column,
                #[expect(clippy::cast_possible_truncation, reason = "a column")]
                None if self.dropped(c).is_some() => {
                    let Some(given) = given.as_deref_mut() else { failed!() };
                    given(context, c as u32)?
                }
                None if run => self.held.source(batch as usize, c).view().slice(start, count),
                None => {
                    let nullable = self.nullable >> c.min(63) & 1 != 0;
                    let data_type = self.held.source(0, c).view().data_type();
                    let source = (&self.held, c);
                    let one = self.batches == 1;
                    let spare = at_mut!(self.spares, c);
                    gather(context, data_type, source, (places, kept), (nullable, one), spare)?
                }
            };
            out.push_column(context.env(), column)?;
        }
        Ok(count)
    }

    /// Column `column`'s `count` values from `at` in the order `scatter` was
    /// given, if it copied the column.
    #[inline(never)]
    fn copied(&self, column: usize, at: u32, count: u32) -> Option<ColumnView> {
        let k = bit_rank(self.scattered, column)?;
        check!(at.is_multiple_of(BATCH_ROWS_MAX));
        let batch = k * self.batches as usize + (at / BATCH_ROWS_MAX) as usize;
        Some(at!(self.copies, batch).slice(0, count))
    }

    /// Copies each column of words with no nulls into the order of `words`,
    /// letting go of the held values. Each word's row is `row_of` it, in bits
    /// below `POSITION_SHIFT`; it uses the bits above. If `decode` is given,
    /// dropped columns are copied too, as `decode(c, word)`, and if any has
    /// nulls nothing is copied.
    pub(crate) fn scatter(
        &mut self,
        context: &mut Context,
        words: &mut [u64],
        row_of: impl Fn(u64) -> u32,
        (by_word, mut decode): (bool, Option<impl FnMut(usize, u64) -> i64>),
    ) -> Result<(), Error> {
        self.flush(context.eval())?;
        let (width, rows) = (self.width as usize, words.len());
        let env = context.env();
        // A bit for each column to copy, and each column's type.
        let (mut copy, mut types) = (0_u64, [DataType::Int64; 63]);
        for c in 0..width.min(63) {
            *at_mut!(types, c) = self.held.source(0, c).view().data_type();
            if (self.nullable | self.dropped) >> c & 1 == 0 && !at!(types, c).has_bytes() {
                copy |= 1 << c;
            }
        }
        let dropped = if decode.is_some() { self.dropped } else { 0 };
        // Decoded by word before the rest, or by row with the rest.
        let (decoded, by_row) = if by_word { (dropped, 0) } else { (0, dropped) };
        let columns = |mask: u64| (0..63).filter(move |c| mask >> c & 1 != 0);
        // Every row is then held in order, a full batch at a time.
        let dense = self.dense as usize == rows && self.len() as usize == rows;
        if !dense
            || !SCATTER_ROWS.contains(&rows)
            || ((copy | self.dropped).count_ones() as usize) < SCATTER_COLUMNS_MIN
            || dropped & self.nullable != 0
        {
            return Ok(());
        }
        // 0. Columns decoded from the words, in order already: a bit for
        // each of the columns copied.
        let moved = copy | dropped;
        let mut copies = Copies::new(env, moved.count_ones() as usize, rows)?;
        let mut in_order = 0_u64;
        if let Some(decode) = decode.as_mut() {
            for (k, c) in columns(moved).enumerate().filter(|&(_, c)| decoded >> c & 1 != 0) {
                in_order |= 1 << k;
                copies.decode(context, k, |at| decode(c, *at!(words, at)))?;
            }
        }
        // 1. Where each row goes, in its own word.
        mark_positions(words, row_of);
        // 2. Each held batch's rows to the next slots of their regions, then
        // its values are let go of. A region's slots fill from its start, so
        // an output batch's buffer is taken when its first slot is: by then
        // about as many held batches are let go of, whose buffers it reuses.
        let mut next: [usize; 256] = core::array::from_fn(|r| r << REGION_BITS);
        // What's held in place of a column copied, which is never read.
        let empty = nothing(context, DataType::Int64)?;
        let mut slots = [0_usize; BATCH_ROWS_MAX as usize];
        for b in 0..rows.div_ceil(BATCH_ROWS_MAX as usize) {
            let first = b * BATCH_ROWS_MAX as usize;
            let count = (rows - first).min(BATCH_ROWS_MAX as usize);
            for (slot, row) in slots.iter_mut().zip(first..first + count) {
                let position = (*at!(words, row) >> POSITION_SHIFT & POSITION_MASK) as usize;
                let region = position >> REGION_BITS;
                *slot = *at!(next, region);
                // So every slot is written once.
                check!(*slot < rows.min((region + 1) << REGION_BITS));
                *at_mut!(next, region) += 1;
                if slot.is_multiple_of(BATCH_ROWS_MAX as usize) {
                    copies.take(context, *slot)?;
                }
                let offset = (position & ((1 << REGION_BITS) - 1)) as u64;
                let word = at_mut!(words, *slot);
                *word = *word & !(u64::MAX << OFFSET_SHIFT) | offset << OFFSET_SHIFT;
            }
            for (k, c) in columns(moved).enumerate().filter(|&(_, c)| decoded >> c & 1 == 0) {
                if let (Some(decode), true) = (decode.as_mut(), by_row >> c & 1 != 0) {
                    for (row, &slot) in (first as u64..).zip(at!(slots, ..count)) {
                        copies.write(k, slot, decode(c, row));
                    }
                    continue;
                }
                let source = self.held.source(b, c);
                for (row, &slot) in (0..).zip(at!(slots, ..count)) {
                    copies.write(k, slot, source.word(row));
                }
                self.held.set(b, c, GatherSource::of(&empty));
            }
        }
        // 3. Each region in order.
        copies.put_in_order(env, words, in_order)?;
        self.copies = copies.views(context, columns(moved).map(|c| *at!(types, c)))?;
        self.scattered = moved;
        Ok(())
    }

    /// Writes to `found` where each of `rows` that `kept` keeps is, by its
    /// place in `rows`.
    fn find_places(
        &mut self,
        context: &Context,
        rows: &[u32],
        kept: &RowIndices,
    ) -> Result<(), Error> {
        if self.found.is_none() {
            self.found = Some(Array::zeroed(context.env(), BATCH_ROWS_MAX as usize)?);
        }
        let (Some(found), dense, held) = (&mut self.found, self.dense, &self.places) else {
            failed!()
        };
        let places = kept
            .cells(rows)
            .map(|(_, row)| if row < dense { row } else { *at!(held, (row - dense) as usize) });
        kept.scatter(found, places);
        Ok(())
    }

    /// Where row `row` is: its batch, shifted up `ROW_BITS`, and its row in it.
    fn place(&self, row: u32) -> u32 {
        if row < self.dense { row } else { *at!(self.places, (row - self.dense) as usize) }
    }
}

/// The sources of the batches held, by column: a column's in batch order,
/// then copies of its first up to a power of two, so a batch's is found by
/// masking its number, which can't fall outside them.
struct Held {
    /// Each column's sources, `stride` apart.
    sources: SmallVec<GatherSource>,
    /// How many sources each column has room for: a power of two.
    stride: usize,
    /// How many batches are held.
    batches: usize,
}

impl Held {
    fn new(env: &Env) -> Result<Held, AllocError> {
        Ok(Held { sources: SmallVec::new(env, 1 << 31)?, stride: 0, batches: 0 })
    }

    /// Holds `source` as column `column`'s of the next batch, of `width`
    /// columns, which is held once each column's is.
    fn push(&mut self, width: usize, column: usize, source: GatherSource) -> Result<(), Error> {
        if self.batches == 0 {
            self.stride = 1;
            return Ok(self.sources.push(source)?);
        }
        if self.batches == self.stride && column == 0 {
            self.grow(width)?;
        }
        *at_mut!(self.sources, column * self.stride + self.batches) = source;
        Ok(())
    }

    /// Twice the room for each of `width` columns, the new room copies of
    /// its first.
    #[cold]
    fn grow(&mut self, width: usize) -> Result<(), Error> {
        let stride = self.stride * 2;
        let mut sources = SmallVec::fixed(self.sources.env(), width * stride)?;
        for column in 0..width {
            for batch in 0..stride {
                let batch = if batch < self.batches { batch } else { 0 };
                sources.push(GatherSource::of(self.source(batch, column).view()))?;
            }
        }
        (self.sources, self.stride) = (sources, stride);
        Ok(())
    }

    /// Column `column`'s source of batch `batch`, a batch held.
    fn source(&self, batch: usize, column: usize) -> &GatherSource {
        check!(batch < self.batches);
        at!(self.sources, column * self.stride + batch)
    }

    /// Makes column `column`'s source of batch `batch`, a batch held,
    /// `source`: and the copies', if it's the first, so they hold no more
    /// of the batch it replaces.
    fn set(&mut self, batch: usize, column: usize, source: GatherSource) {
        check!(batch < self.batches);
        let first = column * self.stride;
        if batch == 0 {
            for copy in at_mut!(self.sources, first + self.batches..first + self.stride) {
                *copy = GatherSource::of(source.view());
            }
        }
        *at_mut!(self.sources, first + batch) = source;
    }

    /// Column `column`'s sources, a power of two of them, of which batch
    /// `b`'s is at `b & (len - 1)`.
    fn column(&self, column: usize) -> &[GatherSource] {
        at!(self.sources, column * self.stride..(column + 1) * self.stride)
    }
}

/// Writes where in `words`' order each row is into its own word, above
/// its row's number.
fn mark_positions(words: &mut [u64], row_of: impl Fn(u64) -> u32) {
    for at in 0..words.len() {
        let word = at_mut!(words, row_of(*at!(words, at)) as usize);
        *word = *word & !(POSITION_MASK << POSITION_SHIFT) | (at as u64) << POSITION_SHIFT;
    }
}

/// What `scatter` copies columns into: by column copied, then batch of
/// output rows, a buffer once its first row is taken.
struct Copies {
    buffers: SmallVec<Option<Buffer>>,
    rows: usize,
    batches: usize,
}

impl Copies {
    fn new(env: &Env, columns: usize, rows: usize) -> Result<Copies, Error> {
        let batches = rows.div_ceil(BATCH_ROWS_MAX as usize);
        let buffers = SmallVec::fixed_from(env, (0..columns * batches).map(|_| None))?;
        Ok(Copies { buffers, rows, batches })
    }

    /// Takes every column's buffer for the batch output row `first`, a
    /// batch's first, is in, if not taken.
    #[inline(never)]
    fn take(&mut self, context: &mut Context, first: usize) -> Result<(), Error> {
        let batch = first / BATCH_ROWS_MAX as usize;
        let len = (self.rows - first).min(BATCH_ROWS_MAX as usize);
        for k in 0..self.buffers.len() / self.batches {
            let buffer = at_mut!(self.buffers, k * self.batches + batch);
            if buffer.is_none() {
                // Zeroed, as rows arrive in any order.
                *buffer = Some(zeroed(context.eval(), len)?);
            }
        }
        Ok(())
    }

    /// The buffer column `k` holds output row `at` in, taken, and the row's
    /// place in it.
    fn buffer(&mut self, k: usize, at: usize) -> (&mut Buffer, usize) {
        let batch = k * self.batches + at / BATCH_ROWS_MAX as usize;
        let Some(buffer) = at_mut!(self.buffers, batch) else { failed!() };
        (buffer, at % BATCH_ROWS_MAX as usize)
    }

    fn write(&mut self, k: usize, at: usize, value: i64) {
        let (buffer, at) = self.buffer(k, at);
        *at_mut!(buffer.as_mut_slice::<i64>(), at) = value;
    }

    /// Takes column `k`'s buffers, and writes each output row `at` of it as
    /// `value(at)`.
    fn decode(
        &mut self,
        context: &mut Context,
        k: usize,
        mut value: impl FnMut(usize) -> i64,
    ) -> Result<(), Error> {
        for b in 0..self.batches {
            let first = b * BATCH_ROWS_MAX as usize;
            let len = (self.rows - first).min(BATCH_ROWS_MAX as usize);
            let mut values = context.values::<i64>(len)?;
            values.extend((first..first + len).map(&mut value));
            *at_mut!(self.buffers, k * self.batches + b) = Some(values.finish());
        }
        Ok(())
    }

    /// Puts each region of output rows in order, through a copy that stays
    /// in cache: each slot's word in `words` says where in its region the
    /// value that arrived in it goes.
    /// Columns with a bit in `in_order` are left as they are.
    fn put_in_order(&mut self, env: &Env, words: &[u64], in_order: u64) -> Result<(), Error> {
        let mut values = Array::<i64>::zeroed(env, 1 << REGION_BITS)?;
        for first in (0..self.rows).step_by(1 << REGION_BITS) {
            let end = self.rows.min(first + (1 << REGION_BITS));
            for k in (0..self.buffers.len() / self.batches).filter(|k| in_order >> k & 1 == 0) {
                let values = at_mut!(values, ..end - first);
                // A region starts a batch, so is whole batches, but maybe the
                // last.
                for (chunk, at) in values
                    .chunks_mut(BATCH_ROWS_MAX as usize)
                    .zip((first..).step_by(BATCH_ROWS_MAX as usize))
                {
                    let (buffer, _) = self.buffer(k, at);
                    chunk.copy_from_slice(at!(buffer.as_slice::<i64>(), ..chunk.len()));
                }
                for (&value, &word) in values.iter().zip(at!(words, first..end)) {
                    self.write(k, first + (word >> OFFSET_SHIFT) as usize, value);
                }
            }
        }
        Ok(())
    }

    /// Each column, of the `types` given, as views of each output batch.
    fn views(
        &mut self,
        context: &mut Context,
        types: impl Iterator<Item = DataType>,
    ) -> Result<SmallVec<ColumnView>, Error> {
        let mut views = SmallVec::fixed(context.env(), self.buffers.len())?;
        for (data_type, buffers) in types.zip(self.buffers.chunks_mut(self.batches)) {
            for buffer in buffers {
                let Some(buffer) = buffer.take() else { failed!() };
                views.push(ColumnView::new(context.eval(), data_type, buffer, None)?)?;
            }
        }
        Ok(views)
    }
}

/// Whether `batch` is held by sharing its buffers rather than packed: if it
/// keeps at least half a batch's worth of rows, or its columns all borrow
/// what they view, and each column's buffer has a batch's worth of words
/// from its first, as gathering reads.
fn shares(batch: &RowBatch) -> bool {
    let columns = 0..batch.column_count();
    (batch.selection().len() * 2 >= BATCH_ROWS_MAX || columns.clone().all(|c| batch.is_borrowed(c)))
        && columns.into_iter().all(|c| GatherSource::fits(batch.column(c)))
}

/// A column being packed: its values, up to a batch's, and nulls.
struct Packing {
    /// What type the column is.
    data_type: DataType,
    /// The rows packed, until taken.
    packed: Option<Packed>,
    /// A bit for each row, set if it isn't null.
    validity: Buffer,
    /// Whether any row is null.
    nulls: bool,
    /// How many rows are packed.
    rows: u32,
}

impl Packing {
    fn new(context: &mut EvalContext, data_type: DataType) -> Result<Packing, AllocError> {
        let packed = Some(Packed::new(context, data_type.has_bytes())?);
        let mut validity =
            context.small::<u8>(BitSlice::<u8>::words_for(BATCH_ROWS_MAX as usize))?;
        validity.fill(0);
        let validity = validity.finish();
        Ok(Packing { data_type, packed, validity, nulls: false, rows: 0 })
    }

    /// Packs `column`'s rows `rows`, after those packed.
    fn append(&mut self, column: &ColumnView, kept: Kept, rows: Range<u32>) -> Result<(), Error> {
        let values = column.values();
        let words = if self.data_type.has_bytes() { &[][..] } else { values.words() };
        let Some(packed) = &mut self.packed else { failed!() };
        let validity = self.validity.as_mut_slice::<u8>();
        for i in rows {
            let row = kept.row(i);
            let at = self.rows as usize;
            let valid = !values.is_null(row);
            BitSlice::of_mut(validity).set_if(at, valid);
            self.nulls |= !valid;
            packed.push((values, words), row, valid)?;
            self.rows += 1;
        }
        Ok(())
    }

    /// The rows packed, as a flat column.
    fn take(&mut self, context: &mut EvalContext) -> Result<ColumnView, Error> {
        let validity = self.nulls.then(|| self.validity.clone());
        let Some(packed) = self.packed.take() else { failed!() };
        // A batch's worth of words, as `GatherSource::fits` needs.
        Ok(packed.finish(context, self.data_type, validity)?.slice(0, self.rows))
    }
}

/// A batch's worth of zeroed words of `data_type`, never read.
#[inline(never)]
fn nothing(context: &mut Context, data_type: DataType) -> Result<ColumnView, AllocError> {
    let words = zeroed(context.eval(), BATCH_ROWS_MAX as usize)?;
    ColumnView::new(context.eval(), data_type, words, None)
}

/// A flat column of `data_type` holding, for each row `kept`, the row at
/// its place in `places` of its batch's column in `held`: the store's
/// columns, how many each batch has, and which column. `kept` increase,
/// the last below `places`' length. Other rows are unspecified, but a
/// string's is one of the column's. `nullable` is whether any has nulls,
/// and `one` whether there's one batch held, whose strings' bytes are then
/// shared rather than copied. `spare` is the column's words from the last
/// gather, kept to be reused.
fn gather(
    context: &mut Context,
    data_type: DataType,
    (held, column): (&Held, usize),
    (places, kept): (&[u32], &RowIndices),
    (nullable, one): (bool, bool),
    spare: &mut Option<Buffer>,
) -> Result<ColumnView, Error> {
    let rows = places.len();
    // A power of two of them, so a batch's is found by masking its number.
    let sources = held.column(column);
    let mask = sources.len() - 1;
    let sources = at!(sources, ..=mask);
    let found = || {
        kept.cells(places).map(move |(r, place)| {
            (r, at!(sources, (place >> ROW_BITS) as usize & mask), place & ROW_MASK)
        })
    };
    let mut validity = None;
    if nullable {
        let mut bits = context.small::<u8>(BitSlice::<u8>::words_for(rows))?;
        bits.fill(0);
        let mut nulls = false;
        for (r, source, row) in found() {
            let valid = source.is_valid(row);
            BitSlice::of_mut(bits.written_mut()).set_if(usize::from(r), valid);
            nulls |= !valid;
        }
        validity = nulls.then(|| bits.finish());
    }
    if data_type.has_bytes() {
        // Strings of one batch held keep its bytes; others are copied to new.
        if one && !kept.as_slice().is_empty() {
            let rows_in = || found().map(|(_, _, row)| row);
            return Ok(shared_strings(
                context.eval(),
                at!(sources, 0),
                (rows, kept),
                rows_in,
                validity,
            )?);
        }
        let strings =
            || found().map(|(_, source, row)| source.string(source.word(row).cast_unsigned()));
        // An empty string first, which every other row is.
        let total = strings().fold(4_u64, |total, string| total + 4 + string.len() as u64);
        // So no word's offset is past 32 bits.
        let Ok(total) = u32::try_from(total) else { return Err(Error::OutOfMemory) };
        return Ok(copied_strings(context.eval(), (rows, kept), (strings, total), validity)?);
    }
    let words = || found().map(|(_, source, row)| source.word(row));
    let values = gather_words(context, (rows, kept), spare, words)?;
    *spare = Some(values.clone());
    Ok(ColumnView::new(context.eval(), data_type, values, validity)?)
}

/// The words of `rows` rows, of which `words` are the kept rows', in
/// `kept`'s order, and 0 the others': the last gather's, in `spare`, if
/// nothing else holds them, as a row not kept can hold any word, so only
/// the kept rows are written.
fn gather_words<W: Iterator<Item = i64>>(
    context: &mut Context,
    (rows, kept): (usize, &RowIndices),
    spare: &mut Option<Buffer>,
    words: impl Fn() -> W,
) -> Result<Buffer, AllocError> {
    let reused = spare
        .take()
        .filter(|spare| spare.is_unique() && spare.size_bytes() == rows * size_of::<i64>());
    let mut values = match reused {
        Some(values) => values,
        None => zeroed(context.eval(), rows)?,
    };
    kept.scatter(at_mut!(values.as_mut_slice::<i64>(), ..rows), words());
    Ok(values)
}

/// Callback supplying values for a dropped column during [`RowStore::gather`].
pub(crate) type Given<'a> = &'a mut dyn FnMut(&mut Context, u32) -> Result<ColumnView, Error>;

/// Rank (0-based popcount below `column`) if bit `column` is set in `mask`.
fn bit_rank(mask: u64, column: usize) -> Option<usize> {
    (column < 63 && mask >> column & 1 != 0)
        .then(|| (mask & ((1 << column) - 1)).count_ones() as usize)
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::vec::Vec;

    use super::*;

    /// How many rows `rows` are, as a `Selection` of them all takes.
    fn rows_of(rows: &[u32]) -> u32 {
        u32::try_from(rows.len()).unwrap()
    }

    /// The value row `row` of the batch from `base` holds, `None` if null.
    fn value(base: i64, row: u32) -> Option<i64> {
        (row % 7 != 3).then_some(base + i64::from(row))
    }

    /// A batch of a full batch's rows, an integer and a string column, of
    /// `value`s, keeping the rows `keep` says.
    fn batch(context: &mut Context, base: i64, keep: impl FnMut(u16) -> bool) -> RowBatch<'static> {
        let rows = BATCH_ROWS_MAX;
        let ints =
            ColumnView::from_int64s(context.eval(), (0..rows).map(|row| value(base, row))).unwrap();
        let strings: Vec<_> =
            (0..rows).map(|row| value(base, row).map(|value| format!("v{value}"))).collect();
        let string = |row: usize| strings[row].as_deref().map(str::as_bytes);
        let strings = ColumnView::from_strings(context.eval(), rows as usize, string).unwrap();
        let mut batch = RowBatch::new();
        batch.reset(rows);
        batch.push_column(context.env(), ints).ok().unwrap();
        batch.push_column(context.env(), strings).ok().unwrap();
        batch.selection_mut().retain(keep);
        batch
    }

    /// The rows of `out`, as `value`s and their strings.
    fn read(out: &RowBatch) -> Vec<(Option<i64>, Vec<u8>)> {
        let (ints, strings) = (out.column(0), out.column(1));
        (0..out.row_count())
            .map(|r| {
                let int = (!ints.is_null(r)).then(|| ints.int64s()[r as usize]);
                (int, strings.string_values().get(r as usize).to_vec())
            })
            .collect()
    }

    /// A full batch of the two columns `batch` makes, with no nulls.
    fn batch_without_nulls(context: &mut Context, base: i64) -> RowBatch<'static> {
        let rows = BATCH_ROWS_MAX as usize;
        let values = (0..rows).map(|row| base + i64::try_from(row).unwrap());
        let ints = ColumnView::from_int64s(context.eval(), values.clone().map(Some)).unwrap();
        let strings: Vec<_> = values.map(|value| format!("v{value}")).collect();
        let strings =
            ColumnView::from_strings(context.eval(), rows, |row| Some(strings[row].as_bytes()))
                .unwrap();
        let mut batch = RowBatch::new();
        batch.reset(BATCH_ROWS_MAX);
        batch.push_column(context.env(), ints).ok().unwrap();
        batch.push_column(context.env(), strings).ok().unwrap();
        batch
    }

    /// Which of a batch's rows to keep.
    type Keep = fn(u16) -> bool;

    #[test]
    fn hands_back_rows_shared_and_packed_in_any_order() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let mut store = RowStore::new(env).unwrap();
        // Shared, packed, shared after packed rows, and packed again.
        let keeps: [(i64, Keep); 4] = [
            (0, |_| true),
            (10_000, |row| row % 10 == 0),
            (20_000, |row| row < 1500),
            (30_000, |row| row % 30 == 1),
        ];
        let mut expected = Vec::new();
        let mut first = None;
        for (base, keep) in keeps {
            let batch = batch(&mut context, base, keep);
            first.get_or_insert_with(|| batch.column(0).clone());
            for row in (0..BATCH_ROWS_MAX).filter(|&row| keep(u16::try_from(row).unwrap())) {
                let value = value(base, row);
                let string = value.map_or_else(Vec::new, |value| format!("v{value}").into_bytes());
                expected.push((value, string));
            }
            store.append(context.eval(), &batch).unwrap();
        }
        assert_eq!(store.len() as usize, expected.len());

        let mut out = RowBatch::new();
        let all: Vec<u32> = (0..store.len()).collect();
        let mut got = Vec::new();
        for chunk in all.chunks(BATCH_ROWS_MAX as usize) {
            assert_eq!(
                store
                    .gather(
                        &mut context,
                        &mut out,
                        (chunk, &Selection::all(rows_of(chunk))),
                        0,
                        None
                    )
                    .unwrap() as usize,
                chunk.len()
            );
            if chunk[0] == 0 {
                // The first batch's rows, in order, are viewed where held.
                assert!(out.column(0).shares_values(first.as_ref().unwrap()));
            }
            got.extend(read(&out));
        }
        assert_eq!(got, expected);

        let backwards: Vec<u32> = (0..store.len()).rev().step_by(3).collect();
        let mut got = Vec::new();
        for chunk in backwards.chunks(BATCH_ROWS_MAX as usize) {
            store
                .gather(&mut context, &mut out, (chunk, &Selection::all(rows_of(chunk))), 0, None)
                .unwrap();
            got.extend(read(&out));
        }
        let expected: Vec<_> = backwards.iter().map(|&r| expected[r as usize].clone()).collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn gathers_across_batches_with_and_without_nulls() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let mut store = RowStore::new(env).unwrap();
        let with = batch(&mut context, 0, |_| true);
        store.append(context.eval(), &with).unwrap();
        let without = batch_without_nulls(&mut context, 10_000);
        store.append(context.eval(), &without).unwrap();

        let last = BATCH_ROWS_MAX * 2 - 1;
        let rows = [last, 3, BATCH_ROWS_MAX, 0];
        let mut out = RowBatch::new();
        store
            .gather(&mut context, &mut out, (&rows, &Selection::all(rows_of(&rows))), 0, None)
            .unwrap();
        let int = |value: i64| (Some(value), format!("v{value}").into_bytes());
        let null = (None, Vec::new());
        let newest = 10_000 + i64::from(BATCH_ROWS_MAX) - 1;
        assert_eq!(read(&out), [int(newest), null, int(10_000), int(0)]);
    }

    #[test]
    fn gathers_only_the_rows_kept() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let mut store = RowStore::new(env).unwrap();
        // Half the rows, shared: row `i` held is the batch's `2 * i`.
        let one = batch(&mut context, 0, |row| row % 2 == 0);
        store.append(context.eval(), &one).unwrap();
        // Rows 0 and 2 aren't kept, and their rows held aren't any.
        let rows = [u32::MAX, 4, u32::MAX, 2];
        let mut out = RowBatch::new();
        let mut kept = Selection::all(4);
        kept.retain(|row| row % 2 == 1);
        store.gather(&mut context, &mut out, (&rows, &kept), 0, None).unwrap();
        // One batch held: its strings' bytes are shared.
        assert!(core::ptr::eq(
            out.column(1).string_values().get(1).as_ptr(),
            one.column(1).string_values().get(8).as_ptr()
        ));
        let int = |value: i64| (Some(value), format!("v{value}").into_bytes());
        // Only the kept rows: the others' are unspecified.
        let (ints, strings) = (out.column(0), out.column(1));
        let row = |r: u32| {
            let int = (!ints.is_null(r)).then(|| ints.int64s()[r as usize]);
            (int, strings.string_values().get(r as usize).to_vec())
        };
        assert_eq!([row(1), row(3)], [int(8), int(4)]);
    }

    /// Columns dropped out of their order keep their types when scattered, as
    /// a sort's keys can be.
    #[test]
    fn scatters_dropped_columns_of_their_types() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let mut store = RowStore::new(env).unwrap();
        store.drop_column(&mut context, 3, DataType::Float64).unwrap();
        store.drop_column(&mut context, 2, DataType::Int64).unwrap();
        for b in 0..40 {
            let mut batch = batch_without_nulls(&mut context, i64::from(b) * 10_000);
            for data_type in [DataType::Int64, DataType::Float64] {
                let mut values = context.values::<i64>(BATCH_ROWS_MAX as usize).unwrap();
                values.fill(0);
                let view =
                    ColumnView::new(context.eval(), data_type, values.finish(), None).unwrap();
                batch.push_column(context.env(), view).ok().unwrap();
            }
            store.append(context.eval(), &batch).unwrap();
        }
        let n = store.len();
        let mut words: Vec<u64> = (0..u64::from(n)).rev().collect();
        // Column 2 is each row's number, and column 3 half of it.
        #[expect(clippy::cast_precision_loss, clippy::cast_possible_wrap, reason = "small rows")]
        let decode = |c: usize, row: u64| match c {
            2 => row as i64,
            _ => (row as f64 / 2.0).to_bits().cast_signed(),
        };
        let row_of = |word: u64| (word & 0xff_ffff) as u32;
        store.scatter(&mut context, &mut words, row_of, (true, Some(decode))).unwrap();
        assert_eq!(store.scattered.count_ones(), 3);
        let rows: Vec<u32> = (0..n).rev().collect();
        let mut out = RowBatch::new();
        let chunk = &rows[..BATCH_ROWS_MAX as usize];
        store
            .gather(&mut context, &mut out, (chunk, &Selection::all(rows_of(chunk))), 0, None)
            .unwrap();
        assert!(out.column(2).data_type() == DataType::Int64);
        assert!(out.column(3).data_type() == DataType::Float64);
        assert_eq!(out.column(2).int64s()[0], i64::from(n - 1));
        assert_eq!(out.column(3).float64s()[0].to_bits(), (f64::from(n - 1) / 2.0).to_bits());
    }

    #[test]
    fn scatters_columns_into_an_order() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let mut store = RowStore::new(env).unwrap();
        let batches = 40;
        for b in 0..batches {
            let mut batch = batch_without_nulls(&mut context, i64::from(b) * 10_000);
            // Two more integer columns, so there are enough to copy.
            for k in 1..3 {
                let column = batch.column(0).clone();
                let values = column.int64s().iter().map(|&value| Some(value * 10 + k));
                let view = ColumnView::from_int64s(context.eval(), values).unwrap();
                batch.push_column(context.env(), view).ok().unwrap();
            }
            store.append(context.eval(), &batch).unwrap();
        }
        let n = store.len();
        // Every row once, out of order.
        let order = |i: u32| u32::try_from(u64::from(i) * 48_271 % u64::from(n)).unwrap();
        let rows: Vec<u32> = (0..n).map(order).collect();
        let mut sorted = rows.clone();
        sorted.sort_unstable();
        assert!(sorted.iter().copied().eq(0..n));
        let mut words: Vec<u64> = rows.iter().map(|&row| u64::from(row) | 0xdead << 30).collect();
        let no_decode = (false, None::<fn(usize, u64) -> i64>);
        store
            .scatter(&mut context, &mut words, |word| (word & 0xff_ffff) as u32, no_decode)
            .unwrap();
        assert_eq!(store.scattered.count_ones(), 3);

        let mut out = RowBatch::new();
        let value =
            |row: u32| i64::from(row / BATCH_ROWS_MAX) * 10_000 + i64::from(row % BATCH_ROWS_MAX);
        for (chunk, at) in
            rows.chunks(BATCH_ROWS_MAX as usize).zip((0..).step_by(BATCH_ROWS_MAX as usize))
        {
            store
                .gather(&mut context, &mut out, (chunk, &Selection::all(rows_of(chunk))), at, None)
                .unwrap();
            for (r, &row) in chunk.iter().enumerate() {
                assert_eq!(out.column(0).int64s()[r], value(row));
                assert_eq!(out.column(2).int64s()[r], value(row) * 10 + 1);
                assert_eq!(out.column(3).int64s()[r], value(row) * 10 + 2);
                let string = out.column(1).string_values().get(r).to_vec();
                assert_eq!(string, format!("v{}", value(row)).into_bytes());
            }
        }
    }
}
