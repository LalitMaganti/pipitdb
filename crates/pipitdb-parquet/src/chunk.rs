//! `ChunkReader`: a column chunk's values, a page at a time, decoded into
//! columns a batch at a time.

use pipit_kernel::buffer::{Buffer, Unwritten};
use pipit_kernel::bytes::ByteRange;
use pipit_kernel::column::{Bounds, ColumnView, DataType, Forms, PlainStrings};
use pipit_kernel::containers::BitSlice;
use pipit_kernel::context::Context;
use pipit_kernel::env::MemoryKind;
use pipit_kernel::row_batch::BATCH_ROWS_MAX;

use crate::footer::{Chunk, Column, Physical};
use crate::hybrid::{Hybrid, Run};
use crate::thrift::Cursor;
use crate::{Codec, Error};
use crate::{bits, bounds, page, plain};

/// Page headers are read in windows of this size, larger if need be.
const HEADER_BYTES: usize = 256;

pub struct ChunkReader<'s> {
    /// Sans-I/O file identifier passed to `Context::read_bytes`.
    file: u32,
    /// What decompresses pages.
    codecs: &'s dyn Codec,
    /// The chunk's codec, or 0 if it isn't compressed.
    codec: u8,
    /// The column the chunk is of, as the footer describes it.
    column: Column,
    /// What the column reads as.
    data_type: DataType,
    /// Where the chunk ends.
    end: u64,
    /// Where reading is.
    position: Position,
    /// Where the body of the page last read starts in the file, and its
    /// length.
    page: Option<(u64, usize)>,
    /// The buffer it's in, which can be longer: reused for the next page,
    /// and the next chunk's, unless a column views it.
    body: Option<Buffer>,
    /// Reusable buffer for compressed page bytes.
    stored: Option<Buffer>,
    /// Reusable buffer for page header windows.
    header_buf: Option<Buffer>,
    /// Current read window size for `header`, preserved across `Pending` resumes.
    header_window: u64,
    /// The chunk's dictionary page's body and how many values it has, once
    /// its header is read.
    dictionary_page: Option<(Body, usize)>,
    /// The dictionary's values, once a page needs them.
    dictionary: Option<Dictionary>,
    /// Bounds of the chunk's values, if known, from their type and
    /// statistics.
    bounds: Option<Bounds>,
}

/// A batch's worth of `u32`s, for levels or indices.
const SCRATCH_BYTES: usize = BATCH_ROWS_MAX as usize * 4;

/// Where reading is in a chunk. It's small and copied, so a lazy column can
/// keep one and read its rows from it later, with `seek`.
#[derive(Clone, Copy, Default)]
pub struct Position {
    /// Where the next page's header starts.
    next: u64,
    /// Where the page being read's header starts.
    header: u64,
    /// How many rows the page being read has.
    rows: usize,
    /// The body of the page being read.
    body: Body,
    /// How many rows the page has left.
    left: usize,
    /// Whether the page's values are indices into the dictionary.
    indexed: bool,
    /// End offset of RLE-encoded boolean bytes in the body, or `0` otherwise.
    rle_end: usize,
    /// Whether the body has been read from, which sets the fields below.
    started: bool,
    /// How many rows were skipped before it was, to pass over once it is.
    deferred: usize,
    /// Where an optional column's definition levels are in the body.
    levels: (usize, usize),
    /// How far the levels have been read.
    level: Hybrid,
    /// Where the next plain value is, or where the indices start.
    value: usize,
    /// How far the indices have been read.
    index: Hybrid,
}

/// Where a page's body is.
#[derive(Clone, Copy, Default)]
struct Body {
    /// Where it starts.
    at: u64,
    /// How many bytes it takes, as stored.
    len: u64,
    /// How many bytes it takes once decompressed.
    size: u64,
}

/// A chunk's dictionary: words for fixed-width types, or views into its page
/// for strings.
struct Dictionary {
    /// The values, as a column, with their bounds if they're integers.
    values: ColumnView,
    /// Bounds of the values, if they're integers: their least and greatest.
    bounds: Option<Bounds>,
    /// For a fixed-width type, the values as words.
    words: Option<Buffer>,
    /// The values and then a null, for null rows to point at.
    nullable: ColumnView,
    /// How many values there are.
    count: usize,
}

impl<'s> ChunkReader<'s> {
    /// A reader of `chunk`, of `column`, in sans-I/O file `file`, which
    /// decompresses pages with `codecs`.
    #[inline(never)]
    pub fn new(
        file: u32,
        codecs: &'s dyn Codec,
        column: Column,
        chunk: &Chunk,
    ) -> Result<ChunkReader<'s>, Error> {
        let data_type = column.data_type().ok_or(Error::Unsupported)?;
        let position = Position { next: chunk.start, header: chunk.start, ..Position::default() };
        let end = chunk.start.checked_add(chunk.len).ok_or(Error::Corrupt)?;
        let (page, dictionary_page, dictionary) = (None, None, None);
        Ok(ChunkReader {
            file,
            codecs,
            codec: chunk.codec,
            bounds: bounds::of_chunk(column, chunk),
            column,
            data_type,
            end,
            position,
            page,
            dictionary_page,
            dictionary,
            body: None,
            stored: None,
            header_buf: None,
            header_window: HEADER_BYTES as u64,
        })
    }

    /// As `new`, keeping this reader's buffers for the new chunk's pages.
    pub fn restart(
        &mut self,
        file: u32,
        codecs: &'s dyn Codec,
        column: Column,
        chunk: &Chunk,
    ) -> Result<(), Error> {
        let old = core::mem::replace(self, ChunkReader::new(file, codecs, column, chunk)?);
        (self.body, self.stored, self.header_buf) = (old.body, old.stored, old.header_buf);
        Ok(())
    }

    /// How many rows are left in the page being read, moving to the next
    /// page if that one's done: 0 once the chunk is. Only reads the next
    /// page's header, not its body.
    pub fn page_left(&mut self, context: &mut Context) -> Result<usize, Error> {
        while self.position.left == 0 && self.position.next < self.end {
            self.next_page(context)?;
        }
        Ok(self.position.left)
    }

    /// As `page_left`, attaching `plan` as a prefetch hint on the first
    /// sans-I/O read.
    pub fn page_left_with_plan(
        &mut self,
        context: &mut Context,
        plan: &[ByteRange],
    ) -> Result<usize, Error> {
        let mut first = plan;
        while self.position.left == 0 && self.position.next < self.end {
            self.next_page_with_plan(context, first)?;
            first = &[];
        }
        Ok(self.position.left)
    }

    /// What the column reads as.
    pub fn data_type(&self) -> DataType {
        self.data_type
    }

    /// Where reading is now.
    pub fn position(&self) -> Position {
        self.position
    }

    /// Goes back, or on, to `position`, which this reader gave.
    pub fn seek(&mut self, position: Position) {
        self.position = position;
        self.header_window = HEADER_BYTES as u64;
    }

    /// Where reading is, to come back to with `go_to`: where the page being
    /// read's header starts, and how many of its rows are read or passed.
    pub fn place(&self) -> (u64, usize) {
        (self.position.header, self.position.rows - self.position.left)
    }

    /// Goes to row `row` of the page whose header starts at `header`, which
    /// `place` gave, on from where reading is if that's in the same page and
    /// not past it. Reads the page's header again otherwise.
    pub fn go_to(&mut self, context: &mut Context, header: u64, row: usize) -> Result<(), Error> {
        let (at, read) = self.place();
        if self.position.left == 0 || at != header || read > row {
            if header >= self.end {
                return Err(Error::Corrupt);
            }
            (self.position.next, self.position.left) = (header, 0);
            self.next_page(context)?;
            if self.position.header != header || self.position.left == 0 {
                return Err(Error::Corrupt);
            }
        }
        let (_, read) = self.place();
        if row - read > self.position.left {
            return Err(Error::Corrupt);
        }
        self.skip(context, row - read)
    }

    /// Passes over the next `rows` rows, which must be in the page being
    /// read, without decoding their values. A page that hasn't been read from
    /// isn't read until one of its rows is, so skipping all its rows doesn't
    /// read it at all.
    pub fn skip(&mut self, context: &mut Context, rows: usize) -> Result<(), Error> {
        let mut slot = context.take_scratch();
        let skipped = self.skip_with(context, &mut slot, rows);
        context.give_scratch(slot);
        skipped
    }

    fn skip_with(
        &mut self,
        context: &mut Context,
        slot: &mut Option<Buffer>,
        rows: usize,
    ) -> Result<(), Error> {
        check!(rows <= self.position.left);
        self.position.left -= rows;
        if !self.position.started {
            self.position.deferred += rows;
            return Ok(());
        }
        self.body(context, slot)?;
        let (Some((_, len)), Some(body)) = (self.page, &self.body) else { pipit_kernel::failed!() };
        let page = at!(body.as_slice::<u8>(), ..len);
        let (column, data_type) = (self.column, self.data_type);
        let position = &mut self.position;
        position.advance(context, column, data_type, slot, page, rows)
    }

    /// The next `rows` rows, as `read` gives them, but with values only for
    /// the rows `kept` lists, in increasing order: the others hold any value.
    /// The indices or values of the rows between are passed over, not
    /// decoded. Strings are read whole.
    pub fn read_kept(
        &mut self,
        context: &mut Context,
        rows: usize,
        kept: &[u16],
        forms: Forms,
    ) -> Result<ColumnView, Error> {
        let mut slot = context.take_scratch();
        let read = self.read_kept_with(context, &mut slot, rows, kept, forms);
        context.give_scratch(slot);
        read
    }

    fn read_kept_with(
        &mut self,
        context: &mut Context,
        slot: &mut Option<Buffer>,
        rows: usize,
        kept: &[u16],
        forms: Forms,
    ) -> Result<ColumnView, Error> {
        check!(rows <= self.position.left && rows <= BATCH_ROWS_MAX as usize);
        check!(kept.windows(2).all(|pair| pair[0] < pair[1]));
        check!(kept.last().is_none_or(|&row| usize::from(row) < rows));
        if self.data_type == DataType::String {
            return self.read(context, rows, forms);
        }
        self.body(context, slot)?;
        let (Some((_, len)), Some(body)) = (self.page, &self.body) else { pipit_kernel::failed!() };
        let page = at!(body.as_slice::<u8>(), ..len);
        let position = &mut self.position;
        let decoded = scratch(context, slot)?.as_mut_slice();
        let (validity, valid) =
            position.validity(context, self.column.optional, page, rows, decoded)?;
        let bits = validity.as_ref().map(Buffer::as_slice::<u8>);
        let dictionary = if position.indexed { self.dictionary.as_ref() } else { None };
        let bounds = *dictionary.map_or(&self.bounds, |dictionary| &dictionary.bounds);
        // The rows not kept hold a value within the bounds, so they're still
        // true of every value.
        let mut out = context.values::<i64>(rows)?;
        out.fill(bounds.map_or(0, |bounds| bounds.min));
        let mut out = out.finish();
        let values = out.as_mut_slice::<i64>();
        // Precompute each kept row's non-null value index (`u32::MAX` if null)
        // into `decoded`, so both dictionary and plain loops stay small.
        let (mut row, mut before) = (0, 0_u32);
        for (slot, &kept) in decoded.iter_mut().zip(kept) {
            let kept = usize::from(kept);
            *slot = if let Some(bits) = bits {
                #[expect(clippy::cast_possible_truncation, reason = "within a batch")]
                let added = (row..kept).filter(|&r| BitSlice::of(bits).get(r)).count() as u32;
                before += added;
                row = kept;
                if BitSlice::of(bits).get(kept) { before } else { u32::MAX }
            } else {
                #[expect(clippy::cast_possible_truncation, reason = "within a batch")]
                {
                    kept as u32
                }
            };
        }
        let kept_values = at!(decoded, ..kept.len());
        if let Some(dictionary) = dictionary {
            let Some(words) = &dictionary.words else { return Err(Error::Corrupt) };
            let entries = at!(words.as_slice::<i64>(), ..dictionary.count);
            let indices = position.hybrid_bytes(page)?;
            let (index, mut passed, mut one) = (&mut position.index, 0, [0]);
            for (&kept, &value) in kept.iter().zip(kept_values) {
                if value == u32::MAX {
                    continue;
                }
                let value = value as usize;
                index.skip(indices, value - passed).ok_or(Error::Corrupt)?;
                index.take(indices, &mut one).ok_or(Error::Corrupt)?;
                *at_mut!(values, usize::from(kept)) =
                    *entries.get(one[0] as usize).ok_or(Error::Corrupt)?;
                passed = value + 1;
            }
            index.skip(indices, valid - passed).ok_or(Error::Corrupt)?;
        } else {
            let (width, at) = (plain::width(self.column.physical), position.value);
            for (&kept, &value) in kept.iter().zip(kept_values) {
                if value == u32::MAX {
                    continue;
                }
                *at_mut!(values, usize::from(kept)) =
                    plain::word(self.column, page, at + value as usize * width)?;
            }
            position.value = at + valid * width;
        }
        position.left -= rows;
        let column = ColumnView::new(context, self.data_type, out, validity)?;
        Ok(bounds::bounded(column, bounds))
    }

    /// The next `rows` rows, which must be in the page being read and are at
    /// most `BATCH_ROWS_MAX`: a column in one of `forms`.
    pub fn read(
        &mut self,
        context: &mut Context,
        rows: usize,
        forms: Forms,
    ) -> Result<ColumnView, Error> {
        let mut slot = context.take_scratch();
        let read = self.read_with(context, &mut slot, rows, forms);
        context.give_scratch(slot);
        read
    }

    fn read_with(
        &mut self,
        context: &mut Context,
        slot: &mut Option<Buffer>,
        rows: usize,
        forms: Forms,
    ) -> Result<ColumnView, Error> {
        check!(rows <= self.position.left && rows <= BATCH_ROWS_MAX as usize);
        self.body(context, slot)?;
        let (Some((_, len)), Some(body)) = (self.page, &self.body) else { pipit_kernel::failed!() };
        let page = at!(body.as_slice::<u8>(), ..len);
        let position = &mut self.position;
        let decoded = scratch(context, slot)?.as_mut_slice();
        let (validity, valid) =
            position.validity(context, self.column.optional, page, rows, decoded)?;
        let data_type = self.data_type;
        let column = if position.indexed {
            let Some(dictionary) = &self.dictionary else { pipit_kernel::failed!() };
            let mut column = position
                .indexed(context, data_type, page, dictionary, rows, valid, validity, decoded)?;
            // Strings' dictionaries are kept, and a run of one entry is a
            // constant, unless `forms` rules them out.
            column.make_in(context, forms)?;
            column
        } else {
            let bits = validity.as_ref().map(Buffer::as_slice::<u8>);
            match data_type {
                DataType::String => {
                    // Words into the page, so no string is copied: the column
                    // holds the page. A null's is the empty string after it.
                    let words = context.values::<u64>(rows)?;
                    let with_empty = at!(body.as_slice::<u8>(), ..len + 4);
                    let mut strings = PlainStrings::new(words, with_empty);
                    let mut at = position.value;
                    match bits {
                        None => {
                            for _ in 0..valid {
                                at = strings.push(at).ok_or(Error::Corrupt)?;
                            }
                        }
                        Some(bits) => {
                            for row in 0..rows {
                                let valid = BitSlice::of(bits).get(row);
                                let next = strings
                                    .push(if valid { at } else { len })
                                    .ok_or(Error::Corrupt)?;
                                if valid {
                                    at = next;
                                }
                            }
                        }
                    }
                    position.value = at;
                    ColumnView::built_strings(context, strings.finish(body.clone()), validity)?
                }
                DataType::Int64 | DataType::Float64 => {
                    let mut words = context.values::<i64>(rows)?;
                    let (column, at) = (self.column, position.value);
                    position.value = plain::words(column, page, at, valid, &mut words)?;
                    finish_fixed(context, data_type, words, valid, validity, self.bounds)?
                }
            }
        };
        position.left -= rows;
        Ok(column)
    }

    /// Moves to the next page, reading only its header.
    fn next_page(&mut self, context: &mut Context) -> Result<(), Error> {
        self.next_page_with_plan(context, &[])
    }

    fn next_page_with_plan(
        &mut self,
        context: &mut Context,
        plan: &[ByteRange],
    ) -> Result<(), Error> {
        let header_at = self.position.next;
        let (header, at) = self.header(context, plan)?;
        self.apply_header(header_at, &header, at)
    }

    #[inline]
    fn apply_header(
        &mut self,
        header_at: u64,
        header: &page::Header,
        at: u64,
    ) -> Result<(), Error> {
        let (len, left) = (header.len, header.values);
        let body = Body { at, len, size: header.size };
        let next = at.checked_add(len).ok_or(Error::Corrupt)?;
        self.position.next = next;
        // Levels encoded otherwise than as the hybrid, as very old writers
        // did, would be misread.
        if header.kind == 0 && self.column.optional && header.levels != page::RLE {
            return Err(Error::Unsupported);
        }
        let (indexed, rle_end) = match (header.kind, header.encoding) {
            // Data pages, version 1, of plain values, RLE booleans, or dictionary indices.
            (0, 0) => (false, 0),
            (0, page::RLE) if self.column.physical == Physical::Boolean => (true, 1),
            (0, 2 | 8) => (true, 0),
            // A dictionary page, of plain values, first in the chunk.
            (2, 0 | 2) if self.dictionary_page.is_none() => {
                self.dictionary_page = Some((body, left));
                return Ok(());
            }
            (0 | 2 | 3, _) => return Err(Error::Unsupported),
            // Index pages are skipped.
            _ => return Ok(()),
        };
        if indexed && rle_end == 0 && self.dictionary_page.is_none() {
            return Err(Error::Corrupt);
        }
        self.position = Position {
            next,
            header: header_at,
            rows: left,
            body,
            left,
            indexed,
            rle_end,
            ..Position::default()
        };
        Ok(())
    }

    /// Reads the body of the page being read, if it isn't already, and finds
    /// its levels and values, if they haven't been; and the dictionary, if
    /// its values are indices into it.
    fn body(&mut self, context: &mut Context, slot: &mut Option<Buffer>) -> Result<(), Error> {
        if self.position.indexed && self.dictionary.is_none() {
            self.dictionary(context)?;
        }
        let body = self.position.body;
        if !matches!(self.page, Some((at, _)) if at == body.at) {
            self.page = None;
            let into = self.body.take();
            let (buffer, len) = self.read_body(context, body, into)?;
            (self.page, self.body) = (Some((body.at, len)), Some(buffer));
        }
        if !self.position.started {
            let (Some((_, len)), Some(page)) = (self.page, &self.body) else {
                pipit_kernel::failed!()
            };
            let bytes = at!(page.as_slice::<u8>(), ..len);
            let position = &mut self.position;
            // An optional column's definition levels come first, after their
            // length.
            if self.column.optional {
                let len = plain::length(bytes, 0)?;
                (position.levels, position.value) = ((4, 4 + len), 4 + len);
            }
            // Indices come after their width in bits; RLE booleans come after
            // their 4-byte length; plain booleans are bit-indexed.
            if position.rle_end != 0 {
                let len = plain::length(bytes, position.value)?;
                let start = position.value + 4;
                let end =
                    start.checked_add(len).filter(|&e| e <= bytes.len()).ok_or(Error::Corrupt)?;
                (position.value, position.rle_end) = (start, end);
                position.index = Hybrid::new(1);
            } else if position.indexed {
                let width = u32::from(*bytes.get(position.value).ok_or(Error::Corrupt)?);
                if width > 32 {
                    return Err(Error::Corrupt);
                }
                (position.index, position.value) = (Hybrid::new(width), position.value + 1);
            } else if self.column.physical == Physical::Boolean {
                position.value *= 8;
            }
            (position.level, position.started) = (Hybrid::new(1), true);
            let deferred = core::mem::take(&mut position.deferred);
            if deferred > 0 {
                let (column, data_type) = (self.column, self.data_type);
                position.advance(context, column, data_type, slot, bytes, deferred)?;
            }
        }
        Ok(())
    }

    /// Decodes the chunk's dictionary (or `[0, 1]` for RLE boolean pages).
    #[inline(never)]
    fn dictionary(&mut self, context: &mut Context) -> Result<(), Error> {
        let (owned, len, count) = if self.position.rle_end != 0 {
            (None, 1, 2)
        } else {
            let (body, count) = self.dictionary_page.ok_or(Error::Corrupt)?;
            let (body, len) = self.read_body(context, body, None)?;
            (Some(body), len, count)
        };
        let count32 = u32::try_from(count).map_err(|_| Error::Unsupported)?;
        let make_nulls = |context: &mut Context| -> Result<Buffer, Error> {
            // The values, then a null.
            let mut nulls = context.bytes::<u8>(BitSlice::<u8>::words_for(count + 1))?;
            nulls.fill(0xff);
            BitSlice::of_mut(nulls.written_mut()).clear(count);
            Ok(nulls.finish())
        };
        let (values, nullable, words, mut bounds) = match self.data_type {
            DataType::String => {
                // Words into the page, then the empty string after it, for
                // nulls.
                let Some(body) = owned else { pipit_kernel::failed!() };
                let words = context.bytes::<u64>(count + 1)?;
                let with_empty = at!(body.as_slice::<u8>(), ..len + 4);
                let mut strings = PlainStrings::new(words, with_empty);
                let mut at = 0;
                for _ in 0..count {
                    at = strings.push(at).ok_or(Error::Corrupt)?;
                }
                strings.push(len).ok_or(Error::Corrupt)?;
                let built = strings.finish(body.clone());
                let nulls = make_nulls(context)?;
                let values = ColumnView::built_strings(context, built.clone(), None)?;
                let nullable = ColumnView::built_strings(context, built, Some(nulls))?;
                (values, nullable, None, None)
            }
            DataType::Int64 | DataType::Float64 => {
                let page =
                    owned.as_ref().map_or(&[0b10_u8][..], |b| at!(b.as_slice::<u8>(), ..len));
                let mut words = context.bytes::<i64>(count + 1)?;
                plain::words(self.column, page, 0, count, &mut words)?;
                words.push(0);
                let values = words.finish();
                // The values' own least and greatest are their tightest bounds.
                let entries = at!(values.as_slice::<i64>(), ..count);
                let bounds = (self.data_type == DataType::Int64 && count > 0).then(|| {
                    let (min, max) = entries
                        .iter()
                        .fold((i64::MAX, i64::MIN), |(lo, hi), &w| (lo.min(w), hi.max(w)));
                    Bounds { min, max }
                });
                let nulls = make_nulls(context)?;
                let all = ColumnView::new(context, self.data_type, values.clone(), None)?;
                let nullable =
                    ColumnView::new(context, self.data_type, values.clone(), Some(nulls))?;
                (all, nullable, Some(values), bounds)
            }
        };
        let values = bounds::bounded(values.slice(0, count32), bounds);
        let nullable = bounds::bounded(nullable, bounds);
        bounds = bounds.or(self.bounds);
        self.dictionary = Some(Dictionary { values, bounds, words, nullable, count });
        Ok(())
    }

    /// A page's body, decompressed if it's stored compressed, in `into` if
    /// it can be reused, and its length.
    fn read_body(
        &mut self,
        context: &mut Context,
        body: Body,
        into: Option<Buffer>,
    ) -> Result<(Buffer, usize), Error> {
        let len = usize::try_from(body.len).map_err(|_| Error::Corrupt)?;
        let size = if self.codec == 0 { body.len } else { body.size };
        let size = usize::try_from(size).map_err(|_| Error::Corrupt)?;
        if self.codec == 0 {
            // Caller fills `0..len`; trailing 4 bytes are zeroed.
            let buffer = context.read_bytes_into(self.file, body.at, len, 4, &[], into)?;
            Ok((buffer, size))
        } else {
            let stored =
                context.read_bytes_into(self.file, body.at, len, 0, &[], self.stored.take())?;
            let mut page = reusable(context, into, size + 4)?;
            let from = at!(stored.as_slice(), ..len);
            self.codecs.decompress_into(self.codec, from, size, &mut page)?;
            self.stored = Some(stored);
            page.extend_from_slice(&[0; 4]);
            Ok((page.finish(), size))
        }
    }

    /// The header of the page at `next`, and where its body starts.
    fn header(
        &mut self,
        context: &mut Context,
        plan: &[ByteRange],
    ) -> Result<(page::Header, u64), Error> {
        let next = self.position.next;
        loop {
            let len = (self.end - next).min(self.header_window);
            let len_usize = usize::try_from(len).map_err(|_| Error::Corrupt)?;
            let bytes = context.read_bytes_into(
                self.file,
                next,
                len_usize,
                0,
                plan,
                self.header_buf.take(),
            )?;
            let mut c = Cursor::new(at!(bytes.as_slice::<u8>(), ..len_usize));
            let parsed = page::header(&mut c);
            let pos = c.pos as u64;
            self.header_buf = Some(bytes);
            if let Some(header) = parsed {
                self.header_window = HEADER_BYTES as u64;
                return Ok((header, next + pos));
            }
            if len < self.header_window {
                return Err(Error::Corrupt);
            }
            self.header_window *= 4;
        }
    }
}

/// Room for `len` bytes: in `buffer` if nothing else holds it and it has
/// that many, else new.
fn reusable(context: &Context, buffer: Option<Buffer>, len: usize) -> Result<Unwritten<u8>, Error> {
    match buffer {
        Some(buffer) if buffer.is_unique() && buffer.size_bytes() >= len => {
            Ok(Unwritten::reuse(buffer, len))
        }
        _ => Ok(Unwritten::new(context.env(), MemoryKind::Base, len)?),
    }
}

/// The scratch memory in `slot`, allocated the first time it's needed.
/// Zero-fills remaining slots in `values`, spreads them by `validity` if any,
/// and wraps the result with `bounds`.
#[inline(never)]
fn finish_fixed(
    context: &mut Context,
    data_type: DataType,
    mut values: pipit_kernel::buffer::Unwritten<i64>,
    valid: usize,
    validity: Option<Buffer>,
    bounds: Option<Bounds>,
) -> Result<ColumnView, Error> {
    values.fill(0);
    let mut out = values.finish();
    if let Some(bits) = &validity {
        bits::spread(out.as_mut_slice::<i64>(), valid, bits.as_slice(), 0);
    }
    let column = ColumnView::new(context, data_type, out, validity)?;
    Ok(bounds::bounded(column, bounds))
}

fn scratch<'b>(context: &Context, slot: &'b mut Option<Buffer>) -> Result<&'b mut Buffer, Error> {
    match slot {
        Some(scratch) => Ok(scratch),
        None => Ok(slot.insert(Buffer::allocate(context.env(), SCRATCH_BYTES)?)),
    }
}

impl Position {
    /// The page's definition levels.
    fn levels<'p>(&self, page: &'p [u8]) -> Result<&'p [u8], Error> {
        page.get(self.levels.0..self.levels.1).ok_or(Error::Corrupt)
    }

    /// The page's hybrid-encoded bytes: RLE booleans or dictionary indices.
    fn hybrid_bytes<'p>(&self, page: &'p [u8]) -> Result<&'p [u8], Error> {
        if self.rle_end != 0 {
            page.get(self.value..self.rle_end).ok_or(Error::Corrupt)
        } else {
            page.get(self.value..).ok_or(Error::Corrupt)
        }
    }

    /// Moves past the next `rows` rows of `page`, the body being read, of
    /// `column`, without decoding their values. Levels are decoded into the
    /// scratch memory in `slot`.
    fn advance(
        &mut self,
        context: &Context,
        column: Column,
        data_type: DataType,
        slot: &mut Option<Buffer>,
        page: &[u8],
        rows: usize,
    ) -> Result<(), Error> {
        let mut valid = rows;
        if column.optional {
            let levels = self.levels(page)?;
            let decoded = scratch(context, slot)?.as_mut_slice::<u32>();
            valid = 0;
            for start in (0..rows).step_by(decoded.len()) {
                let chunk = at_mut!(decoded, ..(rows - start).min(BATCH_ROWS_MAX as usize));
                self.level.take(levels, chunk).ok_or(Error::Corrupt)?;
                valid += chunk.iter().filter(|&&level| level == 1).count();
            }
        }
        if self.indexed {
            let bytes = self.hybrid_bytes(page)?;
            self.index.skip(bytes, valid).ok_or(Error::Corrupt)?;
        } else if data_type == DataType::String {
            let mut at = self.value;
            for _ in 0..valid {
                at += 4 + plain::length(page, at)?;
            }
            self.value = at;
        } else {
            self.value += valid * plain::width(column.physical);
        }
        Ok(())
    }

    /// The next `rows` rows of a page of indices into `dictionary`, `valid`
    /// of them not null as `validity` says: a constant, if every row has one
    /// value; else, for strings, a dictionary column, which copies none; else
    /// flat values, looked up once here so operators read them plainly, as
    /// DuckDB's reader does. Indices are decoded into `decoded`, a run at a
    /// time.
    #[expect(clippy::too_many_arguments, reason = "a step of `read`")]
    fn indexed(
        &mut self,
        context: &mut Context,
        data_type: DataType,
        page: &[u8],
        dictionary: &Dictionary,
        rows: usize,
        valid: usize,
        validity: Option<Buffer>,
        decoded: &mut [u32],
    ) -> Result<ColumnView, Error> {
        let bytes = self.hybrid_bytes(page)?;
        let rows32 = u32::try_from(rows).map_err(|_| Error::Corrupt)?;
        let count = dictionary.count;
        let mut run = None;
        let constant = if valid == 0 {
            Some((&dictionary.nullable, dictionary.nullable.row_count() - 1))
        } else {
            run = self.index.next_run(bytes, at_mut!(decoded, ..valid));
            // One value for every row.
            match run {
                Some(Run::Repeat(i, n)) if n == rows && (i as usize) < count => {
                    Some((&dictionary.values, i))
                }
                _ => None,
            }
        };
        if let Some((dict, at)) = constant {
            return Ok(ColumnView::constant(context, &dict.slice(at, 1), rows32)?);
        }
        let null = u32::try_from(count).map_err(|_| Error::Unsupported)?;
        let mut at = 0;
        if let Some(words) = &dictionary.words {
            let entries = at!(words.as_slice::<i64>(), ..count);
            let entry = |i: u32| entries.get(i as usize).copied().ok_or(Error::Corrupt);
            let mut values = context.values::<i64>(rows)?;
            loop {
                match run.ok_or(Error::Corrupt)? {
                    Run::Repeat(i, n) => values.extend_repeat(entry(i)?, n),
                    Run::Packed(n) => {
                        if !values.try_extend_gathered(entries, at!(decoded, ..n)) {
                            return Err(Error::Corrupt);
                        }
                    }
                }
                at += run.map_or(0, Run::len);
                if at == valid {
                    break;
                }
                run = self.index.next_run(bytes, at_mut!(decoded, ..valid - at));
            }
            return finish_fixed(context, data_type, values, valid, validity, dictionary.bounds);
        }
        let mut indices = context.indices::<u32>(rows)?;
        loop {
            match run.ok_or(Error::Corrupt)? {
                Run::Repeat(i, n) => indices.extend_repeat(i, n),
                Run::Packed(n) => indices.extend_from_slice(at!(decoded, ..n)),
            }
            at += run.map_or(0, Run::len);
            if at == valid {
                break;
            }
            run = self.index.next_run(bytes, at_mut!(decoded, ..valid - at));
        }
        if indices.written().iter().any(|&i| i >= null) {
            return Err(Error::Corrupt);
        }
        indices.fill(0);
        let mut indices = indices.finish();
        let dict = if let Some(bits) = &validity {
            bits::spread(indices.as_mut_slice::<u32>(), valid, bits.as_slice(), null);
            &dictionary.nullable
        } else {
            &dictionary.values
        };
        Ok(ColumnView::dictionary(context, dict, indices)?)
    }

    /// The next `rows` rows' validity, from their definition levels, or
    /// `None` if they can't be null or none are; and how many aren't null.
    /// Levels are decoded into `decoded`.
    fn validity(
        &mut self,
        context: &mut Context,
        optional: bool,
        page: &[u8],
        rows: usize,
        decoded: &mut [u32],
    ) -> Result<(Option<Buffer>, usize), Error> {
        if !optional {
            return Ok((None, rows));
        }
        let levels = self.levels(page)?;
        // Most pages have no nulls, so their levels are runs of 1s.
        let mut row = 0;
        let mut run = loop {
            if row == rows {
                return Ok((None, rows));
            }
            let left = at_mut!(decoded, ..rows - row);
            let run = self.level.next_run(levels, left).ok_or(Error::Corrupt)?;
            if run != Run::Repeat(1, run.len()) {
                break run;
            }
            row += run.len();
        };
        let mut validity = context.small::<u8>(BitSlice::<u8>::words_for(rows))?;
        validity.fill(0);
        let mut validity = validity.finish();
        let bits = validity.as_mut_slice::<u8>();
        BitSlice::of_mut(&mut *bits).set_run(0, row);
        let mut valid = row;
        loop {
            match run {
                Run::Repeat(level, n) => {
                    if level == 1 {
                        BitSlice::of_mut(&mut *bits).set_run(row, n);
                        valid += n;
                    }
                    row += n;
                }
                Run::Packed(n) => {
                    for &level in at!(decoded, ..n) {
                        BitSlice::of_mut(&mut *bits).set_if(row, level == 1);
                        (row, valid) = (row + 1, valid + usize::from(level == 1));
                    }
                }
            }
            if row == rows {
                break;
            }
            let left = at_mut!(decoded, ..rows - row);
            run = self.level.next_run(levels, left).ok_or(Error::Corrupt)?;
        }
        if valid == rows {
            return Ok((None, rows));
        }
        Ok((Some(validity), valid))
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::string::String;
    use std::vec::Vec;

    use pipit_kernel::column::Form;

    use super::*;
    use crate::Uncompressed;

    /// Every form a reader can read in.
    const ANY: Forms = Forms::FLAT.union(Forms::CONSTANT).union(Forms::DICTIONARY);
    use crate::footer::ParquetFile;

    /// 5000 rows: `id` is the row, `half` half of it, `name` "row" and it,
    /// in row groups of 2048, as DuckDB writes them.
    const SMALL: &[u8] = include_bytes!("../tests/data/small.parquet");

    /// As `small`, but `id` is null every 7th row from the 3rd, `quarter` a
    /// quarter of the row, null every 5th from the 1st, and `name` "name"
    /// and the row, null every 11th from the 2nd.
    const NULLS: &[u8] = include_bytes!("../tests/data/nulls.parquet");

    /// As `nulls`, but with few distinct values, so DuckDB stores them in a
    /// dictionary: `id` is the row mod 10, `quarter` a quarter of the row mod
    /// 6, and `name` "name" and the row mod 13.
    const DICT: &[u8] = include_bytes!("../tests/data/dict.parquet");

    #[derive(Clone, PartialEq, Debug)]
    enum Cell {
        Int(i64),
        Float(f64),
        Text(String),
        Null,
    }

    /// Row `i` of column `c` of `small`.
    #[expect(clippy::cast_precision_loss, reason = "small test values")]
    fn small(c: usize, i: i64) -> Cell {
        match c {
            0 => Cell::Int(i),
            1 => Cell::Float(i as f64 * 0.5),
            _ => Cell::Text(std::format!("row{i}")),
        }
    }

    /// Row `i` of column `c` of `nulls`.
    #[expect(clippy::cast_precision_loss, reason = "small test values")]
    fn nulls(c: usize, i: i64) -> Cell {
        match c {
            0 if i % 7 != 3 => Cell::Int(i),
            1 if i % 5 != 1 => Cell::Float(i as f64 * 0.25),
            2 if i % 11 != 2 => Cell::Text(std::format!("name{i}")),
            _ => Cell::Null,
        }
    }

    /// Row `i` of column `c` of `dict`.
    #[expect(clippy::cast_precision_loss, reason = "small test values")]
    fn dict(c: usize, i: i64) -> Cell {
        match c {
            0 if i % 7 != 3 => Cell::Int(i % 10),
            1 if i % 5 != 1 => Cell::Float((i % 6) as f64 * 0.25),
            2 if i % 11 != 2 => Cell::Text(std::format!("name{}", i % 13)),
            _ => Cell::Null,
        }
    }

    fn cells(view: &ColumnView) -> Vec<Cell> {
        let env = pipit_testing::env();
        let mut view = view.clone();
        view.make_in(&mut Context::new(env, None), Forms::FLAT).unwrap();
        (0..view.row_count())
            .map(|row| {
                let r = row as usize;
                match view.data_type() {
                    _ if view.is_null(row) => Cell::Null,
                    DataType::Int64 => Cell::Int(view.int64s()[r]),
                    DataType::Float64 => Cell::Float(view.float64s()[r]),
                    DataType::String => {
                        Cell::Text(String::from_utf8(view.string_values().get(r).to_vec()).unwrap())
                    }
                }
            })
            .collect()
    }

    fn drive<T>(
        context: &mut Context,
        bytes: &[u8],
        mut f: impl FnMut(&mut Context) -> Result<T, Error>,
    ) -> Result<T, Error> {
        loop {
            match f(context) {
                Err(Error::Pending) => {
                    let mut req = context.need_bytes().unwrap();
                    let start = usize::try_from(req.offset()).unwrap();
                    let dst = req.dst();
                    dst.copy_from_slice(&bytes[start..start + dst.len()]);
                    req.complete();
                }
                other => return other,
            }
        }
    }

    /// Every row of column `c` of `bytes`, read in batches of at most 1000.
    fn read_all(bytes: &[u8], c: usize) -> Vec<Cell> {
        let env = pipit_testing::env();
        let file = ParquetFile::from_slice(env, bytes).unwrap();
        let mut context = Context::new(env, None);
        let column = file.columns()[c];
        let mut all = Vec::new();
        for group in 0..file.row_groups() {
            let mut reader =
                ChunkReader::new(0, &Uncompressed, column, file.chunk(group, c)).unwrap();
            loop {
                let rows =
                    drive(&mut context, bytes, |ctx| reader.page_left(ctx)).unwrap().min(1000);
                if rows == 0 {
                    break;
                }
                let view = drive(&mut context, bytes, |ctx| reader.read(ctx, rows, ANY)).unwrap();
                all.extend(cells(&view));
            }
        }
        all
    }

    #[test]
    #[expect(clippy::cast_precision_loss, reason = "small test values")]
    fn reads_plain_values() {
        let rows = 0..5000_i64;
        let ids: Vec<_> = rows.clone().map(Cell::Int).collect();
        let halves: Vec<_> = rows.clone().map(|i| Cell::Float(i as f64 * 0.5)).collect();
        let names: Vec<_> = rows.map(|i| Cell::Text(std::format!("row{i}"))).collect();
        assert_eq!(read_all(SMALL, 0), ids);
        assert_eq!(read_all(SMALL, 1), halves);
        assert_eq!(read_all(SMALL, 2), names);
    }

    #[test]
    fn reads_nulls() {
        for c in 0..3 {
            let expected: Vec<_> = (0..5000).map(|i| nulls(c, i)).collect();
            assert_eq!(read_all(NULLS, c), expected);
        }
    }

    #[test]
    fn reads_dictionaries_of_strings_as_dictionary_columns() {
        let env = pipit_testing::env();
        let file = ParquetFile::from_slice(env, DICT).unwrap();
        let mut context = Context::new(env, None);
        for c in 0..3 {
            let column = file.columns()[c];
            let mut reader = ChunkReader::new(0, &Uncompressed, column, file.chunk(0, c)).unwrap();
            drive(&mut context, DICT, |ctx| reader.page_left(ctx)).unwrap();
            let view = drive(&mut context, DICT, |ctx| reader.read(ctx, 100, ANY)).unwrap();
            if c == 2 {
                // Strings: none copied out of the dictionary.
                assert!(matches!(view.form(), Form::Dictionary(_)));
                assert!(view.values().len() <= 14);
            } else {
                assert!(matches!(view.form(), Form::Flat));
            }
            // An integer dictionary's own least and greatest bound its rows.
            if c == 0 {
                assert_eq!(view.bounds().map(|b| (b.min, b.max)), Some((0, 9)));
            }
        }
    }

    #[test]
    fn reads_dictionaries() {
        for c in 0..3 {
            let expected: Vec<_> = (0..5000).map(|i| dict(c, i)).collect();
            assert_eq!(read_all(DICT, c), expected);
        }
    }

    #[test]
    fn skips_and_seeks() {
        skips_and_seeks_in(NULLS, nulls);
        skips_and_seeks_in(DICT, dict);
    }

    /// Skips and reads by turns through each column's first chunk of
    /// `bytes`, whose row `i` of column `c` is `expected(c, i)`.
    fn skips_and_seeks_in(bytes: &[u8], expected: fn(usize, i64) -> Cell) {
        let env = pipit_testing::env();
        let file = ParquetFile::from_slice(env, bytes).unwrap();
        let mut context = Context::new(env, None);
        for c in 0..3 {
            let mut reader =
                ChunkReader::new(0, &Uncompressed, file.columns()[c], file.chunk(0, c)).unwrap();
            let mut row = 0;
            loop {
                let left = drive(&mut context, bytes, |ctx| reader.page_left(ctx)).unwrap();
                if left == 0 {
                    break;
                }
                let skip = left.min(300);
                drive(&mut context, bytes, |ctx| reader.skip(ctx, skip)).unwrap();
                let rows = (left - skip).min(50);
                let start = reader.position();
                let read =
                    cells(&drive(&mut context, bytes, |ctx| reader.read(ctx, rows, ANY)).unwrap());
                let from = i64::try_from(row + skip).unwrap();
                let expected: Vec<_> =
                    (from..from + 50).take(rows).map(|i| expected(c, i)).collect();
                assert_eq!(read, expected);
                reader.seek(start);
                let again =
                    cells(&drive(&mut context, bytes, |ctx| reader.read(ctx, rows, ANY)).unwrap());
                assert_eq!(again, expected);
                row += skip + rows;
            }
            assert_eq!(row, 2048);
        }
    }

    #[test]
    fn reads_kept_rows_as_read_does() {
        reads_kept_rows_in(SMALL, small);
        reads_kept_rows_in(NULLS, nulls);
        reads_kept_rows_in(DICT, dict);
    }

    /// Reads batches of each column's first chunk of `bytes` keeping some
    /// rows, then the next batch whole, which must start where they ended.
    fn reads_kept_rows_in(bytes: &[u8], expected: fn(usize, i64) -> Cell) {
        let env = pipit_testing::env();
        let file = ParquetFile::from_slice(env, bytes).unwrap();
        let mut context = Context::new(env, None);
        let patterns: [&[u16]; 4] = [&[], &[0], &[3, 4, 5, 90, 299], &[1, 7, 150, 151, 152]];
        for c in 0..3 {
            let mut reader =
                ChunkReader::new(0, &Uncompressed, file.columns()[c], file.chunk(0, c)).unwrap();
            let mut row = 0;
            for kept in patterns {
                let rows =
                    drive(&mut context, bytes, |ctx| reader.page_left(ctx)).unwrap().min(300);
                let view = drive(&mut context, bytes, |ctx| reader.read_kept(ctx, rows, kept, ANY))
                    .unwrap();
                let read = cells(&view);
                let got: Vec<_> = kept.iter().map(|&r| read[usize::from(r)].clone()).collect();
                let from = i64::try_from(row).unwrap();
                let want: Vec<_> = kept.iter().map(|&r| expected(c, from + i64::from(r))).collect();
                assert_eq!(got, want, "column {c} from {row}");
                row += rows;
                let rows = drive(&mut context, bytes, |ctx| reader.page_left(ctx)).unwrap().min(10);
                let from = i64::try_from(row).unwrap();
                let want: Vec<_> = (from..).take(rows).map(|i| expected(c, i)).collect();
                let view = drive(&mut context, bytes, |ctx| reader.read(ctx, rows, ANY)).unwrap();
                assert_eq!(cells(&view), want);
                row += rows;
            }
        }
    }

    #[test]
    fn goes_to_places_passed() {
        goes_to_places_passed_in(NULLS, nulls);
        goes_to_places_passed_in(DICT, dict);
    }

    /// Passes over each column's first chunk of `bytes` noting places, as a
    /// scan of lazy columns does, then reads from them out of order, as
    /// loads do: on, back within a page, and again.
    fn goes_to_places_passed_in(bytes: &[u8], expected: fn(usize, i64) -> Cell) {
        let env = pipit_testing::env();
        let file = ParquetFile::from_slice(env, bytes).unwrap();
        let mut context = Context::new(env, None);
        for c in 0..3 {
            let reader =
                || ChunkReader::new(0, &Uncompressed, file.columns()[c], file.chunk(0, c)).unwrap();
            let (mut passing, mut places, mut row) = (reader(), Vec::new(), 0);
            while drive(&mut context, bytes, |ctx| passing.page_left(ctx)).unwrap() > 0 {
                let rows =
                    drive(&mut context, bytes, |ctx| passing.page_left(ctx)).unwrap().min(300);
                places.push((passing.place(), row, rows.min(50)));
                drive(&mut context, bytes, |ctx| passing.skip(ctx, rows)).unwrap();
                row += rows;
            }
            assert_eq!(row, 2048);
            assert!(places.len() > 2);
            let mut loading = reader();
            drive(&mut context, bytes, |ctx| loading.page_left(ctx)).unwrap();
            let order = [2, 0, 1, 1, places.len() - 1, 0];
            for &((header, at), row, rows) in order.iter().map(|&i| &places[i]) {
                drive(&mut context, bytes, |ctx| loading.go_to(ctx, header, at)).unwrap();
                let from = i64::try_from(row).unwrap();
                let expected: Vec<_> = (from..).take(rows).map(|i| expected(c, i)).collect();
                let view = drive(&mut context, bytes, |ctx| loading.read(ctx, rows, ANY)).unwrap();
                assert_eq!(cells(&view), expected);
            }
        }
    }

    #[test]
    fn skipping_pages_reads_only_headers() {
        let env = pipit_testing::env();
        let file = ParquetFile::from_slice(env, SMALL).unwrap();
        let mut context = Context::new(env, None);
        let chunk = file.chunk(0, 0);
        let mut reader = ChunkReader::new(0, &Uncompressed, file.columns()[0], chunk).unwrap();
        let mut read_bytes = 0_u64;
        loop {
            let left = loop {
                match reader.page_left(&mut context) {
                    Err(Error::Pending) => {
                        let mut req = context.need_bytes().unwrap();
                        let start = usize::try_from(req.offset()).unwrap();
                        let dst = req.dst();
                        read_bytes += dst.len() as u64;
                        dst.copy_from_slice(&SMALL[start..start + dst.len()]);
                        req.complete();
                    }
                    other => break other.unwrap(),
                }
            };
            if left == 0 {
                break;
            }
            // In two parts, as a scan skips a page a batch at a time.
            drive(&mut context, SMALL, |ctx| reader.skip(ctx, left / 2)).unwrap();
            drive(&mut context, SMALL, |ctx| reader.skip(ctx, left - left / 2)).unwrap();
        }
        assert!(read_bytes * 10 < chunk.len);
    }

    #[test]
    fn decodes_the_dictionary_only_when_values_are_read() {
        let env = pipit_testing::env();
        let file = ParquetFile::from_slice(env, DICT).unwrap();
        let mut context = Context::new(env, None);
        let mut reader =
            ChunkReader::new(0, &Uncompressed, file.columns()[2], file.chunk(0, 2)).unwrap();
        let left = drive(&mut context, DICT, |ctx| reader.page_left(ctx)).unwrap();
        drive(&mut context, DICT, |ctx| reader.skip(ctx, left)).unwrap();
        assert!(reader.dictionary.is_none());
        let mut reader =
            ChunkReader::new(0, &Uncompressed, file.columns()[2], file.chunk(1, 2)).unwrap();
        drive(&mut context, DICT, |ctx| reader.page_left(ctx)).unwrap();
        let view = drive(&mut context, DICT, |ctx| reader.read(ctx, 1, ANY)).unwrap();
        assert_eq!(cells(&view), [dict(2, 2048)]);
        assert!(reader.dictionary.is_some());
    }

    fn make_v1_page(num_values: i32, encoding: i32, body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let zig = |out: &mut Vec<u8>, v: i32| {
            let mut z = u64::from(((v << 1) ^ (v >> 31)).cast_unsigned());
            loop {
                let mut b = (z & 0x7f) as u8;
                z >>= 7;
                if z != 0 {
                    b |= 0x80;
                }
                out.push(b);
                if z == 0 {
                    break;
                }
            }
        };
        let size = i32::try_from(body.len()).unwrap();
        out.push(0x15);
        zig(&mut out, 0);
        out.push(0x15);
        zig(&mut out, size);
        out.push(0x15);
        zig(&mut out, size);
        out.push(0x2c);
        out.push(0x15);
        zig(&mut out, num_values);
        out.push(0x15);
        zig(&mut out, encoding);
        out.push(0x15);
        zig(&mut out, 3);
        out.extend_from_slice(&[0x00, 0x00]);
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn reads_boolean_plain_and_rle_pages() {
        use crate::footer::Logical;
        use pipit_kernel::names::Name;

        let env = pipit_testing::env();
        let mut context = Context::new(env, None);
        let expected = [
            Cell::Int(1),
            Cell::Null,
            Cell::Int(0),
            Cell::Int(1),
            Cell::Int(1),
            Cell::Int(1),
            Cell::Int(0),
            Cell::Null,
            Cell::Int(1),
            Cell::Int(0),
        ];
        let def_rle = [0x05u8, 0b0111_1101, 0b0000_0011];
        let def_len = u32::try_from(def_rle.len()).unwrap().to_le_bytes();

        let mut plain_body = Vec::new();
        plain_body.extend_from_slice(&def_len);
        plain_body.extend_from_slice(&def_rle);
        plain_body.push(0b0101_1101);
        let plain_page = make_v1_page(10, 0, &plain_body);

        let rle_vals = [0x03u8, 0b0101_1101];
        let mut rle_body = Vec::new();
        rle_body.extend_from_slice(&def_len);
        rle_body.extend_from_slice(&def_rle);
        rle_body.extend_from_slice(&u32::try_from(rle_vals.len()).unwrap().to_le_bytes());
        rle_body.extend_from_slice(&rle_vals);
        let rle_page = make_v1_page(10, 3, &rle_body);

        let col = Column {
            name: Name::default(),
            physical: Physical::Boolean,
            logical: Logical::Plain,
            optional: true,
        };
        for page_bytes in [&plain_page, &rle_page] {
            let bytes = page_bytes.as_slice();
            let chunk = Chunk {
                start: 0,
                len: bytes.len() as u64,
                codec: 0,
                values: 10,
                min: None,
                max: None,
                nulls: None,
                exact: false,
            };
            let mut reader = ChunkReader::new(0, &Uncompressed, col, &chunk).unwrap();
            assert_eq!(drive(&mut context, bytes, |ctx| reader.page_left(ctx)).unwrap(), 10);
            let a = cells(&drive(&mut context, bytes, |ctx| reader.read(ctx, 4, ANY)).unwrap());
            let b = cells(&drive(&mut context, bytes, |ctx| reader.read(ctx, 6, ANY)).unwrap());
            assert_eq!([a, b].concat(), expected);

            let mut reader = ChunkReader::new(0, &Uncompressed, col, &chunk).unwrap();
            assert_eq!(drive(&mut context, bytes, |ctx| reader.page_left(ctx)).unwrap(), 10);
            drive(&mut context, bytes, |ctx| reader.skip(ctx, 3)).unwrap();
            let kept = cells(
                &drive(&mut context, bytes, |ctx| reader.read_kept(ctx, 7, &[0, 4, 6], ANY))
                    .unwrap(),
            );
            assert_eq!(
                [kept[0].clone(), kept[4].clone(), kept[6].clone()],
                [Cell::Int(1), Cell::Null, Cell::Int(0)]
            );
        }
    }

    #[test]
    fn reads_page_header_larger_than_initial_window() {
        use crate::footer::Logical;
        use pipit_kernel::names::Name;

        let body = 42_i32.to_le_bytes();
        let mut page = make_v1_page(1, 0, &body);
        // Splice a 300-byte unknown binary field into DataPageHeader (before
        // the two closing 0x00 struct terminators) so the header exceeds
        // HEADER_BYTES (256) and must widen its read window across Pending.
        let header_end = page.len() - body.len() - 2;
        let mut extra = std::vec![0x68, 0xac, 0x02]; // delta +6 (field 9), BINARY, varint(300)
        extra.resize(extra.len() + 300, b'x');
        page.splice(header_end..header_end, extra);

        let env = pipit_testing::env();
        let mut context = Context::new(env, None);
        let col = Column {
            name: Name::default(),
            physical: Physical::Int32,
            logical: Logical::Plain,
            optional: false,
        };
        let chunk = Chunk {
            start: 0,
            len: page.len() as u64,
            codec: 0,
            values: 1,
            min: None,
            max: None,
            nulls: None,
            exact: false,
        };
        let mut reader = ChunkReader::new(0, &Uncompressed, col, &chunk).unwrap();
        assert_eq!(drive(&mut context, &page, |ctx| reader.page_left(ctx)).unwrap(), 1);
        let got = cells(&drive(&mut context, &page, |ctx| reader.read(ctx, 1, ANY)).unwrap());
        assert_eq!(got, [Cell::Int(42)]);
    }
}
