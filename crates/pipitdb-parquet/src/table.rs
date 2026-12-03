//! `ParquetTable`: Parquet files with the same columns, scanned as one table.

use core::ops::Deref;
use core::sync::atomic::{AtomicU64, Ordering};

use pipit_kernel::allocator::AllocError;
use pipit_kernel::bytes::{ByteRange, ByteSource, Plan};
use pipit_kernel::column::{Bounds, ColumnView, DataType, Forms};
use pipit_kernel::condition::{CONDITIONS_MAX, Condition, Dynamic};
use pipit_kernel::containers::{SMALL_VEC_MAX, SmallVec};
use pipit_kernel::context::Context;
use pipit_kernel::row_batch::{BATCH_ROWS_MAX, RowBatch};
use pipit_kernel::scannable::{Scannable, Summary};
use pipit_kernel::selection::{Kept, Selection};
use pipit_kernel::step::{DynSource, Source};

use crate::chunk::ChunkReader;
use crate::footer::ParquetFile;
use crate::thrift::Cursor;
use crate::{Codec, Error, bounds, page};
use pipit_kernel::env::Env;

/// The most files a table can have.
const FILES_MAX: usize = 1 << 16;

/// A batch keeps few rows if fewer than one in this many: then `load`
/// decodes only those.
const KEPT_FEW: usize = 8;

/// The most row groups a pruned scan reads, in all files.
const ROW_GROUPS_MAX: usize = 1 << 24;

/// The most chunks a scan's plan lists: more than a source reads ahead.
const PLAN_RANGES_MAX: usize = 1 << 12;

/// Its files' sources are held as `S`: borrowed, by default, or owned, as
/// by a `Box`.
pub struct ParquetTable<'a, S = &'a dyn ByteSource> {
    files: SmallVec<File<S>>,
    codecs: &'a dyn Codec,
    /// Each column's distinct values, as `distinct` counted them, plus one:
    /// 0 if not counted yet, `UNCOUNTED` if they can't be.
    counted: SmallVec<AtomicU64>,
}

/// `counted`'s mark for a column whose distinct values can't be counted.
const UNCOUNTED: u64 = u64::MAX;

/// A dictionary page's header fits in this many bytes.
const HEADER_BYTES: usize = 64;

struct File<S> {
    source: S,
    footer: ParquetFile,
}

impl<S> File<S> {
    /// Adds `columns`' chunks of row group `group` to `ranges`, or fails
    /// when there's no room.
    fn chunks(
        &self,
        columns: &[(u32, Forms)],
        group: usize,
        ranges: &mut SmallVec<ByteRange>,
    ) -> Result<(), AllocError> {
        for &(column, _) in columns {
            let chunk = self.footer.chunk(group, column as usize);
            ranges.push(ByteRange { offset: chunk.start, len: chunk.len })?;
        }
        Ok(())
    }
}

/// Where a scan is: the columns read, the next file and row group in it,
/// and the rows of the one started.
pub struct ScanState<'a> {
    file: usize,
    group: usize,
    rows: Rows<'a>,
}

/// Reads a row group a batch at a time, once started: a reader for each
/// column read, which for a lazy column only counts its rows, how many rows
/// are left, and which file and row group it is, for lazy columns' handles.
/// Also the file's source, told what the scan reads and when it's done
/// with it, and how many bytes the row groups started have.
struct Rows<'a> {
    readers: SmallVec<ChunkReader<'a>>,
    started: bool,
    left: u64,
    file: u32,
    group: u32,
    source: Option<&'a dyn ByteSource>,
    before: u64,
}

impl<'a> Rows<'a> {
    fn new(env: &Env, columns: usize) -> Result<Rows<'a>, Error> {
        let readers = SmallVec::fixed(env, columns)?;
        Ok(Rows { readers, started: false, left: 0, file: 0, group: 0, source: None, before: 0 })
    }

    /// Starts reading `columns` of row group `group` of file `file` of
    /// `table`, telling its source the scan then reads the row groups
    /// `upcoming` of that file, in order.
    fn start<'t, S: Deref<Target = dyn ByteSource + 't>>(
        &mut self,
        env: &Env,
        table: &'a ParquetTable<'t, S>,
        columns: &[(u32, Forms)],
        (file, group): (usize, usize),
        upcoming: &mut dyn Iterator<Item = usize>,
    ) -> Result<(), Error> {
        let (index, file) = (file, at!(table.files, file));
        let source: &'a dyn ByteSource = &*file.source;
        let mut bytes = 0;
        // Each column's reader from the last row group, if there was one,
        // keeps its buffers.
        for (i, &(column, _)) in columns.iter().enumerate() {
            let c = column as usize;
            let chunk = file.footer.chunk(group, c);
            bytes += chunk.len;
            let column = *at!(file.footer.columns(), c);
            if let Some(reader) = self.readers.get_mut(i) {
                reader.restart(source, table.codecs, column, chunk)?;
            } else {
                let reader = ChunkReader::new(source, table.codecs, column, chunk)?;
                self.readers.push(reader).map_err(|_| Error::OutOfMemory)?;
            }
        }
        let mut ranges = SmallVec::new(env, PLAN_RANGES_MAX)?;
        let _ = file.chunks(columns, group, &mut ranges);
        let now = ranges.len();
        for g in upcoming.take(PLAN_RANGES_MAX) {
            if file.chunks(columns, g, &mut ranges).is_err() {
                break;
            }
        }
        if let Some(last) = self.source.replace(source)
            && index != self.file as usize
        {
            last.done();
        }
        source.plan(env, Plan { ranges: &ranges, now, before: self.before });
        self.before += bytes;
        (self.started, self.left) = (true, file.footer.group_rows(group));
        self.file = u32::try_from(index).map_err(|_| Error::Unsupported)?;
        self.group = u32::try_from(group).map_err(|_| Error::Unsupported)?;
        Ok(())
    }

    /// Resets `batch` and fills it with the next rows of the row group
    /// started, or stops and returns false when none are left.
    fn next(
        &mut self,
        context: &mut Context,
        columns: &[(u32, Forms)],
        batch: &mut RowBatch,
    ) -> Result<bool, Error> {
        // A batch stays within each column's page, so pages are read whole.
        let mut rows = u32::try_from(self.left).unwrap_or(u32::MAX).min(BATCH_ROWS_MAX);
        for reader in self.readers.iter_mut() {
            rows = rows.min(u32::try_from(reader.page_left(context)?).unwrap_or(u32::MAX));
        }
        if rows == 0 {
            if self.left > 0 {
                return Err(Error::Corrupt);
            }
            self.started = false;
            return Ok(false);
        }
        self.left -= u64::from(rows);
        batch.reset(rows);
        for (reader, &(column, forms)) in self.readers.iter_mut().zip(columns) {
            let view = if forms.contains(Forms::LAZY) {
                // Where its rows are, for `load`: only counted here, so no
                // page body is read.
                let (header, row) = reader.place();
                let row = u32::try_from(row).map_err(|_| Error::Corrupt)?;
                let handle = Handle { file: self.file, group: self.group, column, row, header };
                reader.skip(context, rows as usize)?;
                ColumnView::lazy(context, reader.data_type(), &handle.bytes(), rows)?
            } else {
                reader.read(context, rows as usize, forms)?
            };
            batch.push_column(context.env(), view)?;
        }
        Ok(true)
    }
}

impl Drop for Rows<'_> {
    fn drop(&mut self) {
        if let Some(source) = self.source {
            source.done();
        }
    }
}

/// A scan of a `ParquetTable` that reads only `groups`, by file and row
/// group in it: those whose statistics don't rule out the values kept.
struct Pruned<'p, 'a, S> {
    /// The table it scans.
    table: &'p ParquetTable<'a, S>,
    /// The columns it reads, and the forms each may take.
    columns: SmallVec<(u32, Forms)>,
    /// The row groups it reads, as a file and a row group in it.
    groups: SmallVec<(usize, usize)>,
    /// The `Bound`s steps above publish as the run goes on: a row group
    /// whose statistics rule one out is skipped as it's reached.
    dynamic: SmallVec<Dynamic>,
}

impl<'p, 'a, S: Deref<Target = dyn ByteSource + 'a>> Source for Pruned<'p, 'a, S> {
    const NAME: &'static str = "Pruned";
    /// How many of `groups` are started, and the rows of the last.
    type State = (usize, Rows<'p>);

    fn new_state(&self, context: &mut Context) -> Result<(usize, Rows<'p>), Error> {
        Ok((0, Rows::new(context.env(), self.columns.len())?))
    }

    fn next<'s>(
        &'s self,
        context: &mut Context,
        (started, rows): &mut (usize, Rows<'p>),
        batch: &mut RowBatch<'s>,
    ) -> Result<bool, Error> {
        loop {
            if !rows.started {
                let Some(&(file, group)) = self.groups.get(*started) else { return Ok(false) };
                *started += 1;
                let footer = &at!(self.table.files, file).footer;
                let may_keep = |dynamic: &Dynamic| {
                    let c = dynamic.column as usize;
                    let chunk = footer.chunk(group, c);
                    let bounds =
                        bounds::of_keys(footer.ordered(), *at!(footer.columns(), c), chunk);
                    dynamic.may_keep(context, bounds, chunk.nulls, footer.group_rows(group))
                };
                if !self.dynamic.iter().all(may_keep) {
                    continue;
                }
                let rest = at!(self.groups, *started..).iter();
                let mut upcoming = rest.take_while(|&&(f, _)| f == file).map(|&(_, g)| g);
                let env = context.env();
                rows.start(env, self.table, &self.columns, (file, group), &mut upcoming)?;
            }
            if rows.next(context, &self.columns, batch)? {
                return Ok(true);
            }
        }
    }
}

impl<'a, S: Deref<Target = dyn ByteSource + 'a>> ParquetTable<'a, S> {
    /// What `make` makes of the scan `scan_within` makes, or `None` if it
    /// would skip nothing.
    fn pruned<'s, T>(
        &'s self,
        env: &Env,
        columns: &[(u32, Forms)],
        conditions: &[Condition],
        make: impl FnOnce(Pruned<'s, 'a, S>) -> Result<T, AllocError>,
    ) -> Result<Option<T>, AllocError> {
        let may_keep = |file: &File<S>, group: usize| {
            conditions.iter().all(|condition| {
                let c = condition.column() as usize;
                let chunk = file.footer.chunk(group, c);
                let column = *at!(file.footer.columns(), c);
                let bounds = bounds::of_keys(file.footer.ordered(), column, chunk);
                condition.may_keep(bounds, chunk.nulls, file.footer.group_rows(group))
            })
        };
        let mut groups = SmallVec::new(env, ROW_GROUPS_MAX)?;
        let mut skipped = false;
        for (f, file) in self.files.iter().enumerate() {
            for group in 0..file.footer.row_groups() {
                if may_keep(file, group) {
                    groups.push((f, group))?;
                } else {
                    skipped = true;
                }
            }
        }
        let mut dynamic = SmallVec::new(env, CONDITIONS_MAX)?;
        for found in conditions.iter().filter_map(Condition::dynamic) {
            dynamic.push(found)?;
        }
        if !skipped && dynamic.is_empty() {
            return Ok(None);
        }
        let columns = SmallVec::fixed_from(env, columns.iter().copied())?;
        Ok(Some(make(Pruned { table: self, columns, groups, dynamic })?))
    }

    /// As `open`, with each source held as `S`, such as a `Box` to own it.
    pub fn open_sources(
        env: &Env,
        codecs: &'a dyn Codec,
        sources: impl IntoIterator<Item = S>,
    ) -> Result<ParquetTable<'a, S>, Error> {
        let mut files: SmallVec<File<S>> = SmallVec::new(env, FILES_MAX)?;
        for source in sources {
            let footer = ParquetFile::open(env, &*source)?;
            if let Some(first) = files.first() {
                check_same_columns(&first.footer, &footer)?;
            }
            files.push(File { source, footer }).map_err(|_| Error::OutOfMemory)?;
        }
        if files.is_empty() {
            return Err(Error::Unsupported);
        }
        let columns = files.first().map_or(0, |file| file.footer.columns().len());
        let counted = SmallVec::fixed_from(env, (0..columns).map(|_| AtomicU64::new(0)))?;
        Ok(ParquetTable { files, codecs, counted })
    }

    /// The first of its files, by index, with a chunk compressed by a codec
    /// its codecs don't have, and that codec: reading that chunk would fail.
    pub fn missing_codec(&self) -> Option<(usize, u8)> {
        self.files.iter().enumerate().find_map(|(index, file)| {
            let footer = &file.footer;
            let chunks = (0..footer.row_groups())
                .flat_map(|group| (0..footer.columns().len()).map(move |c| footer.chunk(group, c)));
            let mut codecs = chunks.map(|chunk| chunk.codec);
            let missing = codecs.find(|&codec| codec != 0 && !self.codecs.has(codec))?;
            Some((index, missing))
        })
    }

    fn first(&self) -> &ParquetFile {
        &at!(self.files, 0).footer
    }
}

impl<'a> ParquetTable<'a> {
    /// The files in `sources`, which must have the same columns, in the same
    /// order. Columns of types the kernel doesn't have, and nested ones, are
    /// left out. Their pages are decompressed with
    /// `codecs`.
    pub fn open(
        env: &Env,
        codecs: &'a dyn Codec,
        sources: &[&'a dyn ByteSource],
    ) -> Result<ParquetTable<'a>, Error> {
        ParquetTable::open_sources(env, codecs, sources.iter().copied())
    }
}

/// Fails unless `file` has the columns `first` has, by name and the type
/// they're read as: whether they're required, or how wide their integers
/// are, can differ, as each file's chunks are read by its own columns.
fn check_same_columns(first: &ParquetFile, file: &ParquetFile) -> Result<(), Error> {
    let (a, b) = (first.columns(), file.columns());
    let same = a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| a.data_type() == b.data_type() && first.name(a) == file.name(b));
    if same { Ok(()) } else { Err(Error::Unsupported) }
}

/// Where a lazy column's rows are: column `column` of row group `group` of
/// file `file`, from row `row` of the page whose header starts at `header`.
struct Handle {
    file: u32,
    group: u32,
    column: u32,
    row: u32,
    header: u64,
}

impl Handle {
    const BYTES: usize = 24;

    fn bytes(&self) -> [u8; Handle::BYTES] {
        let mut bytes = [0; Handle::BYTES];
        let words = [self.file, self.group, self.column, self.row];
        for (to, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            to.copy_from_slice(&word.to_le_bytes());
        }
        at_mut!(bytes, 16..).copy_from_slice(&self.header.to_le_bytes());
        bytes
    }

    fn from_bytes(bytes: &[u8]) -> Result<Handle, Error> {
        let Some((words, header)) = bytes.split_first_chunk::<16>() else {
            return Err(Error::Corrupt);
        };
        let header = u64::from_le_bytes(header.try_into().map_err(|_| Error::Corrupt)?);
        let (words, _) = words.as_chunks::<4>();
        let [file, group, column, row] =
            core::array::from_fn(|i| u32::from_le_bytes(*at!(words, i)));
        Ok(Handle { file, group, column, row, header })
    }
}

/// What loading lazy columns keeps between batches: a reader for each
/// column loaded, with the file and row group it reads, and by column, one
/// more than where its reader is, or 0 if it has none.
pub struct Loader<'a> {
    readers: SmallVec<((u32, u32, u32), ChunkReader<'a>)>,
    reader_of: SmallVec<u32>,
}

impl<'a, S: Deref<Target = dyn ByteSource + 'a>> Scannable for ParquetTable<'a, S> {
    type State<'s>
        = ScanState<'s>
    where
        Self: 's;
    type Loader<'s>
        = Loader<'s>
    where
        Self: 's;

    fn column_count(&self) -> u32 {
        let Ok(count) = u32::try_from(self.first().columns().len()) else {
            pipit_kernel::failed!();
        };
        count
    }

    fn column_name(&self, column: u32) -> &str {
        let first = self.first();
        first.name(at!(first.columns(), column as usize))
    }

    fn column_type(&self, column: u32) -> DataType {
        let Some(data_type) = at!(self.first().columns(), column as usize).data_type() else {
            pipit_kernel::failed!();
        };
        data_type
    }

    /// A required column holds no nulls, and nor does an optional one whose
    /// every row group counts none. One that doesn't count them may.
    fn column_nullable(&self, column: u32) -> bool {
        let c = column as usize;
        let counts_nulls = |footer: &ParquetFile, group| footer.chunk(group, c).nulls != Some(0);
        self.files.iter().any(|file| {
            at!(file.footer.columns(), c).optional
                && (0..file.footer.row_groups()).any(|group| counts_nulls(&file.footer, group))
        })
    }

    /// Constant where a page's run of one entry covers a batch, dictionary
    /// for strings' dictionary pages, and lazy, loaded a batch at a time.
    fn forms(&self, _: u32) -> Forms {
        Forms::FLAT | Forms::CONSTANT | Forms::DICTIONARY | Forms::LAZY
    }

    fn new_loader<'s>(&'s self, context: &mut Context) -> Result<Loader<'s>, Error> {
        let env = context.env();
        Ok(Loader {
            readers: SmallVec::new(env, SMALL_VEC_MAX)?,
            reader_of: SmallVec::new(env, SMALL_VEC_MAX)?,
        })
    }

    /// Reads the rows of `lazy` `selection` keeps, keeping a reader for each
    /// column from batch to batch. Only those rows' values are decoded when
    /// few are kept; all are otherwise, which is faster per row.
    fn load<'s>(
        &'s self,
        context: &mut Context,
        loader: &mut Loader<'s>,
        lazy: &ColumnView,
        selection: &Selection,
        forms: Forms,
    ) -> Result<ColumnView, Error> {
        let (bytes, start) = lazy.handle();
        let handle = Handle::from_bytes(bytes)?;
        let key = (handle.column, handle.file, handle.group);
        let c = handle.column as usize;
        if loader.reader_of.len() <= c {
            loader.reader_of.extend_zeroed(c + 1 - loader.reader_of.len())?;
        }
        let found = at!(loader.reader_of, c).checked_sub(1).map(|at| at as usize);
        let at = match found {
            Some(at) if at!(loader.readers, at).0 == key => at,
            _ => {
                let file = self.files.get(handle.file as usize).ok_or(Error::Corrupt)?;
                let group = handle.group as usize;
                if group >= file.footer.row_groups() || c >= file.footer.columns().len() {
                    return Err(Error::Corrupt);
                }
                let column = *at!(file.footer.columns(), c);
                let chunk = file.footer.chunk(group, c);
                let at = if let Some(at) = found {
                    let (was, reader) = at_mut!(loader.readers, at);
                    reader.restart(&*file.source, self.codecs, column, chunk)?;
                    *was = key;
                    at
                } else {
                    let reader = ChunkReader::new(&*file.source, self.codecs, column, chunk)?;
                    loader.readers.push((key, reader)).map_err(|_| Error::OutOfMemory)?;
                    #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
                    let count = loader.readers.len() as u32;
                    *at_mut!(loader.reader_of, c) = count;
                    loader.readers.len() - 1
                };
                // Past the dictionary page, if any, so data pages can be
                // gone to.
                at_mut!(loader.readers, at).1.page_left(context)?;
                at
            }
        };
        let reader = &mut at_mut!(loader.readers, at).1;
        reader.go_to(context, handle.header, handle.row as usize + start as usize)?;
        let rows = lazy.row_count() as usize;
        match selection.kept() {
            Kept::Select(kept) if kept.len() < rows / KEPT_FEW => {
                reader.read_kept(context, rows, kept, forms)
            }
            _ => reader.read(context, rows, forms),
        }
    }

    fn open<'s>(
        &'s self,
        context: &mut Context,
        columns: &[(u32, Forms)],
    ) -> Result<ScanState<'s>, Error> {
        check!(columns.iter().all(|&(column, _)| column < self.column_count()));
        let rows = Rows::new(context.env(), columns.len())?;
        Ok(ScanState { file: 0, group: 0, rows })
    }

    fn next<'s>(
        &'s self,
        context: &mut Context,
        columns: &[(u32, Forms)],
        state: &mut ScanState<'s>,
        batch: &mut RowBatch,
    ) -> Result<bool, Error> {
        loop {
            if !state.rows.started {
                let Some(file) = self.files.get(state.file) else { return Ok(false) };
                if state.group == file.footer.row_groups() {
                    (state.file, state.group) = (state.file + 1, 0);
                    continue;
                }
                let mut upcoming = state.group + 1..file.footer.row_groups();
                let at = (state.file, state.group);
                state.rows.start(context.env(), self, columns, at, &mut upcoming)?;
                state.group += 1;
            }
            if state.rows.next(context, columns, batch)? {
                return Ok(true);
            }
        }
    }

    /// From the footers: the rows' count, a column's least and greatest
    /// values, if every row group's statistics hold them exactly, and its
    /// distinct values, if `distinct` trusts the counts recorded.
    fn summary(&self, column: Option<u32>) -> Option<Summary> {
        let (mut rows, mut bounds, mut bounded) = (0_i64, None::<Bounds>, true);
        let (mut groups, mut least, mut most) = (0_u64, Some(u64::MAX), Some(0_u64));
        for file in self.files.iter() {
            for group in 0..file.footer.row_groups() {
                // A damaged footer's counts can overflow: then they're unknown.
                rows = rows.checked_add(i64::try_from(file.footer.group_rows(group)).ok()?)?;
                let Some(c) = column else { continue };
                let chunk = file.footer.chunk(group, c as usize);
                groups += 1;
                least = least.zip(chunk.distinct).map(|(a, b)| a.min(b));
                most = most.zip(chunk.distinct).map(|(a, b)| a.max(b));
                let recorded = chunk.exact && chunk.min.is_some() && chunk.max.is_some();
                let column = *at!(file.footer.columns(), c as usize);
                let Some(next) = bounds::of_chunk(column, chunk).filter(|_| recorded) else {
                    bounded = false;
                    continue;
                };
                bounds = Some(bounds.map_or(next, |b| Bounds {
                    min: b.min.min(next.min),
                    max: b.max.max(next.max),
                }));
            }
        }
        let bounds = bounds.filter(|_| bounded);
        let distinct = distinct(groups, least, most, bounds.is_some());
        if column.is_some() && bounds.is_none() && distinct.is_none() {
            return None;
        }
        let distinct = distinct.map(|d| d.min(u64::try_from(rows).unwrap_or(0)));
        Some(Summary { rows, bounds, distinct })
    }

    /// False only if every file's string bounds of `column` leave `value`
    /// out.
    fn may_hold(&self, column: u32, value: &[u8]) -> bool {
        self.files.iter().any(|file| {
            let bounds = file.footer.text_bounds(column as usize);
            bounds.is_none_or(|[min, max]| min <= value && value <= max)
        })
    }

    /// From the header of the dictionary page that starts the column's first
    /// row group, read once, if footers record no counts of their own, and
    /// it records that every data page indexes the dictionary: writers fall
    /// back to plain pages when a dictionary grows too large.
    fn distinct(&self, column: u32) -> Option<u64> {
        let counted = at!(self.counted, column as usize);
        match counted.load(Ordering::Relaxed) {
            0 => {}
            UNCOUNTED => return None,
            count => return Some(count - 1),
        }
        let count = self.dictionary_values(column as usize);
        counted.store(count.map_or(UNCOUNTED, |count| count + 1), Ordering::Relaxed);
        count
    }

    /// Skips the row groups whose footer statistics rule out a condition:
    /// a static one's from the start, and a `Bound`'s as it reaches them.
    fn scan_within<'s>(
        &'s self,
        env: &Env,
        columns: &[(u32, Forms)],
        conditions: &[Condition],
    ) -> Result<Option<DynSource<'s>>, AllocError> {
        self.pruned(env, columns, conditions, |pruned| DynSource::new(env, pruned))
    }
}

impl<'a, S: Deref<Target = dyn ByteSource + 'a>> ParquetTable<'a, S> {
    /// As `distinct`, read.
    fn dictionary_values(&self, column: usize) -> Option<u64> {
        let recorded = |file: &File<S>| {
            let footer = &file.footer;
            (0..footer.row_groups()).any(|group| footer.chunk(group, column).distinct.is_some())
        };
        if self.files.iter().any(recorded) {
            return None;
        }
        let file = self.files.first().filter(|file| file.footer.row_groups() > 0)?;
        let chunk = file.footer.chunk(0, column);
        if !chunk.dictionary {
            return None;
        }
        let mut bytes = [0; HEADER_BYTES];
        let bytes = at_mut!(bytes, ..usize::try_from(chunk.len).unwrap_or(0).min(HEADER_BYTES));
        file.source.read(chunk.start, bytes).ok()?;
        let header = page::header(&mut Cursor::new(bytes))?;
        (header.kind == 2).then_some(header.values as u64)
    }
}

/// A column's distinct values, from the `least` and `most` its `groups` row
/// groups recorded. A clustered column's groups each hold a slice of its
/// values, so their counts are trusted only if they agree within `AGREE`,
/// as when each holds the same few values. With several groups, an integer
/// column's bounds count its values better.
fn distinct(groups: u64, least: Option<u64>, most: Option<u64>, bounded: bool) -> Option<u64> {
    let (least, most) = (least?, most?);
    match groups {
        0 => None,
        1 => Some(most),
        _ if bounded || most > least.saturating_mul(AGREE) => None,
        _ => Some(most),
    }
}

/// How many times the least a row group's distinct count may be for the
/// counts to agree: tuned.
const AGREE: u64 = 2;

#[cfg(test)]
mod tests {
    extern crate std;

    use std::string::{String, ToString};
    use std::vec::Vec;

    use core::cell::RefCell;

    use pipit_kernel::bytes::ReadError;
    use pipit_kernel::filter::float_key;

    use pipit_kernel::env::Env;

    use super::*;
    use crate::Uncompressed;

    const SMALL: &[u8] = include_bytes!("../tests/data/small.parquet");
    const NULLS: &[u8] = include_bytes!("../tests/data/nulls.parquet");

    /// Every batch's rows of `columns`: each row's `id`s, or -1 for nulls.
    fn scan(table: &impl Scannable, columns: &[u32]) -> (usize, Vec<i64>) {
        let env = pipit_testing::env();
        let mut context = Context::new(env, None);
        let read: Vec<_> = columns.iter().map(|&column| (column, Forms::FLAT)).collect();
        let mut state = table.open(&mut context, &read).unwrap();
        let mut batch = RowBatch::new();
        let (mut rows, mut ids) = (0, Vec::new());
        while table.next(&mut context, &read, &mut state, &mut batch).unwrap() {
            assert_eq!(batch.column_count() as usize, columns.len());
            rows += batch.row_count() as usize;
            if let Some((i, _)) = (0..).zip(columns).find(|&(_, &c)| c == 0) {
                let column = batch.column(i);
                ids.extend((0..column.row_count()).map(|row| {
                    if column.is_null(row) { -1 } else { column.int64s()[row as usize] }
                }));
            }
        }
        (rows, ids)
    }

    /// Each row of `column`, as text, `-` for nulls.
    fn cells(context: &mut Context, column: &ColumnView) -> Vec<String> {
        let mut flat = column.clone();
        flat.make_in(context, Forms::FLAT).unwrap();
        (0..flat.row_count())
            .map(|row| match flat.data_type() {
                _ if flat.is_null(row) => "-".into(),
                DataType::Int64 => flat.int64s()[row as usize].to_string(),
                DataType::Float64 => flat.float64s()[row as usize].to_string(),
                DataType::String => {
                    String::from_utf8_lossy(flat.string_values().get(row as usize)).into()
                }
            })
            .collect()
    }

    #[test]
    fn trusts_row_groups_distinct_counts_only_if_they_agree() {
        assert_eq!(distinct(1, Some(5), Some(5), true), Some(5));
        assert_eq!(distinct(3, Some(3), Some(5), false), Some(5));
        assert_eq!(distinct(3, Some(2), Some(5), false), None);
        assert_eq!(distinct(3, Some(5), Some(5), true), None);
        assert_eq!(distinct(3, None, Some(5), false), None);
        assert_eq!(distinct(0, Some(u64::MAX), Some(0), false), None);
    }

    #[test]
    fn loads_lazy_columns_as_read_eagerly() {
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&NULLS, &NULLS]).unwrap();
        let mut context = Context::new(env, None);
        let batches = |forms: Forms, context: &mut Context| {
            let read = [(2, forms), (0, forms), (1, forms)];
            let mut state = table.open(context, &read).unwrap();
            let (mut batch, mut batches) = (RowBatch::new(), Vec::new());
            while table.next(context, &read, &mut state, &mut batch).unwrap() {
                batches.push((0..3).map(|i| batch.column(i).clone()).collect::<Vec<_>>());
            }
            batches
        };
        let eager = batches(Forms::FLAT, &mut context);
        let lazy = batches(Forms::FLAT | Forms::LAZY, &mut context);
        assert_eq!(lazy.len(), eager.len());
        assert!(lazy.iter().flatten().all(ColumnView::is_lazy));
        // Every other batch, skipping some, then the rest backwards, going
        // back within pages and to earlier row groups, and one twice.
        let n = lazy.len();
        let order = (0..n).step_by(2).chain((0..n).rev().filter(|b| b % 2 == 1)).chain([0]);
        let mut loader = table.new_loader(&mut context).unwrap();
        for b in order {
            for (lazy, eager) in lazy[b].iter().zip(&eager[b]) {
                let all = Selection::all(lazy.row_count());
                let column =
                    table.load(&mut context, &mut loader, lazy, &all, Forms::FLAT).unwrap();
                assert_eq!(cells(&mut context, &column), cells(&mut context, eager), "batch {b}");
            }
        }
    }

    #[test]
    fn knows_columns_without_nulls_from_their_statistics() {
        let env = pipit_testing::env();
        // Both files' columns are optional; only `NULLS` counts any nulls.
        let none = ParquetTable::open(env, &Uncompressed, &[&SMALL, &SMALL]).unwrap();
        assert!((0..3).all(|column| !none.column_nullable(column)));
        let some = ParquetTable::open(env, &Uncompressed, &[&NULLS]).unwrap();
        assert!((0..3).all(|column| some.column_nullable(column)));
    }

    #[test]
    fn scans_files_as_one_table() {
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&NULLS, &NULLS]).unwrap();
        assert_eq!(table.column_count(), 3);
        assert_eq!(table.column_name(2), "name");
        assert!(table.column_type(2) == DataType::String);
        let expected: Vec<i64> = (0..5000).map(|i| if i % 7 == 3 { -1 } else { i }).collect();
        let (rows, ids) = scan(&table, &[2, 0]);
        assert_eq!(rows, 10_000);
        assert_eq!((&ids[..5000], &ids[5000..]), (&expected[..], &expected[..]));
        // With no columns, only rows are counted.
        assert_eq!(scan(&table, &[]), (10_000, Vec::new()));
        let owned: [std::boxed::Box<dyn ByteSource>; 2] =
            [std::boxed::Box::new(NULLS), std::boxed::Box::new(NULLS)];
        let table = ParquetTable::open_sources(env, &Uncompressed, owned).unwrap();
        assert_eq!(scan(&table, &[2, 0]).1[5000..], expected);
    }

    /// Each plan's ranges and how many are waited on, or `None` for done.
    type Noted = Vec<Option<(Vec<ByteRange>, usize)>>;

    /// A file in memory, noting what it's told.
    struct Noting(&'static [u8], RefCell<Noted>);

    impl ByteSource for Noting {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }

        fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ReadError> {
            self.0.read(offset, into)
        }

        fn plan(&self, _: &Env, plan: Plan<'_>) {
            self.1.borrow_mut().push(Some((plan.ranges.to_vec(), plan.now)));
        }

        fn done(&self) {
            self.1.borrow_mut().push(None);
        }
    }

    #[test]
    fn tells_the_source_what_a_scan_reads() {
        let env = pipit_testing::env();
        let source = Noting(NULLS, RefCell::new(Vec::new()));
        let table = ParquetTable::open(env, &Uncompressed, &[&source, &source]).unwrap();
        let footer = &table.files[0].footer;
        let tail = ByteRange { offset: NULLS.len() as u64 - 8, len: 8 };
        let before = ByteRange { offset: tail.offset - (64 << 10), len: 64 << 10 };
        let footers = [Some((std::vec![tail, before], 1)), None];
        assert_eq!(source.1.take(), [footers.clone(), footers].concat());
        let plain = ParquetTable::open(env, &Uncompressed, &[&NULLS, &NULLS]).unwrap();
        assert_eq!(scan(&table, &[2, 0]), scan(&plain, &[2, 0]));
        // Each row group's chunks, then the file's later ones, and done with
        // each file.
        let groups = footer.row_groups();
        let chunks = |from| {
            let chunks = (from..groups).flat_map(|g| [footer.chunk(g, 2), footer.chunk(g, 0)]);
            chunks.map(|c| ByteRange { offset: c.start, len: c.len }).collect::<Vec<_>>()
        };
        let file = (0..groups).map(|g| Some((chunks(g), 2))).chain([None]).collect::<Vec<_>>();
        assert_eq!(source.1.take(), [file.clone(), file].concat());
    }

    #[test]
    fn files_must_have_the_same_columns() {
        let env = pipit_testing::env();
        let opened = ParquetTable::open(env, &Uncompressed, &[&NULLS, &SMALL]);
        assert_eq!(opened.err(), Some(Error::Unsupported));
    }

    /// A required 32-bit `a` in one file and an optional 64-bit one, with a
    /// null, in another are one column.
    #[test]
    fn files_can_differ_in_nullness_and_width() {
        const REQUIRED: &[u8] = include_bytes!("../tests/data/required_int32.parquet");
        const OPTIONAL: &[u8] = include_bytes!("../tests/data/optional_int64.parquet");
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&REQUIRED, &OPTIONAL]).unwrap();
        assert!(table.column_nullable(0));
        assert_eq!(scan(&table, &[0, 1]), (4, Vec::from([1, 2, 3, -1])));
    }

    /// 5000 rows: `a` is the row less 2500, a 32-bit integer; `u` 4e9 and
    /// the row, an unsigned one; `b` three times the row, 64 bits.
    const TYPES: &[u8] = include_bytes!("../tests/data/types.parquet");

    /// Ten decimals, stored as 32-bit integers.
    const DECIMAL: &[u8] = include_bytes!("../tests/data/decimal.parquet");

    /// Found by fuzzing: a footer damaged anywhere, here with the varint of
    /// `i64::MAX` written over it at each byte in turn, either fails to open
    /// or opens with a summary, as the planner asks for, that doesn't
    /// overflow.
    #[test]
    fn summarizes_damaged_footers_without_overflowing() {
        let env = pipit_testing::env();
        let tail = SMALL.len() - 8;
        let footer = tail - u32::from_le_bytes(SMALL[tail..tail + 4].try_into().unwrap()) as usize;
        let most = [0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01];
        for at in footer..tail - most.len() {
            let mut damaged = SMALL.to_vec();
            damaged[at..at + most.len()].copy_from_slice(&most);
            let bytes = damaged.as_slice();
            let Ok(table) = ParquetTable::open(env, &Uncompressed, &[&bytes, &bytes]) else {
                continue;
            };
            for column in [None, Some(0)] {
                let _ = table.summary(column);
            }
        }
    }

    #[test]
    fn bounds_columns_by_their_row_groups_statistics() {
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&TYPES]).unwrap();
        let mut context = Context::new(env, None);
        let read = [(0, Forms::FLAT), (1, Forms::FLAT), (2, Forms::FLAT)];
        let mut state = table.open(&mut context, &read).unwrap();
        let mut batch = RowBatch::new();
        assert!(table.next(&mut context, &read, &mut state, &mut batch).unwrap());
        let bounds = |c: u32| batch.column(c).bounds().map(|b| (b.min, b.max));
        assert_eq!(bounds(0), Some((-2500, -453)));
        assert_eq!(bounds(1), Some((4_000_000_000, 4_000_002_047)));
        assert_eq!(bounds(2), Some((0, 6141)));
    }

    #[test]
    fn reads_unsigned_integers_above_31_bits() {
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&TYPES]).unwrap();
        let mut context = Context::new(env, None);
        let read = [(1, Forms::FLAT)];
        let mut state = table.open(&mut context, &read).unwrap();
        let mut batch = RowBatch::new();
        let mut values = Vec::new();
        while table.next(&mut context, &read, &mut state, &mut batch).unwrap() {
            let mut column = batch.column(0).clone();
            column.make_in(&mut context, Forms::FLAT).unwrap();
            values.extend_from_slice(column.int64s());
        }
        assert!(values.iter().copied().eq((0..5000).map(|i| 4_000_000_000 + i)));
    }

    /// 100 rows: `id` the row, `flag` a boolean, `tags` a list, `pair` a
    /// struct of two, `name` `name` and the row, and `n` three times the row.
    const MIXED: &[u8] = include_bytes!("../tests/data/mixed.parquet");

    #[test]
    fn leaves_out_columns_it_cant_read() {
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&MIXED]).unwrap();
        let names: Vec<_> = (0..table.column_count()).map(|c| table.column_name(c)).collect();
        assert_eq!(names, ["id", "name", "n"]);
        let mut context = Context::new(env, None);
        let read = [(1, Forms::FLAT), (2, Forms::FLAT)];
        let mut state = table.open(&mut context, &read).unwrap();
        let mut batch = RowBatch::new();
        assert!(table.next(&mut context, &read, &mut state, &mut batch).unwrap());
        assert_eq!(cells(&mut context, batch.column(0))[7], "name7");
        assert_eq!(cells(&mut context, batch.column(1))[7], "21");
    }

    #[test]
    fn doesnt_read_decimals_as_integers() {
        let env = pipit_testing::env();
        let opened = ParquetTable::open(env, &Uncompressed, &[&DECIMAL]);
        assert_eq!(opened.err(), Some(Error::Unsupported));
    }

    /// The `id`s `pruned` keeps, as the first column it reads. After each
    /// batch, `after` is given the context and how many rows were read.
    fn kept(
        pruned: &Pruned<'_, '_, &dyn ByteSource>,
        mut after: impl FnMut(&mut Context, usize),
    ) -> Vec<i64> {
        let mut context = Context::new(pipit_testing::env(), None);
        let mut state = pruned.new_state(&mut context).unwrap();
        let (mut batch, mut ids, mut read) = (RowBatch::new(), Vec::new(), 0);
        while pruned.next(&mut context, &mut state, &mut batch).unwrap() {
            let (selection, column) = (batch.selection(), batch.column(0));
            let rows = (0..selection.len()).map(|i| selection.kept().row(i) as usize);
            ids.extend(rows.map(|row| column.int64s()[row]));
            read += batch.row_count() as usize;
            after(&mut context, read);
        }
        ids
    }

    #[test]
    fn skips_row_groups_statistics_rule_out() {
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&SMALL, &SMALL]).unwrap();
        // Each file's row groups have `id`s 0 to 2047, 2048 to 4095 and 4096
        // to 4999.
        let ids = |min, max| {
            // Not exact: it only skips.
            let conditions = [Condition::between(0, min, max)];
            let pruned = table.pruned(env, &[(0, Forms::FLAT)], &conditions, Ok).unwrap();
            pruned.map(|pruned| kept(&pruned, |_, _| {}))
        };
        let middle: Vec<i64> = (2048..4096).collect();
        assert_eq!(ids(3000, 3000), Some([&middle[..], &middle[..]].concat()));
        assert_eq!(ids(5000, i64::MAX), Some(Vec::new()));
        assert_eq!(ids(0, 4999), None);
    }

    /// A double `x` in row groups of -1 and -0, 0 and 1, 2 and NaN, and 3:
    /// 2048 rows each written by DuckDB, which counts NaNs, and 2 by Arrow,
    /// which doesn't.
    const DOUBLES: &[u8] = include_bytes!("../tests/data/doubles.parquet");
    const DOUBLES_ARROW: &[u8] = include_bytes!("../tests/data/doubles_arrow.parquet");

    #[test]
    fn skips_row_groups_of_doubles_unless_they_may_hold_nan_or_zero() {
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&DOUBLES, &DOUBLES_ARROW]).unwrap();
        let read = |conditions: &[Condition]| {
            let pruned = table.pruned(env, &[(0, Forms::FLAT)], conditions, Ok).unwrap();
            let (mut context, pruned) = (Context::new(env, None), pruned.unwrap());
            let mut state = pruned.new_state(&mut context).unwrap();
            let (mut batch, mut rows) = (RowBatch::new(), 0);
            while pruned.next(&mut context, &mut state, &mut batch).unwrap() {
                rows += batch.row_count();
            }
            rows
        };
        let rows = |min, max| read(&[Condition::between(0, min, max)]);
        let keys = |min: f64, max: f64| rows(float_key(min), float_key(max));
        // -0 is 0, which both files' first two groups may hold.
        assert_eq!(keys(-0.0, -0.0), 3 * 2048 + 2 * 2);
        assert_eq!(rows(i64::MIN, float_key(0.0) - 1), 2 * 2048 + 2);
        // DuckDB's group holding NaN has no bounds, and each of Arrow's,
        // which may hold NaN, which is above every number, no upper bound.
        assert_eq!(keys(1.5, 2.5), 2048 + 3 * 2);
        assert_eq!(rows(float_key(2.5) + 1, i64::MAX), 2 * 2048 + 4 * 2);
        assert_eq!(keys(f64::NAN, f64::NAN), 2048 + 4 * 2);
        let above = Condition::between(0, float_key(0.5), i64::MAX);
        let below = Condition::between(0, i64::MIN, float_key(1.5));
        assert_eq!(read(&[above, below]), 2 * 2048 + 2 * 2);
    }

    #[test]
    fn skips_row_groups_a_bound_rules_out() {
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&SMALL, &SMALL]).unwrap();
        // Each file's row groups have `id`s 0 to 2047, 2048 to 4095 and 4096
        // to 4999. Once the first two are read, a `TopK` of the first 3 by
        // `id` publishes at most 2: the third is skipped, and of the second
        // file only the first, whose rows a filter above then tests.
        let conditions = [Condition::bounded(0, 0)];
        let pruned = table.pruned(env, &[(0, Forms::FLAT)], &conditions, Ok).unwrap().unwrap();
        let ids = kept(&pruned, |context, read| {
            if read >= 4096 {
                context.reserve_bound(0).unwrap();
                context
                    .set_bound(0, Some(pipit_kernel::condition::Bound::between(i64::MIN, 2, true)));
            }
        });
        assert_eq!(ids, (0..4096).chain(0..2048).collect::<Vec<i64>>());
    }

    #[test]
    fn summarizes_from_statistics() {
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&SMALL, &SMALL]).unwrap();
        let summary =
            |column| table.summary(column).map(|s| (s.rows, s.bounds.map(|b| (b.min, b.max))));
        assert_eq!(summary(None), Some((10000, None)));
        // `id` is 0 to 4999 in each file.
        assert_eq!(summary(Some(0)), Some((10000, Some((0, 4999)))));
        // `name` is a string, with no bounds.
        assert_eq!(summary(Some(2)), None);
    }

    #[test]
    fn counts_distinct_values_from_footers_or_dictionaries() {
        const DICT: &[u8] = include_bytes!("../tests/data/dict.parquet");
        const ARROW: &[u8] = include_bytes!("../tests/data/doubles_arrow.parquet");
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&DICT]).unwrap();
        let recorded = |column| table.summary(Some(column)).and_then(|s| s.distinct);
        // Each row group records 10 ids, 6 quarters and 13 names, but the
        // ids' bounds count them better.
        assert_eq!([recorded(0), recorded(1), recorded(2)], [None, Some(6), Some(13)]);
        assert_eq!(table.distinct(2), None);
        // Arrow records no counts, but its dictionary pages hold them.
        let table = ParquetTable::open(env, &Uncompressed, &[&ARROW]).unwrap();
        assert_eq!(table.summary(Some(0)).and_then(|s| s.distinct), None);
        assert_eq!(table.distinct(0), Some(2));
        assert_eq!(table.distinct(0), Some(2));
    }

    #[test]
    fn makes_dictionaries_where_allowed() {
        const DICT: &[u8] = include_bytes!("../tests/data/dict.parquet");
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&DICT]).unwrap();
        // `name`, a string column of dictionary pages.
        assert!(table.forms(2).contains(Forms::DICTIONARY));
        let first = |forms: Forms| {
            let mut context = Context::new(env, None);
            let read = [(2, forms)];
            let mut state = table.open(&mut context, &read).unwrap();
            let mut batch = RowBatch::new();
            assert!(table.next(&mut context, &read, &mut state, &mut batch).unwrap());
            let column = batch.column(0).clone();
            let dictionary = matches!(column.form(), pipit_kernel::column::Form::Dictionary(_));
            let mut flat = column;
            flat.make_in(&mut context, Forms::FLAT).unwrap();
            let strings = flat.string_values();
            let values: Vec<Vec<u8>> = (0..3).map(|row| strings.get(row).to_vec()).collect();
            (dictionary, values)
        };
        let (kept, values) = first(Forms::FLAT | Forms::DICTIONARY);
        assert!(kept);
        assert_eq!(first(Forms::FLAT), (false, values));
    }
}
