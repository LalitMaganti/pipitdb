//! `ParquetTable`: Parquet files with the same columns, scanned as one table.

use core::ops::Deref;

use pipit_kernel::allocator::AllocError;
use pipit_kernel::bytes::{ByteRange, ByteSource, Plan};
use pipit_kernel::column::{Bounds, ColumnView, DataType, Forms};
use pipit_kernel::condition::{Condition, Cutoff};
use pipit_kernel::containers::{SMALL_VEC_MAX, SmallVec};
use pipit_kernel::context::Context;
use pipit_kernel::filter::{
    self,
    Comparison::{GreaterEqual, LessEqual},
};
use pipit_kernel::now;
use pipit_kernel::ready::Ready;
use pipit_kernel::row_batch::{BATCH_ROWS_MAX, RowBatch};
use pipit_kernel::scannable::{Scannable, Summary};
use pipit_kernel::selection::{Kept, Selection};
use pipit_kernel::step::{DynSource, Source};

use crate::chunk::ChunkReader;
use crate::footer::ParquetFile;
use crate::{Codec, Error, bounds};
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
}

/// A `ParquetTable` being opened: its sources, with the footers read so far.
pub struct Opening<'a, S> {
    files: SmallVec<(Option<S>, Option<ParquetFile>)>,
    codecs: &'a dyn Codec,
}

impl<'a, S: Deref<Target = dyn ByteSource + 'a>> Opening<'a, S> {
    /// Reads the footers not read yet, every one of them before it pends, so
    /// a host feeds them all at once.
    pub fn poll(&mut self, env: &Env) -> Result<Ready<()>, Error> {
        let mut pended = None;
        for (source, footer) in self.files.iter_mut() {
            let (Some(source), None) = (source, &footer) else { continue };
            match ParquetFile::open(env, &**source)? {
                Ready::Now(read) => *footer = Some(read),
                Ready::Later(wait) => pended = Some(wait),
            }
        }
        Ok(pended.map_or(Ready::Now(()), Ready::Later))
    }

    /// The table, once `poll` has read every footer.
    pub fn table(self) -> Result<ParquetTable<'a, S>, Error> {
        let Opening { files: mut opened, codecs } = self;
        let mut files: SmallVec<File<S>> = SmallVec::new(opened.env(), FILES_MAX)?;
        for (source, footer) in opened.iter_mut() {
            let (Some(source), Some(footer)) = (source.take(), footer.take()) else {
                return Err(Error::Unsupported);
            };
            if let Some(first) = files.first() {
                check_same_columns(&first.footer, &footer)?;
            }
            files.push(File { source, footer }).map_err(|_| Error::OutOfMemory)?;
        }
        if files.is_empty() {
            return Err(Error::Unsupported);
        }
        Ok(ParquetTable { files, codecs })
    }
}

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
    columns: &'a [(u32, Forms)],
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
                reader.restart(table.codecs, column, chunk)?;
            } else {
                let reader = ChunkReader::new(table.codecs, column, chunk)?;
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
    /// started, or stops and returns false when none are left. With a
    /// `cutoff`, on the column at that index of `columns`, once a `TopK` has
    /// published one it keeps only the rows that could come before it, and
    /// skips batches with none, without reading the other columns' pages.
    /// Reads every page a batch takes rows from before taking any, so a
    /// read that pends takes none.
    fn next(
        &mut self,
        context: &mut Context,
        columns: &[(u32, Forms)],
        cutoff: Option<(usize, Cutoff)>,
        batch: &mut RowBatch,
    ) -> Result<Ready<bool>, Error> {
        let Some(source) = self.source else { pipit_kernel::failed!() };
        loop {
            // A batch stays within each column's page, so pages are read whole.
            let mut rows = u32::try_from(self.left).unwrap_or(u32::MAX).min(BATCH_ROWS_MAX);
            for reader in self.readers.iter_mut() {
                let left = now!(reader.page_left(context, source));
                rows = rows.min(u32::try_from(left).unwrap_or(u32::MAX));
            }
            if rows == 0 {
                if self.left > 0 {
                    return Err(Error::Corrupt);
                }
                self.started = false;
                return Ok(Ready::Now(false));
            }
            batch.reset(rows);
            // The cutoff's column is read flat, even if it could be lazy, to
            // test its rows, noting where its reader was.
            let published =
                cutoff.and_then(|(c, cutoff)| Some((c, cutoff, context.cutoff(cutoff.slot)?)));
            let mut tested = match published {
                Some((c, cutoff, value)) => {
                    let reader = at_mut!(self.readers, c);
                    now!(reader.prepare(context, source));
                    let before = reader.position();
                    let values = reader.read(context, rows as usize, Forms::FLAT)?;
                    // Nulls sort first ascending, so they're kept, which
                    // `compare` doesn't do.
                    if cutoff.descending || !values.has_nulls() {
                        let by = if cutoff.descending { GreaterEqual } else { LessEqual };
                        filter::compare(&values, by, value, batch.selection_mut());
                    }
                    Some((c, values, before))
                }
                _ => None,
            };
            let kept = !batch.selection().is_empty();
            let tested_at = tested.as_ref().map(|t| t.0);
            if kept && let Ready::Later(wait) = self.prepare(context, source, columns, tested_at)? {
                if let Some((c, _, before)) = tested {
                    at_mut!(self.readers, c).seek(before);
                }
                return Ok(Ready::Later(wait));
            }
            self.left -= u64::from(rows);
            if !kept {
                for (i, reader) in self.readers.iter_mut().enumerate() {
                    if tested.as_ref().is_none_or(|t| t.0 != i) {
                        reader.skip(context, rows as usize)?;
                    }
                }
                continue;
            }
            for (i, (reader, &(column, forms))) in self.readers.iter_mut().zip(columns).enumerate()
            {
                let view = match tested.take_if(|t| t.0 == i) {
                    Some((_, view, _)) => view,
                    None if forms.contains(Forms::LAZY) => {
                        // Where its rows are, for `load`: only counted here, so
                        // no page body is read.
                        let (header, row) = reader.place();
                        let row = u32::try_from(row).map_err(|_| Error::Corrupt)?;
                        let handle =
                            Handle { file: self.file, group: self.group, column, row, header };
                        reader.skip(context, rows as usize)?;
                        ColumnView::lazy(context, reader.data_type(), &handle.bytes(), rows)?
                    }
                    None => reader.read(context, rows as usize, forms)?,
                };
                batch.push_column(context.env(), view)?;
            }
            return Ok(Ready::Now(true));
        }
    }

    /// Reads from `source` the pages of the batch's columns that aren't lazy
    /// or `tested`, which is read: all wanted at once if any pends.
    fn prepare(
        &mut self,
        context: &mut Context,
        source: &dyn ByteSource,
        columns: &[(u32, Forms)],
        tested: Option<usize>,
    ) -> Result<Ready<()>, Error> {
        let mut pended = None;
        for (i, (reader, &(_, forms))) in self.readers.iter_mut().zip(columns).enumerate() {
            if !forms.contains(Forms::LAZY)
                && tested != Some(i)
                && let Ready::Later(wait) = reader.prepare(context, source)?
            {
                pended = Some(wait);
            }
        }
        Ok(pended.map_or(Ready::Now(()), Ready::Later))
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
    /// What a `TopK` above publishes a cutoff on, if anything: a row group
    /// whose rows all sort after it is skipped as it's reached.
    cutoff: Option<Cutoff>,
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
    ) -> Result<Ready<bool>, Error> {
        loop {
            if !rows.started {
                let Some(&(file, group)) = self.groups.get(*started) else {
                    return Ok(Ready::Now(false));
                };
                *started += 1;
                if let Some(cutoff) = self.cutoff {
                    let footer = &at!(self.table.files, file).footer;
                    let c = cutoff.column as usize;
                    let chunk = footer.chunk(group, c);
                    let bounds = bounds::of_chunk(*at!(footer.columns(), c), chunk);
                    if !cutoff.may_keep(context, bounds, chunk.nulls) {
                        continue;
                    }
                }
                let rest = at!(self.groups, *started..).iter();
                let mut upcoming = rest.take_while(|&&(f, _)| f == file).map(|&(_, g)| g);
                let env = context.env();
                rows.start(env, self.table, &self.columns, (file, group), &mut upcoming)?;
            }
            let cutoff = self.cutoff.and_then(|cutoff| {
                let c = self.columns.iter().position(|&(column, _)| column == cutoff.column)?;
                Some((c, cutoff))
            });
            if now!(rows.next(context, &self.columns, cutoff, batch)) {
                return Ok(Ready::Now(true));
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
        cutoff: Option<Cutoff>,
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
        if !skipped && cutoff.is_none() {
            return Ok(None);
        }
        let columns = SmallVec::fixed_from(env, columns.iter().copied())?;
        Ok(Some(make(Pruned { table: self, columns, groups, cutoff })?))
    }

    /// As `open`, with each source held as `S`, such as a `Box` to own it.
    pub fn open_sources(
        env: &Env,
        codecs: &'a dyn Codec,
        sources: impl IntoIterator<Item = S>,
    ) -> Result<Ready<ParquetTable<'a, S>>, Error> {
        let mut files: SmallVec<File<S>> = SmallVec::new(env, FILES_MAX)?;
        // Every file's footer is read, or says it wants its bytes, so a host
        // feeds them all at once. To go on after a pend without reading
        // footers again, use `opening`.
        let mut pended = None;
        for source in sources {
            let footer = match ParquetFile::open(env, &*source)? {
                Ready::Now(footer) => footer,
                Ready::Later(wait) => {
                    pended = Some(wait);
                    continue;
                }
            };
            if let Some(first) = files.first() {
                check_same_columns(&first.footer, &footer)?;
            }
            files.push(File { source, footer }).map_err(|_| Error::OutOfMemory)?;
        }
        if let Some(wait) = pended {
            return Ok(Ready::Later(wait));
        }
        if files.is_empty() {
            return Err(Error::Unsupported);
        }
        Ok(Ready::Now(ParquetTable { files, codecs }))
    }

    /// As `open_sources`, but to `poll` until every footer is read, so a
    /// footer read before a pend isn't read again.
    pub fn opening(
        env: &Env,
        codecs: &'a dyn Codec,
        sources: impl IntoIterator<Item = S>,
    ) -> Result<Opening<'a, S>, Error> {
        let mut files = SmallVec::new(env, FILES_MAX)?;
        for source in sources {
            files.push((Some(source), None)).map_err(|_| Error::OutOfMemory)?;
        }
        Ok(Opening { files, codecs })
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
    ) -> Result<Ready<ParquetTable<'a>>, Error> {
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
    ) -> Result<Ready<ColumnView>, Error> {
        let (bytes, start) = lazy.handle();
        let handle = Handle::from_bytes(bytes)?;
        let key = (handle.column, handle.file, handle.group);
        let c = handle.column as usize;
        if loader.reader_of.len() <= c {
            loader.reader_of.extend_zeroed(c + 1 - loader.reader_of.len())?;
        }
        let found = at!(loader.reader_of, c).checked_sub(1).map(|at| at as usize);
        let file = self.files.get(handle.file as usize).ok_or(Error::Corrupt)?;
        let at = match found {
            Some(at) if at!(loader.readers, at).0 == key => at,
            _ => {
                let group = handle.group as usize;
                if group >= file.footer.row_groups() || c >= file.footer.columns().len() {
                    return Err(Error::Corrupt);
                }
                let column = *at!(file.footer.columns(), c);
                let chunk = file.footer.chunk(group, c);
                if let Some(at) = found {
                    let (was, reader) = at_mut!(loader.readers, at);
                    reader.restart(self.codecs, column, chunk)?;
                    *was = key;
                    at
                } else {
                    let reader = ChunkReader::new(self.codecs, column, chunk)?;
                    loader.readers.push((key, reader)).map_err(|_| Error::OutOfMemory)?;
                    #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
                    let count = loader.readers.len() as u32;
                    *at_mut!(loader.reader_of, c) = count;
                    loader.readers.len() - 1
                }
            }
        };
        // Where the rows are, and their page, read; then their values,
        // decoded, reading nothing.
        let (reader, source) = (&mut at_mut!(loader.readers, at).1, &*file.source);
        let row = handle.row as usize + start as usize;
        now!(reader.go_to(context, source, handle.header, row));
        now!(reader.prepare(context, source));
        let rows = lazy.row_count() as usize;
        let column = match selection.kept() {
            Kept::Select(kept) if kept.len() < rows / KEPT_FEW => {
                reader.read_kept(context, rows, kept, forms)?
            }
            _ => reader.read(context, rows, forms)?,
        };
        Ok(Ready::Now(column))
    }

    fn open<'s>(
        &'s self,
        context: &mut Context,
        columns: &'s [(u32, Forms)],
    ) -> Result<ScanState<'s>, Error> {
        check!(columns.iter().all(|&(column, _)| column < self.column_count()));
        let rows = Rows::new(context.env(), columns.len())?;
        Ok(ScanState { columns, file: 0, group: 0, rows })
    }

    fn next<'s>(
        &'s self,
        context: &mut Context,
        state: &mut ScanState<'s>,
        batch: &mut RowBatch,
    ) -> Result<Ready<bool>, Error> {
        loop {
            if !state.rows.started {
                let Some(file) = self.files.get(state.file) else { return Ok(Ready::Now(false)) };
                if state.group == file.footer.row_groups() {
                    (state.file, state.group) = (state.file + 1, 0);
                    continue;
                }
                let mut upcoming = state.group + 1..file.footer.row_groups();
                let at = (state.file, state.group);
                state.rows.start(context.env(), self, state.columns, at, &mut upcoming)?;
                state.group += 1;
            }
            if now!(state.rows.next(context, state.columns, None, batch)) {
                return Ok(Ready::Now(true));
            }
        }
    }

    /// From the footers: the rows' count, and a column's least and greatest
    /// values, if every row group's statistics hold them exactly.
    fn summary(&self, column: Option<u32>) -> Option<Summary> {
        let (mut rows, mut bounds) = (0_i64, None::<Bounds>);
        for file in self.files.iter() {
            for group in 0..file.footer.row_groups() {
                // A damaged footer's counts can overflow: then they're unknown.
                rows = rows.checked_add(i64::try_from(file.footer.group_rows(group)).ok()?)?;
                let Some(c) = column else { continue };
                let chunk = file.footer.chunk(group, c as usize);
                if !chunk.exact || chunk.min.is_none() || chunk.max.is_none() {
                    return None;
                }
                let next = bounds::of_chunk(*at!(file.footer.columns(), c as usize), chunk)?;
                bounds = Some(bounds.map_or(next, |b| Bounds {
                    min: b.min.min(next.min),
                    max: b.max.max(next.max),
                }));
            }
        }
        Some(Summary { rows, bounds })
    }

    /// Skips the row groups whose footer statistics rule out a condition,
    /// and, as it reaches them, those that sort after the cutoff.
    fn scan_within<'s>(
        &'s self,
        env: &Env,
        columns: &[(u32, Forms)],
        conditions: &[Condition],
        cutoff: Option<Cutoff>,
    ) -> Result<Option<DynSource<'s>>, AllocError> {
        self.pruned(env, columns, conditions, cutoff, |pruned| DynSource::new(env, pruned))
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::string::{String, ToString};
    use std::vec::Vec;

    use core::cell::RefCell;

    use pipit_io::pending::PendingSource;
    use pipit_kernel::bytes::ReadError;
    use pipit_kernel::filter::float_key;

    use pipit_kernel::env::Env;

    use super::*;
    use crate::Uncompressed;
    use pipit_testing::ExpectReady;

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
        while table.next(&mut context, &mut state, &mut batch).expect_ready().unwrap() {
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
    fn loads_lazy_columns_as_read_eagerly() {
        let env = pipit_testing::env();
        let table =
            ParquetTable::open(env, &Uncompressed, &[&NULLS, &NULLS]).expect_ready().unwrap();
        let mut context = Context::new(env, None);
        let batches = |forms: Forms, context: &mut Context| {
            let read = [(2, forms), (0, forms), (1, forms)];
            let mut state = table.open(context, &read).unwrap();
            let (mut batch, mut batches) = (RowBatch::new(), Vec::new());
            while table.next(context, &mut state, &mut batch).expect_ready().unwrap() {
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
                let column = table
                    .load(&mut context, &mut loader, lazy, &all, Forms::FLAT)
                    .expect_ready()
                    .unwrap();
                assert_eq!(cells(&mut context, &column), cells(&mut context, eager), "batch {b}");
            }
        }
    }

    #[test]
    fn knows_columns_without_nulls_from_their_statistics() {
        let env = pipit_testing::env();
        // Both files' columns are optional; only `NULLS` counts any nulls.
        let none =
            ParquetTable::open(env, &Uncompressed, &[&SMALL, &SMALL]).expect_ready().unwrap();
        assert!((0..3).all(|column| !none.column_nullable(column)));
        let some = ParquetTable::open(env, &Uncompressed, &[&NULLS]).expect_ready().unwrap();
        assert!((0..3).all(|column| some.column_nullable(column)));
    }

    #[test]
    fn scans_files_as_one_table() {
        let env = pipit_testing::env();
        let table =
            ParquetTable::open(env, &Uncompressed, &[&NULLS, &NULLS]).expect_ready().unwrap();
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
        let table = ParquetTable::open_sources(env, &Uncompressed, owned).expect_ready().unwrap();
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

        fn read(&self, offset: u64, into: &mut [u8]) -> Result<Ready<()>, ReadError> {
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
        let table =
            ParquetTable::open(env, &Uncompressed, &[&source, &source]).expect_ready().unwrap();
        let footer = &table.files[0].footer;
        let tail = ByteRange { offset: NULLS.len() as u64 - 8, len: 8 };
        let before = ByteRange { offset: tail.offset - (64 << 10), len: 64 << 10 };
        let footers = [Some((std::vec![tail, before], 1)), None];
        assert_eq!(source.1.take(), [footers.clone(), footers].concat());
        let plain =
            ParquetTable::open(env, &Uncompressed, &[&NULLS, &NULLS]).expect_ready().unwrap();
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
        assert_eq!(opened.expect_ready().err(), Some(Error::Unsupported));
    }

    /// A required 32-bit `a` in one file and an optional 64-bit one, with a
    /// null, in another are one column.
    #[test]
    fn files_can_differ_in_nullness_and_width() {
        const REQUIRED: &[u8] = include_bytes!("../tests/data/required_int32.parquet");
        const OPTIONAL: &[u8] = include_bytes!("../tests/data/optional_int64.parquet");
        let env = pipit_testing::env();
        let table =
            ParquetTable::open(env, &Uncompressed, &[&REQUIRED, &OPTIONAL]).expect_ready().unwrap();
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
            let Ok(table) =
                ParquetTable::open(env, &Uncompressed, &[&bytes, &bytes]).expect_ready()
            else {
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
        let table = ParquetTable::open(env, &Uncompressed, &[&TYPES]).expect_ready().unwrap();
        let mut context = Context::new(env, None);
        let read = [(0, Forms::FLAT), (1, Forms::FLAT), (2, Forms::FLAT)];
        let mut state = table.open(&mut context, &read).unwrap();
        let mut batch = RowBatch::new();
        assert!(table.next(&mut context, &mut state, &mut batch).expect_ready().unwrap());
        let bounds = |c: u32| batch.column(c).bounds().map(|b| (b.min, b.max));
        assert_eq!(bounds(0), Some((-2500, -453)));
        assert_eq!(bounds(1), Some((4_000_000_000, 4_000_002_047)));
        assert_eq!(bounds(2), Some((0, 6141)));
    }

    #[test]
    fn reads_unsigned_integers_above_31_bits() {
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&TYPES]).expect_ready().unwrap();
        let mut context = Context::new(env, None);
        let mut state = table.open(&mut context, &[(1, Forms::FLAT)]).unwrap();
        let mut batch = RowBatch::new();
        let mut values = Vec::new();
        while table.next(&mut context, &mut state, &mut batch).expect_ready().unwrap() {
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
        let table = ParquetTable::open(env, &Uncompressed, &[&MIXED]).expect_ready().unwrap();
        let names: Vec<_> = (0..table.column_count()).map(|c| table.column_name(c)).collect();
        assert_eq!(names, ["id", "name", "n"]);
        let mut context = Context::new(env, None);
        let mut state = table.open(&mut context, &[(1, Forms::FLAT), (2, Forms::FLAT)]).unwrap();
        let mut batch = RowBatch::new();
        assert!(table.next(&mut context, &mut state, &mut batch).expect_ready().unwrap());
        assert_eq!(cells(&mut context, batch.column(0))[7], "name7");
        assert_eq!(cells(&mut context, batch.column(1))[7], "21");
    }

    #[test]
    fn doesnt_read_decimals_as_integers() {
        let env = pipit_testing::env();
        let opened = ParquetTable::open(env, &Uncompressed, &[&DECIMAL]);
        assert_eq!(opened.expect_ready().err(), Some(Error::Unsupported));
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
        while pruned.next(&mut context, &mut state, &mut batch).expect_ready().unwrap() {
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
        let table =
            ParquetTable::open(env, &Uncompressed, &[&SMALL, &SMALL]).expect_ready().unwrap();
        // Each file's row groups have `id`s 0 to 2047, 2048 to 4095 and 4096
        // to 4999.
        let ids = |min, max| {
            // Not exact: it only skips.
            let conditions = [Condition::between(0, min, max)];
            let pruned = table.pruned(env, &[(0, Forms::FLAT)], &conditions, None, Ok).unwrap();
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
        let table = ParquetTable::open(env, &Uncompressed, &[&DOUBLES, &DOUBLES_ARROW])
            .expect_ready()
            .unwrap();
        let read = |conditions: &[Condition]| {
            let pruned = table.pruned(env, &[(0, Forms::FLAT)], conditions, None, Ok).unwrap();
            let (mut context, pruned) = (Context::new(env, None), pruned.unwrap());
            let mut state = pruned.new_state(&mut context).unwrap();
            let (mut batch, mut rows) = (RowBatch::new(), 0);
            while pruned.next(&mut context, &mut state, &mut batch).expect_ready().unwrap() {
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
    fn skips_rows_after_a_cutoff() {
        let env = pipit_testing::env();
        let table =
            ParquetTable::open(env, &Uncompressed, &[&SMALL, &SMALL]).expect_ready().unwrap();
        // Each file's row groups have `id`s 0 to 2047, 2048 to 4095 and 4096
        // to 4999. Once the first two are read, a `TopK` of the first 3 by
        // `id` publishes 2: the third is skipped, and of the second file
        // only 0, 1 and 2 kept.
        let cutoff = Cutoff { slot: 0, column: 0, descending: false };
        let pruned =
            table.pruned(env, &[(0, Forms::FLAT)], &[], Some(cutoff), Ok).unwrap().unwrap();
        let ids = kept(&pruned, |context, read| {
            if read >= 4096 {
                context.reserve_cutoff(0).unwrap();
                context.set_cutoff(0, Some(2));
            }
        });
        assert_eq!(ids, (0..4096).chain(0..3).collect::<Vec<i64>>());
    }

    /// `$e` once it doesn't pend, feeding `$source` what it wants each time
    /// it does: a run that pends with nothing to feed fails.
    macro_rules! fed {
        ($source:expr, $e:expr) => {
            loop {
                match $e {
                    Ok(Ready::Now(done)) => break Ok(done),
                    Ok(Ready::Later(_)) => assert!($source.is_some_and(PendingSource::feed)),
                    Err(error) => break Err(error),
                }
            }
        };
    }

    /// Every batch's rows of every column, read in `forms`, lazy ones
    /// loaded as each batch is read, keeping one row in three, as text. With
    /// a `cutoff`, pruned, as a `TopK` keeping `id`s up to 3000 would.
    fn scanned(
        table: &ParquetTable,
        source: Option<&PendingSource>,
        forms: Forms,
        cutoff: Option<Cutoff>,
    ) -> Vec<Vec<String>> {
        let env = pipit_testing::env();
        let mut context = Context::new(env, None);
        let read: Vec<_> = (0..table.column_count()).map(|c| (c, forms)).collect();
        let mut loader = table.new_loader(&mut context).unwrap();
        let pruned =
            cutoff.map(|cutoff| table.pruned(env, &read, &[], Some(cutoff), Ok).unwrap().unwrap());
        let mut pruned_state = pruned.as_ref().map(|p| p.new_state(&mut context).unwrap());
        if cutoff.is_some() {
            context.reserve_cutoff(0).unwrap();
            context.set_cutoff(0, Some(3000));
        }
        let mut state = table.open(&mut context, &read).unwrap();
        let (mut batch, mut out) = (RowBatch::new(), Vec::new());
        loop {
            let more = fed!(
                source,
                match (&pruned, &mut pruned_state) {
                    (Some(pruned), Some(state)) => pruned.next(&mut context, state, &mut batch),
                    _ => table.next(&mut context, &mut state, &mut batch),
                }
            );
            if !more.unwrap() {
                return out;
            }
            let rows = batch.row_count();
            let kept: Vec<u16> =
                (0..rows).filter(|r| r % 3 == 1).map(|r| u16::try_from(r).unwrap()).collect();
            let mut selection = Selection::all(rows);
            selection.retain(|row| row % 3 == 1);
            for c in 0..batch.column_count() {
                let mut column = batch.column(c).clone();
                if column.is_lazy() {
                    column = fed!(
                        source,
                        table.load(&mut context, &mut loader, &column, &selection, forms)
                    )
                    .unwrap();
                }
                let cells = cells(&mut context, &column);
                out.push(kept.iter().map(|&r| cells[r as usize].clone()).collect());
            }
        }
    }

    /// Scans, loads and pruned scans, through a source that pends each new
    /// read once, or at random, give what reading all at once does.
    #[test]
    fn reads_through_sources_that_pend() {
        const DICT: &[u8] = include_bytes!("../tests/data/dict.parquet");
        let env = pipit_testing::env();
        let all = Forms::FLAT | Forms::CONSTANT | Forms::DICTIONARY;
        for file in [SMALL, NULLS, DICT, TYPES, MIXED] {
            let table =
                ParquetTable::open(env, &Uncompressed, &[&file, &file]).expect_ready().unwrap();
            let cutoff = Some(Cutoff { slot: 0, column: 0, descending: false });
            for forms in [Forms::FLAT, all, Forms::FLAT | Forms::LAZY, all | Forms::LAZY] {
                for pruned in [None, cutoff] {
                    let expected = scanned(&table, None, forms, pruned);
                    for (seed, chance) in [(0, 0), (1, 64), (2, 128), (3, 200)] {
                        let source = PendingSource::random(file, seed, chance);
                        let sources: [&dyn ByteSource; 2] = [&source, &source];
                        let mut opening =
                            ParquetTable::opening(env, &Uncompressed, sources).unwrap();
                        fed!(Some(&source), opening.poll(env)).unwrap();
                        let table = opening.table().unwrap();
                        let got = scanned(&table, Some(&source), forms, pruned);
                        assert_eq!(got, expected, "forms {forms:?} seed {seed}");
                        assert!(source.pends() > 0);
                    }
                }
            }
        }
    }

    #[test]
    fn summarizes_from_statistics() {
        let env = pipit_testing::env();
        let table =
            ParquetTable::open(env, &Uncompressed, &[&SMALL, &SMALL]).expect_ready().unwrap();
        let summary =
            |column| table.summary(column).map(|s| (s.rows, s.bounds.map(|b| (b.min, b.max))));
        assert_eq!(summary(None), Some((10000, None)));
        // `id` is 0 to 4999 in each file.
        assert_eq!(summary(Some(0)), Some((10000, Some((0, 4999)))));
        // `name` is a string, with no bounds.
        assert_eq!(summary(Some(2)), None);
    }

    #[test]
    fn makes_dictionaries_where_allowed() {
        const DICT: &[u8] = include_bytes!("../tests/data/dict.parquet");
        let env = pipit_testing::env();
        let table = ParquetTable::open(env, &Uncompressed, &[&DICT]).expect_ready().unwrap();
        // `name`, a string column of dictionary pages.
        assert!(table.forms(2).contains(Forms::DICTIONARY));
        let first = |forms: Forms| {
            let mut context = Context::new(env, None);
            let read = [(2, forms)];
            let mut state = table.open(&mut context, &read).unwrap();
            let mut batch = RowBatch::new();
            assert!(table.next(&mut context, &mut state, &mut batch).expect_ready().unwrap());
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
