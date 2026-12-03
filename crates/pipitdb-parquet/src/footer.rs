//! `ParquetFile`: a file's footer, read once: its columns, and each row
//! group's size and column chunks.

use pipit_kernel::allocator::AllocError;
use pipit_kernel::buffer::Buffer;
use pipit_kernel::bytes::{ByteRange, ByteSource, Plan};
use pipit_kernel::column::DataType;
use pipit_kernel::containers::{SMALL_VEC_MAX, SmallVec};
use pipit_kernel::env::Env;
use pipit_kernel::filter::float_key;
use pipit_kernel::names::{Name, Names};

use crate::Error;
use crate::thrift::{Cursor, LIST, STRUCT, Value};

/// How values are stored, as Parquet names them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Physical {
    Boolean,
    Int32,
    Int64,
    Int96,
    Float,
    Double,
    ByteArray,
    FixedLenByteArray,
}

/// What a column's values mean, beyond how they're stored, where that
/// changes how they're read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Logical {
    /// As stored: integers are signed.
    Plain,
    /// Unsigned integers.
    Unsigned,
    /// Something reading as stored would get wrong, such as decimals.
    Other,
}

#[derive(Clone, Copy, Debug)]
pub struct Column {
    /// Its name, in the file's names.
    pub name: Name,
    /// How its values are stored.
    pub physical: Physical,
    /// What its stored values mean, as far as this reader cares.
    pub logical: Logical,
    /// Whether rows can be null.
    pub optional: bool,
}

impl Column {
    /// What the column reads as, if this reader can read it. Unsigned 64-bit
    /// integers can't all be held.
    pub fn data_type(&self) -> Option<DataType> {
        match (self.physical, self.logical) {
            (_, Logical::Other)
            | (Physical::Int64, Logical::Unsigned)
            | (Physical::Boolean | Physical::Int96 | Physical::FixedLenByteArray, _) => None,
            (Physical::Int32 | Physical::Int64, _) => Some(DataType::Int64),
            (Physical::Float | Physical::Double, _) => Some(DataType::Float64),
            // Whether annotated as text or not, as strings are bytes,
            // which needn't be UTF-8.
            (Physical::ByteArray, _) => Some(DataType::String),
        }
    }
}

/// A column's values in a row group.
#[derive(Clone, Copy, Debug)]
pub struct Chunk {
    /// Where its first page starts, a dictionary page if it has one.
    pub start: u64,
    /// How many bytes its pages take.
    pub len: u64,
    /// Parquet's number for how its pages are compressed: 0 for none.
    pub codec: u8,
    /// How many values it has, nulls included.
    pub values: u64,
    /// The smallest value, for integer columns that record it, or for a
    /// double column, the smallest `float_key`.
    pub min: Option<i64>,
    /// The largest value, likewise, or for a double column that may hold
    /// NaN, which statistics leave out, `i64::MAX`.
    pub max: Option<i64>,
    /// How many of its values are null, if recorded.
    pub nulls: Option<u64>,
    /// How many distinct values that aren't null it has, if recorded.
    pub distinct: Option<u64>,
    /// Whether it starts with a dictionary page and records that every data
    /// page indexes it: then that page's header counts its distinct values.
    pub dictionary: bool,
    /// Whether `min` and `max` are values it holds, not only bounds of them.
    pub exact: bool,
}

pub struct ParquetFile {
    /// The columns' names.
    names: Names,
    /// The columns, in order.
    columns: SmallVec<Column>,
    /// How many rows each row group has.
    group_rows: SmallVec<u64>,
    /// Row group by row group, a chunk for each column.
    chunks: SmallVec<Chunk>,
    /// Whether its doubles' statistics are ordered as their keys are.
    ordered: bool,
    /// Its string columns' bounds.
    texts: Texts,
}

/// The least and greatest of each string column's values, for those whose
/// every chunk records them exactly, ordered as bytes.
struct Texts {
    /// For each column, if known: where in `bytes` the least starts, the
    /// greatest starts, and it ends.
    bounds: SmallVec<Option<[u32; 3]>>,
    /// The bounds' bytes.
    bytes: SmallVec<u8>,
}

/// Parquet's codecs' names, by number.
const CODECS: [&str; 8] =
    ["UNCOMPRESSED", "SNAPPY", "GZIP", "LZO", "BROTLI", "LZ4", "ZSTD", "LZ4_RAW"];

/// The name of Parquet's codec `codec`.
pub fn codec_name(codec: u8) -> &'static str {
    CODECS.get(usize::from(codec)).copied().unwrap_or("unknown")
}

/// The magic bytes at the start and end of every Parquet file.
const MAGIC: &[u8; 4] = b"PAR1";

/// Most footers are shorter than this.
const FOOTER_BYTES: u64 = 64 << 10;

impl ParquetFile {
    /// Reads `source`'s footer, with memory from `env`.
    pub fn open(env: &Env, source: &dyn ByteSource) -> Result<ParquetFile, Error> {
        let file = ParquetFile::read(env, source);
        source.done();
        file
    }

    fn read(env: &Env, source: &dyn ByteSource) -> Result<ParquetFile, Error> {
        // The footer, then its length and the magic bytes again, read in
        // that order.
        let len = source.len();
        let tail_at = len.checked_sub(8).ok_or(Error::Corrupt)?;
        let before = tail_at.saturating_sub(FOOTER_BYTES);
        let tail = ByteRange { offset: tail_at, len: 8 };
        let ranges = [tail, ByteRange { offset: before, len: tail_at - before }];
        source.plan(env, Plan { ranges: &ranges, now: 1, before: 0 });
        let mut tail = [0; 8];
        source.read(tail_at, &mut tail)?;
        let footer_len = u64::from(u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]));
        if &tail[4..] != MAGIC || footer_len + 12 > len {
            return Err(Error::Corrupt);
        }
        let size = usize::try_from(footer_len).map_err(|_| Error::Corrupt)?;
        let mut footer = Buffer::allocate(env, size)?;
        source.read(len - 8 - footer_len, footer.as_mut_slice::<u8>())?;
        parse(env, footer.as_slice::<u8>()).ok_or(Error::Corrupt)?
    }

    pub fn columns(&self) -> &[Column] {
        &self.columns
    }

    pub fn name(&self, column: &Column) -> &str {
        self.names.get(column.name)
    }

    pub fn row_groups(&self) -> usize {
        self.group_rows.len()
    }

    pub fn ordered(&self) -> bool {
        self.ordered
    }

    pub fn group_rows(&self, group: usize) -> u64 {
        *at!(self.group_rows, group)
    }

    pub fn chunk(&self, group: usize, column: usize) -> &Chunk {
        at!(self.chunks, group * self.columns.len() + column)
    }

    /// The least and greatest of string column `column`'s values, if known.
    pub fn text_bounds(&self, column: usize) -> Option<[&[u8]; 2]> {
        let texts = &self.texts;
        let [min, max, end] = (*at!(texts.bounds, column))?.map(|at| at as usize);
        Some([at!(texts.bytes, min..max), at!(texts.bytes, max..end)])
    }
}

/// The footer's `FileMetaData`: `None` if it's damaged, and an error if it
/// can't be read.
fn parse(env: &Env, footer: &[u8]) -> Option<Result<ParquetFile, Error>> {
    let (Ok(mut names), Ok(mut columns), Ok(mut group_rows), Ok(mut chunks)) = (
        Names::new(env, SMALL_VEC_MAX),
        SmallVec::new(env, SMALL_VEC_MAX),
        SmallVec::new(env, SMALL_VEC_MAX),
        SmallVec::new(env, SMALL_VEC_MAX),
    ) else {
        return Some(Err(Error::OutOfMemory));
    };
    let Ok(mut kept) = SmallVec::new(env, SMALL_VEC_MAX) else {
        return Some(Err(Error::OutOfMemory));
    };
    let mut c = Cursor::new(footer);
    // `FileMetaData`: its schema, then its row groups, each read where it
    // is, so no byte is passed over more than once. What comes after them
    // is read only for its column orders.
    let mut last = 0;
    loop {
        match c.field(&mut last)?? {
            (2, _) => {
                if let Err(error) = schema(&mut c, &mut names, &mut columns, &mut kept)? {
                    return Some(Err(error));
                }
            }
            (4, _) => break,
            (_, kind) => c.skip(kind)?,
        }
    }
    if kept.is_empty() {
        return None;
    }
    if columns.is_empty() {
        return Some(Err(Error::Unsupported));
    }
    let (_, len) = c.list()?;
    // Each column's string bounds so far: `None` before its first chunk.
    let Ok(mut spans) = SmallVec::fixed_from(env, columns.iter().map(|_| None::<Text<'_>>)) else {
        return Some(Err(Error::OutOfMemory));
    };
    // `RowGroup`s: their column chunks, and rows.
    for _ in 0..len {
        let (mut last, mut rows) = (0, None);
        while let Some((id, kind)) = c.field(&mut last)? {
            match id {
                1 => {
                    if c.list()?.1 != kept.len() {
                        return None;
                    }
                    let mut next = columns.iter().zip(spans.iter_mut());
                    for &kept in kept.iter() {
                        if !kept {
                            c.skip(STRUCT)?;
                            continue;
                        }
                        let (&column, span) = next.next()?;
                        let (chunk, text) = column_chunk(&mut c, column)?;
                        *span = Some(span.map_or(text, |span| union(span, text)));
                        if chunks.push(chunk).is_err() {
                            return Some(Err(Error::OutOfMemory));
                        }
                    }
                }
                3 => rows = Some(c.int()?),
                _ => c.skip(kind)?,
            }
        }
        // One chunk for each column, as a footer without or with two lists
        // of them wouldn't have.
        if chunks.len() != (group_rows.len() + 1) * columns.len() {
            return None;
        }
        if group_rows.push(u64::try_from(rows?).ok()?).is_err() {
            return Some(Err(Error::OutOfMemory));
        }
    }
    let ordered = ordered(c, last, kept.len()) == Some(true);
    let Ok(texts) = Texts::new(env, &spans, ordered) else { return Some(Err(Error::OutOfMemory)) };
    Some(Ok(ParquetFile { names, columns, group_rows, chunks, ordered, texts }))
}

/// The least and greatest strings of `a` and `b`, if both know them.
fn union<'a>(a: Text<'a>, b: Text<'a>) -> Text<'a> {
    let ([min, max], [lo, hi]) = (a?, b?);
    Some([min.min(lo), max.max(hi)])
}

impl Texts {
    /// Copies of each column's bounds of `spans`, if the file `ordered` them
    /// as bytes: older writers ordered them as signed bytes.
    fn new(env: &Env, spans: &[Option<Text<'_>>], ordered: bool) -> Result<Texts, AllocError> {
        let mut texts = Texts {
            bounds: SmallVec::fixed_from(env, spans.iter().map(|_| None))?,
            bytes: SmallVec::new(env, SMALL_VEC_MAX)?,
        };
        for (bounds, span) in texts.bounds.iter_mut().zip(spans) {
            let Some(Some([min, max])) = span.filter(|_| ordered) else { continue };
            let start = texts.bytes.len();
            texts.bytes.extend_from_slice(min)?;
            texts.bytes.extend_from_slice(max)?;
            #[expect(clippy::cast_possible_truncation, reason = "slices of a footer's u32 bytes")]
            let at = [start, start + min.len(), texts.bytes.len()].map(|at| at as u32);
            *bounds = Some(at);
        }
        Ok(texts)
    }
}

/// Whether the rest of the `FileMetaData` at `c`, after field `last`, says
/// in field 7, a `ColumnOrder` for each of its `leaves`, that every column's
/// statistics are in its type's order or IEEE 754's total order: Parquet
/// leaves what a double's mean in another, or none, undefined. Those two
/// differ only on -0, whose key is 0's, and NaN, which bounds leave out.
fn ordered(mut c: Cursor<'_>, mut last: i16, leaves: usize) -> Option<bool> {
    while let Some((id, kind)) = c.field(&mut last)? {
        if (id, kind) != (7, LIST) {
            c.skip(kind)?;
            continue;
        }
        if c.list()?.1 != leaves {
            return Some(false);
        }
        // A union, of `TypeDefinedOrder` and `IEEE754TotalOrder` so far.
        let mut order = [Value::Missing; 2];
        for _ in 0..leaves {
            c.fields(&[1, 2], &mut order)?;
            if order == [Value::Missing; 2] {
                return Some(false);
            }
        }
        return Some(true);
    }
    Some(false)
}

/// Reads the schema at `c` into `names` and `columns`, and whether each of
/// its leaves, in order, is one of `columns` into `kept`: `None` if it's
/// damaged. Leaves this reader can't read are left out, so a file of some
/// it can still be read.
fn schema(
    c: &mut Cursor<'_>,
    names: &mut Names,
    columns: &mut SmallVec<Column>,
    kept: &mut SmallVec<bool>,
) -> Option<Result<(), Error>> {
    let (_, len) = c.list()?;
    // `SchemaElement`s: its type, repetition, name, children's count, and
    // converted and logical types. The first is the root.
    let mut element = [Value::Missing; 6];
    // How many elements below a nested one are still to be passed over.
    let mut nested: usize = 0;
    for i in 0..len {
        c.fields(&[1, 3, 4, 5, 6, 10], &mut element)?;
        let children = usize::try_from(element[3].int().unwrap_or(0)).ok()?;
        if i == 0 {
            continue;
        }
        // Nested and repeated columns need repetition levels.
        if nested > 0 || children > 0 {
            nested = (nested + children).checked_sub(usize::from(nested > 0))?;
            if children == 0 && kept.push(false).is_err() {
                return Some(Err(Error::OutOfMemory));
            }
            continue;
        }
        let physical = match element[0].int() {
            Some(0) => Physical::Boolean,
            Some(1) => Physical::Int32,
            Some(2) => Physical::Int64,
            Some(3) => Physical::Int96,
            Some(4) => Physical::Float,
            Some(5) => Physical::Double,
            Some(6) => Physical::ByteArray,
            Some(7) => Physical::FixedLenByteArray,
            _ => return None,
        };
        let optional = element[1].int() == Some(1);
        let logical = logical(c, element[4], element[5])?;
        let name = Name::default();
        let column = Column { name, physical, logical, optional };
        let readable = column.data_type().is_some() && element[1].int() != Some(2);
        if kept.push(readable).is_err() {
            return Some(Err(Error::OutOfMemory));
        }
        if !readable {
            continue;
        }
        let Ok(name) = names.add(core::str::from_utf8(element[2].bytes()?).ok()?) else {
            return Some(Err(Error::OutOfMemory));
        };
        if columns.push(Column { name, ..column }).is_err() {
            return Some(Err(Error::OutOfMemory));
        }
    }
    Some(Ok(()))
}

/// A column's `Logical` kind, from its converted type, and its logical type
/// at `logical`, if any.
fn logical(c: &Cursor<'_>, converted: Value<'_>, logical: Value<'_>) -> Option<Logical> {
    // `ConvertedType`: 5 is a decimal, 11 to 14 unsigned integers.
    match converted.int() {
        Some(5) => return Some(Logical::Other),
        Some(11..=14) => return Some(Logical::Unsigned),
        _ => {}
    }
    let Some(at) = logical.at() else { return Some(Logical::Plain) };
    // `LogicalType`, a union: 5 is a decimal, 10 an integer, with whether
    // it's signed as its field 2.
    let mut kind = [Value::Missing; 2];
    c.at(at).fields(&[5, 10], &mut kind)?;
    if kind[0].at().is_some() {
        return Some(Logical::Other);
    }
    if let Some(at) = kind[1].at() {
        let mut signed = [Value::Missing];
        c.at(at).fields(&[2], &mut signed)?;
        if signed[0].int() == Some(0) {
            return Some(Logical::Unsigned);
        }
    }
    Some(Logical::Plain)
}

/// The least and greatest of a chunk's strings, as `ParquetFile::text_bounds`.
type Text<'a> = Option<[&'a [u8]; 2]>;

/// A `ColumnChunk`, at `c`, of `column`, and its `Text`.
fn column_chunk<'a>(c: &mut Cursor<'a>, column: Column) -> Option<(Chunk, Text<'a>)> {
    // Its `ColumnMetaData`, read where it is.
    let (mut last, mut chunk) = (0, None);
    while let Some((id, kind)) = c.field(&mut last)? {
        if id == 3 {
            chunk = Some(column_meta(c, column)?);
        } else {
            c.skip(kind)?;
        }
    }
    chunk
}

/// A `ColumnMetaData`, at `c`, of `column`, and its `Text`.
fn column_meta<'a>(c: &mut Cursor<'a>, column: Column) -> Option<(Chunk, Text<'a>)> {
    // Its codec, values, size, the offsets of its data and dictionary pages,
    // and its statistics, read where they are.
    let (mut last, mut meta) = (0, [None; 5]);
    let (mut min, mut max, mut nulls, mut distinct, mut exact) = (None, None, None, None, false);
    let mut text = None;
    let unsigned = |value: Option<i64>| u64::try_from(value?).ok();
    let (mut indexed, mut plain) = (false, false);
    while let Some((id, kind)) = c.field(&mut last)? {
        let slot = match (id, kind) {
            (13, LIST) => {
                // `PageEncodingStats`: a page type, 0 or 3 for data, and
                // its encoding, 2 or 8 for a dictionary's indices.
                indexed = true;
                let mut stats = [Value::Missing; 2];
                for _ in 0..c.list()?.1 {
                    c.fields(&[1, 2], &mut stats)?;
                    let data = matches!(stats[0].int(), Some(0 | 3));
                    plain |= data && !matches!(stats[1].int(), Some(2 | 8));
                }
                continue;
            }
            (4, 3..=6) => 0,
            (5, 3..=6) => 1,
            (7, 3..=6) => 2,
            (9, 3..=6) => 3,
            (11, 3..=6) => 4,
            (12, STRUCT) => {
                // `Statistics`: the current max and min are fields 5 and 6,
                // ordered as the column's values are. 1 and 2 are older and
                // always ordered as signed, so are only right for signed
                // integers. 3 counts nulls, 4 distinct values, and 9 NaNs. 7
                // and 8 say whether max and min are exact: writers don't
                // truncate integers, so they are unless they say not.
                let mut stats = [Value::Missing; 9];
                c.fields(&[5, 6, 1, 2, 3, 7, 8, 9, 4], &mut stats)?;
                nulls = unsigned(stats[4].int());
                distinct = unsigned(stats[8].int());
                let nan = stats[7].int() != Some(0);
                exact = stats[5].int() != Some(0) && stats[6].int() != Some(0);
                let integer = |value: Value<'_>| integer(value.bytes()?, column);
                let double = |value: Value<'_>| double(value.bytes()?, column);
                let signed = column.logical == Logical::Plain;
                let top = |max| if nan { i64::MAX } else { max };
                max = integer(stats[0]).or_else(|| double(stats[0]).map(top));
                max = max.or_else(|| integer(stats[2]).filter(|_| signed));
                min = integer(stats[1]).or_else(|| double(stats[1]));
                min = min.or_else(|| integer(stats[3]).filter(|_| signed));
                // Strings' only if both are flagged exact: a writer that
                // truncates may not round the greatest up.
                let flagged = stats[5].int() == Some(1) && stats[6].int() == Some(1);
                let string = column.data_type() == Some(DataType::String);
                text = stats[1].bytes().zip(stats[0].bytes()).filter(|_| string && flagged);
                continue;
            }
            _ => {
                c.skip(kind)?;
                continue;
            }
        };
        *meta.get_mut(slot)? = Some(c.int()?);
    }
    let data = unsigned(meta[3])?;
    let start = unsigned(meta[4]).map_or(data, |dictionary| dictionary.min(data));
    let chunk = Chunk {
        start,
        len: unsigned(meta[2])?,
        codec: u8::try_from(meta[0].unwrap_or(0)).ok()?,
        values: unsigned(meta[1]).unwrap_or(0),
        min,
        max,
        nulls,
        distinct,
        dictionary: meta[4].is_some() && indexed && !plain,
        exact,
    };
    Some((chunk, text.map(|(min, max)| [min, max])))
}

/// A statistic of `column`, a double column, as its `float_key`, unless it's
/// NaN, which Parquet's spec says to ignore.
#[inline(never)]
fn double(bytes: &[u8], column: Column) -> Option<i64> {
    column.data_type().filter(|&data_type| data_type == DataType::Float64)?;
    let value = match column.physical {
        Physical::Double => f64::from_le_bytes(bytes.try_into().ok()?),
        Physical::Float => f64::from(f32::from_le_bytes(bytes.try_into().ok()?)),
        _ => return None,
    };
    (!value.is_nan()).then(|| float_key(value))
}

/// A statistic of `column`, an integer column it can read, as its value.
fn integer(bytes: &[u8], column: Column) -> Option<i64> {
    column.data_type().filter(|&data_type| data_type == DataType::Int64)?;
    Some(match (column.physical, column.logical) {
        (Physical::Int32, Logical::Unsigned) => {
            i64::from(u32::from_le_bytes(bytes.try_into().ok()?))
        }
        (Physical::Int32, _) => i64::from(i32::from_le_bytes(bytes.try_into().ok()?)),
        _ => i64::from_le_bytes(bytes.try_into().ok()?),
    })
}

#[cfg(test)]
mod tests {
    use pipit_io::file::FileSource;
    use pipit_kernel::allocator::Heap;
    use pipit_kernel::env::Memory;

    use super::*;

    /// 5000 rows of an `id`, `half` of it, and a `name`, in row groups of
    /// 2048, uncompressed, as DuckDB writes them.
    const SMALL: &[u8] = include_bytes!("../tests/data/small.parquet");

    fn small() -> ParquetFile {
        let env = pipit_testing::env();
        ParquetFile::open(env, &SMALL).unwrap()
    }

    extern crate std;

    #[test]
    fn reads_the_schema() {
        let file = small();
        let columns: std::vec::Vec<_> =
            file.columns().iter().map(|c| (file.name(c), c.physical, c.optional)).collect();
        assert_eq!(
            columns,
            [
                ("id", Physical::Int64, true),
                ("half", Physical::Double, true),
                ("name", Physical::ByteArray, true),
            ]
        );
        let types = [DataType::Int64, DataType::Float64, DataType::String];
        assert!(file.columns().iter().zip(types).all(|(c, t)| c.data_type() == Some(t)));
    }

    #[test]
    fn reads_row_groups_and_their_statistics() {
        let file = small();
        let rows: std::vec::Vec<u64> = (0..file.row_groups()).map(|g| file.group_rows(g)).collect();
        assert_eq!(rows, [2048, 2048, 904]);
        let ids: std::vec::Vec<_> =
            (0..3).map(|g| (file.chunk(g, 0).min, file.chunk(g, 0).max)).collect();
        assert_eq!(
            ids,
            [(Some(0), Some(2047)), (Some(2048), Some(4095)), (Some(4096), Some(4999))]
        );
        // A double's are its keys, with no upper bound as it doesn't count
        // NaNs, and strings' are kept apart.
        let half = (file.chunk(0, 1).min, file.chunk(0, 1).max);
        assert_eq!(half, (Some(float_key(0.0)), Some(i64::MAX)));
        assert_eq!(file.chunk(0, 2).max, None);
        assert_eq!(file.text_bounds(2), Some([&b"row0"[..], b"row999"]));
        assert_eq!((file.chunk(0, 0).start, file.chunk(1, 0).start), (4, 54277));
    }

    #[test]
    fn reads_through_a_file() {
        let env = pipit_testing::env();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/small.parquet");
        let file = ParquetFile::open(env, &FileSource::open(path).unwrap()).unwrap();
        assert_eq!(file.row_groups(), 3);
    }

    #[test]
    fn runs_out_of_memory_as_an_error() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mixed.parquet");
        let file = FileSource::open(path).unwrap();
        let mut failed = false;
        for limit in (1 << 10..1 << 16).step_by(256) {
            let Ok(env) = Env::new(Memory::new(Heap, limit)) else { continue };
            match ParquetFile::open(&env, &file) {
                Ok(_) => {}
                Err(error) => {
                    assert_eq!(error, Error::OutOfMemory, "at {limit} bytes");
                    failed = true;
                }
            }
        }
        assert!(failed);
    }

    /// Found by fuzzing: a row group whose list of chunks is another field,
    /// so it has none, is corrupt, not one whose chunks are another's.
    #[test]
    fn rejects_a_row_group_without_its_chunks() {
        let env = pipit_testing::env();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mixed.parquet");
        let bytes = std::fs::read(path).unwrap();
        let footer_len =
            u32::from_le_bytes(bytes[bytes.len() - 8..bytes.len() - 4].try_into().unwrap());
        let footer = bytes.len() - 8 - footer_len as usize;
        // Each list that's field 1 of its struct, as a row group's chunks are,
        // made field 2.
        for at in (footer..bytes.len() - 8).filter(|&at| bytes[at] == 0x19) {
            let mut changed = bytes.clone();
            changed[at] = 0x29;
            if let Ok(file) = ParquetFile::open(env, &changed.as_slice()) {
                for group in 0..file.row_groups() {
                    for column in 0..file.columns().len() {
                        let _ = file.chunk(group, column);
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_what_isnt_parquet() {
        let env = pipit_testing::env();
        let bytes: &[u8] = b"not parquet at all";
        assert_eq!(ParquetFile::open(env, &bytes).err(), Some(Error::Corrupt));
    }
}
