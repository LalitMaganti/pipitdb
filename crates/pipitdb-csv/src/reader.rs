//! `Rows`: a file's rows, found in a window of its bytes that's moved along
//! it as they're used. Every byte is accounted for: in a row, an empty
//! line or the byte order mark. A file isn't over until they add up.

use pipit_kernel::buffer::Buffer;
use pipit_kernel::bytes::{ByteSource, ReadError};
use pipit_kernel::env::Env;
use pipit_kernel::ready::Ready;

use crate::Error;
use crate::dialect::{Dialect, Field, Machine, Row};

pub struct Rows<'s> {
    source: &'s dyn ByteSource,
    machine: Machine,
    /// Bytes of the file from `offset`: `len` of them, used up to `at`.
    buffer: Buffer,
    len: usize,
    at: usize,
    offset: u64,
    /// Whether the buffer holds the end of the file.
    last: bool,
    /// How many bytes rows, empty lines and the byte order mark took.
    accounted: u64,
    /// How many rows were read, from 1.
    pub row: u64,
    /// Whether a blank line is a row with no fields, as DuckDB reads one in
    /// a file of one column.
    pub blank_is_null_row: bool,
}

/// What `Rows::next` found.
pub enum Step {
    /// A row of `fields` fields, starting at `start` of `bytes`.
    Row {
        start: usize,
        fields: u32,
    },
    /// A row that doesn't fit with those held: `next` again, holding none.
    Full,
    /// The file ends inside the quoted field of the row from `offset`.
    Unterminated {
        offset: u64,
    },
    End,
}

impl<'s> Rows<'s> {
    /// The rows of `source` in `dialect`, read `size` bytes at a time at
    /// least, after its byte order mark.
    pub fn new(
        env: &Env,
        source: &'s dyn ByteSource,
        dialect: Dialect,
        size: usize,
    ) -> Result<Rows<'s>, Error> {
        let size = usize::try_from(source.len()).unwrap_or(usize::MAX).clamp(1, size.max(1));
        let buffer = Buffer::allocate(env, size)?;
        let machine = Machine::new(&dialect);
        let mut rows = Rows {
            source,
            machine,
            buffer,
            len: 0,
            at: 0,
            offset: 0,
            last: false,
            accounted: 0,
            row: 0,
            blank_is_null_row: false,
        };
        rows.fill(env)?;
        while rows.len < 3 && !rows.last {
            rows.fill(env)?;
        }
        if rows.bytes().starts_with(&[0xEF, 0xBB, 0xBF]) {
            rows.at = 3;
            rows.accounted = 3;
        }
        Ok(rows)
    }

    pub fn machine(&self) -> &Machine {
        &self.machine
    }

    pub fn bytes(&self) -> &[u8] {
        at!(self.buffer.as_slice::<u8>(), ..self.len)
    }

    /// Where `at` of `bytes` is in the file.
    pub fn offset(&self, at: usize) -> u64 {
        self.offset + at as u64
    }

    /// Moves what's left to the start of the buffer, if more than half is
    /// used, so a batch's rows have room: only while no rows are held.
    pub fn compact(&mut self, env: &Env) -> Result<(), Error> {
        if !self.last && self.at > self.buffer.size_bytes() / 2 {
            self.fill(env)?;
        }
        Ok(())
    }

    /// Moves what's left to the start of the buffer, growing it if that's
    /// all of it, and reads more of the file after it.
    fn fill(&mut self, env: &Env) -> Result<(), Error> {
        if self.at == 0 && self.len == self.buffer.size_bytes() {
            let mut bigger = Buffer::allocate(env, self.buffer.size_bytes() * 2)?;
            at_mut!(bigger.as_mut_slice::<u8>(), ..self.len)
                .copy_from_slice(at!(self.buffer.as_slice::<u8>(), ..self.len));
            self.buffer = bigger;
        }
        let bytes = self.buffer.as_mut_slice::<u8>();
        bytes.copy_within(self.at..self.len, 0);
        self.offset += self.at as u64;
        self.len -= self.at;
        self.at = 0;
        let end = self.offset + self.len as u64;
        let more = usize::try_from(self.source.len().saturating_sub(end)).unwrap_or(usize::MAX);
        let more = more.min(bytes.len() - self.len);
        read(self.source, end, at_mut!(bytes, self.len..self.len + more))?;
        self.len += more;
        self.last = end + more as u64 >= self.source.len();
        Ok(())
    }

    /// Finds the next row, giving each field to `field` with its index.
    /// If `holding`, the rows found since the last `Full` or `End` must
    /// stay where they are in `bytes`, so a row that isn't all there is
    /// `Full` rather than read after moving them.
    pub fn next(
        &mut self,
        env: &Env,
        holding: bool,
        mut field: impl FnMut(u32, Field),
    ) -> Result<Step, Error> {
        loop {
            let start = self.at;
            let bytes = at!(self.buffer.as_slice::<u8>(), ..self.len);
            match self.machine.row(bytes, start, self.last, &mut field) {
                Row::Fields { end, fields } => {
                    self.accounted += (end - start) as u64;
                    self.at = end;
                    self.row += 1;
                    return Ok(Step::Row { start, fields });
                }
                Row::Empty { end } => {
                    self.accounted += (end - start) as u64;
                    self.at = end;
                    if self.blank_is_null_row && matches!(bytes.get(start), Some(b'\r' | b'\n')) {
                        self.row += 1;
                        return Ok(Step::Row { start, fields: 0 });
                    }
                    if self.last && end >= self.len {
                        // Every byte read is in a row, an empty line or the
                        // byte order mark, or one was lost.
                        let whole = self.accounted == self.source.len();
                        return if whole { Ok(Step::End) } else { Err(Error::Unaccounted) };
                    }
                }
                Row::More if holding => return Ok(Step::Full),
                Row::More => self.fill(env)?,
                Row::Unterminated => return Ok(Step::Unterminated { offset: self.offset(start) }),
            }
        }
    }
}

/// Reads `source` as `ByteSource::read`, but a read that pends fails: rows
/// are found as they're read, so they can't wait for bytes.
pub fn read(source: &dyn ByteSource, offset: u64, into: &mut [u8]) -> Result<(), ReadError> {
    match source.read(offset, into)? {
        Ready::Now(()) => Ok(()),
        Ready::Later(_) => Err(ReadError),
    }
}

/// How many lines end before `offset` of `source`: each `\n`, `\r\n` or
/// lone `\r`.
pub fn count_lines(env: &Env, source: &dyn ByteSource, offset: u64) -> Result<u64, Error> {
    let mut chunk = Buffer::allocate(env, 64 << 10)?;
    let (mut at, mut lines, mut cr) = (0, 0, false);
    while at < offset {
        let len = usize::try_from(offset - at).unwrap_or(usize::MAX).min(chunk.size_bytes());
        let bytes = at_mut!(chunk.as_mut_slice::<u8>(), ..len);
        read(source, at, bytes)?;
        for &b in bytes.iter() {
            lines += u64::from(b == b'\r' || (b == b'\n' && !cr));
            cr = b == b'\r';
        }
        at += len as u64;
    }
    Ok(lines)
}
