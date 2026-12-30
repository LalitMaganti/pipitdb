//! `Rows`: a file's rows, found in a window of its bytes that's moved along
//! it as they're used. Every byte is accounted for: in a row, an empty
//! line or the byte order mark. A file isn't over until they add up.

use pipit_kernel::Error as KernelError;
use pipit_kernel::memory::Buffer;
use pipit_kernel::memory::Env;
use pipit_kernel::table::ScanContext;

use crate::Error;
use crate::dialect::{Dialect, Field, Machine, Row};

#[expect(clippy::struct_excessive_bools, reason = "independent reader state flags")]
pub struct Rows {
    file: u32,
    file_len: u64,
    machine: Machine,
    /// Bytes of the file from `offset`: `len` of them, used up to `at`.
    buffer: Buffer,
    len: usize,
    at: usize,
    offset: u64,
    /// Number of line endings before `offset`, and whether the last byte before
    /// `offset` was `\r`.
    lines_before: u64,
    last_cr: bool,
    /// Whether a `fill` suspended on `Error::Pending` and must resume first.
    filling: bool,
    /// Whether the buffer holds the end of the file.
    last: bool,
    /// Whether the leading UTF-8 BOM has been checked yet.
    bom_checked: bool,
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
    /// The file ends inside the quoted field of the row starting at `start`.
    Unterminated {
        start: usize,
    },
    End,
}

impl Rows {
    /// The rows of sans-I/O file `(file, file_len)` in `dialect`, read `size`
    /// bytes at a time at least, after its byte order mark. Does no I/O until
    /// `next` is called.
    pub fn new(
        env: &Env,
        file: u32,
        file_len: u64,
        dialect: Dialect,
        size: usize,
    ) -> Result<Rows, Error> {
        let size = usize::try_from(file_len).unwrap_or(usize::MAX).clamp(1, size.max(1));
        let buffer = Buffer::allocate(env, size)?;
        let machine = Machine::new(dialect);
        Ok(Rows {
            file,
            file_len,
            machine,
            buffer,
            len: 0,
            at: 0,
            offset: 0,
            lines_before: 0,
            last_cr: false,
            filling: false,
            last: file_len == 0,
            bom_checked: false,
            accounted: 0,
            row: 0,
            blank_is_null_row: false,
        })
    }

    pub fn machine(&self) -> &Machine {
        &self.machine
    }

    pub fn bytes(&self) -> &[u8] {
        at!(self.buffer.as_slice::<u8>(), ..self.len)
    }

    /// 1-based line number of byte `at` in `bytes`.
    pub fn line_of(&self, at: usize) -> u64 {
        let (lines, _) = count_lines_in(at!(self.bytes(), ..at), self.last_cr);
        self.lines_before + lines + 1
    }

    /// Moves what's left to the start of the buffer, if more than half is
    /// used, so a batch's rows have room: only while no rows are held.
    pub fn compact(&mut self, context: &mut ScanContext) -> Result<(), Error> {
        if self.filling || (!self.last && self.at > self.buffer.size_bytes() / 2) {
            self.fill(context)?;
        }
        Ok(())
    }

    /// Moves what's left to the start of the buffer, growing it if that's
    /// all of it, and reads more of the file after it.
    fn fill(&mut self, context: &mut ScanContext) -> Result<(), Error> {
        let env = context.env();
        if !self.filling {
            if self.at == 0 && self.len == self.buffer.size_bytes() {
                let mut bigger = Buffer::allocate(env, self.buffer.size_bytes() * 2)?;
                at_mut!(bigger.as_mut_slice::<u8>(), ..self.len)
                    .copy_from_slice(at!(self.buffer.as_slice::<u8>(), ..self.len));
                self.buffer = bigger;
            }
            if self.at > 0 {
                let bytes = self.buffer.as_mut_slice::<u8>();
                let (lines, cr) = count_lines_in(at!(bytes, ..self.at), self.last_cr);
                self.lines_before += lines;
                self.last_cr = cr;
                bytes.copy_within(self.at..self.len, 0);
                self.offset += self.at as u64;
                self.len -= self.at;
                self.at = 0;
            }
            self.filling = true;
        }
        let end = self.offset + self.len as u64;
        let more = usize::try_from(self.file_len.saturating_sub(end)).unwrap_or(usize::MAX);
        let more = more.min(self.buffer.size_bytes() - self.len);
        let buf = context.read_bytes(self.file, end, more, 0, &[]).map_err(|e| match e {
            KernelError::Pending => Error::Pending,
            KernelError::OutOfMemory => Error::OutOfMemory,
            _ => Error::Io,
        })?;
        self.filling = false;
        if self.len == 0 && more == self.buffer.size_bytes() {
            self.buffer = buf;
        } else {
            let bytes = self.buffer.as_mut_slice::<u8>();
            at_mut!(bytes, self.len..self.len + more)
                .copy_from_slice(at!(buf.as_slice::<u8>(), ..more));
        }
        self.len += more;
        self.last = end + more as u64 >= self.file_len;
        Ok(())
    }

    /// Finds the next row, giving each field to `field` with its index.
    /// If `holding`, the rows found since the last `Full` or `End` must
    /// stay where they are in `bytes`, so a row that isn't all there is
    /// `Full` rather than read after moving them.
    pub fn next(
        &mut self,
        context: &mut ScanContext,
        holding: bool,
        mut field: impl FnMut(u32, Field),
    ) -> Result<Step, Error> {
        if self.filling {
            self.fill(context)?;
        }
        if !self.bom_checked {
            while self.len < 3 && !self.last {
                self.fill(context)?;
            }
            if self.bytes().starts_with(&[0xEF, 0xBB, 0xBF]) {
                self.at = 3;
                self.accounted = 3;
            }
            self.bom_checked = true;
        }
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
                        let whole = self.accounted == self.file_len;
                        return if whole { Ok(Step::End) } else { Err(Error::Unaccounted) };
                    }
                }
                Row::More if holding => return Ok(Step::Full),
                Row::More => self.fill(context)?,
                Row::Unterminated => return Ok(Step::Unterminated { start }),
            }
        }
    }
}

/// Counts `\n`, `\r\n`, and lone `\r` line endings in `bytes`, given whether
/// the preceding byte was `\r`.
pub(crate) fn count_lines_in(bytes: &[u8], mut cr: bool) -> (u64, bool) {
    let mut lines = 0_u64;
    for &b in bytes {
        lines += u64::from(b == b'\r' || (b == b'\n' && !cr));
        cr = b == b'\r';
    }
    (lines, cr)
}
