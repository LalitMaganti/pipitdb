//! `ColumnView`: a range of rows over a column's buffers.

#![allow(unsafe_code)]

use crate::containers::{BitSlice, SmallVec};
use alloc::borrow::Cow;
use core::cell::Cell;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr::NonNull;

use crate::allocator::AllocError;
use crate::buffer::{Buffer, Primitive, Unwritten};
use crate::context::Context;
use crate::env::MemoryKind;
use crate::row_batch::BATCH_ROWS_MAX;
use crate::row_indices::RowIndices;
use crate::selection::Selection;

/// A set of the forms a column may come in: what a plan lets a producer
/// make a column in, and what a consumer takes it in. Every producer can
/// make flat columns and every consumer takes them, so every set a plan
/// gives holds `FLAT`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Forms(u8);

impl Forms {
    /// Row `i` is value `i`.
    pub const FLAT: Forms = Forms(1);
    /// Not read yet: read when loaded, for the rows still kept.
    pub const LAZY: Forms = Forms(2);
    /// Every row the same value.
    pub const CONSTANT: Forms = Forms(4);
    /// Each row an index into a column of values.
    pub const DICTIONARY: Forms = Forms(8);
    /// Each row's value its own number, from a first: an id column, stored
    /// as nothing.
    pub const SEQUENCE: Forms = Forms(16);

    /// Whether every form in `other` is in this.
    pub fn contains(self, other: Forms) -> bool {
        self.0 & other.0 == other.0
    }

    /// The forms in this or `other`, as `|` gives, for constants.
    pub const fn union(self, other: Forms) -> Forms {
        Forms(self.0 | other.0)
    }
}

impl core::ops::BitOr for Forms {
    type Output = Forms;

    fn bitor(self, other: Forms) -> Forms {
        self.union(other)
    }
}

impl core::ops::BitAnd for Forms {
    type Output = Forms;

    fn bitand(self, other: Forms) -> Forms {
        Forms(self.0 & other.0)
    }
}

/// A column's type. Strings are bytes, as stored: usually UTF-8 text, but
/// not checked to be, as nothing reads them as text. They're compared,
/// hashed and grouped byte by byte; what shows them to people decides what
/// to do with bytes that aren't UTF-8.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    Int64,
    Float64,
    String,
}

impl DataType {
    /// How many bytes a value takes: a word, or for a string, a view: where
    /// its bytes start, and how many there are.
    pub fn width_bytes(self) -> usize {
        match self {
            DataType::Int64 | DataType::Float64 | DataType::String => 8,
        }
    }

    /// Whether a column's values are views into a buffer of bytes.
    pub fn has_bytes(self) -> bool {
        matches!(self, DataType::String)
    }
}

/// The least and greatest values of a column of integers, so operators can
/// pick narrower arithmetic.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Bounds {
    pub min: i64,
    pub max: i64,
}

impl Bounds {
    /// How many integers lie within them.
    pub fn count(self) -> u64 {
        self.max.abs_diff(self.min).saturating_add(1)
    }
}

/// Rows of values in Arrow's layout: values, and an optional validity bitmap
/// with one bit per value, set if it isn't null. As DuckDB's vectors, rows
/// map to values in one of three forms: each to its own (flat), all to one
/// (constant), or each through an index (dictionary). Or the values aren't
/// read yet (lazy): a handle says where they are, for whoever wrote it to
/// load them.
///
/// It's a handle, small to move: the buffers and what they hold are in a
/// header it shares with its clones and slices.
///
/// A view in a batch has the batch's rows, at most `BATCH_ROWS_MAX`. One an
/// integration keeps for itself, such as a chunk's dictionary, may have more.
#[derive(Clone)]
pub struct ColumnView {
    /// A `Header`, written in it.
    header: Buffer,
    /// Where the view's rows start among the header's.
    start: u32,
    /// How many rows the view has.
    row_count: u32,
}

/// A column's buffers and what they hold, shared by its views. Its values
/// are `len` of `values`, and of `bytes` and `validity` if any, from
/// `value_start`. A flat header's rows are its values, a dictionary one's its
/// `indices`, and a constant or lazy one's as many as its views say. A lazy
/// header's `values` hold its handle, `len` bytes of it.
struct Header {
    data_type: DataType,
    kind: Kind,
    values: Buffer,
    bytes: Option<Buffer>,
    validity: Option<Buffer>,
    indices: Option<Buffer>,
    value_start: u32,
    len: u32,
    bounds: Cell<Bounds>,
}

/// A flat view, with where its values are, flat enough to read in a loop
/// as Perfetto's `GatherSource`: row `row` is the word at `row` and the bit
/// at `row`.
///
/// Each word is an integer, a float's bits, or a string's word into `bytes`.
/// It keeps the view, so the buffers its pointers are into stay alive, and
/// they aren't written once shared. Their bytes don't move with it. Each
/// is a cache line, so finding one is a shift and reading one a line.
#[repr(align(64))]
pub(crate) struct GatherSource {
    view: ColumnView,
    words: NonNull<[i64; BATCH_ROWS_MAX as usize]>,
    validity: Option<NonNull<[u8; BATCH_ROWS_MAX as usize / 8]>>,
    bytes: NonNull<[u8]>,
}

impl GatherSource {
    /// `view`'s, which must `fit`.
    pub(crate) fn of(view: &ColumnView) -> GatherSource {
        check!(GatherSource::fits(view));
        let header = view.header();
        let start = (header.value_start + view.start) as usize;
        let at = |buffer: &Buffer, at: usize| buffer.as_ptr::<u8>().wrapping_add(at).cast_mut();
        let validity = header.validity.as_ref().map(|bits| at(bits, start / 8));
        let bytes = header.bytes.as_ref().map_or(&[][..], Buffer::as_slice::<u8>);
        let Some(words) = NonNull::new(at(&header.values, start * 8)) else { failed!() };
        GatherSource {
            view: view.clone(),
            words: words.cast(),
            validity: validity.and_then(NonNull::new).map(NonNull::cast),
            bytes: NonNull::from(bytes),
        }
    }

    /// Whether `view` has a batch's worth of words and of bits from its
    /// first, its first bit the first of a byte.
    #[inline(never)]
    pub(crate) fn fits(view: &ColumnView) -> bool {
        let header = view.header();
        let start = (header.value_start + view.start) as usize;
        let rows = BATCH_ROWS_MAX as usize;
        header.values.size_bytes() >= (start + rows) * 8
            && header.validity.as_ref().is_none_or(|bits| {
                start.is_multiple_of(8) && bits.size_bytes() >= (start + rows) / 8
            })
    }

    pub(crate) fn view(&self) -> &ColumnView {
        &self.view
    }

    /// What a string column's words are into, or none.
    pub(crate) fn bytes(&self) -> Option<&Buffer> {
        self.view.header().bytes.as_ref()
    }

    /// The word of row `row`, a row of a batch.
    #[inline]
    pub(crate) fn word(&self, row: u32) -> i64 {
        // SAFETY: made from the view's words, which it keeps alive.
        let words = unsafe { self.words.as_ref() };
        *at!(words, row as usize % BATCH_ROWS_MAX as usize)
    }

    /// Whether row `row`, a row of a batch, isn't null.
    #[inline]
    pub(crate) fn is_valid(&self, row: u32) -> bool {
        let row = row as usize % BATCH_ROWS_MAX as usize;
        self.validity.is_none_or(|bits| {
            // SAFETY: made from the view's validity, which it keeps alive.
            let bits = unsafe { bits.as_ref() };
            BitSlice::of(bits).get(row)
        })
    }

    /// The string at `word` of a string column's bytes.
    #[inline]
    pub(crate) fn string(&self, word: u64) -> &[u8] {
        // SAFETY: made from the view's bytes, which it keeps alive, and
        // `word` is one of its words, valid when it was made.
        unsafe { string_at(self.bytes.as_ref(), word) }
    }

    /// As `string`, as a `StringRef`.
    #[inline]
    pub(crate) fn string_ref(&self, word: u64) -> StringRef<'_> {
        #[expect(clippy::cast_possible_truncation, reason = "an offset is its low half")]
        let at = word as u32 as usize;
        // SAFETY: `word` is one of the view's, so its length is at `at`, in
        // the bytes.
        let length = unsafe { self.bytes.cast::<u8>().add(at) };
        StringRef { length, bytes: PhantomData }
    }
}

/// A string of a column, as where its length is, its bytes after it: a
/// word, where the slice it reads as is two.
#[derive(Clone, Copy)]
pub(crate) struct StringRef<'a> {
    length: NonNull<u8>,
    bytes: PhantomData<&'a [u8]>,
}

impl<'a> StringRef<'a> {
    #[inline]
    pub(crate) fn get(self) -> &'a [u8] {
        // SAFETY: `string_ref` made it from a valid word of a column that
        // outlives `'a`: its length, then that many bytes.
        unsafe {
            let length = self.length.cast::<[u8; 4]>().read_unaligned();
            core::slice::from_raw_parts(
                self.length.as_ptr().add(4),
                u32::from_le_bytes(length) as usize,
            )
        }
    }
}

/// Each is its bit in `Forms`.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Kind {
    Flat = Forms::FLAT.0,
    Lazy = Forms::LAZY.0,
    Constant = Forms::CONSTANT.0,
    Dictionary = Forms::DICTIONARY.0,
    Sequence = Forms::SEQUENCE.0,
}

/// Bounds no value is within, for when they aren't known.
const UNKNOWN: Bounds = Bounds { min: 1, max: 0 };

/// How a column's rows map to its `values`.
#[derive(Clone, Copy)]
pub enum Form<'a> {
    /// Row `i` is value `i`.
    Flat,
    /// Every row is value 0.
    Constant,
    /// Row `i` is value `indices[i]`.
    Dictionary(&'a [u32]),
    /// Row `i` is the integer `first + i`, with no values.
    Sequence(i64),
}

/// The values a column's rows map to.
#[derive(Clone, Copy)]
pub struct Values<'a> {
    header: &'a Header,
    start: u32,
    len: u32,
}

impl ColumnView {
    /// A flat view of every value in `values`.
    pub fn new(
        context: &mut Context,
        data_type: DataType,
        values: Buffer,
        validity: Option<Buffer>,
    ) -> Result<ColumnView, AllocError> {
        check!(!data_type.has_bytes());
        check!(values.size_bytes().is_multiple_of(data_type.width_bytes()));
        let Ok(len) = u32::try_from(values.size_bytes() / data_type.width_bytes()) else {
            failed!();
        };
        ColumnView::flat(context, data_type, values, None, validity, len)
    }

    /// `Int64` values, each null if `None`, in buffers of their own: for
    /// tests and tools, which make columns from values they hold.
    pub fn from_int64s(
        context: &mut Context,
        values: impl ExactSizeIterator<Item = Option<i64>>,
    ) -> Result<ColumnView, AllocError> {
        let env = context.env();
        let mut words = Buffer::allocate(env, values.len() * 8)?;
        let mut bits = Buffer::allocate(env, BitSlice::<u8>::words_for(values.len()))?;
        let mut nulls = false;
        let (out, valid) = (words.as_mut_slice::<i64>(), bits.as_mut_slice::<u8>());
        for (row, value) in values.enumerate() {
            *at_mut!(out, row) = value.unwrap_or(0);
            BitSlice::of_mut(&mut *valid).set_if(row, value.is_some());
            nulls |= value.is_none();
        }
        ColumnView::new(context, DataType::Int64, words, nulls.then_some(bits))
    }

    /// Strings as words: value `i` is the string at `words[i]` of `bytes`, a
    /// 4-byte little-endian length and then that many bytes, as a Parquet
    /// page holds them. The strings needn't be in order or next to each
    /// other, so they can stay where they were read, between other bytes. A
    /// null's word is that of a string too, such as an empty one. Each word
    /// is checked, so strings are read without checks.
    pub fn strings(
        context: &mut Context,
        words: Buffer,
        bytes: Buffer,
        validity: Option<Buffer>,
    ) -> Result<ColumnView, AllocError> {
        check!(strings_valid(words.as_slice(), bytes.as_slice()));
        // SAFETY: each word was checked just above.
        unsafe { ColumnView::strings_unchecked(context, words, bytes, validity) }
    }

    /// As `strings`, for words already known to be valid, as whoever wrote
    /// them checked or made them so.
    ///
    /// # Safety
    ///
    /// Each word's low half, a null's too, must be where a 4-byte
    /// little-endian length is in `bytes`, followed by that many bytes, all
    /// in `bytes`: strings are read without checks.
    pub unsafe fn strings_unchecked(
        context: &mut Context,
        words: Buffer,
        bytes: Buffer,
        validity: Option<Buffer>,
    ) -> Result<ColumnView, AllocError> {
        check!(words.size_bytes().is_multiple_of(8));
        let Ok(len) = u32::try_from(words.size_bytes() / 8) else {
            failed!();
        };
        ColumnView::flat(context, DataType::String, words, Some(bytes), validity, len)
    }

    /// `count` strings, string `i` being `string(i)`, null if `None`, in
    /// buffers of their own from `context`.
    pub fn from_strings<'s>(
        context: &mut Context,
        count: usize,
        string: impl Fn(usize) -> Option<&'s [u8]>,
    ) -> Result<ColumnView, AllocError> {
        let mut bits = context.small::<u8>(BitSlice::<u8>::words_for(count))?;
        bits.fill(0);
        let mut nulls = false;
        for i in 0..count {
            let value = string(i).is_some();
            BitSlice::of_mut(bits.written_mut()).set_if(i, value);
            nulls |= !value;
        }
        let built = string_buffers(context, count, |i| string(i).unwrap_or_default())?;
        ColumnView::built_strings(context, built, nulls.then(|| bits.finish()))
    }

    /// The strings `string_buffers` or `PlainStrings` built.
    pub fn built_strings(
        context: &mut Context,
        Built(words, bytes): Built,
        validity: Option<Buffer>,
    ) -> Result<ColumnView, AllocError> {
        // SAFETY: only `string_buffers` and `PlainStrings` make a `Built`, and
        // each makes every word where its string is.
        unsafe { ColumnView::strings_unchecked(context, words, bytes, validity) }
    }

    /// `rows` rows of `text`, each a word of one copy of it.
    pub(crate) fn repeated_string(
        context: &mut Context,
        rows: usize,
        text: &[u8],
        validity: Option<Buffer>,
    ) -> Result<ColumnView, AllocError> {
        let Ok(len) = u32::try_from(text.len()) else { return Err(AllocError) };
        let mut bytes = context.bytes::<u8>(4 + text.len())?;
        bytes.extend_from_slice(&len.to_le_bytes());
        bytes.extend_from_slice(text);
        let mut words = context.values::<u64>(rows)?;
        words.fill(0);
        let (words, bytes) = (words.finish(), bytes.finish());
        // SAFETY: every word is 0, where the string just written is.
        unsafe { ColumnView::strings_unchecked(context, words, bytes, validity) }
    }

    fn flat(
        context: &mut Context,
        data_type: DataType,
        values: Buffer,
        bytes: Option<Buffer>,
        validity: Option<Buffer>,
        len: u32,
    ) -> Result<ColumnView, AllocError> {
        if let Some(validity) = &validity {
            check!(validity.size_bytes() >= BitSlice::<u8>::words_for(len as usize));
        }
        let (indices, bounds) = (None, Cell::new(UNKNOWN));
        let kind = Kind::Flat;
        let header = Header {
            data_type,
            kind,
            values,
            bytes,
            validity,
            indices,
            value_start: 0,
            len,
            bounds,
        };
        ColumnView::with_header(context, header, len)
    }

    /// `row_count` rows of the one value of `value`, a flat view.
    pub fn constant(
        context: &mut Context,
        value: &ColumnView,
        row_count: u32,
    ) -> Result<ColumnView, AllocError> {
        check!(value.header().kind == Kind::Flat && value.row_count == 1);
        let header = Header { kind: Kind::Constant, len: 1, ..value.shared(None) };
        ColumnView::with_header(context, header, row_count)
    }

    /// A row for each of `indices`, a `u32` each, into the values of
    /// `dictionary`, a flat view.
    pub fn dictionary(
        context: &mut Context,
        dictionary: &ColumnView,
        indices: Buffer,
    ) -> Result<ColumnView, AllocError> {
        check!(dictionary.header().kind == Kind::Flat);
        let Ok(row_count) = u32::try_from(indices.size_bytes() / 4) else {
            failed!();
        };
        // Each index is checked when it's read.
        let header = Header { kind: Kind::Dictionary, ..dictionary.shared(Some(indices)) };
        ColumnView::with_header(context, header, row_count)
    }

    /// `row_count` integers from `first`, one more each row, such as ids:
    /// with no values, so they cost nothing to read, and their bounds known.
    pub fn sequence(
        context: &mut Context,
        first: i64,
        row_count: u32,
    ) -> Result<ColumnView, AllocError> {
        let mut values = context.small::<i64>(1)?;
        values.push(first);
        let values = values.finish();
        let last = first.checked_add(i64::from(row_count) - 1);
        let bounds = match last {
            Some(last) if row_count > 0 => Bounds { min: first, max: last },
            _ => UNKNOWN,
        };
        let header = Header {
            data_type: DataType::Int64,
            kind: Kind::Sequence,
            values,
            bytes: None,
            validity: None,
            indices: None,
            value_start: 0,
            len: row_count,
            bounds: Cell::new(bounds),
        };
        ColumnView::with_header(context, header, row_count)
    }

    /// `row_count` rows of `data_type` whose values aren't read yet: a copy
    /// of `handle`, which says where they are, for whoever wrote it to load
    /// them.
    pub fn lazy(
        context: &mut Context,
        data_type: DataType,
        handle: &[u8],
        row_count: u32,
    ) -> Result<ColumnView, AllocError> {
        let Ok(len) = u32::try_from(handle.len()) else { return Err(AllocError) };
        let mut values = context.small::<u8>(handle.len())?;
        values.extend_from_slice(handle);
        let values = values.finish();
        let header = Header {
            data_type,
            kind: Kind::Lazy,
            values,
            bytes: None,
            validity: None,
            indices: None,
            value_start: 0,
            len,
            bounds: Cell::new(UNKNOWN),
        };
        ColumnView::with_header(context, header, row_count)
    }

    /// Whether the view's values aren't read yet. Nothing but loading them
    /// reads a lazy view.
    pub fn is_lazy(&self) -> bool {
        self.header().kind == Kind::Lazy
    }

    /// A lazy view's handle, and where its rows start among the handle's.
    pub fn handle(&self) -> (&[u8], u32) {
        let header = self.header();
        check!(header.kind == Kind::Lazy);
        (header.values.as_slice::<u8>(), self.start)
    }

    /// A header for a new view of this one's values: those of its rows, for
    /// a flat one, or all of them.
    fn shared(&self, indices: Option<Buffer>) -> Header {
        let header = self.header();
        let values = self.values();
        Header {
            data_type: header.data_type,
            kind: header.kind,
            values: header.values.clone(),
            bytes: header.bytes.clone(),
            validity: header.validity.clone(),
            indices,
            value_start: values.start,
            len: values.len,
            bounds: Cell::new(header.bounds.get()),
        }
    }

    /// A view of all `row_count` rows of `header`, written into a column
    /// buffer.
    fn with_header(
        context: &mut Context,
        header: Header,
        row_count: u32,
    ) -> Result<ColumnView, AllocError> {
        // SAFETY: a header is written in it just below, and its bytes are
        // never read as such.
        let mut block = unsafe {
            Buffer::allocate_uninit(context.env(), MemoryKind::Small, size_of::<Header>())?
        };
        // SAFETY: the block is the size of a `Header`, aligned for any, and
        // only this view has it.
        unsafe { block.as_mut_non_null().cast::<Header>().write(header) };
        Ok(ColumnView { header: block, start: 0, row_count })
    }

    fn header(&self) -> &Header {
        // SAFETY: a `Header` was written in the block when the view was made,
        // and is dropped only with the last view.
        unsafe { header_in(&self.header).as_ref() }
    }

    /// This view, said to have every value that isn't null within `bounds`,
    /// which whoever says so must be sure of. Views made from it keep them.
    pub fn with_bounds(self, bounds: Bounds) -> ColumnView {
        check!(self.data_type() == DataType::Int64 && bounds.min <= bounds.max);
        check!(!self.is_lazy());
        self.header().bounds.set(bounds);
        self
    }

    /// Bounds every value that isn't null is within, if known.
    pub fn bounds(&self) -> Option<Bounds> {
        let bounds = self.header().bounds.get();
        (bounds.min <= bounds.max).then_some(bounds)
    }

    /// How rows map to `values`.
    pub fn form(&self) -> Form<'_> {
        let header = self.header();
        match header.kind {
            Kind::Flat => Form::Flat,
            Kind::Constant => Form::Constant,
            Kind::Dictionary => {
                let Some(indices) = &header.indices else { failed!() };
                let start = self.start as usize;
                Form::Dictionary(at!(
                    indices.as_slice::<u32>(),
                    start..start + self.row_count as usize
                ))
            }
            Kind::Sequence => {
                let first = *at!(header.values.as_slice::<i64>(), 0);
                Form::Sequence(first.wrapping_add(i64::from(self.start)))
            }
            Kind::Lazy => failed!(),
        }
    }

    /// The values rows map to: for a flat view, its rows' own. A sequence
    /// has none.
    pub fn values(&self) -> Values<'_> {
        let header = self.header();
        match header.kind {
            Kind::Flat => {
                Values { header, start: header.value_start + self.start, len: self.row_count }
            }
            Kind::Constant | Kind::Dictionary => {
                Values { header, start: header.value_start, len: header.len }
            }
            Kind::Lazy | Kind::Sequence => failed!(),
        }
    }

    /// Makes this view one of `forms`, which holds `FLAT`: as it is if its
    /// form is one, or else flat, copying values. A lazy view can't be made
    /// flat without loading, so `forms` must hold `LAZY` for it.
    #[inline]
    pub fn make_in(&mut self, context: &mut Context, forms: Forms) -> Result<(), AllocError> {
        if !self.is_in(forms) {
            *self = self.flatten(context)?;
        }
        Ok(())
    }

    /// This view in one of `forms`, which holds `FLAT`: itself if its form is
    /// one, or else a flat copy. For a reader that must take a form the core
    /// couldn't rule out ahead.
    #[inline]
    pub fn in_forms(
        &self,
        context: &mut Context,
        forms: Forms,
    ) -> Result<Cow<'_, ColumnView>, AllocError> {
        if self.is_in(forms) {
            return Ok(Cow::Borrowed(self));
        }
        Ok(Cow::Owned(self.flatten(context)?))
    }

    /// Whether this view's values are `other`'s: the same values of the same
    /// buffer, as two batches of a dictionary column from one chunk share.
    pub fn shares_values(&self, other: &ColumnView) -> bool {
        let (mine, theirs) = (self.header(), other.header());
        core::ptr::eq(mine.values.as_ptr::<u8>(), theirs.values.as_ptr::<u8>())
            && (mine.value_start, mine.len) == (theirs.value_start, theirs.len)
    }

    /// Whether this view's form is one of `forms`.
    #[inline]
    pub fn is_in(&self, forms: Forms) -> bool {
        forms.contains(self.forms())
    }

    /// The form this view is in, as a set of one.
    pub fn forms(&self) -> Forms {
        Forms(self.header().kind as u8)
    }

    /// A flat copy of this view. Out of line, so `make_in` stays small
    /// where, as usually, the view is in a form allowed.
    #[cold]
    #[inline(never)]
    fn flatten(&self, context: &mut Context) -> Result<ColumnView, AllocError> {
        let form = self.form();
        if let Form::Sequence(first) = form {
            let mut out = context.values::<i64>(self.row_count as usize)?;
            out.extend((0..).map(|row| first.wrapping_add(row)));
            let flat = ColumnView::new(context, DataType::Int64, out.finish(), None)?;
            flat.header().bounds.set(self.header().bounds.get());
            return Ok(flat);
        }
        let index = |row: u32| match form {
            Form::Dictionary(indices) => *at!(indices, row as usize),
            Form::Flat | Form::Constant | Form::Sequence(_) => 0,
        };
        let (rows, values) = (self.row_count as usize, self.values());
        let validity = match values.validity() {
            None => None,
            Some(valid) => {
                let mut bits = context.small::<u8>(BitSlice::<u8>::words_for(rows))?;
                bits.fill(0);
                for row in 0..self.row_count {
                    let i = index(row);
                    check!(i < values.len);
                    // SAFETY: `i` is one of the values, checked just above.
                    let valid = unsafe { valid.is_valid_unchecked(i) };
                    BitSlice::of_mut(bits.written_mut()).set_if(row as usize, valid);
                }
                Some(bits.finish())
            }
        };
        // A string is a word too: the words are gathered, and keep their
        // bytes, so no string is copied.
        let words = values.slice_of::<i64>();
        let mut out = context.values::<i64>(rows)?;
        match form {
            Form::Dictionary(indices) => out.extend_gathered(words, at!(indices, ..rows)),
            Form::Flat | Form::Constant | Form::Sequence(_) => out.fill(*at!(words, 0)),
        }
        let out = out.finish();
        if let Some(bytes) = &values.header.bytes {
            // SAFETY: each word is one of the view's, valid when it was made.
            return unsafe { ColumnView::strings_unchecked(context, out, bytes.clone(), validity) };
        }
        let flat = ColumnView::new(context, self.data_type(), out, validity)?;
        flat.header().bounds.set(self.header().bounds.get());
        Ok(flat)
    }

    /// The strings of a flat view.
    pub fn string_values(&self) -> Strings<'_> {
        self.check_flat();
        self.values().strings()
    }

    pub fn data_type(&self) -> DataType {
        self.header().data_type
    }

    pub fn row_count(&self) -> u32 {
        self.row_count
    }

    /// Rows `start..start + row_count` of this view.
    pub fn slice(&self, start: u32, row_count: u32) -> ColumnView {
        check!(start.checked_add(row_count).is_some_and(|end| end <= self.row_count));
        ColumnView { header: self.header.clone(), start: self.start + start, row_count }
    }

    /// The integers of a flat view.
    pub fn int64s(&self) -> &[i64] {
        self.check_flat();
        self.values().int64s()
    }

    /// The floats of a flat view.
    pub fn float64s(&self) -> &[f64] {
        self.check_flat();
        self.values().float64s()
    }

    /// Whether any row may be null.
    pub fn has_nulls(&self) -> bool {
        check!(!self.is_lazy());
        self.header().validity.is_some()
    }

    /// Which rows of a flat view aren't null, or `None` if none are, for
    /// reading in a loop.
    pub fn validity(&self) -> Option<Validity<'_>> {
        self.check_flat();
        self.values().validity()
    }

    /// Which of the first `rows` rows `select` keeps, all if it's empty,
    /// hold a value, bit `i` for row `i`, of any form: `None` if every row
    /// does.
    pub(crate) fn valid_rows(
        &self,
        context: &mut Context,
        select: &[u16],
        rows: usize,
    ) -> Result<Option<Buffer>, AllocError> {
        if self.values().validity().is_none() {
            return Ok(None);
        }
        let mut words = context.small::<u64>(BitSlice::<u64>::words_for(rows))?;
        words.fill(0);
        let out = BitSlice::of_mut(words.written_mut());
        let row_of = |i: usize| if select.is_empty() { i } else { usize::from(*at!(select, i)) };
        match self.form() {
            // A flat column's bits are read as they are, as most are.
            Form::Flat => {
                let Some(validity) = self.validity() else { failed!() };
                for i in 0..rows {
                    out.set_if(i, validity.is_valid(row_of(i)));
                }
            }
            _ => {
                for i in 0..rows {
                    #[expect(clippy::cast_possible_truncation, reason = "a batch's row")]
                    out.set_if(i, !self.is_null(row_of(i) as u32));
                }
            }
        }
        Ok(Some(words.finish()))
    }

    pub fn is_null(&self, row: u32) -> bool {
        check!(row < self.row_count);
        let value = match self.form() {
            Form::Flat => row,
            Form::Constant => 0,
            Form::Dictionary(indices) => *at!(indices, row as usize),
            Form::Sequence(_) => return false,
        };
        self.values().is_null(value)
    }

    fn check_flat(&self) {
        check!(self.header().kind == Kind::Flat);
    }
}

impl Drop for ColumnView {
    fn drop(&mut self) {
        if self.header.is_unique() {
            // SAFETY: this is the header's last view, so its fields are
            // dropped once, before its block is let go.
            unsafe { core::ptr::drop_in_place(header_in(&self.header).as_ptr()) }
        }
    }
}

/// Where the `Header` in `block` is: buffers are aligned for any.
fn header_in(block: &Buffer) -> NonNull<Header> {
    block.as_non_null().cast()
}

impl<'a> Values<'a> {
    pub fn len(self) -> u32 {
        self.len
    }

    pub fn is_empty(self) -> bool {
        self.len == 0
    }

    pub fn int64s(self) -> &'a [i64] {
        check!(self.header.data_type == DataType::Int64);
        self.slice_of()
    }

    pub fn float64s(self) -> &'a [f64] {
        check!(self.header.data_type == DataType::Float64);
        self.slice_of()
    }

    /// The values of a column of integers or floats, as words: integers, or
    /// floats' bits.
    pub(crate) fn words(self) -> &'a [i64] {
        check!(!self.header.data_type.has_bytes());
        self.slice_of()
    }

    pub fn strings(self) -> Strings<'a> {
        check!(self.header.data_type == DataType::String);
        let Some(bytes) = &self.header.bytes else { failed!() };
        Strings { words: self.slice_of::<u64>(), bytes: bytes.as_slice() }
    }

    /// Which values aren't null, or `None` if none are, for reading in a loop.
    pub fn validity(self) -> Option<Validity<'a>> {
        let bits = self.header.validity.as_ref()?.as_slice::<u8>();
        Some(Validity { bits, start: self.start, row_count: self.len })
    }

    pub fn is_null(self, value: u32) -> bool {
        check!(value < self.len);
        let Some(validity) = &self.header.validity else { return false };
        let bit = (self.start + value) as usize;
        !BitSlice::of(validity.as_slice::<u8>()).get(bit)
    }

    fn slice_of<T: Primitive>(self) -> &'a [T] {
        let width = self.header.data_type.width_bytes() / size_of::<T>();
        let (start, len) = (self.start as usize * width, self.len as usize * width);
        at!(self.header.values.as_slice::<T>(), start..start + len)
    }
}

/// A string column's values: words into bytes, each where a string's length
/// is, its bytes after it.
#[derive(Clone, Copy)]
pub struct Strings<'a> {
    /// Where each value's length is in `bytes`, in its low half.
    words: &'a [u64],
    /// What the words are into.
    bytes: &'a [u8],
}

impl<'a> Strings<'a> {
    pub fn len(self) -> usize {
        self.words.len()
    }

    pub fn is_empty(self) -> bool {
        self.words.is_empty()
    }

    /// The length of string `row`.
    #[inline]
    pub fn len_of(self, row: usize) -> usize {
        // SAFETY: the column's words were valid when it was made.
        unsafe { length_at(self.bytes, *at!(self.words, row)) }
    }

    /// Narrows `selection` to the rows whose string `keep` is true for:
    /// checked once that the words cover every row it can keep, so each
    /// row's string is read without checking.
    #[inline]
    pub fn retain(self, selection: &mut Selection, mut keep: impl FnMut(&[u8]) -> bool) {
        // SAFETY: each word is one of the column's, valid when it was made.
        selection.retain_cells(self.words, |word| keep(unsafe { string_at(self.bytes, word) }));
    }

    #[inline]
    pub fn get(self, row: usize) -> &'a [u8] {
        // SAFETY: the column's words were valid when it was made.
        unsafe { string_at(self.bytes, *at!(self.words, row)) }
    }

    /// What the strings are in.
    pub fn bytes(self) -> &'a [u8] {
        self.bytes
    }
}

/// The length of the string at `word` of `bytes`, unchecked, as filters
/// read many.
///
/// # Safety
///
/// `word` must be valid, as `ColumnView::strings_unchecked` says.
#[inline]
unsafe fn length_at(bytes: &[u8], word: u64) -> usize {
    #[expect(clippy::cast_possible_truncation, reason = "an offset is its low half")]
    let at = word as u32 as usize;
    // SAFETY: the 4 bytes from `at` are in `bytes`, as the caller promises.
    let length = unsafe { bytes.as_ptr().add(at).cast::<[u8; 4]>().read_unaligned() };
    u32::from_le_bytes(length) as usize
}

/// Whether each of `words` is where a string is in `bytes`, its length and
/// then its bytes, with nothing in its high half, as strings are read
/// without checks.
pub fn strings_valid(words: &[u64], bytes: &[u8]) -> bool {
    words.iter().all(|&word| {
        let Ok(at) = u32::try_from(word) else { return false };
        let at = at as usize;
        let Some(&length) = bytes.get(at..).and_then(<[u8]>::first_chunk::<4>) else {
            return false;
        };
        let end = (at + 4).checked_add(u32::from_le_bytes(length) as usize);
        end.is_some_and(|end| end <= bytes.len())
    })
}

/// A column packed a row at a time into a batch's worth of words: values,
/// or a string column's strings, each written as its length then its
/// bytes, after an empty string at 0 that empty strings point to: valid by
/// how they're written, as only this writes them.
pub(crate) struct Packed {
    /// A word for each row so far: its value, or where its string's length
    /// is in `bytes`.
    words: Unwritten<i64>,
    /// For a string column, the empty string, then each string's length and
    /// bytes.
    bytes: Option<SmallVec<u8>>,
}

impl Packed {
    pub(crate) fn new(context: &mut Context, strings: bool) -> Result<Packed, AllocError> {
        let words = context.values::<i64>(BATCH_ROWS_MAX as usize)?;
        let mut bytes = None;
        if strings {
            let empty = bytes.insert(SmallVec::new(context.env(), 1 << 31)?);
            empty.extend_from_slice(&[0; 4])?;
        }
        Ok(Packed { words, bytes })
    }

    /// Adds row `row` of `values`, whose words are `words` unless they're
    /// strings, empty if not `valid`: out of memory if a string's offset or
    /// length is past 32 bits.
    pub(crate) fn push(
        &mut self,
        (values, words): (Values, &[i64]),
        row: u32,
        valid: bool,
    ) -> Result<(), AllocError> {
        let Some(bytes) = &mut self.bytes else {
            self.words.push(*at!(words, row as usize));
            return Ok(());
        };
        let string = if valid { values.strings().get(row as usize) } else { &[] };
        if string.is_empty() {
            self.words.push(0);
            return Ok(());
        }
        let (Ok(at), Ok(len)) = (u32::try_from(bytes.len()), u32::try_from(string.len())) else {
            return Err(AllocError);
        };
        bytes.extend_from_slice(&len.to_le_bytes())?;
        bytes.extend_from_slice(string)?;
        self.words.push(i64::from(at));
        Ok(())
    }

    /// The rows, as a column of `data_type` of a batch's rows, those after
    /// the rows added zero or empty, with `validity`.
    pub(crate) fn finish(
        mut self,
        context: &mut Context,
        data_type: DataType,
        validity: Option<Buffer>,
    ) -> Result<ColumnView, AllocError> {
        self.words.fill_zeroed();
        let words = self.words.finish();
        let Some(packed) = self.bytes else {
            return ColumnView::new(context, data_type, words, validity);
        };
        let mut bytes = context.bytes::<u8>(packed.len())?;
        bytes.extend_from_slice(&packed);
        // SAFETY: each word is where a string's length and that many bytes
        // were written, or the empty string's at 0, as only this writes them.
        unsafe { ColumnView::strings_unchecked(context, words, bytes.finish(), validity) }
    }
}

/// A string column of `rows` rows sharing `source`'s bytes: each of
/// `kept`'s rows the string at its row of `source`, `rows_in` in `kept`'s
/// order, and the others the first of those. `kept` mustn't be empty. Its
/// words are `source`'s, so valid.
pub(crate) fn shared_strings<I: Iterator<Item = u32>>(
    context: &mut Context,
    source: &GatherSource,
    (rows, kept): (usize, &RowIndices),
    rows_in: impl Fn() -> I,
    validity: Option<Buffer>,
) -> Result<ColumnView, AllocError> {
    let Some(bytes) = source.bytes() else { failed!() };
    let word = |row| source.word(row);
    let Some(first) = rows_in().next() else { failed!() };
    let mut words = context.values::<i64>(rows)?;
    words.fill(word(first));
    let mut words = words.finish();
    kept.scatter(at_mut!(words.as_mut_slice::<i64>(), ..rows), rows_in().map(word));
    // SAFETY: every word is one of `source`'s, valid when its column was
    // made.
    unsafe { ColumnView::strings_unchecked(context, words, bytes.clone(), validity) }
}

/// A string column of `rows` rows: each of `kept`'s rows its string of
/// `strings`, in `kept`'s order, copied, and the others empty. `total` is
/// how many bytes they take, each after its 4-byte length, with 4 for the
/// empty string, at most 32 bits'.
pub(crate) fn copied_strings<'s, I: Iterator<Item = &'s [u8]>>(
    context: &mut Context,
    (rows, kept): (usize, &RowIndices),
    (strings, total): (impl Fn() -> I, u32),
    validity: Option<Buffer>,
) -> Result<ColumnView, AllocError> {
    let mut bytes = context.bytes::<u8>(total as usize)?;
    bytes.extend_from_slice(&[0; 4]);
    let mut words = zeroed(context, rows)?;
    let at = strings().map(|string| {
        let at = bytes.written().len();
        let (Ok(at32), Ok(len)) = (u32::try_from(at), u32::try_from(string.len())) else {
            failed!()
        };
        bytes.extend_from_slice(&len.to_le_bytes());
        bytes.extend_from_slice(string);
        i64::from(at32)
    });
    kept.scatter(at_mut!(words.as_mut_slice::<i64>(), ..rows), at);
    // SAFETY: each word is where a string's length and that many bytes
    // were just written, or the empty string's, at 0.
    unsafe { ColumnView::strings_unchecked(context, words, bytes.finish(), validity) }
}

/// The words of `column` at the rows `select` keeps: all of them if it's
/// empty, or else a copy, in `copy`.
pub(crate) fn gathered<'a>(
    context: &mut Context,
    select: &[u16],
    column: &'a [i64],
    copy: &'a mut Option<Buffer>,
) -> Result<&'a [i64], AllocError> {
    if select.is_empty() {
        return Ok(column);
    }
    let mut words = context.values::<i64>(select.len())?;
    words.extend(select.iter().map(|&row| *at!(column, usize::from(row))));
    Ok(copy.insert(words.finish()).as_slice())
}

/// `len` words, zeroed.
#[inline(never)]
pub(crate) fn zeroed(context: &mut Context, len: usize) -> Result<Buffer, AllocError> {
    let mut values = context.values::<i64>(len)?;
    values.fill_zeroed();
    Ok(values.finish())
}

/// Builds a string column a string at a time, each written as its length
/// then its bytes, after an empty string at 0 that empty strings and nulls
/// point to: its words are valid by how they're written, so it's read
/// without checks, and no caller need promise it.
pub struct StringsBuilder {
    /// A word for each string so far: where its length is in `bytes`.
    words: Unwritten<u64>,
    /// The empty string, then each string's length and bytes.
    bytes: Unwritten<u8>,
}

impl StringsBuilder {
    /// Room for `count` strings and `bytes` bytes of them, counting 4 for
    /// each string's length, and 4 for the empty string.
    pub fn new(context: &mut Context, count: usize, bytes: usize) -> Result<Self, AllocError> {
        let words = if count > BATCH_ROWS_MAX as usize {
            context.bytes::<u64>(count)?
        } else {
            context.values::<u64>(count)?
        };
        let mut bytes = context.bytes::<u8>(bytes)?;
        bytes.extend_from_slice(&[0; 4]);
        Ok(StringsBuilder { words, bytes })
    }

    /// Adds the empty string, as a null's is.
    #[inline]
    pub fn push_empty(&mut self) {
        self.words.push(0);
    }

    /// Adds `string`.
    #[inline]
    pub fn push(&mut self, string: &[u8]) {
        self.push_with(|room| at_mut!(room, ..string.len()).write_copy_of_slice(string));
    }

    /// Adds the string of `bytes`, written as they come.
    #[inline]
    pub fn push_iter(&mut self, bytes: impl Iterator<Item = u8>) {
        let at = self.bytes.written().len();
        self.bytes.extend_from_slice(&[0; 4]);
        self.bytes.extend(bytes);
        self.write_length(at);
    }

    /// Writes the length of the string at `at`, its bytes written.
    #[inline]
    fn write_length(&mut self, at: usize) {
        let len = self.bytes.written().len() - at - 4;
        // Words have nothing in their high half, as `strings_valid` says.
        let (Ok(len32), Ok(at32)) = (u32::try_from(len), u32::try_from(at)) else { failed!() };
        at_mut!(self.bytes.written_mut(), at..at + 4).copy_from_slice(&len32.to_le_bytes());
        self.words.push(u64::from(at32));
    }

    /// Adds the string `write` writes in place, in the room after the
    /// strings so far, as `Unwritten::write_in_place` lets it.
    #[inline]
    pub fn push_with(
        &mut self,
        write: impl for<'a> FnOnce(&'a mut [MaybeUninit<u8>]) -> &'a mut [u8],
    ) {
        let at = self.bytes.written().len();
        // Its length, written once its bytes are.
        self.bytes.extend_from_slice(&[0; 4]);
        self.bytes.write_in_place(write);
        self.write_length(at);
    }

    /// The column, with `validity`, once every string is added. Bytes room
    /// was made for and not used are zeroed, so every byte is written.
    pub fn finish(
        mut self,
        context: &mut Context,
        validity: Option<Buffer>,
    ) -> Result<ColumnView, AllocError> {
        self.bytes.fill(0);
        let (words, bytes) = (self.words.finish(), self.bytes.finish());
        // SAFETY: each word is where a string's length and that many bytes
        // were written, or the empty string's at 0, as only this writes them.
        unsafe { ColumnView::strings_unchecked(context, words, bytes, validity) }
    }
}

/// Words, and the bytes where each one's string is, as `string_buffers`
/// or `PlainStrings` makes them: valid, so read without checks.
#[derive(Clone)]
pub struct Built(Buffer, Buffer);

/// Finds the words of strings already in bytes one after another, each its
/// length and then its bytes, as Parquet's plain encoding lays them out:
/// each word is checked as it's found, so they're valid by how they're
/// found, and the strings are read where they are.
pub struct PlainStrings<'b> {
    /// A word for each string so far.
    words: Unwritten<u64>,
    /// The bytes the strings are in.
    bytes: &'b [u8],
}

impl<'b> PlainStrings<'b> {
    pub fn new(words: Unwritten<u64>, bytes: &'b [u8]) -> PlainStrings<'b> {
        PlainStrings { words, bytes }
    }

    /// Adds the string at `at`, and returns where the next one starts, or
    /// `None` if it isn't all in the bytes.
    #[inline]
    pub fn push(&mut self, at: usize) -> Option<usize> {
        let (length, rest) = self.bytes.get(at..)?.split_first_chunk::<4>()?;
        let len = u32::from_le_bytes(*length) as usize;
        if len > rest.len() || at > u32::MAX as usize {
            return None;
        }
        self.words.push(at as u64);
        Some(at + 4 + len)
    }

    /// The words, into `bytes`, which must be the bytes the strings were
    /// found in, once every word is added.
    pub fn finish(self, bytes: Buffer) -> Built {
        let found = bytes.as_slice::<u8>();
        check!(found.as_ptr() == self.bytes.as_ptr() && found.len() >= self.bytes.len());
        Built(self.words.finish(), bytes)
    }
}

/// The words and bytes of `count` strings, string `i` being `string(i)`, in
/// buffers from `context`. Every empty string is one, first in the bytes.
pub(crate) fn string_buffers<'s>(
    context: &mut Context,
    count: usize,
    string: impl Fn(usize) -> &'s [u8],
) -> Result<Built, AllocError> {
    let total = (0..count).fold(4, |total, i| {
        let len = string(i).len();
        total + if len == 0 { 0 } else { 4 + len }
    });
    // So no word's offset is past 32 bits.
    if u32::try_from(total).is_err() {
        return Err(AllocError);
    }
    let mut bytes = context.bytes::<u8>(total)?;
    let mut words = if count > BATCH_ROWS_MAX as usize {
        context.bytes::<u64>(count)?
    } else {
        context.values::<u64>(count)?
    };
    bytes.extend_from_slice(&[0; 4]);
    for i in 0..count {
        let value = string(i);
        if value.is_empty() {
            words.push(0);
            continue;
        }
        words.push(bytes.written().len() as u64);
        #[expect(clippy::cast_possible_truncation, reason = "below `total`")]
        bytes.extend_from_slice(&(value.len() as u32).to_le_bytes());
        bytes.extend_from_slice(value);
    }
    Ok(Built(words.finish(), bytes.finish()))
}

/// The string at `word` of `bytes`, unchecked.
///
/// # Safety
///
/// `word` must be valid, as `ColumnView::strings_unchecked` says.
#[inline]
pub(crate) unsafe fn string_at(bytes: &[u8], word: u64) -> &[u8] {
    #[expect(clippy::cast_possible_truncation, reason = "an offset is its low half")]
    let first = word as u32 as usize + 4;
    // SAFETY: the caller promises the length and the bytes after it are in
    // `bytes`.
    unsafe { core::slice::from_raw_parts(bytes.as_ptr().add(first), length_at(bytes, word)) }
}

/// A view's bitmap of the rows that aren't null.
#[derive(Clone, Copy)]
pub struct Validity<'a> {
    bits: &'a [u8],
    start: u32,
    row_count: u32,
}

impl<'a> Validity<'a> {
    pub fn row_count(self) -> u32 {
        self.row_count
    }

    /// Whether row `row` isn't null.
    #[inline]
    pub fn is_valid(self, row: usize) -> bool {
        check!(row < self.row_count as usize);
        #[expect(clippy::cast_possible_truncation, reason = "checked just above")]
        // SAFETY: checked just above.
        unsafe {
            self.is_valid_unchecked(row as u32)
        }
    }

    /// The bitmap from the byte holding the first row's bit, and which bit
    /// of it that is.
    pub(crate) fn bits(self) -> (&'a [u8], u32) {
        (at!(self.bits, self.start as usize / 8..), self.start % 8)
    }

    /// Whether `row` isn't null, without checking it's a row.
    ///
    /// # Safety
    ///
    /// `row` must be below `row_count`.
    #[inline]
    pub unsafe fn is_valid_unchecked(self, row: u32) -> bool {
        let bit = (self.start + row) as usize;
        // SAFETY: `ColumnView::new` checked the bitmap covers every row, and
        // `slice` keeps rows within it.
        unsafe { BitSlice::of(self.bits).get_unchecked(bit) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::context::Context;
    use crate::env::Env;

    /// A dictionary with a null entry, as Parquet's are, has its rows'
    /// validity.
    #[test]
    fn finds_the_valid_rows_of_a_dictionary_with_nulls() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let mut entries = Buffer::allocate(env, 16).unwrap();
        entries.as_mut_slice::<i64>().copy_from_slice(&[7, 8]);
        let mut validity = Buffer::allocate(env, 1).unwrap();
        validity.as_mut_slice::<u8>()[0] = 0b01;
        let entries =
            ColumnView::new(&mut context, DataType::Int64, entries, Some(validity)).unwrap();
        let mut indices = Buffer::allocate(env, 12).unwrap();
        indices.as_mut_slice::<u32>().copy_from_slice(&[1, 0, 0]);
        let column = ColumnView::dictionary(&mut context, &entries, indices).unwrap();
        let valid = column.valid_rows(&mut context, &[], 3).unwrap().unwrap();
        assert_eq!(valid.as_slice::<u64>()[0], 0b110);
    }

    #[test]
    fn reads_values_and_nulls() {
        let env = Env::current();
        let mut values = Buffer::allocate(env, 4 * 8).unwrap();
        values.as_mut_slice::<i64>().copy_from_slice(&[1, 2, 3, 4]);
        let mut validity = Buffer::allocate(env, 1).unwrap();
        validity.as_mut_slice::<u8>()[0] = 0b1011;

        let column =
            ColumnView::new(&mut Context::new(env, None), DataType::Int64, values, Some(validity))
                .unwrap();
        assert_eq!(column.int64s(), [1, 2, 3, 4]);
        assert!(column.is_null(2));
        assert!(!column.is_null(3));

        let slice = column.slice(1, 2);
        assert_eq!(slice.int64s(), [2, 3]);
        assert!(slice.is_null(1));
    }

    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "Int64"))]
    #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
    fn reading_the_wrong_type_panics() {
        let env = Env::current();
        let values = Buffer::allocate(env, 8).unwrap();
        ColumnView::new(&mut Context::new(env, None), DataType::Float64, values, None)
            .unwrap()
            .int64s();
    }

    /// `values`, one after another in a buffer, as strings.
    fn strings(values: &[&str]) -> ColumnView {
        let value = |i: usize| Some(values[i].as_bytes());
        ColumnView::from_strings(&mut Context::new(Env::current(), None), values.len(), value)
            .unwrap()
    }

    #[test]
    fn strings_are_bytes() {
        // Not UTF-8: a lone continuation byte, and an overlong encoding.
        let values: [&[u8]; 2] = [&[0x80], &[0xc0, 0x80]];
        let context = &mut Context::new(Env::current(), None);
        let column = ColumnView::from_strings(context, 2, |i| Some(values[i])).unwrap();
        let values = column.string_values();
        assert_eq!((values.get(0), values.get(1)), (&[0x80][..], &[0xc0, 0x80][..]));
    }

    #[test]
    fn reads_strings_and_slices_of_them() {
        let column = strings(&["ab", "", "cde", "f"]);
        let values = column.string_values();
        assert_eq!(
            (values.len(), values.get(0), values.get(1), values.get(2)),
            (4, &b"ab"[..], &b""[..], &b"cde"[..])
        );

        let sliced = column.slice(2, 2);
        let slice = sliced.string_values();
        assert_eq!((slice.get(0), slice.get(1)), (&b"cde"[..], &b"f"[..]));
    }

    /// `words` into `bytes`, as strings.
    fn words(bytes: &[u8], words: &[u64], validity: Option<u8>) -> ColumnView {
        let env = Env::current();
        let mut page = Buffer::allocate(env, bytes.len()).unwrap();
        page.as_mut_slice::<u8>().copy_from_slice(bytes);
        let mut out = Buffer::allocate(env, words.len() * 8).unwrap();
        out.as_mut_slice::<u64>().copy_from_slice(words);
        let validity = validity.map(|bits| {
            let mut buffer = Buffer::allocate(env, 1).unwrap();
            buffer.as_mut_slice::<u8>()[0] = bits;
            buffer
        });
        ColumnView::strings(&mut Context::new(env, None), out, page, validity).unwrap()
    }

    #[test]
    fn reads_string_words_and_slices_of_them() {
        // Out of order, sharing a string, between other bytes, and a null,
        // which is the empty string.
        let page = b"..\x05\0\0\0hello.\x03\0\0\0llo\0\0\0\0";
        let column = words(page, &[2, 19, 12, 2], Some(0b1101));
        let values = column.string_values();
        assert_eq!(
            (values.len(), values.get(0), values.get(1), values.get(2), values.get(3)),
            (4, &b"hello"[..], &b""[..], &b"llo"[..], &b"hello"[..])
        );
        assert!(column.is_null(1));
        let sliced = column.slice(2, 2);
        let slice = sliced.string_values();
        assert_eq!((slice.len(), slice.get(0), slice.get(1)), (2, &b"llo"[..], &b"hello"[..]));
    }

    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "has_bytes"))]
    #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
    fn strings_need_their_bytes() {
        let env = Env::current();
        let _ = ColumnView::new(
            &mut Context::new(env, None),
            DataType::String,
            Buffer::allocate(env, 8).unwrap(),
            None,
        )
        .unwrap();
    }

    fn int64s(values: &[i64], nulls: &[usize]) -> ColumnView {
        let env = Env::current();
        let mut buffer = Buffer::allocate(env, values.len() * 8).unwrap();
        buffer.as_mut_slice::<i64>().copy_from_slice(values);
        let validity = (!nulls.is_empty()).then(|| {
            let mut bits = Buffer::allocate(env, BitSlice::<u8>::words_for(values.len())).unwrap();
            bits.as_mut_slice::<u8>().fill(0xff);
            for &row in nulls {
                BitSlice::of_mut(bits.as_mut_slice::<u8>()).clear(row);
            }
            bits
        });
        ColumnView::new(&mut Context::new(env, None), DataType::Int64, buffer, validity).unwrap()
    }

    fn indices(indices: &[u32]) -> Buffer {
        let env = Env::current();
        let mut buffer = Buffer::allocate(env, indices.len() * 4).unwrap();
        buffer.as_mut_slice::<u32>().copy_from_slice(indices);
        buffer
    }

    #[test]
    fn maps_rows_to_values_in_each_form() {
        let env = Env::current();
        let mut context = crate::context::Context::new(env, None);
        // A dictionary of 10, 20 and a null, as Parquet's nulls point at one.
        let bounds = Bounds { min: 10, max: 20 };
        let dictionary = int64s(&[10, 20, 0], &[2]).with_bounds(bounds);
        let column = ColumnView::dictionary(
            &mut Context::new(env, None),
            &dictionary,
            indices(&[1, 0, 2, 1, 1]),
        )
        .unwrap();
        // Bounds hold for whatever's made of a column.
        assert_eq!(column.bounds(), Some(bounds));
        assert_eq!(column.slice(1, 2).flatten(&mut context).unwrap().bounds(), Some(bounds));
        assert_eq!(
            ColumnView::constant(&mut Context::new(env, None), &dictionary.slice(0, 1), 3)
                .unwrap()
                .bounds(),
            Some(bounds)
        );
        assert!(matches!(column.form(), Form::Dictionary([1, 0, 2, 1, 1])));
        assert_eq!(column.row_count(), 5);
        assert_eq!(column.values().int64s(), [10, 20, 0]);
        assert_eq!((column.is_null(2), column.is_null(3)), (true, false));
        let flat = column.flatten(&mut context).unwrap();
        assert_eq!(flat.int64s(), [20, 10, 0, 20, 20]);
        assert_eq!((flat.is_null(2), flat.is_null(0)), (true, false));
        let sliced = column.slice(1, 3).flatten(&mut context).unwrap();
        assert_eq!(sliced.int64s(), [10, 0, 20]);

        let constant =
            ColumnView::constant(&mut Context::new(env, None), &int64s(&[7], &[]), 4).unwrap();
        assert!(matches!(constant.form(), Form::Constant));
        assert_eq!(constant.slice(1, 2).flatten(&mut context).unwrap().int64s(), [7, 7]);
        let nulls =
            ColumnView::constant(&mut Context::new(env, None), &int64s(&[0], &[0]), 3).unwrap();
        assert!((0..3).all(|row| nulls.is_null(row)));
    }

    #[test]
    fn keeps_a_lazy_views_handle() {
        let env = Env::current();
        let column =
            ColumnView::lazy(&mut Context::new(env, None), DataType::Int64, &[1, 2, 3], 10)
                .unwrap();
        assert!(column.is_lazy());
        assert_eq!(column.handle(), (&[1, 2, 3][..], 0));
        let sliced = column.slice(4, 3);
        assert_eq!((sliced.handle(), sliced.row_count()), ((&[1, 2, 3][..], 4), 3));
        assert!(!int64s(&[1], &[]).is_lazy());
    }

    #[test]
    #[should_panic(expected = "check failed")]
    fn lazy_views_have_no_values() {
        let env = Env::current();
        let column =
            ColumnView::lazy(&mut Context::new(env, None), DataType::Int64, &[1], 2).unwrap();
        let _ = column.values();
    }

    #[test]
    fn flattens_strings() {
        let env = Env::current();
        let mut context = crate::context::Context::new(env, None);
        let dictionary = strings(&["ab", "cde"]);
        let column =
            ColumnView::dictionary(&mut Context::new(env, None), &dictionary, indices(&[1, 1, 0]))
                .unwrap();
        let flat = column.flatten(&mut context).unwrap();
        let strings = flat.string_values();
        assert_eq!(
            (strings.get(0), strings.get(1), strings.get(2)),
            (&b"cde"[..], &b"cde"[..], &b"ab"[..])
        );
    }

    #[test]
    fn batches_mark_columns_lent_to_them() {
        let (a, b) = (int64s(&[1, 2], &[]), int64s(&[3, 4], &[]));
        let mut batch = crate::row_batch::RowBatch::new();
        batch.reset(2);
        batch.push_borrowed(Env::current(), [&a, &b]).unwrap();
        assert!(batch.is_borrowed(0) && !a.header.is_unique());
        batch.set_column(0, int64s(&[5, 6], &[]));
        assert!(!batch.is_borrowed(0) && a.header.is_unique());
        drop(batch);
        assert!(b.header.is_unique());
    }
}
