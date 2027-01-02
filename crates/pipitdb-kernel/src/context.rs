//! `Context`: what a run's steps share, passed to each as it runs, so what
//! they share can grow without changing every step's functions.

use crate::aggregate::DynAggregate;
use crate::allocator::AllocError;
use crate::allocator::SMALL_BYTES;
use crate::buffer::{Buffer, HEADER_BYTES, Primitive, Unwritten};
use crate::bytes::{ByteRange, NeedBytes, PendingIo};
use crate::column::DataType;
use crate::condition::Bound;
use crate::containers::{Bitmap, SmallVec};
use crate::env::{Env, MemoryKind};
use crate::erase::{RunSinks, Sinks};
use crate::error::{Error, TypeError};
use crate::function::DynFunction;
use crate::selection::Selection;
use crate::statement::{PARAMS_MAX, Statement};
use crate::string_pool::{Id, StringPool};
use crate::window::DynWindowFunction;

/// The most scratch selections a run can have.
pub(crate) const SCRATCH_SELECTIONS_MAX: usize = 1 << 10;

/// A scalar value bound to a query parameter for a run.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ParamValue<'a> {
    /// A SQL `NULL`.
    Null,
    /// A 64-bit signed integer.
    Int64(i64),
    /// A 64-bit IEEE-754 floating-point number.
    Float64(f64),
    /// A UTF-8 or byte string.
    String(&'a [u8]),
}

/// A bound scalar stored on `Context` for the current run.
#[derive(Clone, Copy, Default)]
pub(crate) struct BoundSlot {
    /// Whether the value is non-null.
    pub(crate) valid: bool,
    /// `Int64` value, `Float64::to_bits() as i64`, or `StringPool` `Id::raw_id()`.
    pub(crate) word: i64,
}

/// Buffer allocation and scratch memory for evaluating functions and building
/// columns.
pub struct EvalContext<'a> {
    /// What column buffers and scratch memory allocate from.
    env: &'a Env,
    /// Scratch bytes a step or function works in and gives back.
    scratch: Option<Buffer>,
}

impl<'a> EvalContext<'a> {
    /// An evaluation context allocating from `env`.
    pub fn new(env: &'a Env) -> EvalContext<'a> {
        EvalContext { env, scratch: None }
    }

    /// What memory comes from, for states and buffers to allocate with.
    pub fn env(&self) -> &'a Env {
        self.env
    }

    /// Room for a batch's column of `len` 8-byte values, at most a batch's,
    /// written in order before it's read.
    pub fn values<T: Primitive>(&mut self, len: usize) -> Result<Unwritten<T>, AllocError> {
        Unwritten::new(self.env, kind(MemoryKind::Values, len * size_of::<T>()), len)
    }

    /// As `values`, for 4-byte values, such as dictionary indices, or string
    /// offsets, of which there's one more than rows.
    pub fn indices<T: Primitive>(&mut self, len: usize) -> Result<Unwritten<T>, AllocError> {
        Unwritten::new(self.env, kind(MemoryKind::Indices, len * size_of::<T>()), len)
    }

    /// As `values`, for small things a column needs: its header, its
    /// validity bitmap, a lazy column's handle.
    pub fn small<T: Primitive>(&mut self, len: usize) -> Result<Unwritten<T>, AllocError> {
        Unwritten::new(self.env, MemoryKind::Small, len)
    }

    /// As `values`, for column data of no fixed size, such as strings'
    /// bytes.
    pub fn bytes<T: Primitive>(&mut self, len: usize) -> Result<Unwritten<T>, AllocError> {
        Unwritten::new(self.env, kind(MemoryKind::Base, len * size_of::<T>()), len)
    }

    /// The scratch bytes, if any, for a step to work in until it gives them
    /// back.
    pub fn take_scratch(&mut self) -> Option<Buffer> {
        self.scratch.take()
    }

    /// Gives back what `take_scratch` took, for the next step to use.
    pub fn give_scratch(&mut self, scratch: Option<Buffer>) {
        self.scratch = scratch;
    }
}

/// Buffer allocation, sans-I/O byte reads, and dynamic bounds for scanning
/// tables.
pub struct ScanContext<'a> {
    /// Column buffer and scratch allocator.
    eval: EvalContext<'a>,
    /// An in-flight sans-I/O byte read, held here so the caller fills the
    /// engine's `Env`-budgeted buffer directly without an extra copy.
    pending_io: Option<PendingIo>,
    /// By slot, the run's scalar values and dynamic range bounds. Made when
    /// first initialized or reserved: most runs need none.
    params: Option<SmallVec<BoundSlot>>,
}

impl<'a> ScanContext<'a> {
    /// A scan context allocating from `env`.
    pub fn new(env: &'a Env) -> ScanContext<'a> {
        ScanContext { eval: EvalContext::new(env), pending_io: None, params: None }
    }

    /// What memory comes from, for states and buffers to allocate with.
    pub fn env(&self) -> &'a Env {
        self.eval.env
    }

    /// The evaluation context for building columns and using scratch memory.
    pub fn eval(&mut self) -> &mut EvalContext<'a> {
        &mut self.eval
    }

    pub fn values<T: Primitive>(&mut self, len: usize) -> Result<Unwritten<T>, AllocError> {
        self.eval.values(len)
    }

    pub fn indices<T: Primitive>(&mut self, len: usize) -> Result<Unwritten<T>, AllocError> {
        self.eval.indices(len)
    }

    pub fn small<T: Primitive>(&mut self, len: usize) -> Result<Unwritten<T>, AllocError> {
        self.eval.small(len)
    }

    pub fn bytes<T: Primitive>(&mut self, len: usize) -> Result<Unwritten<T>, AllocError> {
        self.eval.bytes(len)
    }

    pub fn take_scratch(&mut self) -> Option<Buffer> {
        self.eval.take_scratch()
    }

    pub fn give_scratch(&mut self, scratch: Option<Buffer>) {
        self.eval.give_scratch(scratch);
    }

    /// Requests `len` bytes from `(file, offset)` in a `Buffer` of `len + pad`
    /// bytes allocated from `self.env()`. Returns `Err(Error::Pending)` until
    /// the caller fills the buffer via [`NeedBytes::complete`], at which point
    /// the next call returns that `Buffer` directly without copying.
    pub fn read_bytes(
        &mut self,
        file: u32,
        offset: u64,
        len: usize,
        pad: usize,
        plan: &[ByteRange],
    ) -> Result<Buffer, Error> {
        self.read_bytes_into(file, offset, len, pad, plan, None)
    }

    /// As [`ScanContext::read_bytes`], reusing `reuse` when it is unique and
    /// large enough so repeated page reads avoid allocation and zeroing.
    pub fn read_bytes_into(
        &mut self,
        file: u32,
        offset: u64,
        len: usize,
        pad: usize,
        plan: &[ByteRange],
        reuse: Option<Buffer>,
    ) -> Result<Buffer, Error> {
        if let Some(pending) = &self.pending_io {
            check!(pending.file == file && pending.offset == offset && pending.len == len);
            if pending.filled {
                let Some(pending) = self.pending_io.take() else { failed!() };
                return Ok(pending.buffer);
            }
            return Err(Error::Pending);
        }
        let size = len.checked_add(pad).ok_or(Error::OutOfMemory)?;
        let buffer = match reuse {
            Some(mut buf) if buf.is_unique() && buf.size_bytes() >= size => {
                if pad > 0 {
                    at_mut!(buf.as_mut_slice::<u8>(), len..size).fill(0);
                }
                buf
            }
            _ => Buffer::allocate(self.eval.env, size)?,
        };
        let plan = SmallVec::from_slice(self.eval.env, plan)?;
        self.pending_io = Some(PendingIo { file, offset, buffer, len, plan, filled: false });
        Err(Error::Pending)
    }

    /// The in-flight byte read waiting to be filled by the caller, if any.
    pub fn need_bytes(&mut self) -> Option<NeedBytes<'_>> {
        self.pending_io.as_mut().filter(|p| !p.filled).map(NeedBytes::from_pending)
    }

    /// Ensures at least `count` scalar slots exist for this run.
    pub(crate) fn init_params(&mut self, count: usize) -> Result<(), AllocError> {
        check!(count <= PARAMS_MAX);
        if count == 0 {
            return Ok(());
        }
        let params = match &mut self.params {
            Some(params) if params.len() >= count => return Ok(()),
            Some(params) => params,
            None => self.params.insert(SmallVec::new(self.eval.env, PARAMS_MAX)?),
        };
        while params.len() < count {
            params.push(BoundSlot::default())?;
        }
        Ok(())
    }

    /// Makes sure scalar slots `slot` and `slot + 1` exist for publishing a
    /// dynamic `Bound` (`[lo, hi]` pair).
    pub fn reserve_bound(&mut self, slot: u32) -> Result<(), AllocError> {
        self.init_params(slot as usize + 2)
    }

    /// The bound a step published in scalar slots `(slot, slot + 1)`, if any.
    pub fn bound(&self, slot: u32) -> Option<Bound> {
        let params = self.params.as_deref()?;
        let lo = *params.get(slot as usize)?;
        if !lo.valid {
            return None;
        }
        let hi = *at!(params, slot as usize + 1);
        Some(Bound::between(lo.word, hi.word, hi.valid))
    }

    /// Publishes `bound` into scalar slots `(slot, slot + 1)`, which must be
    /// reserved.
    pub fn set_bound(&mut self, slot: u32, bound: Option<Bound>) {
        let params = self.params.as_deref_mut().unwrap_or_default();
        match bound {
            None => *at_mut!(params, slot as usize) = BoundSlot::default(),
            Some(bound) => {
                let (lo, hi, nulls) = bound.parts();
                *at_mut!(params, slot as usize) = BoundSlot { valid: true, word: lo };
                *at_mut!(params, slot as usize + 1) = BoundSlot { valid: nulls, word: hi };
            }
        }
    }

    /// The bound scalar in `slot`, which must be within `init_params`.
    pub(crate) fn param(&self, slot: u32) -> BoundSlot {
        let params = self.params.as_deref().unwrap_or_default();
        *at!(params, slot as usize)
    }

    /// Writes `value` to bound scalar `slot`, which must be within `init_params`.
    pub(crate) fn set_param(&mut self, slot: u32, value: BoundSlot) {
        let params = self.params.as_deref_mut().unwrap_or_default();
        *at_mut!(params, slot as usize) = value;
    }
}

pub(crate) struct Context<'a> {
    /// Scan and evaluation context (memory, scratch, pending I/O, and bounds).
    scan: ScanContext<'a>,
    /// Made when first reserved: most runs need none.
    selections: Option<SmallVec<Selection>>,
    /// Made when first used: most runs intern no strings.
    string_pool: Option<StringPool>,
    /// The strings the statement's conditions compare with, if it has any.
    literals: Option<&'a StringPool>,
    /// The functions the statement's expressions call, by id.
    functions: &'a [DynFunction],
    /// The aggregate functions the statement's plans call, by id.
    aggregates: &'a [DynAggregate],
    /// The window functions the statement's plans call, by id.
    windows: &'a [DynWindowFunction],
    /// Number of caller-bound external parameters (`0..declared_params`);
    /// computed scalars start at `declared_params`.
    declared_params: u32,
    /// The plan's pipelines that end in sinks, if it has any, and their
    /// states once the run has built them.
    sinks: Option<RunSinks<'a>>,
    /// A sink index needed by a streaming side pipeline (`poll_stream`),
    /// picked up by `Execution::step` on `Error::Pending`.
    need_sink: Option<u32>,
    /// Optional exact key bitsets published alongside dynamic bounds,
    /// keyed by `slot`.
    bitsets: Option<SmallVec<(u32, KeyBitset)>>,
}

/// An exact bitset of present `Int64` join keys over `[lo, lo + span]`.
pub(crate) struct KeyBitset {
    /// Smallest key in the set.
    lo: i64,
    /// Distance from `lo` to the largest key (`hi - lo`).
    span: u64,
    /// One bit per offset in `0..=span`.
    bits: Bitmap,
}

impl KeyBitset {
    /// Builds an exact bitset for `keys` spanning `[lo, hi]`.
    pub(crate) fn from_keys(
        env: &Env,
        keys: &[i64],
        lo: i64,
        hi: i64,
    ) -> Result<KeyBitset, AllocError> {
        let span = hi.wrapping_sub(lo).cast_unsigned();
        #[expect(clippy::cast_possible_truncation, reason = "bounded by caller")]
        let mut bits = Bitmap::new(env, span as usize + 1)?;
        for &k in keys {
            #[expect(clippy::cast_possible_truncation, reason = "bounded by span")]
            bits.set(k.wrapping_sub(lo).cast_unsigned() as usize);
        }
        Ok(KeyBitset { lo, span, bits })
    }

    /// No keys, of those from `lo` to `hi`.
    pub(crate) fn new(env: &Env, lo: i64, hi: i64) -> Result<KeyBitset, AllocError> {
        KeyBitset::from_keys(env, &[], lo, hi)
    }

    /// Adds `key`, which must be within its range.
    pub(crate) fn insert(&mut self, key: i64) {
        #[expect(clippy::cast_possible_truncation, reason = "bounded by span")]
        self.bits.set(key.wrapping_sub(self.lo).cast_unsigned() as usize);
    }

    /// Whether `key` is present in the bitset.
    #[inline]
    pub fn contains(&self, key: i64) -> bool {
        let off = key.wrapping_sub(self.lo).cast_unsigned();
        #[expect(clippy::cast_possible_truncation, reason = "span fits in usize")]
        let found = off <= self.span && self.bits.get(off as usize);
        found
    }
}

impl<'a> Context<'a> {
    /// A context allocating from `env`, of `statement`, if any.
    pub(crate) fn new(env: &'a Env, statement: Option<&'a Statement>) -> Context<'a> {
        Context {
            scan: ScanContext::new(env),
            selections: None,
            string_pool: None,
            literals: statement.and_then(Statement::literals),
            functions: statement.map_or(&[], Statement::functions),
            aggregates: statement.map_or(&[], Statement::aggregates),
            windows: statement.map_or(&[], Statement::windows),
            #[expect(clippy::cast_possible_truncation, reason = "at most `PARAMS_MAX`")]
            declared_params: statement.map_or(0, |s| s.params().len() as u32),
            sinks: None,
            need_sink: None,
            bitsets: None,
        }
    }

    pub(crate) fn eval(&mut self) -> &mut EvalContext<'a> {
        &mut self.scan.eval
    }

    pub(crate) fn scan(&mut self) -> &mut ScanContext<'a> {
        &mut self.scan
    }

    /// As `new`, of a plan whose pipelines that end in sinks are `sinks`.
    pub(crate) fn with_sinks(
        env: &'a Env,
        statement: Option<&'a Statement>,
        sinks: &'a Sinks<'a>,
    ) -> Context<'a> {
        Context { sinks: Some(RunSinks::new(sinks)), ..Context::new(env, statement) }
    }

    /// The plan's sinks, and the run's states of them.
    pub(crate) fn run_sinks(&mut self) -> Option<&mut RunSinks<'a>> {
        self.sinks.as_mut()
    }

    pub(crate) fn run_sinks_ref(&self) -> Option<&RunSinks<'a>> {
        self.sinks.as_ref()
    }

    pub(crate) fn set_need_sink(&mut self, index: u32) {
        self.need_sink = Some(index);
    }

    pub(crate) fn take_need_sink(&mut self) -> Option<u32> {
        self.need_sink.take()
    }

    /// The in-flight byte read waiting to be filled by the caller, if any.
    pub(crate) fn need_bytes(&mut self) -> Option<NeedBytes<'_>> {
        self.scan.need_bytes()
    }

    /// The strings the statement's conditions compare with, if it has any.
    pub(crate) fn literals(&self) -> Option<&'a StringPool> {
        self.literals
    }

    /// The function the statement's expressions call as `id`.
    pub(crate) fn function(&self, id: u32) -> &'a DynFunction {
        at!(self.functions, id as usize)
    }

    /// The aggregate function the statement's plans call as `id`.
    pub(crate) fn aggregate(&self, id: u32) -> &'a DynAggregate {
        at!(self.aggregates, id as usize)
    }

    /// The window function the statement's plans call as `id`.
    pub(crate) fn window(&self, id: u32) -> &'a DynWindowFunction {
        at!(self.windows, id as usize)
    }

    /// What the run's memory comes from, for states to allocate with.
    pub(crate) fn env(&self) -> &'a Env {
        self.scan.eval.env
    }

    pub(crate) fn values<T: Primitive>(&mut self, len: usize) -> Result<Unwritten<T>, AllocError> {
        self.scan.eval.values(len)
    }

    pub(crate) fn indices<T: Primitive>(&mut self, len: usize) -> Result<Unwritten<T>, AllocError> {
        self.scan.eval.indices(len)
    }

    pub(crate) fn small<T: Primitive>(&mut self, len: usize) -> Result<Unwritten<T>, AllocError> {
        self.scan.eval.small(len)
    }

    pub(crate) fn bytes<T: Primitive>(&mut self, len: usize) -> Result<Unwritten<T>, AllocError> {
        self.scan.eval.bytes(len)
    }

    /// Makes sure there are at least `count` scratch selections. Steps call
    /// this when making their states, so no batch allocates. Steps never
    /// run at once, so they share them: there are as many as the most any
    /// step reserved.
    pub(crate) fn reserve_selections(&mut self, count: usize) -> Result<(), AllocError> {
        if count > SCRATCH_SELECTIONS_MAX {
            return Err(AllocError);
        }
        let env = self.env();
        let selections = match &mut self.selections {
            Some(selections) => selections,
            None => self.selections.insert(SmallVec::new(env, SCRATCH_SELECTIONS_MAX)?),
        };
        while selections.len() < count {
            selections.push(Selection::all(0))?;
        }
        Ok(())
    }

    /// Takes the scratch selections, for a step to use while it runs and
    /// then give back. They hold whatever the last step left in them.
    pub(crate) fn take_selections(&mut self) -> Option<SmallVec<Selection>> {
        self.selections.take()
    }

    /// Gives back the scratch selections `take_selections` took.
    pub(crate) fn give_selections(&mut self, selections: Option<SmallVec<Selection>>) {
        self.selections = selections;
    }

    /// Makes sure scalar slots `slot` and `slot + 1` exist for publishing a
    /// dynamic `Bound` (`[lo, hi]` pair). Steps call this when making their
    /// states, so publishing doesn't allocate.
    pub(crate) fn reserve_bound(&mut self, slot: u32) -> Result<(), AllocError> {
        self.scan.reserve_bound(slot)
    }

    /// The bound a step published in scalar slots `(slot, slot + 1)`, if any.
    pub(crate) fn bound(&self, slot: u32) -> Option<Bound> {
        self.scan.bound(slot)
    }

    /// Publishes `bound` into scalar slots `(slot, slot + 1)`, which must be
    /// reserved.
    pub(crate) fn set_bound(&mut self, slot: u32, bound: Option<Bound>) {
        self.scan.set_bound(slot, bound);
    }

    /// Publishes an exact key bitset alongside the bound in `slot`.
    pub(crate) fn set_bitset(&mut self, slot: u32, bitset: KeyBitset) -> Result<(), AllocError> {
        let env = self.env();
        let bitsets = match &mut self.bitsets {
            Some(b) => b,
            None => self.bitsets.insert(SmallVec::new(env, PARAMS_MAX)?),
        };
        bitsets.push((slot, bitset))
    }

    /// The exact key bitset published alongside the bound in `slot`, if any.
    pub(crate) fn bitset(&self, slot: u32) -> Option<&KeyBitset> {
        self.bitsets.as_deref()?.iter().rev().find(|(s, _)| *s == slot).map(|(_, b)| b)
    }

    /// The run's string pool, so the ids of strings interned anywhere in it
    /// can be compared.
    pub(crate) fn string_pool(&mut self) -> Result<&mut StringPool, AllocError> {
        let env = self.env();
        if self.string_pool.is_none() {
            self.string_pool = Some(StringPool::new(env)?);
        }
        let Some(pool) = &mut self.string_pool else { failed!() };
        Ok(pool)
    }

    /// Ensures at least `count` scalar slots exist for this run.
    pub(crate) fn init_params(&mut self, count: usize) -> Result<(), AllocError> {
        self.scan.init_params(count)
    }

    /// The slot index in `self.params` for computed scalar `index`.
    pub(crate) fn scalar_slot(&self, index: u32) -> u32 {
        self.declared_params + index
    }

    /// The bound scalar in `slot`, which must be within `init_params`.
    pub(crate) fn param(&self, slot: u32) -> BoundSlot {
        self.scan.param(slot)
    }

    /// Writes `value` to bound scalar `slot`, which must be within `init_params`.
    pub(crate) fn set_param(&mut self, slot: u32, value: BoundSlot) {
        self.scan.set_param(slot, value);
    }

    /// Binds external `values` to `declared` parameter slots `0..declared.len()`,
    /// which must already be allocated by `init_params`.
    pub(crate) fn bind_params(
        &mut self,
        declared: &[DataType],
        values: &[ParamValue<'_>],
    ) -> Result<(), Error> {
        if values.len() != declared.len() {
            return Err(Error::ParameterCount);
        }
        for (i, (&data_type, &value)) in declared.iter().zip(values.iter()).enumerate() {
            let slot = match (data_type, value) {
                (_, ParamValue::Null) => BoundSlot::default(),
                (DataType::Int64, ParamValue::Int64(v)) => BoundSlot { valid: true, word: v },
                (DataType::Float64, ParamValue::Float64(v)) => {
                    BoundSlot { valid: true, word: v.to_bits().cast_signed() }
                }
                (DataType::Float64, ParamValue::Int64(v)) => {
                    #[expect(clippy::cast_precision_loss, reason = "as SQL widens integers")]
                    let f = v as f64;
                    BoundSlot { valid: true, word: f.to_bits().cast_signed() }
                }
                (DataType::String, ParamValue::String(bytes)) => {
                    let env = self.env();
                    let id = self.string_pool()?.intern_string(env, Some(bytes))?;
                    BoundSlot { valid: true, word: i64::from(id.raw_id()) }
                }
                _ => return Err(Error::WrongType(TypeError::Parameter)),
            };
            #[expect(clippy::cast_possible_truncation, reason = "at most `PARAMS_MAX`")]
            self.set_param(i as u32, slot);
        }
        Ok(())
    }

    /// Copies `id` from either the run's string pool (`from_pool`) or the
    /// statement's literals (or empty bytes if `None`) into a length-prefixed
    /// `bytes` buffer (`[len: u32][bytes]`).
    pub(crate) fn string_bytes(
        &mut self,
        from_pool: bool,
        id: Option<Id>,
    ) -> Result<Buffer, AllocError> {
        let text: &[u8] = match id {
            None => &[],
            Some(id) => {
                let pool = if from_pool { self.string_pool.as_ref() } else { self.literals };
                let Some(text) = pool.and_then(|pool| pool.get(id)) else { failed!() };
                text
            }
        };
        let Ok(len) = u32::try_from(text.len()) else { return Err(AllocError) };
        let size = 4 + text.len();
        let mut buf = Unwritten::new(self.env(), kind(MemoryKind::Base, size), size)?;
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(text);
        Ok(buf.finish())
    }
}

/// The allocator of `kind` for `size_bytes`, or the small one if they fit
/// a small slot: a batch's would take as much memory for each column of a
/// batch of few rows as a full one.
fn kind(kind: MemoryKind, size_bytes: usize) -> MemoryKind {
    if HEADER_BYTES + size_bytes <= SMALL_BYTES { MemoryKind::Small } else { kind }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_scratch_between_steps() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        assert!(context.take_selections().is_none());
        // As many as the most reserved, not the sum.
        assert!(context.reserve_selections(2).is_ok() && context.reserve_selections(1).is_ok());
        assert_eq!(context.take_selections().map(|s| s.len()), Some(2));
        assert_eq!(context.reserve_selections(SCRATCH_SELECTIONS_MAX + 1), Err(AllocError));
    }

    #[test]
    fn key_bitset_filters_sparse_keys() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let bs = KeyBitset::from_keys(env, &[-10, 5, 1000], -10, 1000).unwrap();
        context.set_bitset(4, bs).unwrap();
        let stored = context.bitset(4).unwrap();
        assert!(stored.contains(-10) && stored.contains(5) && stored.contains(1000));
        assert!(!stored.contains(-11) && !stored.contains(0) && !stored.contains(1001));
        assert!(context.bitset(0).is_none());
    }
}
