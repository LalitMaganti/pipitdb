//! `Context`: what a run's steps share, passed to each as it runs, so what
//! they share can grow without changing every step's functions.

use crate::allocator::AllocError;
use crate::buffer::{Buffer, HEADER_BYTES, Primitive, Unwritten};
use crate::bytes::{ByteRange, NeedBytes, PendingIo};
use crate::condition::Bound;
use crate::containers::SmallVec;
use crate::env::{Env, MemoryKind};
use crate::erase::{RunSinks, Sinks};
use crate::error::Error;
use crate::function::DynFunction;
use crate::selection::Selection;
use crate::slab_allocator::SMALL_BYTES;
use crate::statement::Statement;
use crate::string_pool::StringPool;

/// The most scratch selections a run can have.
pub const SCRATCH_SELECTIONS_MAX: usize = 1 << 10;

/// The most bounds a run's steps can publish: more are not published.
pub const BOUNDS_MAX: u32 = 1 << 6;

pub struct Context<'a> {
    /// What states, other metadata and column buffers allocate from.
    env: &'a Env,
    /// Made when first reserved: most runs need none.
    selections: Option<SmallVec<Selection>>,
    /// Bytes a step works in while it makes a batch's column, which it takes
    /// and gives back: steps never run at once, so they share it.
    scratch: Option<Buffer>,
    /// Made when first used: most runs intern no strings.
    string_pool: Option<StringPool>,
    /// The strings the statement's conditions compare with, if it has any.
    literals: Option<&'a StringPool>,
    /// The functions the statement's expressions call, by id.
    functions: &'a [DynFunction],
    /// By slot, the first key of the last row a `TopK` keeps, once it has
    /// published one, so its scan can skip rows that sort after it. Made
    /// when first reserved: most runs publish none.
    bounds: Option<SmallVec<Option<Bound>>>,
    /// The plan's pipelines that end in sinks, if it has any, and their
    /// states once the run has built them.
    sinks: Option<RunSinks<'a>>,
    /// An in-flight sans-I/O byte read, held here so the caller fills the
    /// engine's `Env`-budgeted buffer directly without an extra copy.
    pending_io: Option<PendingIo>,
}

impl<'a> Context<'a> {
    /// A context allocating from `env`, of `statement`, if any.
    pub fn new(env: &'a Env, statement: Option<&'a Statement>) -> Context<'a> {
        Context {
            env,
            selections: None,
            scratch: None,
            string_pool: None,
            literals: statement.and_then(Statement::literals),
            functions: statement.map_or(&[], Statement::functions),
            bounds: None,
            sinks: None,
            pending_io: None,
        }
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

    /// As [`Context::read_bytes`], reusing `reuse` when it is unique and large
    /// enough so repeated page reads avoid allocation and zeroing.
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
            _ => Buffer::allocate(self.env, size)?,
        };
        let plan = SmallVec::fixed_from(self.env, plan.iter().copied())?;
        self.pending_io = Some(PendingIo { file, offset, buffer, len, plan, filled: false });
        Err(Error::Pending)
    }

    /// The in-flight byte read waiting to be filled by the caller, if any.
    pub fn need_bytes(&mut self) -> Option<NeedBytes<'_>> {
        self.pending_io.as_mut().filter(|p| !p.filled).map(NeedBytes)
    }

    /// The strings the statement's conditions compare with, if it has any.
    pub fn literals(&self) -> Option<&'a StringPool> {
        self.literals
    }

    /// The function the statement's expressions call as `id`.
    pub fn function(&self, id: u32) -> &'a DynFunction {
        at!(self.functions, id as usize)
    }

    /// What the run's memory comes from, for states to allocate with.
    pub fn env(&self) -> &'a Env {
        self.env
    }

    /// Room for a batch's column of `len` 8-byte values, at most a batch's,
    /// written in order before it's read. Steps get all their columns'
    /// memory from these functions, by kind, so how it's found can change
    /// in one place.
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

    /// The scratch bytes, if a step made them, for it to work in until it
    /// gives them back.
    pub fn take_scratch(&mut self) -> Option<Buffer> {
        self.scratch.take()
    }

    /// Gives back what `take_scratch` took, for the next step to use.
    pub fn give_scratch(&mut self, scratch: Option<Buffer>) {
        self.scratch = scratch;
    }

    /// Makes sure there are at least `count` scratch selections. Steps call
    /// this when making their states, so no batch allocates. Steps never
    /// run at once, so they share them: there are as many as the most any
    /// step reserved.
    pub fn reserve_selections(&mut self, count: usize) -> Result<(), AllocError> {
        if count > SCRATCH_SELECTIONS_MAX {
            return Err(AllocError);
        }
        let selections = match &mut self.selections {
            Some(selections) => selections,
            None => self.selections.insert(SmallVec::new(self.env, SCRATCH_SELECTIONS_MAX)?),
        };
        while selections.len() < count {
            selections.push(Selection::all(0))?;
        }
        Ok(())
    }

    /// Takes the scratch selections, for a step to use while it runs and
    /// then give back. They hold whatever the last step left in them.
    pub fn take_selections(&mut self) -> Option<SmallVec<Selection>> {
        self.selections.take()
    }

    /// Gives back the scratch selections `take_selections` took.
    pub fn give_selections(&mut self, selections: Option<SmallVec<Selection>>) {
        self.selections = selections;
    }

    /// Makes sure there is a bound in `slot`, below `BOUNDS_MAX`, for a step
    /// to publish in. Steps call this when making their states, so
    /// publishing doesn't allocate.
    pub fn reserve_bound(&mut self, slot: u32) -> Result<(), AllocError> {
        check!(slot < BOUNDS_MAX);
        let bounds = match &mut self.bounds {
            Some(bounds) => bounds,
            None => self.bounds.insert(SmallVec::new(self.env, BOUNDS_MAX as usize)?),
        };
        while bounds.len() <= slot as usize {
            bounds.push(None)?;
        }
        Ok(())
    }

    /// The bound a step published in `slot`, if any.
    pub fn bound(&self, slot: u32) -> Option<Bound> {
        self.bounds.as_deref()?.get(slot as usize).copied().flatten()
    }

    /// Publishes `bound` in `slot`, which must be reserved.
    pub fn set_bound(&mut self, slot: u32, bound: Option<Bound>) {
        let bounds = self.bounds.as_deref_mut().unwrap_or_default();
        *at_mut!(bounds, slot as usize) = bound;
    }

    /// The run's string pool, so the ids of strings interned anywhere in it
    /// can be compared.
    pub fn string_pool(&mut self) -> Result<&mut StringPool, AllocError> {
        if self.string_pool.is_none() {
            self.string_pool = Some(StringPool::new(self.env)?);
        }
        let Some(pool) = &mut self.string_pool else { failed!() };
        Ok(pool)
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
}
