//! `Context`: what a run's steps share, passed to each as it runs, so what
//! they share can grow without changing every step's functions.

#![allow(unsafe_code)]

use crate::allocator::AllocError;
use crate::buffer::{Buffer, HEADER_BYTES, Primitive, Unwritten};
use crate::condition::{Bound, KeySet};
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
    bounds: Option<SmallVec<(Option<Bound>, Option<KeySet>)>>,
    /// The plan's pipelines that end in sinks, if it has any, and their
    /// states once the run has built them.
    sinks: Option<RunSinks<'a>>,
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

    /// Memory for a batch's column of 8-byte values, `size_bytes` of them,
    /// at most a batch's. Steps get all their columns' memory from these
    /// functions, by kind, so how it's found can change in one place. It
    /// isn't zeroed: whoever fills it writes every byte that's read.
    pub fn values_buffer(&mut self, size_bytes: usize) -> Result<Buffer, AllocError> {
        buffer(self.env, MemoryKind::Values, size_bytes)
    }

    /// As `values_buffer`, for 4-byte values, such as dictionary indices, or
    /// string offsets, of which there's one more than rows.
    pub fn indices_buffer(&mut self, size_bytes: usize) -> Result<Buffer, AllocError> {
        buffer(self.env, MemoryKind::Indices, size_bytes)
    }

    /// As `values_buffer`, for small things a column needs: its header, its
    /// validity bitmap, a lazy column's handle.
    pub fn small_buffer(&mut self, size_bytes: usize) -> Result<Buffer, AllocError> {
        buffer(self.env, MemoryKind::Small, size_bytes)
    }

    /// As `values_buffer`, for column data of no fixed size, such as
    /// strings' bytes.
    pub fn bytes_buffer(&mut self, size_bytes: usize) -> Result<Buffer, AllocError> {
        buffer(self.env, MemoryKind::Base, size_bytes)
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
            bounds.push((None, None))?;
        }
        Ok(())
    }

    /// Builds the sink that publishes a `Bound` in `slot`, if one does and
    /// it isn't published yet, so rows can be tested against it from the
    /// first.
    pub(crate) fn await_bound(&mut self, slot: u32) -> Result<(), Error> {
        if self.bound(slot).is_none() {
            crate::erase::build_publisher(self, slot)?;
        }
        Ok(())
    }

    /// The bound a step published in `slot`, if any.
    pub fn bound(&self, slot: u32) -> Option<Bound> {
        self.bounds.as_deref()?.get(slot as usize)?.0
    }

    /// Publishes `bound` in `slot`, which must be reserved.
    pub fn set_bound(&mut self, slot: u32, bound: Option<Bound>) {
        let bounds = self.bounds.as_deref_mut().unwrap_or_default();
        at_mut!(bounds, slot as usize).0 = bound;
    }

    /// The keys a join published in `slot` with its bound, if any.
    pub fn keys(&self, slot: u32) -> Option<&KeySet> {
        self.bounds.as_deref()?.get(slot as usize)?.1.as_ref()
    }

    /// Publishes `keys` in `slot`, which must be reserved.
    pub fn set_keys(&mut self, slot: u32, keys: Option<KeySet>) {
        let bounds = self.bounds.as_deref_mut().unwrap_or_default();
        at_mut!(bounds, slot as usize).1 = keys;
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

/// `size_bytes` bytes from `env`, not zeroed.
#[inline(never)]
fn buffer(env: &Env, kind: MemoryKind, size_bytes: usize) -> Result<Buffer, AllocError> {
    // SAFETY: whoever fills it writes every byte that's read.
    unsafe { Buffer::allocate_uninit(env, self::kind(kind, size_bytes), size_bytes) }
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
