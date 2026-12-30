//! `Statement`: what a statement's plan holds for its runs to read, which
//! the physical plan takes from the logical one.

use crate::aggregate::DynAggregate;
use crate::allocator::AllocError;
use crate::column::DataType;
use crate::containers::SmallVec;
use crate::env::Env;
use crate::function::DynFunction;
use crate::string_pool::{Id, StringPool};
use crate::window::DynWindowFunction;

/// The most functions a statement binds.
pub const FUNCTIONS_MAX: usize = 1 << 16;

/// The most parameters a statement declares.
pub const PARAMS_MAX: usize = 1 << 10;

#[derive(Default)]
pub struct Statement {
    /// The strings it compares with: made with the first, as most statements
    /// have none.
    literals: Option<StringPool>,
    /// The functions its expressions call, by id: made with the first.
    functions: Option<SmallVec<DynFunction>>,
    /// The aggregate functions its plans call, by id: made with the first.
    aggregates: Option<SmallVec<DynAggregate>>,
    /// The window functions its plans call, by id: made with the first.
    windows: Option<SmallVec<DynWindowFunction>>,
    /// The types of the parameters its expressions read, by slot: made with
    /// the first.
    params: Option<SmallVec<DataType>>,
    /// Number of computed scalar slots allocated (`declared..declared + scalars`).
    scalars: u32,
    /// Total bound scalar slots needed by a run (external `params` + `scalars`
    /// + dynamic range bounds). Always at most `PARAMS_MAX`.
    param_slots: u32,
}

impl Statement {
    /// Adds `literal` to its literals, allocating from `env`, which
    /// must outlive it, and returns its id there.
    pub fn add_literal(&mut self, env: &Env, literal: &[u8]) -> Result<Id, AllocError> {
        let literals = match &mut self.literals {
            Some(literals) => literals,
            None => self.literals.insert(StringPool::new(env)?),
        };
        literals.intern_string(env, Some(literal))
    }

    /// The strings it compares with, if it has any.
    pub fn literals(&self) -> Option<&StringPool> {
        self.literals.as_ref()
    }

    /// Adds `function`, allocating from `env`, which must outlive it,
    /// and returns its id, or `None` if it has `FUNCTIONS_MAX`.
    pub fn add_function(
        &mut self,
        env: &Env,
        function: DynFunction,
    ) -> Result<Option<u32>, AllocError> {
        let functions = match &mut self.functions {
            Some(functions) => functions,
            None => self.functions.insert(SmallVec::new(env, FUNCTIONS_MAX)?),
        };
        if functions.len() == FUNCTIONS_MAX {
            return Ok(None);
        }
        functions.push(function)?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `FUNCTIONS_MAX`")]
        Ok(Some(functions.len() as u32 - 1))
    }

    /// The functions its expressions call, by id.
    pub fn functions(&self) -> &[DynFunction] {
        self.functions.as_deref().unwrap_or_default()
    }

    /// Adds `aggregate`, allocating from `env`, and returns its id, or `None`
    /// if it has `FUNCTIONS_MAX`.
    pub fn add_aggregate(
        &mut self,
        env: &Env,
        aggregate: DynAggregate,
    ) -> Result<Option<u32>, AllocError> {
        let aggregates = match &mut self.aggregates {
            Some(aggregates) => aggregates,
            None => self.aggregates.insert(SmallVec::new(env, FUNCTIONS_MAX)?),
        };
        if aggregates.len() == FUNCTIONS_MAX {
            return Ok(None);
        }
        aggregates.push(aggregate)?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `FUNCTIONS_MAX`")]
        Ok(Some(aggregates.len() as u32 - 1))
    }

    /// The aggregate functions its plans call, by id.
    pub fn aggregates(&self) -> &[DynAggregate] {
        self.aggregates.as_deref().unwrap_or_default()
    }

    /// Adds `window`, allocating from `env`, and returns its id, or `None`
    /// if it has `FUNCTIONS_MAX`.
    pub fn add_window(
        &mut self,
        env: &Env,
        window: DynWindowFunction,
    ) -> Result<Option<u32>, AllocError> {
        let windows = match &mut self.windows {
            Some(windows) => windows,
            None => self.windows.insert(SmallVec::new(env, FUNCTIONS_MAX)?),
        };
        if windows.len() == FUNCTIONS_MAX {
            return Ok(None);
        }
        windows.push(window)?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `FUNCTIONS_MAX`")]
        Ok(Some(windows.len() as u32 - 1))
    }

    /// The window functions its plans call, by id.
    pub fn windows(&self) -> &[DynWindowFunction] {
        self.windows.as_deref().unwrap_or_default()
    }

    /// Declares a parameter of `data_type`, allocating from `env`, and
    /// returns its slot, or `None` if it has `PARAMS_MAX`.
    pub fn add_param(&mut self, env: &Env, data_type: DataType) -> Result<Option<u32>, AllocError> {
        let params = match &mut self.params {
            Some(params) => params,
            None => self.params.insert(SmallVec::new(env, PARAMS_MAX)?),
        };
        if params.len() + self.scalars as usize >= PARAMS_MAX {
            return Ok(None);
        }
        params.push(data_type)?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `PARAMS_MAX`")]
        let slot = params.len() as u32 - 1;
        self.param_slots = self.param_slots.max(slot + 1 + self.scalars);
        Ok(Some(slot))
    }

    /// Allocates a computed scalar slot index (`0..scalars`), or `None` if the
    /// total scalar slots would exceed `PARAMS_MAX`.
    pub fn add_scalar(&mut self) -> Option<u32> {
        let used = self.params().len() + self.scalars as usize;
        if used >= PARAMS_MAX {
            return None;
        }
        let index = self.scalars;
        self.scalars += 1;
        #[expect(clippy::cast_possible_truncation, reason = "at most `PARAMS_MAX`")]
        let total = (used + 1) as u32;
        self.param_slots = self.param_slots.max(total);
        Some(index)
    }

    /// The declared parameters' types, by slot.
    pub fn params(&self) -> &[DataType] {
        self.params.as_deref().unwrap_or_default()
    }

    /// Total bound parameter slots a run of this statement needs.
    pub fn param_slots(&self) -> usize {
        self.param_slots as usize
    }

    /// Records the total bound parameter slots (external plus internal) needed
    /// by this statement after optimization/lowering.
    pub(crate) fn set_param_slots(&mut self, slots: u32) {
        let min = self.params().len() + self.scalars as usize;
        check!(slots as usize >= min && slots as usize <= PARAMS_MAX);
        self.param_slots = slots;
    }
}
