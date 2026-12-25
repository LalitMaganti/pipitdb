//! `Statement`: what a statement's plan holds for its runs to read, which
//! the physical plan takes from the logical one.

use crate::allocator::AllocError;
use crate::column::DataType;
use crate::containers::SmallVec;
use crate::env::Env;
use crate::function::DynFunction;
use crate::string_pool::{Id, StringPool};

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
    /// The types of the parameters its expressions read, by slot: made with
    /// the first.
    params: Option<SmallVec<DataType>>,
    /// Total bound parameter slots needed by a run: external `params` plus any
    /// internal slots allocated during lowering. Always at most `PARAMS_MAX`.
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

    /// Declares a parameter of `data_type`, allocating from `env`, and
    /// returns its slot, or `None` if it has `PARAMS_MAX`.
    pub fn add_param(&mut self, env: &Env, data_type: DataType) -> Result<Option<u32>, AllocError> {
        let params = match &mut self.params {
            Some(params) => params,
            None => self.params.insert(SmallVec::new(env, PARAMS_MAX)?),
        };
        if params.len() == PARAMS_MAX {
            return Ok(None);
        }
        params.push(data_type)?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `PARAMS_MAX`")]
        let slot = params.len() as u32 - 1;
        self.param_slots = self.param_slots.max(slot + 1);
        Ok(Some(slot))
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
    /// by this statement after lowering.
    #[allow(dead_code)]
    pub(crate) fn set_param_slots(&mut self, slots: u32) {
        check!(slots as usize >= self.params().len() && slots as usize <= PARAMS_MAX);
        self.param_slots = slots;
    }
}
