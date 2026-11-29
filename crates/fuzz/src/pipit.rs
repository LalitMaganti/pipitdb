//! Runs PipeSQL in-process over tables stored as Parquet bytes or as kernel
//! `Table`s, collecting the result's rows.

use pipit_kernel::allocator::Heap;
use pipit_kernel::buffer::Buffer;
use pipit_kernel::bytes::ByteSource;
use pipit_kernel::column::{ColumnView, DataType, Form};
use pipit_kernel::containers::BitSlice;
use pipit_kernel::context::Context;
use pipit_kernel::env::{Env, Memory};
use pipit_kernel::row_batch::BATCH_ROWS_MAX;
use pipit_kernel::scannable::{Catalog, DynScannable};
use pipit_kernel::selection::Kept;
use pipit_kernel::session::Session;
use pipit_parquet::table::ParquetTable;
use pipit_parquet_full::Codecs;
use pipit_pipesql::compile::compile;
use pipit_pipesql::registry::Registry;

use crate::data::{Layout, Table};
use crate::value::{Type, Value};

static REGISTRY: Registry = Registry::new(&[
    pipit_pipesql::stages::RELATIONAL,
    pipit_pipesql::stages::AGGREGATION,
    pipit_pipesql::stages::JOINS,
])
.with_functions(&[
    pipit_pipesql::choices::CHOICES,
    pipit_pipesql::string_functions::STRING_FUNCTIONS,
]);

/// A table as pipitdb reads it.
#[derive(Clone)]
pub enum Stored {
    /// Parquet files, read as one table.
    Parquet(Vec<Vec<u8>>),
    /// Values, made into a kernel `Table` for each run.
    Memory(Table, Layout),
}

/// Why a query failed: where, as `open`, `compile`, `prepare` or `run`, and
/// the error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure(pub String);

fn fail(step: &str, e: &dyn std::fmt::Debug) -> Failure {
    Failure(format!("{step}: {e:?}"))
}

/// A query's result.
#[derive(Clone, Debug)]
pub struct Output {
    /// The types of the first batch's columns.
    pub types: Vec<Type>,
    /// Each row's values.
    pub rows: Vec<Vec<Value>>,
    /// Whether a column's type changed from one batch to another.
    pub mixed: bool,
}

struct Tables<'a>(Vec<(String, DynScannable<'a>)>);

impl Catalog for Tables<'_> {
    fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
        self.0.iter().find(|(table, _)| table == name).map(|(_, scannable)| scannable)
    }
}

/// Runs `query` over `tables` within `budget` bytes.
pub fn run(tables: &[(String, Stored)], query: &str, budget: usize) -> Result<Output, Failure> {
    let global = Env::current();
    let slices: Vec<Vec<&[u8]>> = tables
        .iter()
        .map(|(_, stored)| match stored {
            Stored::Parquet(files) => files.iter().map(Vec::as_slice).collect(),
            Stored::Memory(..) => Vec::new(),
        })
        .collect();
    let sources: Vec<Vec<&dyn ByteSource>> =
        slices.iter().map(|files| files.iter().map(|f| f as &dyn ByteSource).collect()).collect();
    let mut opened = Vec::new();
    for ((name, stored), sources) in tables.iter().zip(&sources) {
        let scannable = match stored {
            Stored::Parquet(_) => {
                let table =
                    ParquetTable::open(global, &Codecs, sources).map_err(|e| fail("open", &e))?;
                DynScannable::new(global, table)
            }
            Stored::Memory(table, layout) => {
                DynScannable::new(global, memory_table(table, *layout))
            }
        };
        opened.push((name.clone(), scannable.map_err(|e| fail("open", &e))?));
    }
    let catalog = Tables(opened);
    let env = Env::new(Memory::new(Heap, budget)).map_err(|e| fail("prepare", &e))?;
    let mut session = Session::new(&env);
    let query = compile(&env, &REGISTRY, &catalog, query.as_bytes())
        .map_err(|e| Failure(format!("compile: {:?}/{}", e.code, e.detail)))?;
    let prepared = session.prepare(query).map_err(|e| fail("prepare", &e))?;
    let mut rows = prepared.run(&mut session).map_err(|e| fail("run", &e))?;
    let mut types = Vec::new();
    let mut mixed = false;
    let mut out = Vec::new();
    while let Some(batch) = rows.next().map_err(|e| fail("run", &e))? {
        let kept: Vec<u32> = match batch.selection().kept() {
            Kept::Prefix => (0..batch.selection().len()).collect(),
            Kept::None => Vec::new(),
            Kept::Select(rows) => rows.iter().map(|&row| u32::from(row)).collect(),
        };
        let batch_types: Vec<Type> = prepared
            .columns()
            .iter()
            .map(|c| type_of(batch.column(c.position).data_type()))
            .collect();
        if types.is_empty() {
            types = batch_types;
        } else if types != batch_types && !kept.is_empty() {
            mixed = true;
        }
        for &row in &kept {
            let row = prepared.columns().iter().map(|c| cell(batch.column(c.position), row));
            out.push(row.collect());
        }
    }
    Ok(Output { types, mixed, rows: out })
}

fn type_of(data_type: DataType) -> Type {
    match data_type {
        DataType::Int64 => Type::Int,
        DataType::Float64 => Type::Double,
        DataType::String => Type::Str,
    }
}

/// Row `row` of `column`, read through its form.
fn cell(column: &ColumnView, row: u32) -> Value {
    if column.is_null(row) {
        return Value::Null;
    }
    if let Form::Sequence(first) = column.form() {
        return Value::Int(first + i64::from(row));
    }
    let values = column.values();
    let at = match column.form() {
        Form::Flat => row as usize,
        Form::Constant => 0,
        Form::Dictionary(indices) => indices[row as usize] as usize,
        Form::Sequence(_) => unreachable!(),
    };
    match column.data_type() {
        DataType::Int64 => Value::Int(values.int64s()[at]),
        DataType::Float64 => Value::Double(values.float64s()[at]),
        DataType::String => Value::Str(values.strings().get(at).to_vec()),
    }
}

/// `table` as a kernel `Table`, in row groups of `layout`'s rows, at most a
/// batch's: a column of one value is a constant, of few strings a
/// dictionary, and of consecutive integers a sequence.
fn memory_table(table: &Table, layout: Layout) -> pipit_kernel::table::Table {
    let env = Env::current();
    let mut context = Context::new(env, None);
    let group = layout.row_group_rows.clamp(1, BATCH_ROWS_MAX as usize);
    let mut groups: Vec<Vec<ColumnView>> = Vec::new();
    let mut start = 0;
    while start < table.rows {
        let end = (start + group).min(table.rows);
        let views = table
            .columns
            .iter()
            .map(|c| view(&mut context, &c.values[start..end], c.ty, true))
            .collect();
        groups.push(views);
        start = end;
    }
    let schema: Vec<(&str, DataType)> = table
        .columns
        .iter()
        .map(|c| {
            let data_type = match c.ty {
                Type::Int => DataType::Int64,
                Type::Double => DataType::Float64,
                Type::Str => DataType::String,
            };
            (c.name.as_str(), data_type)
        })
        .collect();
    let groups: Vec<&[ColumnView]> = groups.iter().map(Vec::as_slice).collect();
    pipit_kernel::table::Table::new(env, &schema, &groups).expect("allocates")
}

fn validity(values: &[Value]) -> Option<Buffer> {
    if !values.iter().any(Value::is_null) {
        return None;
    }
    let mut bits = Buffer::allocate(Env::current(), BitSlice::<u8>::words_for(values.len()).max(1))
        .expect("allocates");
    let valid = bits.as_mut_slice::<u8>();
    valid.fill(0);
    for (row, value) in values.iter().enumerate() {
        BitSlice::of_mut(&mut *valid).set_if(row, !value.is_null());
    }
    Some(bits)
}

fn view(context: &mut Context, values: &[Value], ty: Type, forms: bool) -> ColumnView {
    let no_nulls = !values.iter().any(Value::is_null);
    if forms && no_nulls && ty == Type::Int && values.len() > 1 {
        let ints: Vec<i64> =
            values.iter().map(|v| if let Value::Int(i) = v { *i } else { 0 }).collect();
        let sequence = ints.windows(2).all(|w| w[0].checked_add(1) == Some(w[1]));
        if sequence {
            return ColumnView::sequence(context, ints[0], values.len() as u32).expect("allocates");
        }
    }
    if forms && values.len() > 1 && values.iter().all(|v| same(v, &values[0])) {
        let one = view(context, &values[..1], ty, false);
        return ColumnView::constant(context, &one, values.len() as u32).expect("allocates");
    }
    if forms && ty == Type::Str {
        let mut distinct: Vec<&Value> = Vec::new();
        let mut indices = Buffer::allocate(Env::current(), values.len() * 4).expect("allocates");
        let mut few = true;
        for (slot, value) in indices.as_mut_slice::<u32>().iter_mut().zip(values) {
            let at = distinct.iter().position(|v| same(v, value)).unwrap_or_else(|| {
                distinct.push(value);
                distinct.len() - 1
            });
            *slot = at as u32;
            if distinct.len() > 16 {
                few = false;
                break;
            }
        }
        if few && !distinct.is_empty() {
            let entries: Vec<Value> = distinct.into_iter().cloned().collect();
            let dictionary = view(context, &entries, ty, false);
            return ColumnView::dictionary(context, &dictionary, indices).expect("allocates");
        }
    }
    match ty {
        Type::Int => {
            let ints = values.iter().map(|v| if let Value::Int(i) = v { Some(*i) } else { None });
            ColumnView::from_int64s(context, ints.collect::<Vec<_>>().into_iter())
                .expect("allocates")
        }
        Type::Double => {
            let mut buffer = Buffer::allocate(Env::current(), values.len() * 8).expect("allocates");
            for (slot, v) in buffer.as_mut_slice::<f64>().iter_mut().zip(values) {
                *slot = if let Value::Double(d) = v { *d } else { 0.0 };
            }
            ColumnView::new(context, DataType::Float64, buffer, validity(values))
                .expect("allocates")
        }
        Type::Str => ColumnView::from_strings(context, values.len(), |i| match &values[i] {
            Value::Str(s) => Some(s.as_slice()),
            _ => None,
        })
        .expect("allocates"),
    }
}

/// Whether `a` and `b` are the same value, bit for bit.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Double(x), Value::Double(y)) => x.to_bits() == y.to_bits(),
        (Value::Str(x), Value::Str(y)) => x == y,
        _ => false,
    }
}
