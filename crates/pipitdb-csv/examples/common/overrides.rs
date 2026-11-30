//! The options `csvq` and `csvsniff` take, named as DuckDB's `read_csv`
//! names them, and what they say when a row fails: `--delim C`,
//! `--quote C`, `--escape C` (`''` for none), `--header true|false`,
//! `--skip ROWS`, `--types COLUMN=KIND` for a column from 1,
//! `--nullstr TEXT` (again for more), `--decimal_separator C`,
//! `--null_padding`, `--ignore_errors` and `--buffer_size BYTES`.

use pipit_csv::table::{CsvTable, RowError, RowErrorKind};
use pipit_csv::{Kind, Options};

#[derive(Default)]
#[expect(clippy::option_option, reason = "as `Options` has: sniffed, none, or a byte")]
pub struct Overrides {
    delim: Option<u8>,
    quote: Option<Option<u8>>,
    escape: Option<Option<u8>>,
    header: Option<bool>,
    skip: Option<u32>,
    types: Vec<Option<Kind>>,
    nullstr: Vec<Vec<u8>>,
    decimal_separator: Option<u8>,
    null_padding: bool,
    ignore_errors: bool,
    buffer_size: Option<usize>,
}

/// A byte, or `None` for `''`.
#[expect(clippy::option_option, reason = "as `Options` has: sniffed, none, or a byte")]
fn byte(text: Option<String>) -> Option<Option<u8>> {
    let text = text?;
    Some(if text.is_empty() || text == "''" { None } else { text.bytes().next() })
}

impl Overrides {
    /// Takes `arg`, and the value after it from `rest`, if it's an option.
    pub fn parse(&mut self, arg: &str, rest: &mut impl Iterator<Item = String>) -> bool {
        match arg {
            "--delim" => self.delim = byte(rest.next()).flatten(),
            "--quote" => self.quote = byte(rest.next()),
            "--escape" => self.escape = byte(rest.next()),
            "--header" => self.header = rest.next().map(|h| h == "true"),
            "--skip" => self.skip = rest.next().and_then(|n| n.parse().ok()),
            "--nullstr" => self.nullstr.push(rest.next().unwrap_or_default().into_bytes()),
            "--decimal_separator" => self.decimal_separator = byte(rest.next()).flatten(),
            "--null_padding" => self.null_padding = true,
            "--ignore_errors" => self.ignore_errors = true,
            "--buffer_size" => self.buffer_size = rest.next().and_then(|n| n.parse().ok()),
            "--types" => {
                let Some(spec) = rest.next() else { return true };
                let Some((column, kind)) = spec.split_once('=') else { return true };
                let Ok(column) = column.parse::<usize>() else { return true };
                let kind = match kind {
                    "int" | "BIGINT" => Kind::Int,
                    "float" | "DOUBLE" => Kind::Float,
                    "bool" | "BOOLEAN" => Kind::Bool,
                    _ => Kind::String,
                };
                if self.types.len() < column {
                    self.types.resize(column, None);
                }
                self.types[column.max(1) - 1] = Some(kind);
            }
            _ => return false,
        }
        true
    }

    /// The values `--nullstr` gave, for `options`.
    pub fn nullstr(&self) -> Vec<&[u8]> {
        self.nullstr.iter().map(Vec::as_slice).collect()
    }

    /// The options set, with `nullstr` as `nullstr` returns.
    pub fn options<'a>(&'a self, nullstr: &'a [&'a [u8]]) -> Options<'a> {
        let defaults = Options::default();
        Options {
            delim: self.delim,
            quote: self.quote,
            escape: self.escape,
            header: self.header,
            skip: self.skip,
            types: &self.types,
            nullstr,
            decimal_separator: self.decimal_separator.unwrap_or(defaults.decimal_separator),
            null_padding: self.null_padding,
            ignore_errors: self.ignore_errors,
            buffer_size: self.buffer_size.unwrap_or(defaults.buffer_size),
        }
    }
}

/// What `row` says, with what to set to read it.
pub fn explain(table: &CsvTable, row: &RowError) -> String {
    let s = table.describe();
    let column = row
        .column
        .map_or(String::new(), |c| format!(", column {} ({})", c + 1, s.name(c as usize)));
    let value = String::from_utf8_lossy(row.value());
    let what = match (row.kind, row.column) {
        (RowErrorKind::NotOfType, Some(c)) => {
            let fits = if pipit_csv::types::parse_float(value.trim().as_bytes(), b'.').is_some() {
                "float"
            } else {
                "string"
            };
            format!(
                "{value:?} isn't of type {}, which the first {} rows were sniffed as; \
                 set it with --types {}={fits}, or Options::types",
                s.columns[c as usize].kind.name(),
                pipit_csv::sniff::SAMPLE_ROWS,
                c + 1
            )
        }
        (RowErrorKind::NotUtf8, _) => {
            format!("{value:?} isn't UTF-8, which every file must be")
        }
        (RowErrorKind::Unterminated, _) => "the file ends inside this row's quoted field".into(),
        (RowErrorKind::TooFewFields { expected, found }, _) => format!(
            "expected {expected} field(s), found {found}; set --null_padding to pad it with \
             NULLs, or --ignore_errors to skip it"
        ),
        (RowErrorKind::TooManyFields { expected, found }, _) => {
            format!("expected {expected} field(s), found {found}; set --ignore_errors to skip it")
        }
        (kind, _) => format!("{kind:?}"),
    };
    format!("line {} (row {}){column}: {what}", row.line, row.row)
}

/// What a failure to open files says, with what to set to read them.
pub fn explain_open(error: pipit_csv::Error) -> String {
    match error {
        pipit_csv::Error::NotUtf8 { column } => {
            format!("column {}'s name isn't UTF-8, which every file must be", column + 1)
        }
        pipit_csv::Error::BudgetTooSmallToSniff => {
            "the budget is too small to sniff the sample, which every budget reads".into()
        }
        error => format!("{error:?}"),
    }
}
