//! Expressions over the columns in scope, built into the query, as
//! Perfetto's `CompileExpr`.

use pipit_kernel::batch::DataType;
use pipit_kernel::containers::SmallVec;
use pipit_kernel::function::DynFunction;
use pipit_kernel::query::{Binary, Expr, Unary, Value};

use crate::aggregate::aggregate;
use crate::ast::{Node, Operator, Tag};
use crate::compile::Compiler;
use crate::error::{Error, ErrorCode, Unsupported};
use crate::parser::NESTING_MAX;
use crate::subquery::{self, is_in_subquery};

/// Compiles the expression `node` against the columns in scope.
pub fn compile_expr(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<Expr, Error> {
    compile(compiler, node, compiler.expr_depth)?;
    finish_expr(compiler, node)
}

/// Takes the expression built, compiled from `node`.
pub(crate) fn finish_expr(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<Expr, Error> {
    compiler.builder.expr().map_err(|e| compiler.at(e, node))
}

/// Whether `node` is the literal `NULL`.
pub fn is_null(compiler: &Compiler<'_, '_>, node: Node) -> bool {
    node.tag() == Tag::Word && *at!(compiler.bytes(node.span()), 0) | 0x20 == b'n'
}

/// `a IN (1, 2)`, `a IN (0.5, 2)` or `a IN ('x', 'y')`: a list of
/// integers, of doubles if any is a decimal, or of strings, all literals.
/// With a `NULL` too, it's never false, as in SQL: null where it isn't
/// true.
fn in_list(compiler: &mut Compiler<'_, '_>, node: Node, depth: usize) -> Result<Value, Error> {
    let operand = compile(compiler, compiler.child(node, 0), depth + 1)?;
    let list = compiler.child(node, 1);
    let mut listed = compiler.builder.in_list(operand);
    let (mut nulls, mut values) = (false, false);
    for i in 0..list.child_count() {
        let item = compiler.child(list, i);
        if is_null(compiler, item) {
            nulls = true;
            continue;
        }
        values = true;
        let Some(literal) = literal(compiler, item)? else {
            return Err(Error::unsupported(Unsupported::Where, compiler.span(item)));
        };
        let added = match literal {
            Literal::Int(value) => compiler.builder.list_int(&mut listed, value),
            Literal::Double(value) => compiler.builder.list_double(&mut listed, value),
            Literal::String(value) => compiler.builder.list_string(&mut listed, value),
        };
        added.map_err(|e| compiler.at(e, item))?;
    }
    let (tested, then) = if values {
        let tested = compiler.builder.listed(listed)?;
        if !nulls {
            return Ok(tested);
        }
        (tested, compiler.builder.int(1)?)
    } else {
        (compiler.builder.unary(Unary::IsNull, operand)?, compiler.builder.null()?)
    };
    let null = compiler.builder.null()?;
    Ok(compiler.builder.case(&[(Some(tested), then)], null)?)
}

/// Builds `CAST(expr AS type)` via `Builder::cast`.
#[cfg(feature = "cast")]
fn compile_cast(compiler: &mut Compiler<'_, '_>, node: Node, depth: usize) -> Result<Value, Error> {
    use crate::keywords::same_word;
    use pipit_kernel::query::CastTarget;

    if node.child_count() != 3 {
        return Err(Error::new(ErrorCode::ArgumentCount, compiler.span(node)));
    }
    let kind = compiler.child(node, 2);
    let word = compiler.bytes(kind.span());
    let target = if kind.tag() != Tag::Name {
        None
    } else if same_word(word, b"int64")
        || same_word(word, b"bigint")
        || same_word(word, b"int")
        || same_word(word, b"integer")
    {
        Some(CastTarget::Int64)
    } else if same_word(word, b"float64")
        || same_word(word, b"double")
        || same_word(word, b"float")
        || same_word(word, b"real")
    {
        Some(CastTarget::Float64)
    } else if same_word(word, b"string") || same_word(word, b"varchar") || same_word(word, b"text")
    {
        Some(CastTarget::String)
    } else if same_word(word, b"bool") || same_word(word, b"boolean") {
        Some(CastTarget::Bool)
    } else {
        None
    }
    .ok_or_else(|| Error::new(ErrorCode::InvalidArgument, compiler.span(kind)))?;
    let value = compile(compiler, compiler.child(node, 1), depth + 1)?;
    Ok(compiler.builder.cast(value, target)?)
}

/// Builds the expression `node`, `depth` deep, and returns its value. A
/// kernel error is about it, unless about a part of it.
fn compile(compiler: &mut Compiler<'_, '_>, node: Node, depth: usize) -> Result<Value, Error> {
    compile_node(compiler, node, depth).map_err(|error| error.at(compiler.span(node)))
}

/// Compiles a literal number or string, out of line so `SmallVec` doesn't
/// sit on `compile_node`'s stack frame at every recursion level.
#[inline(never)]
fn compile_literal(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<Option<Value>, Error> {
    let Some(literal) = literal(compiler, node)? else {
        return Ok(None);
    };
    Ok(Some(constant(compiler, literal)?))
}

/// Compiles `a LIKE pattern`, out of line so `unquoted`'s `SmallVec` doesn't
/// sit on `compile_node`'s stack frame.
#[inline(never)]
fn compile_like(compiler: &mut Compiler<'_, '_>, node: Node, depth: usize) -> Result<Value, Error> {
    let pattern = compiler.child(node, 1);
    if pattern.tag() != Tag::String {
        let span = compiler.span(pattern);
        return Err(Error::unsupported(Unsupported::SelectExpression, span));
    }
    let a = compile(compiler, compiler.child(node, 0), depth + 1)?;
    let pattern = unquoted(compiler, pattern)?;
    Ok(compiler.builder.like(a, pattern)?)
}

/// Compiles a function call (or `CAST` when the `cast` feature is enabled),
/// out of line so its locals don't grow `compile_node`'s stack frame.
#[inline(never)]
fn compile_call(compiler: &mut Compiler<'_, '_>, node: Node, depth: usize) -> Result<Value, Error> {
    #[cfg(feature = "cast")]
    if crate::keywords::same_word(compiler.bytes(compiler.child(node, 0).span()), b"cast") {
        return compile_cast(compiler, node, depth);
    }
    (compiler.registry().call)(compiler, node, depth)
}

fn compile_node(compiler: &mut Compiler<'_, '_>, node: Node, depth: usize) -> Result<Value, Error> {
    // Each level recurses, so as deep as the parser lets a query nest: a
    // chain of operators is as deep as it is long, but nests no deeper.
    if depth == NESTING_MAX {
        return Err(Error::new(ErrorCode::NestingTooDeep, compiler.span(node)));
    }
    if let Some(column) = compiler.substitute(node) {
        return Ok(compiler.builder.column_value(column)?);
    }
    if let Some(value) = compile_literal(compiler, node)? {
        return Ok(value);
    }
    let value = match node.tag() {
        // `TRUE` and `FALSE` are 1 and 0, as comparisons make them.
        Tag::Word => match *at!(compiler.bytes(node.span()), 0) | 0x20 {
            b'n' => compiler.builder.null()?,
            letter => compiler.builder.int(i64::from(letter == b't'))?,
        },
        Tag::Name | Tag::Qualified => {
            let column = compiler.find_column(node)?.column;
            compiler.builder.column_value(column)?
        }
        Tag::Query => return subquery::value(compiler, node, depth, subquery::add_scalar),
        Tag::Unary if node.operator() == Operator::Exists => {
            return subquery::value(compiler, node, depth, subquery::add_mark);
        }
        Tag::Binary if is_in_subquery(compiler, node) => {
            return subquery::value(compiler, node, depth, subquery::add_mark);
        }
        // As in SQLite, -x is x * -1: an integer overflows only at its
        // smallest.
        Tag::Unary if node.operator() == Operator::Negate => {
            let x = compile(compiler, compiler.child(node, 0), depth + 1)?;
            let minus_one = compiler.builder.int(-1)?;
            compiler.builder.binary(Binary::Multiply, x, minus_one)?
        }
        Tag::Unary if let Some(op) = unary(node.operator()) => {
            let x = compile(compiler, compiler.child(node, 0), depth + 1)?;
            compiler.builder.unary(op, x)?
        }
        // The pattern must be a string literal, as Perfetto's `GLOB`'s must.
        Tag::Binary if node.operator() == Operator::Like => {
            return compile_like(compiler, node, depth);
        }
        Tag::Binary if node.operator() == Operator::In => return in_list(compiler, node, depth),
        Tag::Call => return compile_call(compiler, node, depth),
        Tag::Case => return case(compiler, node, depth),
        Tag::Binary if let Some(op) = binary(node.operator()) => {
            let a = compile(compiler, compiler.child(node, 0), depth + 1)?;
            let b = compile(compiler, compiler.child(node, 1), depth + 1)?;
            compiler.builder.binary(op, a, b)?
        }
        _ => return Err(Error::unsupported(Unsupported::SelectExpression, compiler.span(node))),
    };
    Ok(value)
}

/// A literal number or string's value.
#[derive(Clone, Copy)]
enum Literal<'q> {
    Int(i64),
    Double(f64),
    String(&'q [u8]),
}

/// The value of `node` if it's a literal number or string, or a number's
/// negation, read as negative so the smallest integer can be written.
fn literal<'q>(compiler: &Compiler<'q, '_>, mut node: Node) -> Result<Option<Literal<'q>>, Error> {
    let negative = node.tag() == Tag::Unary && node.operator() == Operator::Negate;
    if negative {
        node = compiler.child(node, 0);
    }
    Ok(Some(match node.tag() {
        Tag::Integer => Literal::Int(integer(compiler, node, negative)?),
        Tag::Float => Literal::Double(double(compiler, node, negative)?),
        Tag::String if !negative => Literal::String(unquoted(compiler, node)?),
        _ => return Ok(None),
    }))
}

/// The value of `literal`.
fn constant(compiler: &mut Compiler<'_, '_>, literal: Literal<'_>) -> Result<Value, Error> {
    Ok(match literal {
        Literal::Int(value) => compiler.builder.int(value)?,
        Literal::Double(value) => compiler.builder.double(value)?,
        Literal::String(value) => compiler.builder.string(value)?,
    })
}

/// The kernel's operation of the unary `operator`, if it has one.
fn unary(operator: Operator) -> Option<Unary> {
    match operator {
        Operator::IsNull => Some(Unary::IsNull),
        Operator::IsNotNull => Some(Unary::IsNotNull),
        Operator::Not => Some(Unary::Not),
        _ => None,
    }
}

/// The kernel's operation of the binary `operator`, if it has one.
fn binary(operator: Operator) -> Option<Binary> {
    Some(match operator {
        Operator::Add => Binary::Add,
        Operator::Subtract => Binary::Subtract,
        Operator::Multiply => Binary::Multiply,
        Operator::Divide => Binary::Divide,
        Operator::Modulo => Binary::Modulo,
        Operator::Equal => Binary::Equal,
        Operator::NotEqual => Binary::NotEqual,
        Operator::Less => Binary::Less,
        Operator::LessEqual => Binary::LessEqual,
        Operator::Greater => Binary::Greater,
        Operator::GreaterEqual => Binary::GreaterEqual,
        Operator::And => Binary::And,
        Operator::Or => Binary::Or,
        _ => return None,
    })
}

/// How a registry compiles a call of a function it may have: as
/// `call_function` does, or as `no_function` does when it has none.
pub(crate) type CallFunction = fn(&mut Compiler<'_, '_>, Node, usize) -> Result<Value, Error>;

/// Fails the call `node`, as a registry without functions can't compile it.
pub(crate) fn no_function(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    _: usize,
) -> Result<Value, Error> {
    Err(Error::unsupported(Unsupported::SelectExpression, compiler.span(node)))
}

/// Builds the call `node`, `depth` deep, as the registry's rule for its
/// function does.
pub(crate) fn call_function(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    depth: usize,
) -> Result<Value, Error> {
    let name = compiler.child(node, 0).span();
    let text = compiler.bytes(name);
    let Some(rule) = compiler.registry().function(text) else {
        // An aggregate can't be called here.
        if aggregate(compiler, text).is_some() {
            return Err(Error::unsupported(Unsupported::SelectExpression, name));
        }
        return Err(Error::new(ErrorCode::UnknownFunction, name));
    };
    (rule.compile)(compiler, node, depth)
}

/// Builds each argument of the call `node`, `depth` deep, if it has from
/// `fewest` to `most`, and returns their values.
pub fn compile_arguments<'q>(
    compiler: &mut Compiler<'q, '_>,
    (node, depth): (Node, usize),
    fewest: u32,
    most: u32,
) -> Result<&'q [Value], Error> {
    let count = node.child_count() - 1;
    if count < fewest || count > most {
        return Err(Error::new(ErrorCode::ArgumentCount, compiler.span(node)));
    }
    let values = SmallVec::fixed_in(compiler.scoped(), count as usize)?;
    for i in 1..=count {
        values.push(compile(compiler, compiler.child(node, i), depth + 1)?)?;
    }
    Ok(values)
}

/// Binds a function to the statement being compiled for the call node
/// passed, whose children after the name are its arguments: what needs only
/// doing once, such as compiling a pattern, is done here.
pub type Bind = fn(&mut Compiler<'_, '_>, Node) -> Result<DynFunction, Error>;

/// Builds a call of the function `bind` binds for the call `node`, `depth`
/// deep, which takes `arguments`, of those types, and gives a `result`. A
/// `NULL` is an argument of any type, and an integer widens to a double.
pub fn call_bound(
    compiler: &mut Compiler<'_, '_>,
    (node, depth): (Node, usize),
    (arguments, result): (&[DataType], DataType),
    bind: Bind,
) -> Result<Value, Error> {
    check!(!arguments.is_empty());
    let Ok(count) = u32::try_from(arguments.len()) else { failed!() };
    let values = compile_arguments(compiler, (node, depth), count, count)?;
    let function = bind(compiler, node)?;
    let typed = SmallVec::fixed_in(compiler.scoped(), arguments.len())?;
    for (&value, &data_type) in values.iter().zip(arguments) {
        typed.push((value, data_type))?;
    }
    Ok(compiler.builder.call(function, typed, result)?)
}

/// Builds the `CASE` `node`, `depth` deep. No `ELSE` is `NULL`, and
/// `CASE s WHEN v` tests `s = v`, with `s` computed once.
fn case(compiler: &mut Compiler<'_, '_>, node: Node, depth: usize) -> Result<Value, Error> {
    let count = node.child_count();
    let subject = compiler.child(node, 0);
    let subject =
        if subject.is_empty() { None } else { Some(compile(compiler, subject, depth + 1)?) };
    // Each `WHEN`'s condition and value.
    let branches = SmallVec::fixed_in(compiler.scoped(), (count as usize - 2) / 2)?;
    let mut i = 1;
    while i < count - 1 {
        let mut condition = compile(compiler, compiler.child(node, i), depth + 1)?;
        if let Some(subject) = subject {
            condition = compiler.builder.binary(Binary::Equal, subject, condition)?;
        }
        let value = compile(compiler, compiler.child(node, i + 1), depth + 1)?;
        branches.push((Some(condition), value))?;
        i += 2;
    }
    let otherwise = compiler.child(node, count - 1);
    let otherwise = if otherwise.is_empty() {
        compiler.builder.null()?
    } else {
        compile(compiler, otherwise, depth + 1)?
    };
    Ok(compiler.builder.case(branches, otherwise)?)
}

/// The value of `node`, an `Integer`, negated if `negative`.
fn integer(compiler: &Compiler<'_, '_>, node: Node, negative: bool) -> Result<i64, Error> {
    let magnitude = i128::from(compiler.integer(node)?);
    let value = if negative { -magnitude } else { magnitude };
    i64::try_from(value).map_err(|_| Error::new(ErrorCode::NumberTooLarge, node.span()))
}

/// The double `node`, a float literal, is, negated if `negative`. It's
/// read exactly, as one multiplication or division of two doubles that
/// hold their values exactly, so only with digits that fit 53 bits and
/// a net decimal exponent within `[-22, 22]`.
fn double(compiler: &Compiler<'_, '_>, node: Node, negative: bool) -> Result<f64, Error> {
    const EXPONENT_MAX: u32 = 22;
    let bytes = compiler.bytes(node.span());
    let mut digits = 0_u64;
    let mut frac: Option<i32> = None;
    let mut i = 0;
    while i < bytes.len() {
        let byte = *at!(bytes, i);
        i += 1;
        if byte == b'.' {
            frac = Some(0);
            continue;
        }
        if matches!(byte, b'e' | b'E') {
            break;
        }
        check!(byte.is_ascii_digit());
        digits = digits * 10 + u64::from(byte - b'0');
        frac = frac.map(|count| count.saturating_add(1));
        if digits >> f64::MANTISSA_DIGITS != 0 {
            return Err(Error::unsupported(Unsupported::Decimal, node.span()));
        }
    }
    let mut exp = 0_i32;
    if i < bytes.len() {
        let neg = *at!(bytes, i) == b'-';
        if neg || *at!(bytes, i) == b'+' {
            i += 1;
        }
        check!(i < bytes.len());
        let mut mag = 0_i32;
        for &byte in at!(bytes, i..) {
            check!(byte.is_ascii_digit());
            mag = mag.saturating_mul(10).saturating_add(i32::from(byte - b'0'));
        }
        exp = if neg { -mag } else { mag };
    }
    let scale = exp.saturating_sub(frac.unwrap_or(0));
    if scale.unsigned_abs() > EXPONENT_MAX {
        return Err(Error::unsupported(Unsupported::Decimal, node.span()));
    }
    let mut power = 1.0;
    for _ in 0..scale.unsigned_abs() {
        power *= 10.0;
    }
    #[expect(clippy::cast_precision_loss, reason = "below 2^53, so exact")]
    let value = if scale < 0 { digits as f64 / power } else { digits as f64 * power };
    Ok(if negative { -value } else { value })
}

/// The bytes of `node`, a string literal, a quote for each `''`.
pub fn unquoted<'q>(compiler: &Compiler<'q, '_>, node: Node) -> Result<&'q [u8], Error> {
    let quoted = compiler.bytes(node.span());
    // Between its quotes, which the lexer checked are there.
    let inside = at!(quoted, 1..quoted.len() - 1);
    let unquoted = SmallVec::fixed_in(compiler.scoped(), inside.len())?;
    let mut quote = false;
    for &byte in inside {
        // The second quote of each `''` is the one kept.
        quote = byte == b'\'' && !quote;
        if !quote {
            unquoted.push(byte)?;
        }
    }
    Ok(unquoted)
}
