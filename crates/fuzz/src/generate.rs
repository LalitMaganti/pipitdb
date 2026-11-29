//! Random queries over random tables, steered by swarm weights: each swarm
//! turns about half the features off and weighs the rest from 1/4 to 4.

use crate::data::Table;
use crate::query::{Agg, AggFn, Arith, Cmp, Col, Expr, JoinKind, Query, Stage, Ty, scopes, sql};
use crate::rng::Rng;
use crate::value::Value;

macro_rules! features {
    ($($feature:ident),*) => {
        /// What a swarm's queries may use, and how often.
        #[derive(Clone, Copy, Debug)]
        pub enum Feature { $($feature),* }

        const FEATURES: &[Feature] = &[$(Feature::$feature),*];
    };
}

features! {
    Where, Extend, Select, Aggregate, GroupBy, Distinct, OrderBy, OrderLimit, EndLimit, Join,
    LeftJoin, CrossJoin, Literal, Null, Arith, Div, Compare, And, Or, Not, IsNull, In,
    Like, Coalesce, Iif, Length, Int, Double, Str, Bool
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Swarm {
    /// Each feature's weight, by its position.
    weights: Vec<f64>,
    /// How deep expressions nest.
    pub depth: usize,
    /// How many stages queries have, at most.
    pub stages: usize,
}

impl Swarm {
    pub fn random(rng: &mut Rng) -> Swarm {
        let mut weights: Vec<f64> = FEATURES
            .iter()
            .map(|_| if rng.chance(0.5) { 0.0 } else { *rng.pick(&[0.25, 0.5, 1.0, 2.0, 4.0]) })
            .collect();
        // Integers, comparisons and literals are always there.
        for feature in [Feature::Int, Feature::Compare, Feature::Literal] {
            weights[feature as usize] = weights[feature as usize].max(1.0);
        }
        Swarm { weights, depth: rng.range(1, 4), stages: rng.range(1, 6) }
    }

    pub fn weight(&self, feature: Feature) -> f64 {
        self.weights.get(feature as usize).copied().unwrap_or(0.0)
    }

    /// The type weights for data: Int, Double, Str.
    pub fn data_types(&self) -> [f64; 3] {
        let at_least = |f| self.weight(f).max(0.15);
        [at_least(Feature::Int), at_least(Feature::Double), at_least(Feature::Str)]
    }

    pub fn show(&self) -> String {
        let on = FEATURES.iter().filter(|&&f| self.weight(f) > 0.0);
        let on: Vec<String> = on.map(|&f| format!("{f:?}={}", self.weight(f))).collect();
        format!("depth={} stages={} {}", self.depth, self.stages, on.join(" "))
    }
}

pub struct Generator<'a> {
    /// What draws each choice.
    rng: &'a mut Rng,
    /// What may be made, and how often.
    swarm: &'a Swarm,
    /// The tables queries read.
    tables: &'a [Table],
    /// Whether they hold non-ASCII strings, which `LIKE`'s `_` reads
    /// differently in each engine.
    non_ascii: bool,
    /// Names made so far, to make the next.
    names: usize,
}

impl<'a> Generator<'a> {
    pub fn new(rng: &'a mut Rng, swarm: &'a Swarm, tables: &'a [Table]) -> Generator<'a> {
        let non_ascii =
            tables.iter().flat_map(|t| &t.columns).flat_map(|c| &c.values).any(|v| match v {
                Value::Str(s) => !s.is_ascii(),
                _ => false,
            });
        Generator { rng, swarm, tables, non_ascii, names: 0 }
    }

    fn name(&mut self, prefix: &str) -> String {
        self.names += 1;
        format!("{prefix}{}", self.names)
    }

    fn w(&self, feature: Feature) -> f64 {
        self.swarm.weight(feature)
    }

    /// A value of `column`'s data, if it's a base column with any.
    fn sample(&mut self, column: &str) -> Option<Value> {
        let c = self.tables.iter().flat_map(|t| &t.columns).find(|c| c.name == column)?;
        let values: Vec<&Value> = c.values.iter().filter(|v| !v.is_null()).take(64).collect();
        (!values.is_empty()).then(|| (*self.rng.pick(&values)).clone())
    }

    fn int_literal(&mut self) -> i64 {
        match self.rng.below(4) {
            0 => *self.rng.pick(&[0, 1, -1, 2, 10, 100, i64::MAX, i64::MIN, 1 << 53]),
            1 => self.rng.range(0, 20) as i64 - 10,
            _ => self.rng.range(0, 2000) as i64 - 1000,
        }
    }

    fn str_literal(&mut self, scope: &[Col]) -> Vec<u8> {
        let strings = Self::columns_of(scope, Ty::Str);
        if !strings.is_empty() && self.rng.chance(0.7) {
            let column = self.rng.pick(&strings).name.clone();
            if let Some(Value::Str(s)) = self.sample(&column) {
                return s;
            }
        }
        let words: &[&str] = &["", "a", "ab", "b", "x", "zzz", "10", "é"];
        let words = if self.non_ascii { words } else { &words[..7] };
        self.rng.pick(words).as_bytes().to_vec()
    }

    /// A literal compared with `other`: often one of its column's values.
    fn literal_like(&mut self, other: &Expr, scope: &[Col]) -> Expr {
        if let Expr::Col(name, _) = other
            && self.rng.chance(0.6)
        {
            match self.sample(name) {
                Some(Value::Int(i)) => return Expr::Int(i),
                Some(Value::Str(s)) => return Expr::Str(s),
                // A double's value as the nearest integer, which compares
                // exactly when it can.
                Some(Value::Double(d)) if d.is_finite() && d.abs() < 1e15 => {
                    return Expr::Int(d.round() as i64);
                }
                _ => {}
            }
        }
        match other.ty() {
            Ty::Str => Expr::Str(self.str_literal(scope)),
            _ => Expr::Int(self.int_literal()),
        }
    }

    fn columns_of(scope: &[Col], ty: Ty) -> Vec<&Col> {
        scope.iter().filter(|c| c.ty == ty && c.referable()).collect()
    }

    /// A type expressions can take over `scope`: a double only if a column is
    /// one, and a condition as an integer unless `conditions`.
    fn value_type(&mut self, scope: &[Col], conditions: bool) -> Ty {
        let has = |ty| !Self::columns_of(scope, ty).is_empty();
        let weights = [
            self.w(Feature::Int).max(0.1),
            if has(Ty::Double) { self.w(Feature::Double) } else { 0.0 },
            self.w(Feature::Str),
            if conditions { self.w(Feature::Bool) } else { 0.0 },
        ];
        [Ty::Int, Ty::Double, Ty::Str, Ty::Bool][self.rng.weighted(&weights)]
    }

    fn leaf(&mut self, scope: &[Col], ty: Ty) -> Expr {
        let ty = ty.stored();
        let columns = Self::columns_of(scope, ty);
        if self.rng.chance(0.04 * self.w(Feature::Null)) {
            return Expr::Null(ty);
        }
        let literal =
            columns.is_empty() || self.rng.chance(0.2 * self.w(Feature::Literal).min(2.0));
        match columns.as_slice() {
            _ if literal && ty == Ty::Str => Expr::Str(self.str_literal(scope)),
            _ if literal && ty == Ty::Int => Expr::Int(self.int_literal()),
            [] => Expr::Null(ty),
            columns => {
                let c = self.rng.pick(columns);
                Expr::Col(c.name.clone(), c.ty)
            }
        }
    }

    /// An expression of `ty` over `scope`, at most `depth` deep. With
    /// `some_rows`, it has no integer arithmetic, which pipitdb rejects
    /// where only some rows compute it.
    pub fn expr(&mut self, scope: &[Col], ty: Ty, depth: usize, some_rows: bool) -> Expr {
        if ty == Ty::Bool {
            return self.condition(scope, depth, some_rows);
        }
        if depth == 0 {
            return self.leaf(scope, ty);
        }
        let d = depth - 1;
        let has_double = !Self::columns_of(scope, Ty::Double).is_empty();
        let arith = (ty == Ty::Double && has_double) || (ty == Ty::Int && !some_rows);
        let on = |b: bool, w: f64| if b { w } else { 0.0 };
        let weights = [
            2.0,
            on(arith, self.w(Feature::Arith)),
            on(arith, self.w(Feature::Div)),
            on(ty == Ty::Int, self.w(Feature::Length)),
            self.w(Feature::Coalesce),
            self.w(Feature::Iif),
            on(ty == Ty::Int, self.w(Feature::Bool) * 0.5),
        ];
        match self.rng.weighted(&weights) {
            1 | 2 => {
                let ops: &[Arith] = match self.rng.weighted(&weights[1..3]) {
                    0 => &[Arith::Add, Arith::Sub, Arith::Mul],
                    _ if ty == Ty::Int => &[Arith::Div, Arith::Mod],
                    _ => &[Arith::Div],
                };
                let op = *self.rng.pick(ops);
                let a = self.expr(scope, ty, d, some_rows);
                // A double with an integer, now and then.
                let b = if ty == Ty::Double && !some_rows && self.rng.chance(0.4) {
                    self.leaf(scope, Ty::Int)
                } else {
                    self.expr(scope, ty, d, some_rows)
                };
                let (a, b) = if self.rng.chance(0.5) { (a, b) } else { (b, a) };
                Expr::Arith(op, Box::new(a), Box::new(b))
            }
            3 => Expr::Length(Box::new(self.expr(scope, Ty::Str, d, some_rows))),
            4 => {
                let first = self.expr(scope, ty, d, some_rows);
                let rest = (0..self.rng.range(1, 2)).map(|_| self.expr(scope, ty, d, true));
                Expr::Coalesce(std::iter::once(first).chain(rest.collect::<Vec<_>>()).collect())
            }
            5 => {
                let condition = self.condition(scope, d, some_rows);
                let (a, b) = (self.expr(scope, ty, d, true), self.expr(scope, ty, d, true));
                Expr::Iif(Box::new(condition), Box::new(a), Box::new(b))
            }
            6 => self.condition(scope, d, some_rows),
            _ => self.leaf(scope, ty),
        }
    }

    /// A condition over `scope`.
    pub fn condition(&mut self, scope: &[Col], depth: usize, some_rows: bool) -> Expr {
        let d = depth.saturating_sub(1);
        let nested = |w: f64| if depth > 0 { w } else { 0.0 };
        let strings = !Self::columns_of(scope, Ty::Str).is_empty();
        let weights = [
            self.w(Feature::Compare) * 3.0,
            nested(self.w(Feature::And)),
            nested(self.w(Feature::Or)),
            nested(self.w(Feature::Not)),
            self.w(Feature::IsNull),
            self.w(Feature::In),
            if strings { self.w(Feature::Like) } else { 0.0 },
            0.1,
        ];
        let sub = |g: &mut Self| Box::new(g.condition(scope, d, some_rows));
        match self.rng.weighted(&weights) {
            1 => Expr::And(sub(self), sub(self)),
            2 => Expr::Or(sub(self), sub(self)),
            3 => Expr::Not(sub(self)),
            4 => {
                let ty = self.value_type(scope, false);
                Expr::IsNull(Box::new(self.expr(scope, ty, d, some_rows)), self.rng.chance(0.5))
            }
            5 => {
                let ty = if strings && self.rng.chance(0.4) { Ty::Str } else { Ty::Int };
                let operand = self.expr(scope, ty, d, some_rows);
                let list =
                    (0..self.rng.range(1, 5)).map(|_| self.literal_like(&operand, scope)).collect();
                Expr::In(Box::new(operand), list)
            }
            6 => {
                let operand = self.expr(scope, Ty::Str, d, some_rows);
                let pattern = self.pattern(&operand, scope);
                Expr::Like(Box::new(operand), pattern)
            }
            // A bare integer as a condition.
            7 => self.expr(scope, Ty::Int, d, some_rows),
            _ => self.comparison(scope, d, some_rows),
        }
    }

    fn comparison(&mut self, scope: &[Col], depth: usize, some_rows: bool) -> Expr {
        let op = *self.rng.pick(&[Cmp::Eq, Cmp::Ne, Cmp::Lt, Cmp::Le, Cmp::Gt, Cmp::Ge]);
        let ty = self.value_type(scope, false);
        let a = self.expr(scope, ty, depth, some_rows);
        let b = if self.rng.chance(0.5) {
            self.literal_like(&a, scope)
        } else {
            self.expr(scope, ty, depth, some_rows)
        };
        let (a, b) = if self.rng.chance(0.5) { (a, b) } else { (b, a) };
        Expr::Cmp(op, Box::new(a), Box::new(b))
    }

    /// A `LIKE` pattern, often a value of `operand`'s column cut short.
    fn pattern(&mut self, operand: &Expr, scope: &[Col]) -> Vec<u8> {
        let value = match operand {
            Expr::Col(name, _) => self.sample(name),
            _ => None,
        };
        let text = match value {
            Some(Value::Str(s)) => String::from_utf8_lossy(&s).into_owned(),
            _ => String::from_utf8_lossy(&self.str_literal(scope)).into_owned(),
        };
        let cut: String = text.chars().take(self.rng.range(0, text.chars().count())).collect();
        let pattern = match self.rng.below(5) {
            0 => text,
            1 => format!("{cut}%"),
            2 => format!("%{cut}%"),
            3 => format!("{cut}_%"),
            _ => {
                (*self.rng.pick(&["%", "", "a%", "%a", "a%b%", "%%", "_", "__%", "a_"])).to_string()
            }
        };
        // `_` is a byte to pipitdb and a character to DuckDB.
        if self.non_ascii { pattern.replace('_', "%") } else { pattern }.into_bytes()
    }

    // Stages.

    pub fn query(&mut self) -> Query {
        let at = if self.rng.chance(0.8) { 0 } else { self.rng.below(self.tables.len()) };
        let from = self.tables[at].name.clone();
        let mut query = Query { from, stages: Vec::new() };
        for _ in 0..self.rng.range(0, self.swarm.stages) {
            let scope =
                scopes(self.tables, &query).and_then(|s| s.last().cloned()).unwrap_or_default();
            let Some(mut stages) = self.stage(&query, &scope) else { continue };
            // Not so big that DuckDB takes long to plan it.
            let size: usize = stages.iter_mut().flat_map(Stage::exprs_mut).map(|e| e.size()).sum();
            let before = query.stages.len();
            query.stages.extend(stages);
            if size > 200 || sql(self.tables, &query).is_none() {
                query.stages.truncate(before);
            }
        }
        if self.rng.chance(0.3 * self.w(Feature::EndLimit)) {
            let limit = self.limit();
            query.stages.push(limit);
            if sql(self.tables, &query).is_none() {
                query.stages.pop();
            }
        }
        query
    }

    fn limit(&mut self) -> Stage {
        let n = match self.rng.below(4) {
            0 => 0,
            1 => 1,
            2 => self.rng.range(2, 20) as u64,
            _ => *self.rng.pick(&[100, 2047, 2048, 2049, 5000]),
        };
        Stage::Limit(n, self.rng.chance(0.3).then(|| *self.rng.pick(&[0, 1, 2, 5, 100, 2048])))
    }

    fn stage(&mut self, query: &Query, scope: &[Col]) -> Option<Vec<Stage>> {
        let weights = [
            self.w(Feature::Where) * 2.0,
            self.w(Feature::Extend),
            self.w(Feature::Select),
            self.w(Feature::Aggregate),
            self.w(Feature::OrderBy) + self.w(Feature::OrderLimit),
            self.w(Feature::Join) + self.w(Feature::LeftJoin) + self.w(Feature::CrossJoin),
        ];
        let depth = self.swarm.depth;
        Some(vec![match self.rng.weighted(&weights) {
            0 => Stage::Where(self.condition(scope, depth, false)),
            1 => {
                let items = (0..self.rng.range(1, 3)).map(|_| {
                    let ty = self.value_type(scope, true);
                    (self.expr(scope, ty, depth, false), self.name("e"))
                });
                Stage::Extend(items.collect())
            }
            2 => {
                let mut items: Vec<(Expr, Option<String>)> = Vec::new();
                for c in scope.iter().filter(|c| c.name.chars().all(char::is_alphanumeric)) {
                    if self.rng.chance(0.6) {
                        let alias = self.rng.chance(0.1).then(|| self.name("s"));
                        items.push((Expr::Col(c.name.clone(), c.ty), alias));
                    }
                }
                for _ in 0..self.rng.range(0, 2) {
                    let ty = self.value_type(scope, true);
                    let e = self.expr(scope, ty, depth, false);
                    items.push((e, Some(self.name("s"))));
                }
                for i in (1..items.len()).rev() {
                    items.swap(i, self.rng.below(i + 1));
                }
                Stage::Select(items)
            }
            3 => self.aggregate(scope, depth),
            4 => {
                let candidates = Self::referable(scope);
                if candidates.is_empty() {
                    return None;
                }
                let mut keys: Vec<(String, bool)> = Vec::new();
                for _ in 0..self.rng.range(1, 3) {
                    let c = self.rng.pick(&candidates);
                    if !keys.iter().any(|(k, _)| *k == c.name) {
                        keys.push((c.name.clone(), self.rng.chance(0.4)));
                    }
                }
                let limit = self.w(Feature::OrderLimit) / weights[4];
                if !self.rng.chance(limit) {
                    return Some(vec![Stage::OrderBy(keys)]);
                }
                // Ties at the cut would make which rows are kept undefined,
                // so every column breaks them.
                for c in candidates {
                    if !keys.iter().any(|(k, _)| *k == c.name) {
                        keys.push((c.name.clone(), self.rng.chance(0.3)));
                    }
                }
                return Some(vec![Stage::OrderBy(keys), self.limit()]);
            }
            _ => self.join(query, scope)?,
        }])
    }

    fn referable(scope: &[Col]) -> Vec<&Col> {
        scope.iter().filter(|c| c.referable()).collect()
    }

    fn aggregate(&mut self, scope: &[Col], depth: usize) -> Stage {
        let mut keys: Vec<(Expr, Option<String>)> = Vec::new();
        // Not doubles, which main doesn't group by yet.
        let groupable: Vec<&Col> =
            Self::referable(scope).into_iter().filter(|c| c.ty != Ty::Double).collect();
        for _ in 0..if self.w(Feature::GroupBy) > 0.0 { self.rng.range(0, 3) } else { 0 } {
            if self.rng.chance(0.75) && !groupable.is_empty() {
                let c = self.rng.pick(&groupable);
                if !keys.iter().any(|(e, _)| matches!(e, Expr::Col(n, _) if *n == c.name)) {
                    let alias = self.rng.chance(0.2).then(|| self.name("k"));
                    keys.push((Expr::Col(c.name.clone(), c.ty), alias));
                }
            } else {
                let ty = if self.rng.chance(0.5) { Ty::Int } else { Ty::Str };
                keys.push((self.expr(scope, ty, depth.min(2), false), Some(self.name("k"))));
            }
        }
        let aggregates = (0..self.rng.range(1, 4)).map(|_| self.agg(scope, depth)).collect();
        Stage::Aggregate { aggregates, keys }
    }

    fn agg(&mut self, scope: &[Col], depth: usize) -> Agg {
        use AggFn::{Avg, Count, CountStar, Max, Min, Sum};
        let function = *self.rng.pick(&[CountStar, Count, Sum, Sum, Min, Max, Avg]);
        if function == CountStar {
            let name = self.rng.chance(0.8).then(|| self.name("g"));
            return Agg { function, distinct: false, argument: None, name };
        }
        let ty = match function {
            Sum | Avg
                if self.rng.chance(0.5) && !Self::columns_of(scope, Ty::Double).is_empty() =>
            {
                Ty::Double
            }
            // Only integers are counted on main yet.
            Sum | Avg | Count => Ty::Int,
            _ => self.value_type(scope, false),
        };
        let columns = Self::columns_of(scope, ty);
        let argument = if !columns.is_empty() && self.rng.chance(0.7) {
            let c = self.rng.pick(&columns);
            Expr::Col(c.name.clone(), c.ty)
        } else {
            self.expr(scope, ty, depth.min(2), false)
        };
        let computed = !matches!(argument, Expr::Col(..));
        let name = (computed || self.rng.chance(0.85)).then(|| self.name("g"));
        let distinct = self.rng.chance(0.3 * self.w(Feature::Distinct).min(2.0));
        Agg { function, distinct, argument: Some(argument), name }
    }

    fn join(&mut self, query: &Query, scope: &[Col]) -> Option<Stage> {
        let joined = query.tables();
        let others: Vec<&Table> =
            self.tables.iter().filter(|t| !joined.contains(&t.name)).collect();
        if others.is_empty() {
            return None;
        }
        let table = *self.rng.pick(&others);
        let kinds = [self.w(Feature::Join), self.w(Feature::LeftJoin), self.w(Feature::CrossJoin)];
        let kind = [JoinKind::Inner, JoinKind::Left, JoinKind::Cross][self.rng.weighted(&kinds)];
        // The rows so far could be as many as all their tables' rows' product.
        let rows = |name: &String| {
            self.tables.iter().find(|t| t.name == *name).map_or(1, |t| t.rows.max(1))
        };
        let probe = joined.iter().fold(1_usize, |n, t| n.saturating_mul(rows(t)));
        if kind == JoinKind::Cross {
            let small = probe.saturating_mul(table.rows) <= 50_000;
            return small.then(|| Stage::Join { kind, table: table.name.clone(), on: None });
        }
        let build: Vec<Col> =
            table.columns.iter().map(|c| Col::new(&c.name, Ty::of(c.ty))).collect();
        let pairs: Vec<(&Col, &Col)> = Self::referable(scope)
            .into_iter()
            .flat_map(|a| build.iter().filter(move |b| a.ty == b.ty).map(move |b| (a, b)))
            .collect();
        if pairs.is_empty() {
            return None;
        }
        let (a, b) = *self.rng.pick(&pairs);
        if self.join_rows(a, b, probe) > 300_000 {
            return None;
        }
        let mut on = Expr::Cmp(
            Cmp::Eq,
            Box::new(Expr::Col(a.name.clone(), a.ty)),
            Box::new(Expr::Col(b.name.clone(), b.ty)),
        );
        if self.rng.chance(0.3) {
            let both: Vec<Col> = scope.iter().chain(&build).cloned().collect();
            on = Expr::And(Box::new(on), Box::new(self.condition(&both, 1, false)));
        }
        Some(Stage::Join { kind, table: table.name.clone(), on: Some(on) })
    }

    /// How many rows joining `a` of the `probe` rows so far with `b` could
    /// make, at most.
    fn join_rows(&self, a: &Col, b: &Col, probe: usize) -> usize {
        let values = |name: &str| {
            self.tables.iter().flat_map(|t| &t.columns).find(|c| c.name == name).map(|c| &c.values)
        };
        let mut build = std::collections::HashMap::new();
        for v in values(&b.name).into_iter().flatten().filter(|v| !v.is_null()) {
            *build.entry(v.show()).or_insert(0_usize) += 1;
        }
        match values(&a.name) {
            Some(probes) if probes.len() == probe => {
                probes.iter().map(|v| build.get(&v.show()).copied().unwrap_or(0)).sum()
            }
            _ => probe.saturating_mul(build.values().copied().max().unwrap_or(1)),
        }
    }
}
