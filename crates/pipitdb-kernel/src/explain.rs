//! What planning expected of each plan node, beside the rows its runs
//! output: to judge estimates by their q-error, the larger of
//! expected/true and true/expected.

use alloc::vec::Vec;
use core::fmt::Write;
use core::sync::atomic::Ordering::Relaxed;

use crate::erase::Counted;
use crate::estimate::{Estimate, Source};
use crate::pipeline::Pipeline;
use crate::plan::{LogicalPlan, PlanNodeId};
use crate::step::Step;

/// A plan node, as planning expected it.
pub(crate) struct Expected {
    /// The node.
    node: PlanNodeId,
    /// How many nodes it is within.
    depth: usize,
    /// The rows expected.
    rows: u64,
    /// Where `rows` came from.
    source: Source,
    /// Whether it is a join.
    join: bool,
}

/// Each node of `plan`, from its root down, as planning expects it.
pub(crate) fn expected(plan: &LogicalPlan<'_>) -> Vec<Expected> {
    let mut estimates: Vec<Estimate> = Vec::with_capacity(plan.nodes.len());
    for node in plan.nodes.iter() {
        let inputs: Vec<Estimate> =
            node.children.iter().map(|&c| *at!(estimates, c as usize)).collect();
        estimates.push(node.op.estimate(&plan.exprs, &inputs));
    }
    let (mut expected, mut pending) = (Vec::new(), Vec::from([(plan.root, 0)]));
    while let Some((node, depth)) = pending.pop() {
        let estimate = at!(estimates, node as usize);
        let join = at!(plan.nodes, node as usize).op.as_join();
        let planned = join.and_then(|join| join.planned);
        let (rows, source) = planned.unwrap_or((estimate.rows.estimated, estimate.source));
        expected.push(Expected { node, depth, rows, source, join: join.is_some() });
        let children = &at!(plan.nodes, node as usize).children;
        pending.extend(children.iter().rev().map(|&child| (child, depth + 1)));
    }
    expected
}

/// The plan node a step outputs the rows of, and how many it has output.
pub(crate) fn counted<'s>(step: &'s Step<'_>) -> &'s Counted {
    match step {
        Step::Transform(transform) => &transform.counted,
        Step::Operator(operator) => &operator.counted,
    }
}

/// Writes a line for each node of `expected` a step of `pipelines` outputs
/// the rows of, and starts counting afresh. Returns the joins' q-errors.
pub(crate) fn write<'p>(
    out: &mut impl Write,
    expected: &[Expected],
    pipelines: impl Iterator<Item = &'p Pipeline<'p>>,
) -> Result<Vec<f64>, core::fmt::Error> {
    let mut found: Vec<Option<(&str, u64)>> = Vec::new();
    for pipeline in pipelines {
        let source = pipeline.source();
        let steps = pipeline.steps().iter().map(|step| match step {
            Step::Transform(transform) => (transform.name().0, counted(step)),
            Step::Operator(operator) => (operator.name().0, counted(step)),
        });
        for (name, counted) in core::iter::once((source.name().0, &source.counted)).chain(steps) {
            let node = counted.node.load(Relaxed) as usize;
            if node != u32::MAX as usize {
                found.resize(found.len().max(node + 1), None);
                *at_mut!(found, node) = Some((name, counted.rows.swap(0, Relaxed)));
            }
        }
    }
    let mut joins = Vec::new();
    for e in expected {
        let Some(&Some((name, rows))) = found.get(e.node as usize) else { continue };
        #[expect(clippy::cast_precision_loss, reason = "a ratio")]
        let (estimated, true_rows) = (e.rows.max(1) as f64, rows.max(1) as f64);
        let q = (estimated / true_rows).max(true_rows / estimated);
        if e.join {
            joins.push(q);
        }
        let indent = 2 * e.depth;
        let (estimated, source) = (e.rows, e.source);
        writeln!(
            out,
            "{:indent$}{name}  est {estimated}  true {rows}  q {q:.1}  [{source:?}]",
            ""
        )?;
    }
    Ok(joins)
}
