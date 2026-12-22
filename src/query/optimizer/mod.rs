mod equality;
mod join;
mod join_order;
mod predicate;
pub(super) mod selectivity;

pub use join_order::reorder_joins;

use std::{
    collections::{HashMap, HashSet},
    mem,
    ops::ControlFlow,
};

use super::{
    expr::Expr,
    logical::{
        AggregateFunction, AggregateOutput, AggregateValue, Assignment, ColumnId, LogicalPlan,
        ScanColumn,
    },
};

#[derive(Default)]
struct RequiredColumns {
    words: Vec<u64>,
}

impl RequiredColumns {
    fn insert(&mut self, ColumnId(id): ColumnId) {
        let word = (id / u64::BITS) as usize;

        if word >= self.words.len() {
            self.words.resize(word + 1, 0);
        }

        self.words[word] |= 1u64 << (id % u64::BITS);
    }

    fn contains(&self, ColumnId(id): ColumnId) -> bool {
        self.words
            .get((id / u64::BITS) as usize)
            .is_some_and(|word| word & (1u64 << (id % u64::BITS)) != 0)
    }
}

pub fn optimizer(mut plan: LogicalPlan) -> LogicalPlan {
    let mut required = RequiredColumns::default();
    let _ = plan.visit_outputs(&mut |field| {
        required.insert(field.id);
        ControlFlow::<()>::Continue(())
    });

    plan = prune_columns(plan, &mut required, true);
    eliminate_projection(&mut plan);

    plan
}

// fold direct column references into scans from the bottom up
fn eliminate_projection(plan: &mut LogicalPlan) {
    let (input, assignments) = match plan {
        LogicalPlan::WithInputs { body, .. } => return eliminate_projection(body),
        LogicalPlan::Cte { .. } | LogicalPlan::Scan { .. } => return,
        LogicalPlan::InnerJoin { left, right, .. } => {
            eliminate_projection(left);
            return eliminate_projection(right);
        }
        LogicalPlan::Limit { input, .. } => return eliminate_projection(input),
        LogicalPlan::Filter { input, .. }
        | LogicalPlan::OrderBy { input, .. }
        | LogicalPlan::Aggregate { input, .. } => {
            return eliminate_projection(input);
        }
        LogicalPlan::Projection { input, assignments } => (input, assignments),
    };

    eliminate_projection(input);

    let LogicalPlan::Scan {
        table,
        columns,
        qualifier,
    } = input.as_mut()
    else {
        return;
    };

    if assignments
        .iter()
        .any(|a| !matches!(a.expr, Expr::Column { .. }))
    {
        return;
    }

    // after pruning, projections in scan order only need new output metadata
    let in_order = columns.len() == assignments.len()
        && columns
            .iter()
            .zip(assignments.iter())
            .all(|(column, a)| matches!(a.expr, Expr::Column { id, .. } if id == column.output.id));

    if in_order {
        for (column, assignment) in columns.iter_mut().zip(assignments.drain(..)) {
            column.output = assignment.output;
        }
    } else {
        // resolve reordered or repeated references before changing the scan
        let sources = columns
            .iter()
            .map(|column| (column.output.id, column.source_index))
            .collect::<HashMap<_, _>>();

        let indices = assignments
            .iter()
            .map(|a| match a.expr {
                Expr::Column { id, .. } => sources.get(&id).copied(),
                _ => None,
            })
            .collect::<Option<Vec<_>>>();

        let Some(indices) = indices else { return };

        columns.clear();
        columns.extend(
            assignments
                .drain(..)
                .zip(indices)
                .map(|(assignment, source_index)| ScanColumn {
                    output: assignment.output,
                    source_index,
                }),
        );
    }

    *plan = LogicalPlan::Scan {
        table: *table,
        qualifier: mem::take(qualifier),
        columns: mem::take(columns),
    };
}

// Query-wide IDs let all operators share one growing set of dependencies.
// All supported aggregates ignore input order. Discard sorts before collecting
// their keys so columns used only for ordering can also disappear.
fn prune_columns(plan: LogicalPlan, required: &mut RequiredColumns, ordered: bool) -> LogicalPlan {
    use LogicalPlan::*;
    match plan {
        WithInputs { inputs, body } => WithInputs {
            inputs: inputs
                .into_iter()
                .map(|(kind, plan)| (kind, optimizer(plan)))
                .collect(),
            body: Box::new(prune_columns(*body, required, ordered)),
        },
        OrderBy { input, keys } => {
            if !ordered {
                return prune_columns(*input, required, false);
            }
            for key in &keys {
                required.insert(key.column);
            }
            OrderBy {
                input: Box::new(prune_columns(*input, required, true)),
                keys,
            }
        }
        Limit {
            input,
            count,
            offset,
        } => Limit {
            offset,
            input: Box::new(prune_columns(*input, required, true)),
            count,
        },
        InnerJoin {
            distinct_right,
            left,
            right,
            mut keys,
            predicates,
            mut columns,
        } => {
            let (left, right, predicates) = join::normalize(*left, *right, predicates, &mut keys);
            // Match-only inputs are needed by the children, not the join output.
            columns.retain(|&id| required.contains(id));
            for predicate in &predicates {
                predicate.visit_columns(&mut |id| required.insert(id));
            }
            for key in &keys {
                required.insert(key.left);
                required.insert(key.right);
            }
            InnerJoin {
                distinct_right,
                left: Box::new(prune_columns(left, required, false)),
                right: Box::new(prune_columns(right, required, false)),
                predicates,
                keys,
                columns,
            }
        }
        Cte {
            slot,
            qualifier,
            mut columns,
        } => {
            columns.retain(|column| required.contains(column.output.id));
            Cte {
                slot,
                qualifier,
                columns,
            }
        }
        Scan {
            table,
            mut columns,
            qualifier,
        } => {
            columns.retain(|column| required.contains(column.output.id));
            Scan {
                table,
                columns,
                qualifier,
            }
        }
        Aggregate {
            input,
            mut keys,
            mut outputs,
        } => {
            for &key in &keys {
                required.insert(key);
            }
            for output in &outputs {
                for arg in output.value.arguments() {
                    arg.visit_columns(&mut |id| required.insert(id));
                }
            }
            let input = prune_columns(*input, required, false);
            let input = fuse_aggregate_input(input, &mut keys, &mut outputs);
            Aggregate {
                input: Box::new(input),
                keys,
                outputs,
            }
        }
        Filter { input, predicate } => {
            predicate.visit_columns(&mut |id| required.insert(id));
            Filter {
                input: Box::new(prune_columns(*input, required, ordered)),
                predicate,
            }
        }
        Projection {
            input,
            mut assignments,
        } => {
            assignments.retain(|a| required.contains(a.output.id));
            for assignment in &assignments {
                assignment.expr.visit_columns(&mut |id| required.insert(id));
            }
            Projection {
                input: Box::new(prune_columns(*input, required, ordered)),
                assignments,
            }
        }
    }
}

// Peel projections into aggregate arguments and intervening filters. Group keys
// still need stored columns, so stop at a projection that computes a key.
fn fuse_aggregate_input(
    mut input: LogicalPlan,
    keys: &mut Vec<ColumnId>,
    outputs: &mut [AggregateOutput],
) -> LogicalPlan {
    let mut predicates: Vec<Expr> = Vec::new();
    loop {
        match input {
            LogicalPlan::Filter {
                input: child,
                predicate,
            } => {
                predicates.push(predicate);
                input = *child;
            }
            LogicalPlan::Projection {
                ref assignments,
                input: child,
            } if inline_projection(assignments, keys, outputs, &mut predicates) => {
                input = *child;
            }
            _ => break,
        }
    }
    // A computed grouping key needs a projection, but materializing a
    // decimal measure there can truncate products before SUM widens them.
    if predicates.is_empty()
        && let LogicalPlan::Projection {
            input: child,
            assignments,
        } = &mut input
        && matches!(child.as_ref(), LogicalPlan::InnerJoin { .. })
    {
        let mut needed = HashSet::new();
        for out in outputs.iter_mut() {
            if let AggregateValue::Function(AggregateFunction::Sum(arg)) = &mut out.value
                && let Expr::Column { id, .. } = arg
                && !keys.contains(id)
                && let Some(source) = assignments.iter().find(|a| a.output.id == *id)
                && matches!(source.expr, Expr::Binary { .. })
            {
                *arg = source.expr.clone();
                arg.visit_columns(&mut |id| {
                    needed.insert(id);
                });
            }
        }
        if !needed.is_empty() {
            let mut keep: HashSet<_> = keys.iter().copied().collect();
            for arg in outputs.iter().flat_map(|o| o.value.arguments()) {
                arg.visit_columns(&mut |id| {
                    keep.insert(id);
                });
            }
            assignments.retain(|a| keep.contains(&a.output.id));
            let _ = child.visit_outputs(&mut |field| {
                if needed.remove(&field.id) {
                    assignments.push(Assignment {
                        output: field.clone(),
                        expr: Expr::from(field),
                    });
                }
                ControlFlow::<()>::Continue(())
            });
        }
    }
    for predicate in predicates.into_iter().rev() {
        input = LogicalPlan::Filter {
            input: Box::new(input),
            predicate,
        };
    }
    input
}

fn inline_projection(
    assignments: &[Assignment],
    keys: &mut Vec<ColumnId>,
    outputs: &mut [AggregateOutput],
    predicates: &mut [Expr],
) -> bool {
    use AggregateFunction::*;
    let bindings: HashMap<_, _> = assignments.iter().map(|a| (a.output.id, &a.expr)).collect();
    let source = |key: ColumnId| match bindings.get(&key) {
        Some(Expr::Column { id, .. }) => Some(*id),
        _ => None,
    };
    if keys.iter().any(|&key| source(key).is_none()) {
        return false;
    }
    // Do not expand a shared computation into an exponentially
    // growing expression tree across nested projections.
    let mut used = HashSet::new();
    let arguments = outputs.iter().flat_map(|o| o.value.arguments());
    for expr in arguments.chain(predicates.iter()) {
        used.clear();
        let mut shared = false;
        expr.visit_columns(&mut |id| {
            if !matches!(bindings[&id], Expr::Column { .. }) && !used.insert(id) {
                shared = true;
            }
        });
        if shared {
            return false;
        }
    }
    for key in keys.iter_mut() {
        *key = source(*key).unwrap();
    }
    // Different aliases may collapse onto the same key.
    let mut seen = HashSet::new();
    keys.retain(|id| seen.insert(*id));
    for output in outputs.iter_mut() {
        match &mut output.value {
            AggregateValue::Key(key) => *key = source(*key).unwrap(),
            AggregateValue::DivideSum { arg, .. } => inline(arg, &bindings),
            AggregateValue::SumRatio { args, .. } => {
                for arg in args {
                    inline(arg, &bindings);
                }
            }
            AggregateValue::Function(Count) => (),
            AggregateValue::Function(
                CountValid(arg) | Sum(arg) | Avg(arg) | Min(arg) | Max(arg),
            ) => inline(arg, &bindings),
        }
    }
    for predicate in predicates {
        inline(predicate, &bindings);
    }
    true
}

fn inline(expr: &mut Expr, bindings: &HashMap<ColumnId, &Expr>) {
    match expr {
        Expr::Column { id, .. } => *expr = bindings[id].clone(),
        Expr::Literal(_) => (),
        Expr::Dictionary { code, .. } => inline(code, bindings),
        Expr::Case {
            branches,
            otherwise,
        } => {
            for (condition, result) in branches {
                inline(condition, bindings);
                inline(result, bindings);
            }
            inline(otherwise, bindings);
        }
        Expr::Unary { expr, .. } | Expr::Cast { expr, .. } => inline(expr, bindings),
        Expr::Binary { left, right, .. } => {
            inline(left, bindings);
            inline(right, bindings);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catalog::Catalog,
        gpu::GpuContext,
        query::binder::Binder,
        storage::{Column, Table},
    };
    use anyhow::Result;
    use sqlparser::{dialect::GenericDialect, parser::Parser};

    #[test]
    fn bitmap_preserves_bits_across_word_boundaries() {
        let mut required = RequiredColumns::default();
        for id in [63, 64, 0, 64, 192] {
            required.insert(ColumnId(id));
        }

        for id in 0..=256 {
            assert_eq!(
                required.contains(ColumnId(id)),
                matches!(id, 0 | 63 | 64 | 192)
            );
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn folds_direct_projections_and_preserves_output_identity() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();

        let table = catalog.register(
            "places",
            Table::new([
                Column::upload_utf8(&gpu, "city", &["Paris"])?,
                Column::upload_utf8(&gpu, "country", &["France"])?,
            ])?,
        )?;

        let bind = |sql| {
            let statement = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
            Binder::new(&catalog).try_bind(&statement)
        };

        for (sql, sources) in [
            ("select * from places", &[0, 1][..]),
            ("select country as name from places", &[1][..]),
            (
                "select country, city, country as name from places",
                &[1, 0, 1][..],
            ),
        ] {
            let plan = bind(sql)?;
            let mut outputs = Vec::new();
            let _ = plan.visit_outputs(&mut |field| {
                outputs.push((field.id, field.field_ref.clone()));
                ControlFlow::<()>::Continue(())
            });

            let LogicalPlan::Scan {
                table: id, columns, ..
            } = optimizer(plan)
            else {
                panic!("expected scan for {sql}");
            };

            assert_eq!(id, table);
            assert_eq!(columns.len(), outputs.len());
            assert!(
                columns
                    .iter()
                    .map(|c| c.source_index)
                    .eq(sources.iter().copied())
            );

            for (column, (id, field)) in columns.iter().zip(outputs) {
                assert_eq!(column.output.id, id);
                assert!(std::sync::Arc::ptr_eq(&column.output.field_ref, &field));
            }
        }

        let computed = bind("select city, country = 'France' as local from places")?;

        assert!(matches!(
            optimizer(computed),
            LogicalPlan::Projection { .. }
        ));

        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn pruning_preserves_filter_inputs_and_source_indices() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();

        catalog.register(
            "places",
            Table::new([
                Column::upload_utf8(&gpu, "unused", &["x"])?,
                Column::upload_utf8(&gpu, "city", &["Paris"])?,
                Column::upload_utf8(&gpu, "country", &["France"])?,
            ])?,
        )?;

        let sql = "select city, city as name from places where country = 'France'";
        let statement = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let plan = Binder::new(&catalog).try_bind(&statement)?;

        let LogicalPlan::Projection { input, assignments } = optimizer(plan) else {
            panic!("expected projection");
        };

        assert_eq!(assignments.len(), 2);

        let LogicalPlan::Filter { input, .. } = *input else {
            panic!("expected filter");
        };

        let LogicalPlan::Scan { columns, .. } = *input else {
            panic!("expected scan");
        };

        assert_eq!(columns.len(), 2);

        for (column, index) in columns.iter().zip([1, 2]) {
            assert_eq!(column.source_index, index);
            assert_eq!(column.output.id, ColumnId(index as u32));
        }

        Ok(())
    }
}
