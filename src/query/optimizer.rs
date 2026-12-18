use std::{collections::HashMap, mem, ops::ControlFlow};

use super::{
    expr::Expr,
    logical::{AggregateFunction, AggregateValue, ColumnId, LogicalPlan, ScanColumn},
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

    fn aggregate(&mut self, function: &AggregateFunction) {
        if let Some(expr) = function.argument() {
            expr.visit_columns(&mut |id| self.insert(id));
        }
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

    prune_columns(&mut plan, &mut required);
    eliminate_projection(&mut plan);

    plan
}

// fold direct column references into scans from the bottom up
fn eliminate_projection(plan: &mut LogicalPlan) {
    let (input, assignments) = match plan {
        LogicalPlan::Scan { .. } => return,
        LogicalPlan::Filter { input, .. }
        | LogicalPlan::OrderBy { input, .. }
        | LogicalPlan::Aggregate { input, .. } => {
            return eliminate_projection(input);
        }
        LogicalPlan::Projection { input, assignments } => (input, assignments),
    };

    eliminate_projection(input);

    let LogicalPlan::Scan { table, columns } = input.as_mut() else {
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
        columns: mem::take(columns),
    };
}

// query wide ids let all operators share one growing set of dependencies
fn prune_columns(plan: &mut LogicalPlan, required: &mut RequiredColumns) {
    match plan {
        LogicalPlan::OrderBy { input, keys } => {
            for key in keys {
                required.insert(key.column);
            }

            prune_columns(input, required);
        }
        LogicalPlan::Scan { columns, .. } => {
            columns.retain(|column| required.contains(column.output.id));
        }
        LogicalPlan::Aggregate {
            input,
            keys,
            outputs,
        } => {
            for key in keys {
                required.insert(*key);
            }

            for output in outputs {
                if let AggregateValue::Function(function) = &output.value {
                    required.aggregate(function);
                }
            }

            prune_columns(input, required);
        }
        LogicalPlan::Filter { input, predicate } => {
            predicate.visit_columns(&mut |id| required.insert(id));

            prune_columns(input, required);
        }
        LogicalPlan::Projection { input, assignments } => {
            assignments.retain(|a| required.contains(a.output.id));

            for assignment in assignments {
                assignment.expr.visit_columns(&mut |id| required.insert(id));
            }

            prune_columns(input, required);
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

            let LogicalPlan::Scan { table: id, columns } = optimizer(plan) else {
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
