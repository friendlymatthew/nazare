use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};

use crate::{
    catalog::{Catalog, TableId},
    query::{
        expr::Expr,
        logical::{Assignment, LogicalField, LogicalPlan, ScanColumn},
    },
    storage::Column,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineId(pub usize);

/// We represent the physical plan as a DAG
///
/// i'll note: for simple queries, we don't really need a graph.
/// a single pipeline is probably chill
#[derive(Debug)]
pub struct PhysicalPlan<'a> {
    pub pipelines: Vec<Pipeline<'a>>,
}

/// A pipeline is a sequence of operations that can process data together without
/// having to materialize a complete intermediate relation between each op
///
/// For example:
///     select price * quantity
///     from orders
///     where quantity > 10
///
/// we could do this by:
///     1. reading the columns from orders
///     2. filtering rows where quantity > 10
///     3. compute price * quantity
///     4. write the results
///
/// we can do all 4 of these ops in a single GPU kernel
///
/// ```text
///     input
///         scan(orders)
///
///     operators
///         filter(quantity > 10)
///         project(price * quantity)
///
///     output
///         materialize
/// ```
#[derive(Debug)]
pub struct Pipeline<'a> {
    pub input: Input<'a>,
    pub operators: Vec<Operator<'a>>,
    pub output: Output<'a>,
}

/// An input answers where a pipeline gets its data
///
/// The input is responsible for establishing the initial stream of rows
/// Either we can read directly from table columns or we might read
/// intermediate results produced by another pipeline
#[derive(Debug)]
pub enum Input<'a> {
    Scan {
        columns: Vec<PhysicalColumn<'a>>,
        row_count: usize,
    },
    Intermediate {
        pipeline: PipelineId,
    },
}

#[derive(Debug)]
pub struct PhysicalColumn<'a> {
    pub output: &'a LogicalField,
    pub column: &'a Column,
}

/// The intermediate steps that transform rows as they flow from a pipeline's
/// input to its output
#[derive(Debug)]
pub enum Operator<'a> {
    Filter { predicate: &'a Expr },
    Project { assignments: &'a [Assignment] },
}

#[derive(Debug)]
pub enum Output<'a> {
    Materialize {
        columns: Vec<MaterializedColumn<'a>>,
        selection: Selection,
    },
}

#[derive(Debug)]
pub enum MaterializedColumn<'a> {
    Existing {
        field: &'a LogicalField,
        column: &'a Column,
    },
    Computed {
        field: &'a LogicalField,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Selection {
    All,
    Bitmap,
}

pub struct PhysicalPlanner<'a> {
    catalog: &'a Catalog,
}

impl<'a> PhysicalPlanner<'a> {
    pub fn new(catalog: &'a Catalog) -> Self {
        Self { catalog }
    }

    pub fn plan<'plan>(&self, logical: &'plan LogicalPlan) -> Result<PhysicalPlan<'plan>>
    where
        'a: 'plan,
    {
        let mut operators = Vec::new();
        let input = self.collect_pipeline(logical, &mut operators)?;

        let output = Self::plan_output(&input, &operators)?;

        let pipeline = Pipeline {
            input,
            operators,
            output,
        };

        Ok(PhysicalPlan {
            pipelines: vec![pipeline],
        })
    }

    fn plan_output<'plan>(
        input: &Input<'plan>,
        operators: &[Operator<'plan>],
    ) -> Result<Output<'plan>> {
        let Input::Scan { columns, .. } = input else {
            bail!("intermediate inputs are not supported yet");
        };

        let mut selection = Selection::All;
        let mut outputs: Vec<_> = columns
            .iter()
            .map(|scan| MaterializedColumn::Existing {
                field: scan.output,
                column: scan.column,
            })
            .collect();

        for operator in operators {
            match operator {
                Operator::Filter { .. } => selection = Selection::Bitmap,
                Operator::Project { assignments } => {
                    // only direct references to stored values can reuse their buffers
                    let inputs: HashMap<_, _> = outputs
                        .drain(..)
                        .map(|output| match output {
                            MaterializedColumn::Existing { field, column } => {
                                (field.id, Some(column))
                            }
                            MaterializedColumn::Computed { field } => (field.id, None),
                        })
                        .collect();

                    for assignment in *assignments {
                        let field = &assignment.output;
                        let source = match &assignment.expr {
                            Expr::Column { id, .. } => {
                                *inputs.get(id).context("unknown projection column")?
                            }
                            _ => None,
                        };
                        outputs.push(match source {
                            Some(column) => MaterializedColumn::Existing { field, column },
                            None => MaterializedColumn::Computed { field },
                        });
                    }
                }
            }
        }
        Ok(Output::Materialize {
            columns: outputs,
            selection,
        })
    }

    fn plan_scan<'plan>(
        &self,
        table_id: TableId,
        columns: &'plan [ScanColumn],
    ) -> Result<Input<'plan>>
    where
        'a: 'plan,
    {
        let table = self
            .catalog
            .table_by_id(table_id)
            .context("scan table no longer exists")?;

        let mut physical_columns = Vec::with_capacity(columns.len());

        for scan in columns {
            let column = table
                .columns()
                .get(scan.source_index)
                .context("scan column index out of bounds")?;

            ensure!(
                column.field().data_type == scan.output.field_ref.data_type,
                "scan column type mismatch"
            );

            physical_columns.push(PhysicalColumn {
                output: &scan.output,
                column,
            });
        }

        Ok(Input::Scan {
            columns: physical_columns,
            row_count: table.row_count(),
        })
    }

    fn collect_pipeline<'plan>(
        &self,
        logical: &'plan LogicalPlan,
        operators: &mut Vec<Operator<'plan>>,
    ) -> Result<Input<'plan>>
    where
        'a: 'plan,
    {
        match logical {
            LogicalPlan::Scan { table, columns } => self.plan_scan(*table, columns),
            LogicalPlan::Filter { input, predicate } => {
                let source = self.collect_pipeline(input, operators)?;
                operators.push(Operator::Filter { predicate });
                Ok(source)
            }
            LogicalPlan::Projection { input, assignments } => {
                let source = self.collect_pipeline(input, operators)?;
                operators.push(Operator::Project { assignments });
                Ok(source)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DataType, IntegerType,
        gpu::GpuContext,
        query::{binder::Binder, optimizer::optimizer},
        storage::{Field, Table},
    };
    use sqlparser::{dialect::GenericDialect, parser::Parser};
    use std::ptr;

    fn places() -> Result<Catalog> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let population = Field {
            name: "population".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        catalog.register(
            "places",
            Table::new([
                Column::upload_fixed(&gpu, population, &[2_000_000i32, 9_000_000])?,
                Column::upload_utf8(&gpu, "city", &["Paris", "London"])?,
                Column::upload_utf8(&gpu, "country", &["France", "England"])?,
            ])?,
        )?;
        Ok(catalog)
    }

    fn optimize(catalog: &Catalog, sql: &str) -> Result<LogicalPlan> {
        let statement = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        Ok(optimizer(Binder::new(catalog).try_bind(&statement)?))
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn plans_optimized_scan() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select country, city, country as name from places",
        )?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;

        let [pipeline] = plan.pipelines.as_slice() else {
            panic!("expected one pipeline");
        };
        let Input::Scan { columns, row_count } = &pipeline.input else {
            panic!("expected scan");
        };
        assert_eq!(*row_count, 2);
        assert!(pipeline.operators.is_empty());
        let Output::Materialize {
            columns: results,
            selection,
        } = &pipeline.output;
        assert_eq!(*selection, Selection::All);
        assert_eq!(results.len(), 3);

        let LogicalPlan::Scan {
            columns: outputs, ..
        } = &logical
        else {
            panic!("expected folded projection");
        };
        let stored = catalog.table_by_name("places").unwrap().columns();
        assert_eq!(columns.len(), 3);
        for (i, source) in [2, 1, 2].into_iter().enumerate() {
            assert!(ptr::eq(columns[i].output, &outputs[i].output));
            let MaterializedColumn::Existing { field, column } = &results[i] else {
                panic!("expected stored column");
            };
            assert!(ptr::eq(*field, columns[i].output));
            assert!(ptr::eq(*column, &stored[source]));
            assert!(ptr::eq(columns[i].column, &stored[source]));
        }
        assert_ne!(columns[0].output.id, columns[2].output.id);
        assert_eq!(columns[2].output.field_ref.name, "name");
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn plans_filtered_projection() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(&catalog, "select city from places where country = 'France'")?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;

        let [pipeline] = plan.pipelines.as_slice() else {
            panic!("expected one pipeline");
        };
        let Input::Scan { columns, .. } = &pipeline.input else {
            panic!("expected scan");
        };
        let stored = catalog.table_by_name("places").unwrap().columns();
        assert_eq!(columns.len(), 2);
        assert!(ptr::eq(columns[0].column, &stored[1]));
        assert!(ptr::eq(columns[1].column, &stored[2]));
        assert!(matches!(
            pipeline.operators.as_slice(),
            [Operator::Filter { .. }, Operator::Project { .. }]
        ));
        let Output::Materialize {
            columns: results,
            selection,
        } = &pipeline.output;
        assert_eq!(*selection, Selection::Bitmap);
        let [MaterializedColumn::Existing { field, column }] = results.as_slice() else {
            panic!("expected only the city column");
        };
        assert_eq!(field.field_ref.name, "city");
        assert!(ptr::eq(*column, &stored[1]));
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn materializes_only_computed_values() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select city as place, population > 3000000 as large, city from places",
        )?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
        let pipeline = &plan.pipelines[0];
        let [Operator::Project { assignments }] = pipeline.operators.as_slice() else {
            panic!("expected a projection");
        };
        let Output::Materialize { columns, selection } = &pipeline.output;
        assert_eq!(*selection, Selection::All);
        let [
            MaterializedColumn::Existing {
                field: place,
                column: first,
            },
            MaterializedColumn::Computed { field: large },
            MaterializedColumn::Existing {
                field: city,
                column: last,
            },
        ] = columns.as_slice()
        else {
            panic!("expected two stored columns and a computed boolean");
        };
        assert!(ptr::eq(*first, *last));
        assert_eq!(place.field_ref.name, "place");
        assert_ne!(place.id, city.id);
        assert!(ptr::eq(*large, &assignments[1].output));
        assert_eq!(large.field_ref.data_type, DataType::Boolean);
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn rejects_invalid_scan() -> Result<()> {
        let mut catalog = places()?;
        let logical = optimize(&catalog, "select city from places")?;
        for (index, expected) in [(usize::MAX, "out of bounds"), (0, "type mismatch")] {
            let mut invalid = logical.clone();
            let LogicalPlan::Scan { columns, .. } = &mut invalid else {
                panic!("expected scan");
            };
            columns[0].source_index = index;
            let error = PhysicalPlanner::new(&catalog).plan(&invalid).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }

        catalog.remove("places").unwrap();
        let error = PhysicalPlanner::new(&catalog).plan(&logical).unwrap_err();
        assert!(error.to_string().contains("no longer exists"), "{error}");
        Ok(())
    }
}
