use anyhow::{Context, Result, ensure};

use crate::{
    catalog::{Catalog, TableId},
    query::{
        expr::Expr,
        logical::{AggregateOutput, Assignment, ColumnId, LogicalField, LogicalPlan, ScanColumn},
    },
    storage::Column,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineId(pub usize);

/// pipelines form a dependency graph through intermediate inputs
#[derive(Debug)]
pub struct PhysicalPlan<'a> {
    pub pipelines: Vec<Pipeline<'a>>,
}

/// operations that share one input stream without materializing intermediate rows
#[derive(Debug)]
pub struct Pipeline<'a> {
    pub input: Input<'a>,
    pub operators: Vec<Operator<'a>>,
    pub output: Output<'a>,
}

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

#[derive(Debug)]
pub enum Operator<'a> {
    Filter { predicate: &'a Expr },
    Project { assignments: &'a [Assignment] },
}

#[derive(Debug)]
pub enum Output<'a> {
    Aggregate {
        strategy: AggregateStrategy,
        outputs: &'a [AggregateOutput],
    },
    Materialize {
        fields: Vec<&'a LogicalField>,
        strategy: Materialization,
    },
}

/// the grouping key belongs to the strategy even if it is absent from the select list
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggregateStrategy {
    Global,
    Grouped { key: ColumnId },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Materialization {
    Direct,
    Compact(Compaction),
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Compaction {
    #[default]
    Stable,
    GlobalAtomic,
    WorkgroupAtomic,
}

pub struct PhysicalPlanner<'a> {
    catalog: &'a Catalog,
    compaction: Compaction,
}

impl<'a> PhysicalPlanner<'a> {
    pub fn new(catalog: &'a Catalog) -> Self {
        Self {
            catalog,
            compaction: Compaction::Stable,
        }
    }

    /// atomic strategies may reorder matching rows
    pub fn with_compaction(mut self, compaction: Compaction) -> Self {
        self.compaction = compaction;
        self
    }

    pub fn plan<'plan>(&self, logical: &'plan LogicalPlan) -> Result<PhysicalPlan<'plan>>
    where
        'a: 'plan,
    {
        Ok(PhysicalPlan {
            pipelines: vec![self.plan_node(logical)?],
        })
    }

    fn plan_node(&self, node: &'a LogicalPlan) -> Result<Pipeline<'a>> {
        match node {
            LogicalPlan::Scan { table, columns } => self.plan_scan(*table, columns),
            LogicalPlan::Aggregate {
                input,
                keys,
                outputs,
            } => self.plan_aggregate(input, keys, outputs),
            LogicalPlan::Filter { input, predicate } => self.plan_filter(input, predicate),
            LogicalPlan::Projection { input, assignments } => {
                self.plan_projection(input, assignments)
            }
        }
    }

    fn plan_aggregate(
        &self,
        input: &'a LogicalPlan,
        keys: &[ColumnId],
        outputs: &'a [AggregateOutput],
    ) -> Result<Pipeline<'a>> {
        let mut pipeline = self.plan_node(input)?;
        ensure!(
            matches!(pipeline.output, Output::Materialize { .. }),
            "nested aggregates are unsupported"
        );

        let strategy = match keys {
            [] => AggregateStrategy::Global,
            &[key] => AggregateStrategy::Grouped { key },
            _ => anyhow::bail!("only a single group by column is supported"),
        };

        pipeline.output = Output::Aggregate { strategy, outputs };

        Ok(pipeline)
    }

    fn plan_filter(&self, input: &'a LogicalPlan, predicate: &'a Expr) -> Result<Pipeline<'a>> {
        let mut pipeline = self.plan_node(input)?;
        pipeline.operators.push(Operator::Filter { predicate });

        let Output::Materialize { strategy, .. } = &mut pipeline.output else {
            anyhow::bail!("cannot apply a row operator after aggregation")
        };
        *strategy = Materialization::Compact(self.compaction);

        Ok(pipeline)
    }

    fn plan_projection(
        &self,
        input: &'a LogicalPlan,
        assignments: &'a [Assignment],
    ) -> Result<Pipeline<'a>> {
        let mut pipeline = self.plan_node(input)?;
        pipeline.operators.push(Operator::Project { assignments });

        let Output::Materialize { fields, .. } = &mut pipeline.output else {
            anyhow::bail!("cannot apply a row operator after aggregation")
        };
        fields.clear();
        fields.extend(assignments.iter().map(|a| &a.output));

        Ok(pipeline)
    }

    fn plan_scan(&self, table_id: TableId, columns: &'a [ScanColumn]) -> Result<Pipeline<'a>> {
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

        Ok(Pipeline {
            input: Input::Scan {
                columns: physical_columns,
                row_count: table.row_count(),
            },
            operators: Vec::new(),
            output: Output::Materialize {
                fields: columns.iter().map(|c| &c.output).collect(),
                strategy: Materialization::Direct,
            },
        })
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
        let gpu = GpuContext::noop();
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
    fn global_and_grouped_counts_share_the_same_physical_output() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let key = Field {
            name: "k".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        let column = Column::upload_packed(&gpu, key, &[1, 2, 1])?;
        catalog.register("items", Table::new([column])?)?;

        let planner = PhysicalPlanner::new(&catalog);
        let sql = "select count(*) as n, count(k) as copies from items";
        let global = optimize(&catalog, sql)?;
        insta::assert_snapshot!(planner.plan(&global)?, @"
        Pipeline 0
          Scan rows=3
          GlobalAggregate
            n = COUNT(*)
            copies = COUNT(*)
        ");

        // the key is needed to form groups even though it isn't projected
        let grouped = optimize(&catalog, &format!("{sql} group by k"))?;
        insta::assert_snapshot!(planner.plan(&grouped)?, @"
        Pipeline 0
          Scan rows=3
            #0 = k
          GroupedAggregate key=#0
            n = COUNT(*)
            copies = COUNT(*)
        ");

        Ok(())
    }

    #[test]
    fn plans_filtered_aggregates() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select sum(population * 2) as total, min(population) as smallest,
                    max(population) as largest, sum(population * 2) as repeated
             from places where population > 3000000",
        )?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          Filter (#0 > 3000000)
          GlobalAggregate
            total = SUM((#0 * 2))
            smallest = MIN(#0)
            largest = MAX(#0)
            repeated = SUM((#0 * 2))
        ");

        Ok(())
    }

    #[test]
    fn plans_projected_group_key() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select count(*) as n, population as size from places group by population",
        )?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          GroupedAggregate key=#0
            n = COUNT(*)
            size = #0
        ");

        Ok(())
    }

    #[test]
    fn plans_optimized_scan() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select country, city, country as name from places",
        )?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #3 = country
            #4 = city
            #5 = country
          Materialize Direct
            country = #3
            city = #4
            name = #5
        ");

        let [pipeline] = plan.pipelines.as_slice() else {
            panic!("expected one pipeline");
        };
        let Input::Scan { columns, row_count } = &pipeline.input else {
            panic!("expected scan");
        };

        assert_eq!(*row_count, 2);
        assert!(pipeline.operators.is_empty());

        let Output::Materialize { fields, strategy } = &pipeline.output else {
            panic!("expected materialization")
        };
        assert_eq!(*strategy, Materialization::Direct);
        assert_eq!(fields.len(), columns.len());

        let LogicalPlan::Scan {
            columns: outputs, ..
        } = &logical
        else {
            panic!("expected folded projection");
        };
        let stored = catalog.table_by_name("places").unwrap().columns();
        assert_eq!(columns.len(), 3);
        for (i, source) in [2, 1, 2].into_iter().enumerate() {
            assert!(ptr::eq(fields[i], columns[i].output));
            assert!(ptr::eq(columns[i].output, &outputs[i].output));
            assert!(ptr::eq(columns[i].column, &stored[source]));
        }

        assert_ne!(columns[0].output.id, columns[2].output.id);
        assert_eq!(columns[2].output.field_ref.name, "name");

        Ok(())
    }

    #[test]
    fn plans_filtered_projection() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(&catalog, "select city from places where country = 'France'")?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
        insta::assert_snapshot!(plan, @r#"
        Pipeline 0
          Scan rows=2
            #1 = city
            #2 = country
          Filter (#2 = "France")
          Project
            #3 = #1
          Materialize Compact(Stable)
            city = #3
        "#);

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

        let [
            Operator::Filter { .. },
            Operator::Project {
                assignments: [assignment],
            },
        ] = pipeline.operators.as_slice()
        else {
            panic!("expected a filter and projection")
        };

        let Output::Materialize { fields, strategy } = &pipeline.output else {
            panic!("expected materialization")
        };
        assert_eq!(fields.len(), 1);
        assert!(ptr::eq(fields[0], &assignment.output));
        assert_eq!(*strategy, Materialization::Compact(Compaction::Stable));
        assert_eq!(assignment.output.field_ref.name, "city");
        assert!(matches!(assignment.expr, Expr::Column {id,..} if id == columns[0].output.id));

        Ok(())
    }

    #[test]
    fn borrows_projection_including_computed_values() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select city as place, population > 3000000 as large, city from places",
        )?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #0 = population
            #1 = city
          Project
            #3 = #1
            #4 = (#0 > 3000000)
            #5 = #1
          Materialize Direct
            place = #3
            large = #4
            city = #5
        ");
        let pipeline = &plan.pipelines[0];

        let LogicalPlan::Projection { assignments, .. } = &logical else {
            panic!("expected a projection");
        };
        let [
            Operator::Project {
                assignments: projected,
            },
        ] = pipeline.operators.as_slice()
        else {
            panic!("expected projection")
        };

        let Output::Materialize { fields, strategy } = &pipeline.output else {
            panic!("expected materialization")
        };
        assert_eq!(fields.len(), 3);
        assert!(ptr::eq(fields[1], &assignments[1].output));
        assert_eq!(*strategy, Materialization::Direct);
        assert!(ptr::eq(*projected, assignments.as_slice()));

        Ok(())
    }

    #[test]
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
