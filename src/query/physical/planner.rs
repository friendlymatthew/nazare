use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result, ensure};

use super::{
    aggregate::AggregatePlanner,
    plan::*,
    projection::ProjectionPlanner,
    scheduler::{AggregateScheduler, ProjectionScheduler, SchedulingContext},
};
use crate::{
    catalog::{Catalog, TableId},
    gpu::GpuLimits,
    query::{
        expr::Expr,
        logical::{
            AggregateOutput, AggregateValue, Assignment, ColumnId, LogicalField, LogicalPlan,
            ScanColumn,
        },
    },
};

// defer output planning until the pipeline's consumer is known
struct Rows<'a> {
    input: Input<'a>,
    predicates: Vec<&'a Expr>,
    fields: Vec<&'a LogicalField>,
    // scan columns have no defining expression
    columns: HashMap<ColumnId, Option<&'a Expr>>,
    definitions: BTreeMap<ColumnId, &'a Expr>,
}

impl<'a> Rows<'a> {
    // retain a projected expression only when a later expression reads it
    fn resolve(&mut self, expr: &Expr) -> Result<()> {
        let mut valid = true;
        expr.visit_columns(&mut |id| match self.columns.get(&id) {
            Some(Some(definition)) => {
                self.definitions.insert(id, *definition);
            }
            Some(None) => {}
            None => valid = false,
        });
        ensure!(valid, "unknown column");
        Ok(())
    }

    fn finish(self, output: Output<'a>) -> Pipeline<'a> {
        Pipeline {
            input: self.input,
            definitions: self.definitions,
            output,
        }
    }
}

pub struct PhysicalPlanner<'a> {
    catalog: &'a Catalog,
    compaction: Compaction,
    limits: GpuLimits,
}

impl<'a> PhysicalPlanner<'a> {
    pub fn new(catalog: &'a Catalog) -> Self {
        Self {
            catalog,
            compaction: Compaction::Stable,
            limits: GpuLimits::default(),
        }
    }

    pub fn with_limits(mut self, limits: GpuLimits) -> Self {
        self.limits = limits;
        self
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
        let plan = PhysicalPlan {
            pipelines: vec![self.plan_node(logical)?],
        };
        plan.validate()?;
        Ok(plan)
    }

    fn plan_node(&self, node: &'a LogicalPlan) -> Result<Pipeline<'a>> {
        match node {
            LogicalPlan::Aggregate {
                input,
                keys,
                outputs,
            } => self.plan_aggregate(input, keys, outputs),
            _ => {
                let mut rows = self.plan_rows(node)?;
                let predicates = std::mem::take(&mut rows.predicates);
                let compaction = (!predicates.is_empty()).then_some(self.compaction);
                let fields = rows
                    .fields
                    .iter()
                    .map(|&field| (field, rows.columns[&field.id]));
                let scheduler = ProjectionScheduler::new(SchedulingContext::new(
                    &rows.input,
                    &rows.definitions,
                    self.limits,
                )?);
                let projection =
                    ProjectionPlanner::new(compaction).plan(fields, scheduler, predicates)?;
                Ok(rows.finish(Output::Materialize(projection)))
            }
        }
    }

    fn plan_rows(&self, node: &'a LogicalPlan) -> Result<Rows<'a>> {
        match node {
            LogicalPlan::Scan { table, columns } => self.plan_scan(*table, columns),
            LogicalPlan::Filter { input, predicate } => self.plan_filter(input, predicate),
            LogicalPlan::Projection { input, assignments } => {
                self.plan_projection(input, assignments)
            }
            LogicalPlan::Aggregate { .. } => {
                anyhow::bail!("cannot apply another operator after aggregation")
            }
        }
    }

    fn plan_aggregate(
        &self,
        input: &'a LogicalPlan,
        keys: &[ColumnId],
        outputs: &'a [AggregateOutput],
    ) -> Result<Pipeline<'a>> {
        let mut rows = self.plan_rows(input)?;
        let key = match keys {
            [] => None,
            &[key] => Some(key),
            _ => anyhow::bail!("only a single group by column is supported"),
        };
        for output in outputs {
            if let AggregateValue::Function(function) = &output.value
                && let Some(expr) = function.argument()
            {
                rows.resolve(expr)?;
            }
        }
        let predicates = std::mem::take(&mut rows.predicates);
        let scheduler = AggregateScheduler::new(SchedulingContext::new(
            &rows.input,
            &rows.definitions,
            self.limits,
        )?);
        let aggregate = AggregatePlanner::new(key).plan(outputs, scheduler, predicates)?;

        Ok(rows.finish(Output::Aggregate(aggregate)))
    }

    fn plan_filter(&self, input: &'a LogicalPlan, predicate: &'a Expr) -> Result<Rows<'a>> {
        let mut rows = self.plan_rows(input)?;
        rows.resolve(predicate)?;
        rows.predicates.push(predicate);
        Ok(rows)
    }

    fn plan_projection(
        &self,
        input: &'a LogicalPlan,
        assignments: &'a [Assignment],
    ) -> Result<Rows<'a>> {
        let mut rows = self.plan_rows(input)?;
        rows.fields.clear();
        for assignment in assignments {
            let field = &assignment.output;
            ensure!(
                assignment.expr.data_type() == field.field_ref.data_type,
                "projection type mismatch"
            );

            // resolve aliases once and reject forward references before binding the output
            let expr = match &assignment.expr {
                Expr::Column { id, .. } => rows
                    .columns
                    .get(id)
                    .context("unknown column")?
                    .unwrap_or(&assignment.expr),
                expr => {
                    rows.resolve(expr)?;
                    expr
                }
            };
            ensure!(
                rows.columns.insert(field.id, Some(expr)).is_none(),
                "duplicate column id"
            );
            rows.fields.push(field);
        }

        Ok(rows)
    }

    fn plan_scan(&self, table_id: TableId, columns: &'a [ScanColumn]) -> Result<Rows<'a>> {
        let table = self
            .catalog
            .table_by_id(table_id)
            .context("scan table no longer exists")?;

        let mut physical_columns = Vec::with_capacity(columns.len());
        let mut bindings = HashMap::with_capacity(columns.len());

        for scan in columns {
            ensure!(
                bindings.insert(scan.output.id, None).is_none(),
                "duplicate column id"
            );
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

        Ok(Rows {
            input: Input::Scan {
                columns: physical_columns,
                row_count: table.row_count(),
            },
            predicates: Vec::new(),
            fields: columns.iter().map(|column| &column.output).collect(),
            columns: bindings,
            definitions: BTreeMap::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::physical::{ProjectionOp, ProjectionRows};
    use crate::{
        DataType, IntegerType,
        gpu::GpuContext,
        query::{binder::Binder, optimizer::optimizer},
        storage::{Column, Field, Table},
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
            Metadata @0=3
            Accumulators
              @0 = COUNT(*)
            Outputs
              n = @0
              copies = @0
        ");

        // the key is needed to form groups even though it isn't projected
        let grouped = optimize(&catalog, &format!("{sql} group by k"))?;
        insta::assert_snapshot!(planner.plan(&grouped)?, @"
        Pipeline 0
          Scan rows=3
            #0 = k
          GroupedAggregate key=#0
            Execution unsupported
            Accumulators
              @0 = COUNT(*)
            Outputs
              n = @0
              copies = @0
        ");

        Ok(())
    }

    #[test]
    fn empty_aggregates_have_explicit_constant_results() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = Field {
            name: "qty".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        let column = Column::upload_fixed(&gpu, field, &[] as &[i32])?;
        catalog.register("orders", Table::new([column])?)?;
        let logical = optimize(
            &catalog,
            "select count(*) as n, sum(qty) as total from orders",
        )?;
        insta::assert_snapshot!(PhysicalPlanner::new(&catalog).plan(&logical)?, @"
        Pipeline 0
          Scan rows=0
            #0 = qty
          GlobalAggregate
            Metadata @0=0 @1=NULL
            Expressions
              $0 = #0
            Accumulators
              @0 = COUNT(*)
              @1 = SUM($0)
            Outputs
              n = @0
              total = @1
        ");
        Ok(())
    }

    #[test]
    fn splits_writes_at_the_binding_limit() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select population + 1 as a, population + 2 as b from places",
        )?;
        let mut limits = GpuContext::noop().limits();
        limits.max_storage_bindings = 3;
        let planner = PhysicalPlanner::new(&catalog).with_limits(limits);
        insta::assert_snapshot!(planner.plan(&logical)?, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          Materialize
            Project [w0] rows=2 lanes=256 groups=1
            Project [w1] rows=2 lanes=256 groups=1
            Expressions
              $0 = (#0 + 1)
              $1 = (#0 + 2)
            Writes
              w0 = Compute($0)
              w1 = Compute($1)
            Outputs
              a = Written(w0)
              b = Written(w1)
        ");
        Ok(())
    }

    #[test]
    fn schedules_reduction_across_workgroups() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = Field {
            name: "qty".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        let column = Column::upload_fixed(&gpu, field, &vec![1i32; 16385])?;
        catalog.register("orders", Table::new([column])?)?;
        let logical = optimize(
            &catalog,
            "select sum(qty) as total, count(*) as n from orders where qty > 0",
        )?;
        insta::assert_snapshot!(PhysicalPlanner::new(&catalog).plan(&logical)?, @"
        Pipeline 0
          Scan rows=16385
            #0 = qty
          GlobalAggregate
            Filter (#0 > 0) + ReduceRows rows=16385 lanes=128 groups=129
            ReducePartials rows=129 lanes=128 groups=2
            ReducePartials rows=2 lanes=128 groups=1
            Expressions
              $0 = #0
            Accumulators
              @0 = COUNT(*)
              @1 = SUM($0)
            Outputs
              total = @1
              n = @0
        ");
        Ok(())
    }

    #[test]
    fn atomic_projection_fuses_filter_and_writes() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select population, population * 2 as doubled from places where population > 0",
        )?;
        let planner = PhysicalPlanner::new(&catalog).with_compaction(Compaction::WorkgroupAtomic);
        insta::assert_snapshot!(planner.plan(&logical)?, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          Materialize
            Filter (#0 > 0) + WorkgroupAtomic [w1, w0] rows=2 lanes=256 groups=1
            RowCount t0
            Expressions
              $0 = (#0 * 2)
            Writes
              w0 = Copy(#0)
              w1 = Compute($0)
            Outputs
              population = Written(w0)
              doubled = Written(w1)
        ");
        Ok(())
    }

    #[test]
    fn averages_share_sum_and_count_in_any_output_order() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select avg(population * 2) as mean, count(*) as n, sum(population * 2) as total,
                    avg(population * 2) as repeated, avg(population) as other
             from places where population > 0",
        )?;
        insta::assert_snapshot!(PhysicalPlanner::new(&catalog).plan(&logical)?, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          GlobalAggregate
            Filter (#0 > 0) + ReduceRows rows=2 lanes=128 groups=1
            Expressions
              $0 = (#0 * 2)
              $1 = #0
            Accumulators
              @0 = COUNT(*)
              @1 = SUM($0)
              @2 = SUM($1)
            Outputs
              mean = AVG(@1, @0)
              n = @0
              total = @1
              repeated = AVG(@1, @0)
              other = AVG(@2, @0)
        ");
        Ok(())
    }

    #[test]
    fn plans_filtered_aggregates() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select sum(population * 2) as total, min(population) as smallest,
                    max(population * 2) as largest, sum(population * 2) as repeated
             from places where population > 3000000",
        )?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          GlobalAggregate
            Filter (#0 > 3000000) + ReduceRows rows=2 lanes=128 groups=1
            Expressions
              $0 = (#0 * 2)
              $1 = #0
            Accumulators
              @0 = COUNT(*)
              @1 = SUM($0)
              @2 = MIN($1)
              @3 = MAX($0)
            Outputs
              total = @1
              smallest = @2
              largest = @3
              repeated = @1
        ");

        Ok(())
    }

    #[test]
    fn plans_projected_group_key() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select sum(population) as total, population as size, count(*) as n,
                    sum(population * 2) as doubled, sum(population) as repeated
             from places group by population",
        )?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          GroupedAggregate key=#0
            Execution unsupported
            Expressions
              $0 = #0
              $1 = (#0 * 2)
            Accumulators
              @0 = COUNT(*)
              @1 = SUM($0)
              @2 = SUM($1)
            Outputs
              total = @1
              size = #0
              n = @0
              doubled = @2
              repeated = @1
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
          Materialize
            No dispatch
            Outputs
              country = Existing(#3)
              city = Existing(#4)
              name = Existing(#5)
        ");

        let [pipeline] = plan.pipelines.as_slice() else {
            panic!("expected one pipeline");
        };
        let Input::Scan { columns, row_count } = &pipeline.input else {
            panic!("expected scan");
        };

        assert_eq!(*row_count, 2);

        let Output::Materialize(projection) = &pipeline.output else {
            panic!("expected materialization")
        };
        assert!(matches!(projection.schedule.rows, ProjectionRows::Input));
        assert_eq!(projection.outputs.len(), columns.len());

        let LogicalPlan::Scan {
            columns: outputs, ..
        } = &logical
        else {
            panic!("expected folded projection");
        };
        let stored = catalog.table_by_name("places").unwrap().columns();
        assert_eq!(columns.len(), 3);
        for (i, source) in [2, 1, 2].into_iter().enumerate() {
            assert!(ptr::eq(projection.outputs[i].field, columns[i].output));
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
          Materialize
            Filter (#2 = "France") + Select bitmap=t0 offsets=t1 rows=2 lanes=256 groups=1
            Scan t1 totals=t2 rows=1 lanes=256 groups=1
            TextLengths w0 lengths=t3 rows=2 lanes=256 groups=1
            Scan t3 totals=t4 rows=2 lanes=256 groups=1
            ScatterText w0 lengths=t3 rows=2 lanes=256 groups=1
            RowCount t2
            Writes
              w0 = Copy(#1)
            Outputs
              city = Written(w0)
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

        let LogicalPlan::Projection { assignments, .. } = &logical else {
            panic!("expected projection")
        };
        let [assignment] = assignments.as_slice() else {
            panic!("expected a single assignment")
        };

        let Output::Materialize(projection) = &pipeline.output else {
            panic!("expected materialization")
        };
        assert_eq!(projection.outputs.len(), 1);
        assert!(ptr::eq(projection.outputs[0].field, &assignment.output));
        assert!(
            matches!(projection.schedule.stages.first(), Some((_,ProjectionOp::Select {predicates,..})) if predicates.len()==1)
        );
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
          Materialize
            Project [w0] rows=2 lanes=256 groups=1
            Expressions
              $0 = (#0 > 3000000)
            Writes
              w0 = Compute($0)
            Outputs
              place = Existing(#1)
              large = Written(w0)
              city = Existing(#1)
        ");
        let pipeline = &plan.pipelines[0];

        let LogicalPlan::Projection { assignments, .. } = &logical else {
            panic!("expected a projection");
        };
        let Output::Materialize(projection) = &pipeline.output else {
            panic!("expected materialization")
        };
        assert_eq!(projection.outputs.len(), 3);
        assert!(ptr::eq(projection.outputs[1].field, &assignments[1].output));
        assert!(matches!(projection.schedule.rows, ProjectionRows::Input));
        assert!(ptr::eq(projection.expressions[0], &assignments[1].expr));

        Ok(())
    }

    #[test]
    fn filtered_aliases_share_copy_and_compute_writes() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select population, population * 2 as a, population as size, population * 2 as b
             from places where population > 1",
        )?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          Materialize
            Filter (#0 > 1) + Select bitmap=t0 offsets=t1 rows=2 lanes=256 groups=1
            Scan t1 totals=t2 rows=1 lanes=256 groups=1
            Scatter [w1, w0] rows=2 lanes=256 groups=1
            RowCount t2
            Expressions
              $0 = (#0 * 2)
            Writes
              w0 = Copy(#0)
              w1 = Compute($0)
            Outputs
              population = Written(w0)
              a = Written(w1)
              size = Written(w0)
              b = Written(w1)
        ");
        Ok(())
    }

    #[test]
    fn validates_reduction_dependencies_before_lowering() -> Result<()> {
        use crate::query::physical::AggregateSchedule;
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = Field {
            name: "x".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        let column = Column::upload_fixed(&gpu, field, &[1i32; 129])?;
        catalog.register("items", Table::new([column])?)?;
        let logical = optimize(&catalog, "select sum(x) from items")?;
        let planner = PhysicalPlanner::new(&catalog);
        for (lanes, expected) in [
            (0, "workgroup size"),
            (64, "row count"),
            (128, "exactly one state"),
        ] {
            let mut plan = planner.plan(&logical)?;
            let Output::Aggregate(aggregate) = &mut plan.pipelines[0].output else {
                unreachable!()
            };
            let AggregateSchedule::Reduce { rows, partials, .. } = &mut aggregate.schedule else {
                unreachable!()
            };
            if lanes == rows.lanes {
                partials.clear();
            } else {
                rows.lanes = lanes;
            }
            let error = plan.validate().unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
        Ok(())
    }

    #[test]
    fn rejects_broken_projection_schedules() -> Result<()> {
        use crate::query::physical::{ProjectionSchedule, TempId, WriteId};
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select population from places where population > 0",
        )?;
        let planner = PhysicalPlanner::new(&catalog);
        let reject = |change: fn(&mut ProjectionSchedule<'_>), expected: &str| -> Result<()> {
            let mut plan = planner.plan(&logical)?;
            let Output::Materialize(projection) = &mut plan.pipelines[0].output else {
                unreachable!()
            };
            change(&mut projection.schedule);
            let error = plan.validate().unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
            Ok(())
        };
        reject(
            |s| {
                let ProjectionOp::Select { selection, .. } = &mut s.stages[0].1 else {
                    unreachable!()
                };
                selection.bitmap = TempId(usize::MAX);
            },
            "temporary",
        )?;
        reject(
            |s| {
                let ProjectionOp::Project { writes, .. } = &mut s.stages[2].1 else {
                    unreachable!()
                };
                writes.push(WriteId(0));
            },
            "duplicate word write",
        )?;
        reject(
            |s| {
                s.stages.pop();
            },
            "missing projection write",
        )?;
        reject(
            |s| {
                s.stages.remove(1);
            },
            "missing scan",
        )?;
        reject(
            |s| {
                s.aliases.insert(WriteId(0), WriteId(1));
            },
            "write alias",
        )?;
        Ok(())
    }

    #[test]
    fn schedulers_respect_device_limits() -> Result<()> {
        let catalog = places()?;
        let aggregate = optimize(
            &catalog,
            "select sum(population), max(population) from places where population > 0",
        )?;
        let projection = optimize(
            &catalog,
            "select population from places where population > 0",
        )?;
        let metadata = optimize(&catalog, "select count(*) from places")?;
        let mut limits = GpuLimits {
            max_storage_bindings: 3,
            ..Default::default()
        };
        let planner = PhysicalPlanner::new(&catalog).with_limits(limits);
        planner.plan(&aggregate)?;
        assert!(
            planner
                .plan(&projection)
                .unwrap_err()
                .to_string()
                .contains("bindings")
        );
        limits.max_storage_bindings = 2;
        let planner = PhysicalPlanner::new(&catalog).with_limits(limits);
        assert!(
            planner
                .plan(&aggregate)
                .unwrap_err()
                .to_string()
                .contains("bindings")
        );
        planner.plan(&metadata)?;

        let limits = GpuLimits {
            max_storage_buffer_bytes: 12,
            ..Default::default()
        };
        let planner = PhysicalPlanner::new(&catalog).with_limits(limits);
        assert!(
            planner
                .plan(&aggregate)
                .unwrap_err()
                .to_string()
                .contains("planned buffer")
        );

        let limits = GpuLimits {
            max_workgroup_storage_bytes: 1024,
            ..Default::default()
        };
        let planner = PhysicalPlanner::new(&catalog).with_limits(limits);
        for logical in [&aggregate, &projection] {
            let error = planner.plan(logical).unwrap_err();
            assert!(error.to_string().contains("workgroup memory"), "{error}");
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_projection_bindings_during_planning() -> Result<()> {
        let catalog = places()?;
        let planner = PhysicalPlanner::new(&catalog);
        let logical = optimize(&catalog, "select population * 2 as doubled from places")?;

        let check = |modify: fn(&mut Vec<Assignment>), expected: &str| {
            let mut invalid = logical.clone();
            let LogicalPlan::Projection { assignments, .. } = &mut invalid else {
                panic!("expected projection")
            };
            modify(assignments);
            assert_eq!(planner.plan(&invalid).unwrap_err().to_string(), expected);
        };

        check(|a| a[0].expr = Expr::from(&a[0].output), "unknown column");
        check(|a| a.push(a[0].clone()), "duplicate column id");
        check(
            |a| a[0].expr = Expr::Literal(true.into()),
            "projection type mismatch",
        );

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
