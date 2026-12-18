use std::fmt::{self, Display, Formatter};

use super::plan::{
    Accumulator, FinalizeExpr, Input, Output, PhysicalPlan, ProjectionSource, ProjectionWrite,
};
use super::schedule::{
    AggregateSchedule, Grid, GroupExecution, OrderSource, Placement, ProjectionOp, ProjectionRows,
    ProjectionSchedule,
};
use crate::{
    ScalarValue,
    query::expr::{BinaryOp, Expr},
};

// render the planner's decisions without inspecting buffers or generating wgsl
impl Display for PhysicalPlan<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        for (index, pipeline) in self.pipelines.iter().enumerate() {
            writeln!(f, "Pipeline {index}")?;

            match &pipeline.input {
                Input::Scan { columns, row_count } => {
                    writeln!(f, "  Scan rows={row_count}")?;

                    for column in columns {
                        writeln!(
                            f,
                            "    #{} = {}",
                            column.output.id.0,
                            column.column.field().name
                        )?;
                    }
                }
                Input::Intermediate { pipeline } => writeln!(f, "  Read pipeline {}", pipeline.0)?,
            }

            for (id, expr) in &pipeline.definitions {
                writeln!(f, "  Let #{} = {}", id.0, expression(expr))?;
            }

            match &pipeline.output {
                Output::Materialize(plan) => {
                    writeln!(f, "  Materialize")?;
                    projection_schedule(f, &plan.schedule)?;
                    expressions(f, &plan.expressions)?;

                    if !plan.writes.is_empty() {
                        writeln!(f, "    Writes")?;

                        for (index, write) in plan.writes.iter().enumerate() {
                            write!(f, "      w{index} = ")?;

                            match write {
                                ProjectionWrite::Copy(id) => writeln!(f, "Copy(#{})", id.0)?,
                                ProjectionWrite::Compute(id) => writeln!(f, "Compute(${})", id.0)?,
                            }
                        }
                    }

                    writeln!(f, "    Outputs")?;

                    for output in &plan.outputs {
                        write!(f, "      {} = ", output.field.field_ref.name)?;

                        match output.source {
                            ProjectionSource::Existing(id) => writeln!(f, "Existing(#{})", id.0)?,
                            ProjectionSource::Written(id) => writeln!(f, "Written(w{})", id.0)?,
                        }
                    }
                }
                Output::Aggregate(plan) => {
                    if let AggregateSchedule::Grouped { keys, .. } = &plan.schedule {
                        let labels = keys
                            .iter()
                            .map(|k| format!("#{}", k.0))
                            .collect::<Vec<_>>()
                            .join(",");

                        writeln!(f, "  GroupedAggregate key={labels}")?;
                    } else {
                        writeln!(f, "  GlobalAggregate")?;
                    }

                    match &plan.schedule {
                        AggregateSchedule::Metadata { values, .. } => {
                            write!(f, "    Metadata")?;

                            for (index, value) in values.iter().enumerate() {
                                match value {
                                    Some(n) => write!(f, " @{index}={n}")?,
                                    None => write!(f, " @{index}=NULL")?,
                                }
                            }

                            writeln!(f)?;
                        }
                        AggregateSchedule::Grouped {
                            input, execution, ..
                        } => match execution {
                            GroupExecution::Empty => writeln!(f, "    Empty groups=0")?,
                            GroupExecution::Buckets(groups) => {
                                use super::GroupMethod;

                                match &groups.method {
                                    GroupMethod::Dense(dims) if dims.len() == 1 => {
                                        write!(f, "    Dense base={}", dims[0].base)?
                                    }
                                    GroupMethod::Dense(dims) => {
                                        write!(f, "    Dense dimensions={dims:?}")?
                                    }
                                    GroupMethod::Hash => write!(f, "    Hash")?,
                                    GroupMethod::Sort(sort) => write!(
                                        f,
                                        "    Sort radix_passes={} scan_levels={}",
                                        sort.digits.len(),
                                        sort.scans.len()
                                    )?,
                                }

                                writeln!(
                                    f,
                                    " buckets={} capacity={}",
                                    groups.buckets(),
                                    groups.output_capacity()
                                )?;
                                stage(
                                    f,
                                    groups.aggregate,
                                    format_args!("{}AggregateRows", filter(&input.predicates)),
                                )?;
                                stage(
                                    f,
                                    groups.compact,
                                    format_args!("CompactBuckets {:?}", groups.output),
                                )?;
                            }
                        },
                        AggregateSchedule::Reduce {
                            input,
                            rows,
                            partials,
                        } => {
                            stage(
                                f,
                                *rows,
                                format_args!("{}ReduceRows", filter(&input.predicates)),
                            )?;

                            for &grid in partials {
                                stage(f, grid, "ReducePartials")?;
                            }
                        }
                    }

                    expressions(f, &plan.schedule.input().expressions)?;
                    writeln!(f, "    Accumulators")?;

                    for (id, accumulator) in plan.accumulators.as_slice().iter().enumerate() {
                        write!(f, "      @{id} = ")?;

                        match accumulator {
                            Accumulator::Count => writeln!(f, "COUNT(*)")?,
                            Accumulator::Sum(id, _) => writeln!(f, "SUM(${})", id.0)?,
                            Accumulator::SumProduct { left, right, .. } => {
                                writeln!(f, "SUM(WideProduct(${}, ${}))", left.0, right.0)?
                            }
                            Accumulator::Min(id, _) => writeln!(f, "MIN(${})", id.0)?,
                            Accumulator::Max(id, _) => writeln!(f, "MAX(${})", id.0)?,
                        }
                    }

                    writeln!(f, "    Outputs")?;

                    for output in &plan.outputs {
                        write!(f, "      {} = ", output.field.field_ref.name)?;

                        match output.value {
                            FinalizeExpr::Key(id) => writeln!(f, "#{}", id.0)?,
                            FinalizeExpr::Average { sum, count } => {
                                writeln!(f, "AVG(@{}, @{})", sum.0, count.0)?
                            }
                            FinalizeExpr::State(id) => writeln!(f, "@{}", id.0)?,
                        }
                    }
                }
                Output::Order(order) => {
                    writeln!(f, "  OrderBy")?;

                    for (i, pass) in order.passes.iter().enumerate() {
                        if order.passes.len() > 1 {
                            writeln!(f, "    Pass {i}")?;
                        }

                        for key in &pass.keys {
                            if let OrderSource::Average(sum) = key.source {
                                stage(f, order.grid, format_args!("AverageKey sum=@{}", sum.0))?;
                            }
                        }

                        for key in &pass.keys {
                            let direction = if key.descending { "DESC" } else { "ASC" };

                            match key.source {
                                OrderSource::Projection(index) => {
                                    writeln!(f, "    output[{index}] {direction}")?
                                }
                                OrderSource::GroupKey(id) => {
                                    writeln!(f, "    #{} {direction}", id.0)?
                                }
                                OrderSource::State(id) => writeln!(f, "    @{} {direction}", id.0)?,
                                OrderSource::Average(sum) => {
                                    writeln!(f, "    AVG(@{}) {direction}", sum.0)?
                                }
                            }
                        }

                        stage(f, order.grid, "BitonicSort")?;

                        for width in &order.merge_widths {
                            stage(f, order.grid, format_args!("Merge width={width}"))?;
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

fn filter(predicates: &[&Expr]) -> String {
    if predicates.is_empty() {
        return String::new();
    }

    let condition = predicates
        .iter()
        .map(|p| expression(p))
        .collect::<Vec<_>>()
        .join(" AND ");

    format!("Filter {condition} + ")
}

fn stage(f: &mut Formatter<'_>, grid: Grid, op: impl Display) -> fmt::Result {
    writeln!(
        f,
        "    {op} rows={} lanes={} groups={}",
        grid.rows,
        grid.lanes,
        grid.workgroups()
    )
}

fn projection_schedule(f: &mut Formatter<'_>, schedule: &ProjectionSchedule) -> fmt::Result {
    if schedule.stages.is_empty() {
        writeln!(f, "    No dispatch")?;
    }

    for (id, src) in &schedule.aliases {
        writeln!(f, "    w{} aliases w{}", id.0, src.0)?;
    }

    for (grid, op) in &schedule.stages {
        let name = match op {
            ProjectionOp::Select {
                selection: s,
                predicates,
            } => format!(
                "{}Select bitmap=t{} offsets=t{}",
                filter(predicates),
                s.bitmap.0,
                s.offsets.0
            ),
            ProjectionOp::Scan { values, totals } => {
                format!("Scan t{} totals=t{}", values.0, totals.0)
            }
            ProjectionOp::AddOffsets { values, offsets } => {
                format!("AddOffsets t{} offsets=t{}", values.0, offsets.0)
            }
            ProjectionOp::Project { placement, writes } => {
                let op = match placement {
                    Placement::Direct => "Project".to_owned(),
                    Placement::Selected(_) => "Scatter".to_owned(),
                    Placement::Atomic {
                        predicates, local, ..
                    } => format!(
                        "{}{}",
                        filter(predicates),
                        if *local {
                            "WorkgroupAtomic"
                        } else {
                            "GlobalAtomic"
                        }
                    ),
                };

                let ids = writes
                    .iter()
                    .map(|id| format!("w{}", id.0))
                    .collect::<Vec<_>>()
                    .join(", ");

                format!("{op} [{ids}]")
            }
            ProjectionOp::TextLengths { write, lengths, .. } => {
                format!("TextLengths w{} lengths=t{}", write.0, lengths.0)
            }
            ProjectionOp::ScatterText { write, lengths, .. } => {
                format!("ScatterText w{} lengths=t{}", write.0, lengths.0)
            }
        };

        stage(f, *grid, name)?;
    }

    if let ProjectionRows::Computed(count) = schedule.rows {
        writeln!(f, "    RowCount t{}", count.0)?;
    }

    Ok(())
}

fn expressions(f: &mut Formatter<'_>, expressions: &[&Expr]) -> fmt::Result {
    if !expressions.is_empty() {
        writeln!(f, "    Expressions")?;

        for (id, expr) in expressions.iter().enumerate() {
            writeln!(f, "      ${id} = {}", expression(expr))?;
        }
    }

    Ok(())
}

fn expression(expr: &Expr) -> String {
    match expr {
        Expr::Column { id, .. } => format!("#{}", id.0),
        Expr::Literal(ScalarValue::Utf8(text)) => format!("{text:?}"),
        Expr::Literal(value) => value.to_string(),
        Expr::Binary {
            left, op, right, ..
        } => {
            let symbol = match op {
                BinaryOp::Add => "+",
                BinaryOp::Subtract => "-",
                BinaryOp::Multiply => "*",
                BinaryOp::Divide => "/",
                BinaryOp::Modulo => "%",
                BinaryOp::Equal => "=",
                BinaryOp::NotEqual => "!=",
                BinaryOp::LessThan => "<",
                BinaryOp::LessThanOrEqual => "<=",
                BinaryOp::GreaterThan => ">",
                BinaryOp::GreaterThanOrEqual => ">=",
                BinaryOp::And => "AND",
                BinaryOp::Or => "OR",
            };

            format!("({} {symbol} {})", expression(left), expression(right))
        }
        Expr::Unary { op, expr, .. } => format!("{op:?}({})", expression(expr)),
        Expr::Cast { expr, target_type } => {
            format!("CAST({} AS {target_type:?})", expression(expr))
        }
    }
}
