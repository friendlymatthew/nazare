use std::fmt::{self, Display, Formatter};

use super::plan::{
    Accumulator, AggregatePlan, FinalizeExpr, Input, JoinPlan, JoinResiduals, JoinStrategy, Output,
    PhysicalPlan, ProjectionSource, ProjectionWrite,
};
use super::schedule::{
    AggregateSchedule, Grid, GroupExecution, Placement, ProjectionOp, ProjectionRows,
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
                Input::Cte { slot, .. } => writeln!(f, "  Read CTE {slot}")?,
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
                Output::Page { offset, count, .. } => {
                    writeln!(f, "  Limit {count} Offset {offset}")?
                }
                Output::Limit(n) => writeln!(f, "  Limit {n}")?,
                Output::Join(j) => {
                    let name = match j.strategy {
                        JoinStrategy::Direct => "Join",
                        JoinStrategy::Ordered => "OrderedJoin",
                    };
                    join(f, name, j)?;
                }
                Output::DirectJoinAggregate {
                    join: j,
                    aggregate: plan,
                } => {
                    join(f, "DirectJoinAggregate", j)?;
                    aggregate(f, plan)?;
                }
                Output::OrderedJoinAggregate {
                    join: j,
                    aggregate: plan,
                } => {
                    join(f, "OrderedJoinAggregate", j)?;
                    aggregate(f, plan)?;
                }
                Output::Filter { predicates, .. } => {
                    for predicate in predicates {
                        writeln!(f, "  Filter {}", expression(predicate))?;
                    }
                }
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
                Output::Aggregate(plan) => aggregate(f, plan)?,
                Output::TopK(top) => {
                    writeln!(f, "  TopK limit={} {:?}", top.limit, top.strategy)?;
                    for key in &top.order.passes[0].keys {
                        let direction = if key.descending { "DESC" } else { "ASC" };
                        writeln!(f, "    #{} {direction}", key.column.0)?;
                    }
                }
                Output::Order(order) => {
                    writeln!(f, "  OrderBy")?;

                    for (i, pass) in order.passes.iter().enumerate() {
                        if order.passes.len() > 1 {
                            writeln!(f, "    Pass {i}")?;
                        }

                        for key in &pass.keys {
                            let direction = if key.descending { "DESC" } else { "ASC" };
                            writeln!(f, "    #{} {direction}", key.column.0)?;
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

fn join(f: &mut Formatter<'_>, name: &str, j: &JoinPlan<'_>) -> fmt::Result {
    writeln!(
        f,
        "  {name} pipeline {} #{} = #{}",
        j.build.0, j.build_key.0, j.probe_key.0
    )?;
    for predicate in &j.build_predicates {
        writeln!(f, "    Build filter {}", expression(predicate))?;
    }
    for predicate in &j.probe_predicates {
        writeln!(f, "    Probe filter {}", expression(predicate))?;
    }
    match &j.residuals {
        JoinResiduals::Probe(predicates) => {
            for p in predicates {
                writeln!(f, "    Match filter {}", expression(p))?;
            }
        }
        JoinResiduals::Filter(passes) => {
            for (i, predicates) in passes.iter().enumerate() {
                writeln!(f, "    Match pass {i} {}", filter(predicates))?;
            }
        }
    }
    Ok(())
}

fn aggregate(f: &mut Formatter<'_>, plan: &AggregatePlan<'_>) -> fmt::Result {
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
            GroupExecution::OrderedJoin(schedule) => {
                stage(f, schedule.index, "PrepareRangeIndex")?;
                stage(
                    f,
                    schedule.reduce,
                    format_args!(
                        "ReduceRanges capacity={} bindings={}",
                        schedule.capacity, schedule.bindings
                    ),
                )?;
            }
            GroupExecution::Empty => writeln!(f, "    Empty groups=0")?,
            GroupExecution::Buckets(groups) => {
                use super::GroupMethod;

                match &groups.method {
                    GroupMethod::Dense(dims) if dims.len() == 1 => {
                        write!(f, "    Dense base={}", dims[0].base)?
                    }
                    GroupMethod::Dense(dims) => write!(f, "    Dense dimensions={dims:?}")?,
                    GroupMethod::Hash => write!(f, "    Hash")?,
                    GroupMethod::Sort(sort) => write!(
                        f,
                        "    Sort radix_passes={} scan_levels={}",
                        sort.digits.len(),
                        groups.aggregate.levels().count()
                    )?,
                }

                writeln!(
                    f,
                    " buckets={} capacity={}",
                    groups.buckets(),
                    groups.output_capacity()
                )?;
                if let Some(local) = groups.local {
                    writeln!(
                        f,
                        "    {}AggregateRows rows={} lanes={} groups={} stripes={}",
                        filter(&input.predicates),
                        groups.aggregate.rows,
                        groups.aggregate.lanes,
                        local.workgroups,
                        local.stripes
                    )?;
                } else {
                    stage(
                        f,
                        groups.aggregate,
                        format_args!("{}AggregateRows", filter(&input.predicates)),
                    )?;
                }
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
            rows_per_lane,
            partials,
        } => {
            if *rows_per_lane > 1 {
                writeln!(f, "    Rows per lane {rows_per_lane}")?;
            }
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
            Accumulator::CountValid(id) => writeln!(f, "COUNT(#{})", id.0)?,
            Accumulator::Count => writeln!(f, "COUNT(*)")?,
            Accumulator::Sum(id, _) => writeln!(f, "SUM(${})", id.0)?,
            Accumulator::SumProduct {
                left,
                right,
                subtract: Some((a, b)),
                ..
            } => writeln!(
                f,
                "SUM(WideProduct(${}, ${}) - WideProduct(${}, ${}))",
                left.0, right.0, a.0, b.0
            )?,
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
            FinalizeExpr::DivideSum {
                sum,
                divisor,
                scale,
            } => writeln!(f, "@{} / {divisor}e-{scale}", sum.0)?,
            FinalizeExpr::SumRatio {
                numerator,
                denominator,
                factor,
            } => writeln!(f, "{factor} * @{} / @{}", numerator.0, denominator.0)?,
            FinalizeExpr::Average { sum, count } => writeln!(f, "AVG(@{}, @{})", sum.0, count.0)?,
            FinalizeExpr::State(id) => writeln!(f, "@{}", id.0)?,
        }
    }
    Ok(())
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
                BinaryOp::BelowAverage { .. } => "BELOW_AVERAGE",
                BinaryOp::HasDifferent(_) => "HAS_DIFFERENT",
                BinaryOp::Like => "LIKE",
                BinaryOp::AboveSum { .. } => "ABOVE_SUM",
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
        Expr::Dictionary { code, .. } => format!("DICTIONARY({})", expression(code)),
        Expr::Case {
            branches,
            otherwise,
        } => {
            let mut sql = String::from("CASE");
            for (condition, result) in branches {
                sql.push_str(&format!(
                    " WHEN {} THEN {}",
                    expression(condition),
                    expression(result)
                ));
            }
            format!("{sql} ELSE {} END", expression(otherwise))
        }
        Expr::Unary { op, expr, .. } => format!("{op:?}({})", expression(expr)),
        Expr::Cast { expr, target_type } => {
            format!("CAST({} AS {target_type:?})", expression(expr))
        }
    }
}
