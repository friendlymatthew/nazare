use std::fmt::{self, Display, Formatter};

use super::physical::{AggregateStrategy, Input, Operator, Output, PhysicalPlan};
use crate::{
    ScalarValue,
    query::{
        expr::{BinaryOp, Expr},
        logical::{AggregateFunction, AggregateValue},
    },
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

            for operator in &pipeline.operators {
                match operator {
                    Operator::Filter { predicate } => {
                        writeln!(f, "  Filter {}", expression(predicate))?
                    }
                    Operator::Project { assignments } => {
                        writeln!(f, "  Project")?;
                        for assignment in *assignments {
                            writeln!(
                                f,
                                "    #{} = {}",
                                assignment.output.id.0,
                                expression(&assignment.expr)
                            )?;
                        }
                    }
                }
            }

            match &pipeline.output {
                Output::Materialize { strategy, fields } => {
                    writeln!(f, "  Materialize {strategy:?}")?;
                    for field in fields {
                        writeln!(f, "    {} = #{}", field.field_ref.name, field.id.0)?;
                    }
                }
                Output::Aggregate { strategy, outputs } => {
                    match strategy {
                        AggregateStrategy::Global => writeln!(f, "  GlobalAggregate")?,
                        AggregateStrategy::Grouped { key } => {
                            writeln!(f, "  GroupedAggregate key=#{}", key.0)?
                        }
                    }
                    for output in *outputs {
                        write!(f, "    {} = ", output.field.field_ref.name)?;
                        match &output.value {
                            AggregateValue::Key(id) => writeln!(f, "#{}", id.0)?,
                            AggregateValue::Function(function) => match function {
                                AggregateFunction::Count => writeln!(f, "COUNT(*)")?,
                                AggregateFunction::Sum(arg) => {
                                    writeln!(f, "SUM({})", expression(arg))?
                                }
                                AggregateFunction::Min(arg) => {
                                    writeln!(f, "MIN({})", expression(arg))?
                                }
                                AggregateFunction::Max(arg) => {
                                    writeln!(f, "MAX({})", expression(arg))?
                                }
                            },
                        }
                    }
                }
            }
        }
        Ok(())
    }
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
