use anyhow::{Context, Result, bail, ensure};

use super::{
    AggregateInput,
    expr::{ExprPlanner, ExprRange},
    plan::{
        Accumulator, AccumulatorSet, AggregatePlan, ExprId, FinalizeExpr, GroupStrategy,
        PhysicalAggregateOutput,
    },
    planner::Rows,
};
use crate::{
    DataType,
    gpu::GpuLimits,
    query::{
        expr::{BinaryOp, Expr},
        logical::{AggregateFunction, AggregateOutput, AggregateValue, ColumnId},
    },
};

pub(super) struct AggregatePlanner<'rows, 'a> {
    rows: &'rows mut Rows<'a>,
    keys: &'a [ColumnId],
    expressions: ExprPlanner<'a>,
    accumulators: AccumulatorSet,
}

impl<'rows, 'a> AggregatePlanner<'rows, 'a> {
    pub(super) fn new(keys: &'a [ColumnId], rows: &'rows mut Rows<'a>) -> Self {
        // every aggregate needs a row count to distinguish empty input from zero
        Self {
            rows,
            keys,
            expressions: ExprPlanner::default(),
            accumulators: AccumulatorSet::new(),
        }
    }

    pub(super) fn plan(
        mut self,
        outputs: &'a [AggregateOutput],
        grouping: GroupStrategy,
        limits: GpuLimits,
        candidate: Option<super::join::Candidate<'_, 'a>>,
    ) -> Result<AggregatePlan<'a>> {
        let outputs: Vec<_> = outputs
            .iter()
            .map(|output| self.plan_output(output))
            .collect::<Result<_>>()?;

        let predicates = std::mem::take(&mut self.rows.predicates);

        let input = AggregateInput {
            predicates,
            expressions: self.expressions.finish(),
        };
        let schedule = if grouping == GroupStrategy::Auto
            && let Some(candidate) = candidate
            && let Some(schedule) =
                candidate.schedule(self.keys, &input, &self.accumulators, &outputs)?
            && schedule.fits(&self.accumulators, limits)
        {
            super::AggregateSchedule::Grouped {
                input,
                keys: self.keys,
                execution: super::GroupExecution::OrderedJoin(schedule),
            }
        } else {
            self.rows.context(limits)?.aggregate(
                grouping,
                self.keys,
                input,
                &self.accumulators,
                &outputs,
            )?
        };
        Ok(AggregatePlan {
            schedule,
            accumulators: self.accumulators,
            outputs,
        })
    }

    fn plan_output(&mut self, output: &'a AggregateOutput) -> Result<PhysicalAggregateOutput<'a>> {
        let value = match &output.value {
            AggregateValue::Key(id) => {
                ensure!(
                    self.keys.contains(id),
                    "output column is not a grouping key"
                );

                FinalizeExpr::Key(*id)
            }
            AggregateValue::DivideSum {
                arg,
                divisor,
                scale,
            } => {
                let sum = self.sum(arg, arg.data_type().sum_type().unwrap_or(arg.data_type()))?;
                FinalizeExpr::DivideSum {
                    sum: self.accumulators.register(sum),
                    divisor: *divisor,
                    scale: *scale,
                }
            }
            AggregateValue::SumRatio { args, factor } => {
                let mut register = |arg: &'a Expr| -> Result<_> {
                    let ty = arg.data_type().sum_type().unwrap_or(arg.data_type());
                    let sum = self.sum(arg, ty)?;
                    Ok(self.accumulators.register(sum))
                };
                FinalizeExpr::SumRatio {
                    numerator: register(&args[0])?,
                    denominator: register(&args[1])?,
                    factor: *factor,
                }
            }
            AggregateValue::Function(function) => {
                self.plan_function(function, output.field.field_ref.data_type)?
            }
        };

        Ok(PhysicalAggregateOutput {
            field: &output.field,
            value,
        })
    }

    fn plan_function(
        &mut self,
        function: &'a AggregateFunction,
        ty: DataType,
    ) -> Result<FinalizeExpr> {
        let state = match function {
            AggregateFunction::Count => Accumulator::Count,
            AggregateFunction::CountValid(arg) => self.rows.count_valid(arg)?,
            AggregateFunction::Min(arg) => Accumulator::Min(self.word(arg)?, ty),
            AggregateFunction::Max(arg) => Accumulator::Max(self.word(arg)?, ty),
            AggregateFunction::Sum(arg) => self.sum(arg, ty)?,
            AggregateFunction::Avg(arg) => {
                // AVG returns a float, but shares the exact sum and row count.
                let sum_type = arg
                    .data_type()
                    .sum_type()
                    .or_else(|| {
                        matches!(arg.data_type(), DataType::Integer { .. }).then(|| arg.data_type())
                    })
                    .context("invalid average argument")?;
                let sum = self.sum(arg, sum_type)?;

                return Ok(FinalizeExpr::Average {
                    sum: self.accumulators.register(sum),
                    count: self.accumulators.register(Accumulator::Count),
                });
            }
        };

        Ok(FinalizeExpr::State(self.accumulators.register(state)))
    }

    fn word(&mut self, arg: &'a Expr) -> Result<ExprId> {
        self.rows.resolve(arg)?;
        Ok(self.expressions.register(arg))
    }

    fn sum(&mut self, arg: &'a Expr, data_type: DataType) -> Result<Accumulator> {
        if let Expr::Binary {
            left,
            op: BinaryOp::Subtract,
            right,
            ..
        } = arg
            && let (
                Expr::Binary {
                    left: a,
                    op: BinaryOp::Multiply,
                    right: b,
                    ..
                },
                Expr::Binary {
                    left: c,
                    op: BinaryOp::Multiply,
                    right: d,
                    ..
                },
            ) = (&**left, &**right)
            && matches!(arg.data_type(), DataType::Integer { scale: 1.., .. })
        {
            let mut product = |value: &'a Expr| -> Result<_> {
                match self.rows.range(value)? {
                    ExprRange::Word(Some(d)) | ExprRange::Wide(d) => Ok(d),
                    ExprRange::Word(None) => bail!("unbounded decimal product"),
                }
            };
            let x = product(left)?;
            let y = product(right)?;
            let difference = crate::storage::ColumnDomain {
                min: x.min - y.max,
                max: x.max - y.min,
            };
            self.rows.check_sum_range(arg, difference, data_type)?;
            return Ok(Accumulator::SumProduct {
                left: self.expressions.register(a),
                right: self.expressions.register(b),
                subtract: Some((self.expressions.register(c), self.expressions.register(d))),
                data_type,
            });
        }
        let ExprRange::Wide(domain) = self.rows.range(arg)? else {
            return Ok(Accumulator::Sum(self.expressions.register(arg), data_type));
        };

        let Expr::Binary {
            left,
            op: BinaryOp::Multiply,
            right,
            ..
        } = arg
        else {
            bail!("integer arithmetic may overflow a 32-bit value")
        };

        self.rows.check_sum_range(arg, domain, data_type)?;

        Ok(Accumulator::SumProduct {
            left: self.expressions.register(left),
            right: self.expressions.register(right),
            subtract: None,
            data_type,
        })
    }
}
