use anyhow::{Result, ensure};

use super::plan::{
    Accumulator, AccumulatorId, AggregatePlan, FinalizeExpr, PhysicalAggregateOutput, ReductionOp,
};
use super::{AggregateInput, expr::ExprPlanner, scheduler::AggregateScheduler};
use crate::query::logical::{AggregateFunction, AggregateOutput, AggregateValue};
use crate::query::{expr::Expr, logical::ColumnId};

pub(super) struct AggregatePlanner<'a> {
    key: Option<ColumnId>,
    expressions: ExprPlanner<'a>,
    accumulators: Vec<Accumulator>,
}

impl<'a> AggregatePlanner<'a> {
    pub(super) fn new(key: Option<ColumnId>) -> Self {
        // every aggregate needs a row count to distinguish empty input from zero
        Self {
            key,
            expressions: ExprPlanner::default(),
            accumulators: vec![Accumulator::Count],
        }
    }

    pub(super) fn plan(
        mut self,
        outputs: &'a [AggregateOutput],
        scheduler: AggregateScheduler<'_>,
        predicates: Vec<&'a Expr>,
    ) -> Result<AggregatePlan<'a>> {
        let outputs = outputs
            .iter()
            .map(|output| self.plan_output(output))
            .collect::<Result<_>>()?;

        Ok(AggregatePlan {
            schedule: scheduler.plan(
                self.key,
                AggregateInput {
                    predicates,
                    expressions: self.expressions.finish(),
                },
                &self.accumulators,
            )?,
            accumulators: self.accumulators,
            outputs,
        })
    }

    fn plan_output(&mut self, output: &'a AggregateOutput) -> Result<PhysicalAggregateOutput<'a>> {
        let value = match &output.value {
            AggregateValue::Key(id) => {
                ensure!(self.key == Some(*id), "output column is not a grouping key");
                FinalizeExpr::Key(*id)
            }
            AggregateValue::Function(function) => self.plan_function(function),
        };

        Ok(PhysicalAggregateOutput {
            field: &output.field,
            value,
        })
    }

    fn plan_function(&mut self, function: &'a AggregateFunction) -> FinalizeExpr {
        let accumulator = match function {
            AggregateFunction::Count => Accumulator::Count,
            AggregateFunction::Sum(arg) => {
                Accumulator::Reduce(ReductionOp::Sum, self.expressions.register(arg))
            }
            AggregateFunction::Min(arg) => {
                Accumulator::Reduce(ReductionOp::Min, self.expressions.register(arg))
            }
            AggregateFunction::Max(arg) => {
                Accumulator::Reduce(ReductionOp::Max, self.expressions.register(arg))
            }
        };

        FinalizeExpr::State(self.register(accumulator))
    }

    fn register(&mut self, accumulator: Accumulator) -> AccumulatorId {
        if let Some(index) = self.accumulators.iter().position(|a| *a == accumulator) {
            return AccumulatorId(index);
        }

        let id = AccumulatorId(self.accumulators.len());
        self.accumulators.push(accumulator);
        id
    }
}
