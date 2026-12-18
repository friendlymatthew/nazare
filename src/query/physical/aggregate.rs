use anyhow::{Result, ensure};

use super::plan::{
    Accumulator, AccumulatorId, AccumulatorSet, AggregatePlan, FinalizeExpr,
    PhysicalAggregateOutput, ReductionOp,
};
use super::{AggregateInput, expr::ExprPlanner, scheduler::AggregateScheduler};
use crate::query::logical::{AggregateFunction, AggregateOutput, AggregateValue};
use crate::query::{expr::Expr, logical::ColumnId};

pub(super) struct AggregatePlanner<'a> {
    keys: &'a [ColumnId],
    expressions: ExprPlanner<'a>,
    accumulators: AccumulatorSet,
}

impl<'a> AggregatePlanner<'a> {
    pub(super) fn new(keys: &'a [ColumnId]) -> Self {
        // every aggregate needs a row count to distinguish empty input from zero
        Self {
            keys,
            expressions: ExprPlanner::default(),
            accumulators: AccumulatorSet::new(),
        }
    }

    pub(super) fn plan(
        mut self,
        outputs: &'a [AggregateOutput],
        scheduler: AggregateScheduler<'_>,
        predicates: Vec<&'a Expr>,
    ) -> Result<AggregatePlan<'a>> {
        let outputs: Vec<_> = outputs
            .iter()
            .map(|output| self.plan_output(output))
            .collect::<Result<_>>()?;

        Ok(AggregatePlan {
            schedule: scheduler.plan(
                self.keys,
                AggregateInput {
                    predicates,
                    expressions: self.expressions.finish(),
                },
                &self.accumulators,
                &outputs,
            )?,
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
            AggregateValue::Function(function) => self.plan_function(function),
        };

        Ok(PhysicalAggregateOutput {
            field: &output.field,
            value,
        })
    }

    fn plan_function(&mut self, function: &'a AggregateFunction) -> FinalizeExpr {
        match function {
            AggregateFunction::Count => FinalizeExpr::State(self.count()),
            AggregateFunction::Sum(arg) => FinalizeExpr::State(self.reduce(ReductionOp::Sum, arg)),
            AggregateFunction::Avg(arg) => FinalizeExpr::Average {
                sum: self.reduce(ReductionOp::Sum, arg),
                // all supported arguments are non-nullable
                count: self.count(),
            },
            AggregateFunction::Min(arg) => FinalizeExpr::State(self.reduce(ReductionOp::Min, arg)),
            AggregateFunction::Max(arg) => FinalizeExpr::State(self.reduce(ReductionOp::Max, arg)),
        }
    }

    fn count(&mut self) -> AccumulatorId {
        self.accumulators.register(Accumulator::Count)
    }

    fn reduce(&mut self, op: ReductionOp, arg: &'a Expr) -> AccumulatorId {
        let argument = self.expressions.register(arg);
        self.accumulators
            .register(Accumulator::Reduce(op, argument))
    }
}
