use super::{expr::ExprPlanner, plan::*};
use crate::query::{
    expr::Expr,
    logical::{ColumnId, LogicalField},
};

pub(super) struct ProjectionPlanner<'a> {
    compaction: Option<Compaction>,
    expressions: ExprPlanner<'a>,
    writes: Vec<ProjectionWrite>,
}

impl<'a> ProjectionPlanner<'a> {
    pub(super) fn new(compaction: Option<Compaction>) -> Self {
        Self {
            compaction,
            expressions: ExprPlanner::default(),
            writes: Vec::new(),
        }
    }

    pub(super) fn plan(
        mut self,
        fields: impl Iterator<
            Item = (
                &'a LogicalField,
                Option<&'a Expr>,
                Option<crate::storage::ColumnDomain>,
            ),
        >,
        context: super::scheduler::SchedulingContext<'_>,
        predicates: Vec<&'a Expr>,
    ) -> anyhow::Result<ProjectionPlan<'a>> {
        let outputs = fields
            .map(|(field, expr, domain)| {
                let source = match expr {
                    None => self.plan_column(field.id),
                    Some(Expr::Column { id, .. }) => self.plan_column(*id),
                    Some(expr) => {
                        let id = self.expressions.register(expr);
                        self.register_write(ProjectionWrite::Compute(id))
                    }
                };

                ProjectionOutput {
                    field,
                    source,
                    domain,
                }
            })
            .collect();

        let expressions = self.expressions.finish();
        let schedule =
            context.projection(self.compaction, predicates, &expressions, &self.writes)?;

        Ok(ProjectionPlan {
            schedule,
            expressions,
            writes: self.writes,
            outputs,
        })
    }

    fn plan_column(&mut self, id: ColumnId) -> ProjectionSource {
        match self.compaction {
            None => ProjectionSource::Existing(id),
            Some(_) => self.register_write(ProjectionWrite::Copy(id)),
        }
    }

    fn register_write(&mut self, write: ProjectionWrite) -> ProjectionSource {
        let index = self
            .writes
            .iter()
            .position(|existing| *existing == write)
            .unwrap_or_else(|| {
                self.writes.push(write);
                self.writes.len() - 1
            });

        ProjectionSource::Written(WriteId(index))
    }
}
