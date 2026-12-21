use super::{PhysicalPlan, RelationSchema};
use crate::{
    gpu::GpuLimits,
    query::{
        expr::{Expr, Read},
        logical::{LogicalPlan, SubqueryKind},
    },
};
use anyhow::{Context, Result, bail, ensure};

#[derive(Clone, Copy, Debug)]
pub(crate) enum SubqueryLayout {
    Relation,
    Scalar,
    Empty,
    Bitmap { base: u32, size: u32, byte_len: u64 },
}

impl SubqueryLayout {
    pub(super) fn plan(
        kind: SubqueryKind,
        schema: &RelationSchema<'_>,
        limits: GpuLimits,
    ) -> Result<Self> {
        if kind == SubqueryKind::Relation {
            return Ok(Self::Relation);
        }
        let [column] = schema.columns.as_slice() else {
            bail!("expected one subquery column")
        };
        if kind == SubqueryKind::Scalar {
            ensure!(
                schema.capacity == 1 && !schema.computed,
                "expected one scalar row"
            );
            return Ok(Self::Scalar);
        }
        if schema.capacity == 0 {
            return Ok(Self::Empty);
        }
        ensure!(!column.info.nullable, "nullable IN values are unsupported");
        let domain = column
            .info
            .domain
            .context("IN requires a bounded integer domain")?;
        let size = domain
            .bucket_count()
            .and_then(|n| u32::try_from(n).ok())
            .context("membership domain exceeds 32-bit indexing")?;
        // The bit count fits in a word, so rounding and multiplying in u64 is safe.
        let byte_len = u64::from(size.div_ceil(32)) * 4;
        ensure!(
            byte_len <= limits.max_storage_buffer_bytes,
            "membership bitmap exceeds storage buffer limit"
        );
        // Parameters, key, bitmap and optional live count and permutation.
        let bindings = 3 + usize::from(schema.computed) + usize::from(schema.indexed);
        ensure!(
            bindings <= limits.max_storage_bindings,
            "insufficient storage bindings for membership bitmap"
        );
        Ok(Self::Bitmap {
            base: domain.min as u32,
            size,
            byte_len,
        })
    }

    fn kind(self) -> SubqueryKind {
        match self {
            Self::Relation => SubqueryKind::Relation,
            Self::Scalar => SubqueryKind::Scalar,
            Self::Empty | Self::Bitmap { .. } => SubqueryKind::Membership,
        }
    }
}

/// Each producer may reference only earlier slots in the flat input list.
pub(super) fn validate_slots(
    plan: &LogicalPlan,
    available: &[(SubqueryLayout, PhysicalPlan<'_>)],
) -> Result<()> {
    let check = |expr: &Expr| {
        let mut result = Ok(());
        expr.visit_reads(&mut |read| {
            if let Read::Input(slot, kind) = read
                && available.get(slot).map(|(layout, _)| layout.kind()) != Some(kind)
            {
                result = Err(anyhow::anyhow!("invalid {kind:?} input slot {slot}"));
            }
        });
        result
    };
    let input = match plan {
        LogicalPlan::WithInputs { .. } => bail!("expected flattened subquery inputs"),
        LogicalPlan::Cte { .. } | LogicalPlan::Scan { .. } => return Ok(()),
        LogicalPlan::InnerJoin {
            left,
            right,
            predicates,
            keys,
            ..
        } => {
            validate_slots(left, available)?;
            predicates
                .iter()
                .chain(keys.iter().map(|key| &key.predicate))
                .try_for_each(check)?;
            right
        }
        LogicalPlan::Filter { input, predicate } => {
            check(predicate)?;
            input
        }
        LogicalPlan::Projection { input, assignments } => {
            assignments.iter().try_for_each(|a| check(&a.expr))?;
            input
        }
        LogicalPlan::Aggregate { input, outputs, .. } => {
            outputs
                .iter()
                .flat_map(|o| o.value.arguments())
                .try_for_each(check)?;
            input
        }
        LogicalPlan::Limit { input, .. } | LogicalPlan::OrderBy { input, .. } => input,
    };
    validate_slots(input, available)
}
