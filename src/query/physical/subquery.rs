use super::{JoinLookup, PhysicalPlan, RelationSchema};
use crate::{
    gpu::GpuLimits,
    query::{
        expr::{Expr, Read},
        logical::{ColumnId, LogicalPlan, SubqueryKind},
    },
};
use anyhow::{Context, Result, bail, ensure};

#[derive(Clone, Copy, Debug)]
pub(crate) struct LookupFilter<'a> {
    pub predicate: &'a Expr,
    pub key: ColumnId,
    pub value: Option<ColumnId>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SubqueryLayout<'a> {
    Relation,
    Scalar,
    Average,
    Empty,
    Lookup {
        filter: Option<LookupFilter<'a>>,
        kind: SubqueryKind,
        lookup: JoinLookup,
        byte_len: u64,
        value_base: u32,
    },
    Bitmap {
        base: u32,
        size: u32,
        byte_len: u64,
    },
}

impl SubqueryLayout<'_> {
    pub(super) fn plan(
        kind: SubqueryKind,
        schema: &RelationSchema<'_>,
        limits: GpuLimits,
    ) -> Result<Self> {
        if kind == SubqueryKind::Relation {
            return Ok(Self::Relation);
        }
        if matches!(kind, SubqueryKind::Frequencies | SubqueryKind::Different) {
            let (key, value) = match (kind, schema.columns.as_slice()) {
                (SubqueryKind::Different, [key, value]) => (key, Some(value)),
                (SubqueryKind::Frequencies, [key]) => (key, None),
                _ => bail!("invalid keyed input"),
            };
            for col in &schema.columns {
                ensure!(
                    !col.info.nullable
                        && matches!(
                            col.info.ty,
                            crate::DataType::Integer {
                                kind: crate::IntegerType::I32 | crate::IntegerType::U32,
                                scale: 0
                            }
                        ),
                    "lookup requires non-null integer words"
                );
            }
            let bindings = 3
                + usize::from(value.is_some())
                + usize::from(schema.computed)
                + usize::from(schema.indexed);
            ensure!(
                bindings <= limits.max_storage_bindings,
                "insufficient lookup bindings"
            );
            ensure!(
                u32::try_from(schema.capacity).is_ok(),
                "lookup row count overflow"
            );
            let lookup = if schema.capacity == 0 {
                JoinLookup::default()
            } else {
                let d = key.info.domain.context("unbounded lookup key")?;
                JoinLookup::new(d.min as u32, d.max as u32, key.info.constant_bits)
                    .context("invalid lookup domain")?
            };
            let byte_len = lookup.buckets.max(1) as u64 * 4;
            ensure!(
                byte_len <= limits.max_storage_buffer_bytes,
                "lookup exceeds device limit"
            );
            let mut value_base = 0;
            if let Some(value) = value
                && lookup.buckets != 0
            {
                let d = value.info.domain.context("unbounded comparison value")?;
                ensure!(
                    d.max - d.min < i128::from(u32::MAX - 1),
                    "insufficient space for lookup sentinels"
                );
                value_base = d.min as u32;
            }
            return Ok(Self::Lookup {
                filter: None,
                kind,
                lookup,
                byte_len,
                value_base,
            });
        }
        let [column] = schema.columns.as_slice() else {
            bail!("expected one subquery column")
        };
        if matches!(kind, SubqueryKind::Scalar | SubqueryKind::Average) {
            ensure!(
                schema.capacity == 1 && !schema.computed,
                "expected one scalar row"
            );
            let average = column.storage == super::StorageKind::DeferredAverage;
            ensure!(
                average == (kind == SubqueryKind::Average),
                "unexpected scalar input layout"
            );
            return Ok(if average { Self::Average } else { Self::Scalar });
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
            Self::Lookup { kind, .. } => kind,
            Self::Average => SubqueryKind::Average,
            Self::Scalar => SubqueryKind::Scalar,
            Self::Empty | Self::Bitmap { .. } => SubqueryKind::Membership,
        }
    }
}

/// Each producer may reference only earlier slots in the flat input list.
pub(super) fn validate_slots(
    plan: &LogicalPlan,
    available: &[(SubqueryLayout<'_>, PhysicalPlan<'_>)],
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
