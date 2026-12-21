use super::{
    BufferId, BufferLayout, Dispatch, Initialization, Relation, Resource,
    compile::PipelineContext,
    kernel::{Access, KernelBuilder},
};
use crate::{
    DataType,
    query::{
        expr::BinaryOp,
        physical::{Grid, SubqueryLayout},
    },
};
use anyhow::{Context, Result, bail};

pub(super) enum Input {
    Relation(Relation),
    Empty,
    Set {
        bits: BufferId,
        base: u32,
        size: u32,
    },
    Scalar {
        layout: BufferLayout,
        ty: DataType,
    },
}

pub(super) fn materialize(
    input: SubqueryLayout,
    relation: Relation,
    resources: &mut Vec<Resource>,
    dispatches: &mut Vec<Dispatch>,
) -> Result<Input> {
    if matches!(input, SubqueryLayout::Relation) {
        return Ok(Input::Relation(relation));
    }
    let [column] = relation.columns.as_slice() else {
        bail!("expected one subquery column")
    };
    let layout = column
        .value
        .stored()
        .context("expected stored subquery value")?
        .layout;
    let ty = column.field.data_type;
    let (base, size, byte_len) = match input {
        SubqueryLayout::Relation => unreachable!(),
        SubqueryLayout::Scalar => return Ok(Input::Scalar { layout, ty }),
        SubqueryLayout::Empty => return Ok(Input::Empty),
        SubqueryLayout::Bitmap {
            base,
            size,
            byte_len,
        } => (base, size, byte_len),
    };
    let bits = BufferId(resources.len());
    resources.push(Resource::Scratch {
        byte_len,
        initialization: Initialization::Zeroed,
    });
    let mut kernel = KernelBuilder::new(Grid::block(relation.rows.capacity))?;
    kernel.guard_rows(relation.row_count())?;
    kernel.map_row(relation.order())?;
    let (key, _) = kernel.load_fixed(layout, ty, kernel.source_row)?;
    let offset = kernel.parameter(base);
    let dest = kernel.bind(bits, Access::Atomic)?;
    kernel.emit(format_args!(
        "let bit = {key} - {offset};
        atomicOr(&{dest}[bit >> 5u], 1u << (bit & 31u));"
    ));
    dispatches.push(kernel.finish()?);
    Ok(Input::Set { bits, base, size })
}

pub(super) fn contains(
    context: &PipelineContext<'_>,
    kernel: &mut KernelBuilder,
    slot: usize,
    value: String,
) -> Result<String> {
    match context.inputs.get(slot) {
        Some(Input::Empty) => Ok("false".into()),
        Some(Input::Set { bits, base, size }) => {
            let data = kernel.bind(*bits, Access::Read)?;
            let base = kernel.parameter(*base);
            let size = kernel.parameter(*size);
            let bit = format!("({value} - {base})");
            Ok(format!(
                "({bit} < {size} && ({data}[{bit} >> 5u] & (1u << ({bit} & 31u))) != 0u)"
            ))
        }
        _ => bail!("missing membership input"),
    }
}

pub(super) fn compare(
    context: &PipelineContext<'_>,
    kernel: &mut KernelBuilder,
    slot: usize,
    op: BinaryOp,
    lhs: String,
    factors: [u32; 2],
) -> Result<String> {
    let Some(Input::Scalar { layout, ty }) = context.inputs.get(slot) else {
        bail!("missing scalar input")
    };
    let token = match op {
        BinaryOp::Equal => "==",
        BinaryOp::NotEqual => "!=",
        BinaryOp::GreaterThan => ">",
        BinaryOp::GreaterThanOrEqual => ">=",
        BinaryOp::LessThan => "<",
        BinaryOp::LessThanOrEqual => "<=",
        _ => bail!("expected scalar comparison"),
    };
    // A global SUM over no rows is NULL and cannot pass HAVING.
    let valid = match *layout {
        BufferLayout::Constant(None) => return Ok("false".into()),
        BufferLayout::Constant(Some(_)) => "true".to_string(),
        BufferLayout::Aggregate { values, .. } => {
            format!("{}[0] != 0u", kernel.bind(values, Access::Read)?)
        }
        _ => bail!("expected aggregate scalar"),
    };
    let (rhs, _) = kernel.load_fixed(*layout, *ty, "0u")?;
    let [a, b] = factors.map(|v| kernel.parameter(v));
    let signed = ty.is_signed_integer();
    kernel.include(super::aggregate::WIDE_PRODUCT);
    kernel.include(include_str!("scaled.wgsl"));
    Ok(format!(
        "({valid} && compare_scaled({lhs}, {a}, {rhs}, {b}, {signed}) {token} 0)"
    ))
}
