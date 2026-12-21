use super::{
    BufferId, BufferLayout, Dispatch, Initialization, Relation, Resource,
    compile::PipelineContext,
    kernel::{Access, KernelBuilder},
};
use crate::{
    DataType,
    query::{
        expr::BinaryOp,
        physical::{Grid, JoinLookup, SubqueryLayout},
    },
};
use anyhow::{Context, Result, bail};

pub(super) enum Input {
    Relation(Relation),
    Empty,
    Lookup {
        buffer: BufferId,
        lookup: JoinLookup,
        value_base: u32,
    },
    Average {
        sum: super::compile::AggregateState,
        count: super::compile::AggregateState,
    },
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
    input: SubqueryLayout<'_>,
    relation: Relation,
    inputs: &[Input],
    resources: &mut Vec<Resource>,
    dispatches: &mut Vec<Dispatch>,
) -> Result<Input> {
    if matches!(input, SubqueryLayout::Relation) {
        return Ok(Input::Relation(relation));
    }
    if let SubqueryLayout::Lookup {
        filter,
        kind,
        lookup,
        byte_len,
        value_base,
    } = input
    {
        let buffer = BufferId(resources.len());
        resources.push(Resource::Scratch {
            byte_len,
            initialization: Initialization::Zeroed,
        });
        if lookup.buckets != 0 {
            let mut kernel = KernelBuilder::new(Grid::block(relation.rows.capacity))?;
            kernel.guard_rows(relation.row_count())?;
            kernel.map_row(relation.order())?;
            if let Some(filter) = filter {
                let definitions = Default::default();
                let context = PipelineContext::new(&relation, &definitions, inputs);
                let keep = super::expr::condition(&context, &[filter.predicate], &mut kernel)?;
                kernel.emit(format!("if !({keep}) {{ continue; }}"));
            }
            let mut word = |i: usize, id| -> Result<_> {
                let c = match id {
                    Some(id) => relation.column(id)?,
                    None => &relation.columns[i],
                };
                let layout = c
                    .value
                    .stored()
                    .context("expected stored lookup input")?
                    .layout;
                Ok(kernel
                    .load_fixed(layout, c.field.data_type, kernel.source_row)?
                    .0)
            };
            let key = word(0, filter.map(|f| f.key))?;
            let value = (kind == crate::query::logical::SubqueryKind::Different)
                .then(|| word(1, filter.and_then(|f| f.value)))
                .transpose()?;
            let bucket = super::join::bucket(&mut kernel, lookup, &key, super::join::Side::Build);
            let dest = kernel.bind(buffer, Access::Atomic)?;
            kernel.emit(format!("let bucket = {bucket};"));
            if let Some(value) = value {
                // Zero means empty. A second distinct value makes the slot
                // permanently mixed, regardless of insertion order.
                let start = kernel.parameter(value_base);
                kernel.emit(format!(
                    "let code = {value} - {start} + 1u;
                    let prior = atomicMax(&{dest}[bucket], code);
                    if prior != 0u && prior != code {{ atomicMax(&{dest}[bucket], 0xffffffffu); }}"
                ));
            } else {
                kernel.emit(format!("atomicAdd(&{dest}[bucket], 1u);"));
            }
            dispatches.push(kernel.finish()?);
        }
        return Ok(Input::Lookup {
            buffer,
            lookup,
            value_base,
        });
    }
    let [column] = relation.columns.as_slice() else {
        bail!("expected one subquery column")
    };
    if matches!(input, SubqueryLayout::Average) {
        let super::ColumnValue::Average { sum, count } = column.value else {
            bail!("expected scalar average")
        };
        return Ok(Input::Average { sum, count });
    }
    let layout = column
        .value
        .stored()
        .context("expected stored subquery value")?
        .layout;
    let ty = column.field.data_type;
    let (base, size, byte_len) = match input {
        SubqueryLayout::Relation | SubqueryLayout::Average | SubqueryLayout::Lookup { .. } => {
            unreachable!()
        }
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

pub(super) fn lookup(
    context: &PipelineContext<'_>,
    kernel: &mut KernelBuilder,
    slot: usize,
    key: String,
    value: Option<String>,
) -> Result<String> {
    let Some(Input::Lookup {
        buffer,
        lookup,
        value_base,
    }) = context.inputs.get(slot)
    else {
        bail!("missing keyed input")
    };
    let data = kernel.bind(*buffer, Access::Read)?;
    let size = kernel.parameter(lookup.buckets as u32);
    let index = super::join::bucket(kernel, *lookup, &key, super::join::Side::Probe);
    let entry = format!("{data}[select(0u, {index}, {index} < {size})]");
    Ok(if let Some(value) = value {
        let first = kernel.parameter(*value_base);
        format!(
            "({index} < {size} && {entry} != 0u && ({entry} == 0xffffffffu || {entry} - 1u + {first} != {value}))"
        )
    } else {
        format!("select(0u, {entry}, {index} < {size})")
    })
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
