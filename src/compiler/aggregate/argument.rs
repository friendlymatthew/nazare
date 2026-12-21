use super::Reduction;
use crate::{
    compiler::{
        BufferLayout, ColumnValue,
        compile::Compiler,
        kernel::{Access, KernelBuilder},
    },
    query::physical::Accumulator,
};

impl Reduction {
    pub(super) fn input_words(
        &self,
        compiler: &Compiler<'_>,
        kernel: &mut KernelBuilder,
    ) -> anyhow::Result<(String, String)> {
        Ok(match self.op {
            Accumulator::CountValid(id) => {
                let layout = match &compiler.context.input.column(id)?.value {
                    ColumnValue::Stored(value) => value.layout,
                    ColumnValue::SumRatio { numerator, .. } => numerator.layout,
                    ColumnValue::Average { count, .. } => count.layout,
                };
                let valid = match layout {
                    BufferLayout::Constant(_) => "0u".to_owned(),
                    BufferLayout::Aggregate { values, stride, .. } => {
                        let data = kernel.bind(values, Access::Read)?;
                        let row = kernel.source_row;
                        format!("min({data}[{row} * {stride}u], 1u)")
                    }
                    _ => anyhow::bail!("expected nullable aggregate state"),
                };
                (valid, "0u".into())
            }
            Accumulator::Count => unreachable!("count is stored separately"),
            Accumulator::Sum(id, _) | Accumulator::Max(id, _) if self.wide_input => {
                (format!("expr{}.x", id.0), format!("expr{}.y", id.0))
            }
            Accumulator::Sum(id, _) | Accumulator::Min(id, _) | Accumulator::Max(id, _) => {
                let low = format!("expr{}", id.0);
                let high = if self.signed {
                    format!("select(0u, 0xffffffffu, {low} >= 0x80000000u)")
                } else {
                    "0u".into()
                };

                (low, high)
            }
            Accumulator::SumProduct {
                left,
                right,
                subtract,
                ..
            } => {
                kernel.include(WIDE_PRODUCT);
                let product = format!("product{}", self.offset);

                kernel.emit(format_args!(
                    "let {product} = wide_product(expr{}, expr{}, {});",
                    left.0, right.0, self.signed
                ));

                if let Some((a, b)) = subtract {
                    let i = self.offset;
                    kernel.emit(format_args!(
                        "let rhs{i} = wide_product(expr{}, expr{}, {});
                         let diff{i} = {product} - rhs{i} - vec2u(0u, u32({product}.x < rhs{i}.x));",
                        a.0,b.0,self.signed
                    ));
                    (
                        format!("diff{}.x", self.offset),
                        format!("diff{}.y", self.offset),
                    )
                } else {
                    (format!("{product}.x"), format!("{product}.y"))
                }
            }
        })
    }
}

// Each cross product plus its carry fits in a u32. For a negative factor,
// sign extension subtracts the other factor from the high word.
pub(in crate::compiler) const WIDE_PRODUCT: &str = "
fn wide_product(a: u32, b: u32, is_signed: bool) -> vec2u {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let mid0 = a1 * b0 + ((a0 * b0) >> 16u);
    let mid1 = a0 * b1 + (mid0 & 0xffffu);
    var high = a1 * b1 + (mid0 >> 16u) + (mid1 >> 16u);
    if is_signed {
        high -= select(0u, b, a >= 0x80000000u);
        high -= select(0u, a, b >= 0x80000000u);
    }
    return vec2u(a * b, high);
}
";
