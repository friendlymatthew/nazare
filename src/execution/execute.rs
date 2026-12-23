use super::QueryResult;
use super::resources::Resources;
use super::result::{byte_counts, decode_columns, output_ranges};
use crate::{
    compiler::{CompiledPlan, Relation, RowCount},
    gpu::{self, GpuContext, Kernel, Readback},
};
use anyhow::{Context, Result};

/// Kernel compilation is independent. Keep submission order deterministic
/// and bound concurrent driver calls, even for long plans.
fn compile_kernels(
    dispatches: &[crate::compiler::Dispatch],
    compile: impl Fn(&crate::compiler::Dispatch) -> Result<Kernel> + Sync,
) -> Result<Vec<Kernel>> {
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8);
    if workers == 1 || dispatches.len() < 4 {
        return dispatches.iter().map(compile).collect();
    }
    std::thread::scope(|scope| {
        let chunk = dispatches.len().div_ceil(workers);
        let mut kernels = Vec::with_capacity(dispatches.len());
        let mut jobs = Vec::new();
        for batch in dispatches.chunks(chunk) {
            let compile = &compile;
            jobs.push(std::thread::Builder::new().spawn_scoped(scope, move || {
                batch.iter().map(compile).collect::<Result<Vec<_>>>()
            })?);
        }
        for job in jobs {
            kernels.extend(job.join().expect("kernel compiler panicked")?);
        }
        Ok(kernels)
    })
}

pub struct PreparedQuery<'a> {
    gpu: &'a GpuContext,
    kernels: Vec<Kernel>,
    resources: Resources<'a>,
    output: Relation,
    checks: Vec<(usize, &'static str)>,
    // known results read data immediately, filtered results read counts first
    first_read: Option<Readback>,
    cached: Option<CachedReadback>,
}

impl<'a> PreparedQuery<'a> {
    pub fn new(gpu: &'a GpuContext, plan: CompiledPlan) -> Result<Self> {
        let resources = Resources::allocate(gpu, &plan)?;
        let buffers = &resources.buffers;

        let checks: Vec<_> = plan
            .resources
            .iter()
            .enumerate()
            .filter_map(|(id, resource)| {
                use crate::compiler::{Initialization, Resource};
                let Resource::Scratch { initialization, .. } = resource else {
                    return None;
                };
                let message = match initialization {
                    Initialization::CheckedLookup => "composite join requires unique build pairs",
                    Initialization::CheckedArithmetic => {
                        "integer overflow: value out of range for 32-bit integer"
                    }
                    _ => return None,
                };
                Some((id, message))
            })
            .collect();
        let mut indexes = Vec::new();
        let mut setup = Vec::new();
        for (i, resource) in plan.resources.into_iter().enumerate() {
            if let crate::compiler::Resource::Index { build, .. } = resource {
                indexes.push(buffers[i].clone());
                setup.push(build);
            }
        }
        let setup_len = setup.len();
        setup.extend(plan.dispatches);
        let pipelines = gpu::Pipelines::new(gpu, setup.iter().map(|d| d.source.as_str()));
        let compile = |dispatch: &crate::compiler::Dispatch| -> Result<Kernel> {
            let mut bindings = Vec::with_capacity(dispatch.bindings.len() + 1);
            for id in &dispatch.bindings {
                bindings.push(buffers.get(id.0).context("unknown shader buffer")?);
            }

            let params;
            if !dispatch.parameters.is_empty() {
                params = gpu.upload_buffer(&dispatch.parameters)?;
                bindings.push(params.raw());
            }

            pipelines.bind(&dispatch.source, &bindings, dispatch.workgroups)
        };
        let mut setup = compile_kernels(&setup, compile)?;
        let kernels = setup.split_off(setup_len);
        if !setup.is_empty() {
            // Queue order makes the index visible without a CPU wait.
            gpu::submit(gpu, &setup, &indexes, None);
        }

        let first_read = match plan.output.row_count() {
            RowCount::Known(0) if checks.is_empty() => None,
            RowCount::Known(_) if checks.is_empty() && plan.output.buffers().next().is_none() => {
                None
            }
            RowCount::Known(rows) => {
                let ranges = output_ranges(&plan.output, rows, |_| None);
                Some(Readback::new(
                    gpu,
                    buffers,
                    ranges.chain(checks.iter().map(|&(id, _)| (id, Some(4)))),
                )?)
            }
            RowCount::Computed(id) => {
                let source = match plan.output.rows.source_count {
                    Some(RowCount::Computed(source)) => Some(source.0),
                    _ => None,
                };
                let sizes = std::iter::once(id.0)
                    .chain(source)
                    .chain(byte_counts(&plan.output))
                    .chain(checks.iter().map(|&(id, _)| id));
                Some(Readback::new(gpu, buffers, sizes.map(|id| (id, Some(4))))?)
            }
        };

        Ok(Self {
            gpu,
            kernels,
            resources,
            output: plan.output,
            checks,
            first_read,
            cached: None,
        })
    }

    pub fn execute(&mut self) -> Result<QueryResult> {
        let gpu = self.gpu;
        let output = &self.output;

        let Some(first) = &self.first_read else {
            let RowCount::Known(rows) = output.row_count() else {
                unreachable!()
            };

            return decode_columns(output, rows, |_| &[]);
        };

        let submission = gpu::submit(gpu, &self.kernels, &self.resources.clear, first);

        let check = |words: &[u32]| -> Result<()> {
            for &(id, message) in &self.checks {
                anyhow::ensure!(first.words(words, id)[0] == 0, "{message}");
            }
            Ok(())
        };
        let (rows, data, submission) = match output.row_count() {
            RowCount::Known(rows) => (rows, first, submission),
            RowCount::Computed(id) => {
                let cached = &mut self.cached;
                let rows = first.map(gpu, submission, |metadata| {
                    check(metadata)?;
                    let rows = first.words(metadata, id.0)[0] as usize;

                    if rows > 0 && cached.as_ref().is_none_or(|old| old.counts != metadata) {
                        let sizes = |id| Some(u64::from(first.words(metadata, id)[0]));
                        let ranges = output_ranges(output, rows, sizes);
                        let data = Readback::new(gpu, &self.resources.buffers, ranges)?;

                        *cached = Some(CachedReadback {
                            counts: metadata.to_vec(),
                            data,
                        });
                    }

                    Ok(rows)
                })?;

                if rows == 0 {
                    return decode_columns(output, 0, |_| &[]);
                }

                let data = &cached.as_ref().context("missing result readback")?.data;

                (rows, data, gpu::submit(gpu, &[], &[], data))
            }
        };

        data.map(gpu, submission, |words| {
            if matches!(output.row_count(), RowCount::Known(_)) {
                check(words)?;
            }
            let slices = data.slices(words);
            decode_columns(output, rows, |id| slices[id.0])
        })
    }
}

struct CachedReadback {
    counts: Vec<u32>,
    data: Readback,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DataType, IntegerType, ScalarValue,
        storage::{Column, Field, Table},
    };
    use crate::{catalog::Catalog, execution::prepare};

    fn field(name: &str, scale: u8) -> Field {
        Field {
            name: name.into(),
            data_type: DataType::integer(IntegerType::I32, scale),
        }
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn clears_only_scratch_that_requires_initialization() -> Result<()> {
        use crate::compiler::{
            BufferId, BufferLayout, Dispatch, Initialization, MaterializedColumn, RelationColumn,
            Resource,
        };

        let gpu = pollster::block_on(GpuContext::try_new())?;

        let plan = CompiledPlan {
            resources: vec![
                Resource::Scratch {
                    byte_len: 4,
                    initialization: Initialization::Zeroed,
                },
                Resource::Scratch {
                    byte_len: 4,
                    initialization: Initialization::Uninitialized,
                },
            ],
            dispatches: vec![Dispatch {
                source: "
                    @group(0) @binding(0) var<storage, read_write> counter: array<u32>;
                    @group(0) @binding(1) var<storage, read_write> result: array<u32>;
                    @compute @workgroup_size(1)
                    fn main() {
                        counter[0] += 1u;
                        result[0] = counter[0];
                    }
                "
                .into(),
                bindings: vec![BufferId(0), BufferId(1)],
                parameters: vec![],
                workgroups: 1,
            }],
            output: Relation {
                columns: vec![RelationColumn {
                    id: crate::query::logical::ColumnId::test(0),
                    field: field("count", 0).into(),
                    value: crate::compiler::ColumnValue::Stored(MaterializedColumn {
                        layout: BufferLayout::Words {
                            values: BufferId(1),
                            bits: 32,
                        },
                        dictionary: None,
                    }),
                }],
                rows: crate::compiler::Rows {
                    capacity: 1,
                    count: RowCount::Known(1),
                    indices: None,
                    source_count: None,
                },
            },
        };

        let mut query = PreparedQuery::new(&gpu, plan)?;
        assert_eq!(query.resources.clear.len(), 1);

        for _ in 0..2 {
            assert_eq!(query.execute()?.to_rows(), [[ScalarValue::from(1i32)]]);
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn order_by_merges_filtered_text_and_wide_keys_across_blocks() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let ids: Vec<i32> = (0..1031).collect();
        let labels: Vec<_> = ids
            .iter()
            .map(|&i| ["é", "aa", "", "a", "z"][i as usize % 5])
            .collect();
        let values: Vec<_> = ids.iter().map(|&i| (i64::from(i % 13) - 6) << 33).collect();
        let wide = Field {
            name: "v".into(),
            data_type: DataType::integer(IntegerType::I64, 0),
        };

        catalog.register(
            "t",
            Table::new([
                Column::upload_fixed(&gpu, field("id", 0), &ids)?,
                Column::upload_fixed(&gpu, wide, &values)?,
                Column::upload_dictionary(&gpu, "label", &labels)?,
                Column::upload_utf8(&gpu, "title", &labels)?,
            ])?,
        )?;

        let mut expected: Vec<_> = (0..ids.len()).filter(|i| i % 3 != 0).collect();

        expected.sort_by_key(|&i| (labels[i], std::cmp::Reverse(values[i])));

        let expected: Vec<_> = expected
            .into_iter()
            .map(|i| {
                vec![
                    ScalarValue::from(ids[i]),
                    ScalarValue::from(labels[i]),
                    ScalarValue::from(values[i]),
                ]
            })
            .collect();

        for key in ["label", "title"] {
            let sql = format!(
                "select id, {key} as name, v from t where id % 3 <> 0 order by name, v desc"
            );
            let mut query = prepare(&gpu, &catalog, &sql)?;

            for _ in 0..2 {
                assert_eq!(query.execute()?.to_rows(), expected);
            }
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn order_by_preserves_double_precision_and_orders_nan_last() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let score = Field {
            name: "score".into(),
            data_type: DataType::Float64,
        };

        let values = [
            f64::NAN,
            0.0,
            -1.0,
            1.0 + f64::EPSILON,
            1.0,
            -0.0,
            f64::INFINITY,
            -2.0,
        ];

        catalog.register(
            "t",
            Table::new([
                Column::upload_fixed(&gpu, field("id", 0), &[0i32, 1, 2, 3, 4, 5, 6, 7])?,
                Column::upload_fixed(&gpu, score, &values)?,
            ])?,
        )?;

        let result =
            prepare(&gpu, &catalog, "select id, score from t order by score, id")?.execute()?;
        let ids: Vec<_> = result.columns()[0]
            .iter()
            .map(crate::ScalarValue::from)
            .collect();

        assert_eq!(ids, [7i32, 2, 1, 5, 4, 3, 6, 0].map(ScalarValue::from));

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn filtered_prices_preserve_scale_order_and_bitmap_tails() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let prices: Vec<i32> = (0..515).map(|i| i * 127 - 200).collect();
        let quantities: Vec<u32> = (0..515).map(|i| i % 16).collect();

        catalog.register(
            "orders",
            Table::new([
                Column::upload_fixed(&gpu, field("price", 2), &prices)?,
                Column::upload_packed(&gpu, field("quantity", 0), &quantities)?,
            ])?,
        )?;

        for threshold in [10, 15, 0] {
            let sql = format!("select price as cost from orders where quantity > {threshold}");
            let mut query = prepare(&gpu, &catalog, &sql)?;

            assert_eq!(query.kernels.len(), 3);

            let expected: Vec<_> = prices
                .iter()
                .zip(&quantities)
                .filter(|&(_, &quantity)| quantity > threshold)
                .map(|(&units, _)| vec![ScalarValue::I32 { units, scale: 2 }])
                .collect();

            for _ in 0..2 {
                let result = query.execute()?;

                assert_eq!(result.columns()[0].field().name, "cost");
                assert_eq!(result.to_rows(), expected);

                let counts = query.first_read.as_ref().unwrap();
                let cached = &query.cached;

                assert_eq!(counts.size(), 4);
                assert_eq!(
                    cached.as_ref().map_or(0, |cache| cache.data.size()),
                    expected.len() as u64 * 4
                );
            }
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn signed_predicate_and_reused_output_buffers() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();

        catalog.register(
            "orders",
            Table::new([
                Column::upload_fixed(&gpu, field("price", 2), &[-20i32, 0, 100, 101, 200])?,
                Column::upload_packed(&gpu, field("quantity", 0), &[1, 2, 3, 4, 5])?,
                Column::upload_utf8(&gpu, "item", &["a", "b", "c", "é", "e"])?,
                Column::upload_dictionary(&gpu, "kind", &["x", "x", "x", "y", "y"])?,
            ])?,
        )?;

        let mut query = prepare(
            &gpu,
            &catalog,
            "select quantity, item, kind, price from orders where price > 1 and not (quantity = 5)",
        )?;

        let mut direct = prepare(&gpu, &catalog, "select quantity from orders")?;
        assert!(direct.kernels.is_empty());
        assert_eq!(
            direct.execute()?.to_rows(),
            (1..=5i32)
                .map(|n| vec![ScalarValue::from(n)])
                .collect::<Vec<_>>()
        );
        drop(catalog);

        assert_eq!(
            query.execute()?.to_rows(),
            vec![vec![
                ScalarValue::from(4i32),
                ScalarValue::from("é"),
                ScalarValue::from("y"),
                ScalarValue::I32 {
                    units: 101,
                    scale: 2
                }
            ]]
        );

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn empty_input_and_direct_scans_skip_dispatch() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();

        catalog.register(
            "orders",
            Table::new([Column::upload_fixed(
                &gpu,
                field("price", 0),
                &[] as &[i32],
            )?])?,
        )?;

        for sql in [
            "select price from orders",
            "select price from orders where price > 1",
            "select price > 1 as keep from orders",
            "select price > 1 as keep from orders where price > 0",
        ] {
            let mut query = prepare(&gpu, &catalog, sql)?;
            assert!(query.kernels.is_empty());
            assert!(query.execute()?.is_empty());
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn compact_mixed_columns_across_scan_levels() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let flags: Vec<u32> = (0..65_793).map(|i| i % 7).collect();
        let numbers: Vec<i64> = (0..65_793).map(|i| (i << 33) - 13).collect();
        let tags: Vec<_> = (0..65_793)
            .map(|i| ["", "é", "東京", "abcd"][i % 4])
            .collect();

        let wide = Field {
            name: "num".into(),
            data_type: DataType::integer(IntegerType::I64, 0),
        };

        catalog.register(
            "orders",
            Table::new([
                Column::upload_fixed(&gpu, wide, &numbers)?,
                Column::upload_packed(&gpu, field("flag", 0), &flags)?,
                Column::upload_utf8(&gpu, "title", &tags)?,
                Column::upload_dictionary(&gpu, "kind", &tags)?,
            ])?,
        )?;

        let mut query = prepare(
            &gpu,
            &catalog,
            "select num, flag, title, title as copy, kind from orders where flag < 2",
        )?;

        let selected: Vec<_> = (0..flags.len()).filter(|&i| flags[i] < 2).collect();
        let n = selected.len() as u64;
        let bytes: u64 = selected.iter().map(|&i| tags[i].len() as u64).sum();

        for _ in 0..2 {
            let result = query.execute()?;

            assert_eq!(result.len(), selected.len());

            for (row, &i) in result.to_rows().iter().zip(&selected) {
                let tag = ScalarValue::from(tags[i]);

                assert_eq!(
                    *row,
                    [
                        ScalarValue::from(numbers[i]),
                        ScalarValue::from(flags[i] as i32),
                        tag.clone(),
                        tag.clone(),
                        tag
                    ]
                );
            }

            let counts = query.first_read.as_ref().unwrap();
            let data = &query.cached.as_ref().unwrap().data;

            assert_eq!(counts.size(), 8);
            assert_eq!(
                data.size(),
                8 * n
                    + 4 * n.div_ceil(8)
                    + 4 * (n + 1)
                    + bytes.next_multiple_of(4)
                    + 4 * n.div_ceil(16)
            );
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn shared_offsets_do_not_merge_distinct_text_columns() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let offsets = gpu.upload_buffer(&[0u32, 1, 3])?;

        let text = |name: &str, bytes: &[u8]| {
            Column::variable_width(
                Field {
                    name: name.into(),
                    data_type: DataType::Utf8,
                },
                offsets.clone(),
                gpu.upload_buffer(bytes)?,
            )
        };

        catalog.register(
            "orders",
            Table::new([
                Column::upload_fixed(&gpu, field("flag", 0), &[0i32, 1])?,
                text("a", b"abc")?,
                text("b", b"xyz")?,
            ])?,
        )?;

        let mut query = prepare(
            &gpu,
            &catalog,
            "select a, b, a as copy from orders where flag = 1",
        )?;

        assert_eq!(
            query.execute()?.to_rows(),
            [[
                ScalarValue::from("bc"),
                ScalarValue::from("yz"),
                ScalarValue::from("bc")
            ]]
        );

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn compact_only_empty_strings() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();

        catalog.register(
            "orders",
            Table::new([
                Column::upload_fixed(&gpu, field("flag", 0), &[0i32, 1, 0])?,
                Column::upload_utf8(&gpu, "title", &["", "abc", ""])?,
            ])?,
        )?;

        let mut query = prepare(&gpu, &catalog, "select title from orders where flag = 0")?;
        assert_eq!(
            query.execute()?.to_rows(),
            vec![vec![ScalarValue::from("")]; 2]
        );

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn compact_past_dispatch_limit_resets_workgroup_flags() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let mut flags = vec![0u32; 65_535 * 256 + 3];

        flags[7] = 1;
        *flags.last_mut().unwrap() = 2;

        catalog.register(
            "orders",
            Table::new([Column::upload_packed(&gpu, field("flag", 0), &flags)?])?,
        )?;

        let mut query = prepare(&gpu, &catalog, "select flag from orders where flag > 0")?;

        assert_eq!(
            query.execute()?.to_rows(),
            [[ScalarValue::from(1i32)], [ScalarValue::from(2i32)]]
        );

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn mixed_computed_projections_preserve_input_rows() -> Result<()> {
        use crate::{
            compiler::compile,
            query::{
                binder::Binder,
                optimizer::optimizer,
                physical::{Compaction, PhysicalPlanner},
            },
        };
        use sqlparser::{dialect::GenericDialect, parser::Parser};

        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let qty = Column::upload_packed(&gpu, field("qty", 0), &[1, 15, 2, 5, 20])?;
        catalog.register("orders", Table::new([qty])?)?;

        let sql = "select qty, qty > 10 as large, qty < 20 as small from orders";

        let expected = |n: i32| {
            vec![
                ScalarValue::from(n),
                ScalarValue::Boolean(n > 10),
                ScalarValue::Boolean(n < 20),
            ]
        };

        let mut direct = prepare(&gpu, &catalog, sql)?;
        assert_eq!(direct.kernels.len(), 1);
        assert_eq!(direct.execute()?.to_rows(), [1, 15, 2, 5, 20].map(expected));

        let filtered = format!("{sql} where qty > 2");
        let stmt = Parser::parse_sql(&GenericDialect, &filtered)?.remove(0);
        let logical = optimizer(Binder::new(&catalog).try_bind(&stmt)?);

        for mode in [
            Compaction::Stable,
            Compaction::GlobalAtomic,
            Compaction::WorkgroupAtomic,
        ] {
            let plan = PhysicalPlanner::new(&catalog)
                .with_limits(gpu.limits())
                .with_compaction(mode)
                .plan(&logical)?;
            let mut query = PreparedQuery::new(&gpu, compile(&plan, gpu.limits())?)?;
            let mut rows = query.execute()?.to_rows();

            if mode == Compaction::Stable {
                assert_eq!(query.kernels.len(), 3);
                assert_eq!(rows, [15, 5, 20].map(expected));
            } else {
                assert_eq!(query.kernels.len(), 1);
                rows.sort_by_key(|row| match row[0] {
                    ScalarValue::I32 { units, .. } => units,
                    _ => panic!(),
                });

                assert_eq!(rows, [5, 15, 20].map(expected));
            }
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn fused_outputs_share_rows_across_all_strategies() -> Result<()> {
        use crate::{
            compiler::compile,
            query::{
                binder::Binder,
                optimizer::optimizer,
                physical::{Compaction, PhysicalPlanner},
            },
        };
        use sqlparser::{dialect::GenericDialect, parser::Parser};

        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let ids: Vec<i32> = (0..1027).collect();
        let wide: Vec<_> = ids.iter().map(|&i| (i64::from(i) << 33) - 1).collect();
        let tags: Vec<_> = ids
            .iter()
            .map(|&i| ["x", "é", "y"][i as usize % 3])
            .collect();

        catalog.register(
            "orders",
            Table::new([
                Column::upload_fixed(&gpu, field("id", 0), &ids)?,
                Column::upload_fixed(
                    &gpu,
                    Field {
                        name: "num".into(),
                        data_type: DataType::integer(IntegerType::I64, 0),
                    },
                    &wide,
                )?,
                Column::upload_dictionary(&gpu, "tag", &tags)?,
            ])?,
        )?;

        for mode in [
            Compaction::Stable,
            Compaction::GlobalAtomic,
            Compaction::WorkgroupAtomic,
        ] {
            for cutoff in [0, 513, 1027] {
                let sql = format!("select id,num,tag,id as copy from orders where id < {cutoff}");
                let stmt = Parser::parse_sql(&GenericDialect, &sql)?.remove(0);
                let logical = optimizer(Binder::new(&catalog).try_bind(&stmt)?);
                let plan = PhysicalPlanner::new(&catalog)
                    .with_limits(gpu.limits())
                    .with_compaction(mode)
                    .plan(&logical)?;
                let mut query = PreparedQuery::new(&gpu, compile(&plan, gpu.limits())?)?;

                if mode != Compaction::Stable {
                    assert_eq!(query.kernels.len(), 1);
                } else {
                    assert!(query.kernels.len() <= 4);
                }

                for _ in 0..2 {
                    let mut rows = query.execute()?.to_rows();

                    if mode != Compaction::Stable {
                        rows.sort_unstable_by_key(|row| match row[0] {
                            ScalarValue::I32 { units, .. } => units,
                            _ => panic!(),
                        });
                    }

                    assert_eq!(rows.len(), cutoff);

                    for (i, row) in rows.iter().enumerate() {
                        let id = ScalarValue::from(ids[i]);

                        assert_eq!(
                            *row,
                            [
                                id.clone(),
                                ScalarValue::from(wide[i]),
                                ScalarValue::from(tags[i]),
                                id
                            ]
                        );
                    }
                }
            }
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn wide_scatter_splits_at_binding_limit() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let cols = (0..15)
            .map(|i| Column::upload_fixed(&gpu, field(&format!("v{i}"), 0), &[i, i + 10]))
            .collect::<Result<Vec<_>>>()?;
        catalog.register("orders", Table::new(cols)?)?;

        let mut query = prepare(&gpu, &catalog, "select * from orders where v0 > 0")?;
        assert!(query.kernels.len() >= 5);
        assert_eq!(
            query.execute()?.to_rows(),
            vec![(10..25).map(ScalarValue::from).collect::<Vec<_>>()]
        );

        Ok(())
    }
}
