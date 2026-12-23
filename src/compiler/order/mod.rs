mod compare;
mod sort;
mod top_k;
pub(super) use top_k::compile as top_k;

pub(super) use sort::compile;

#[cfg(test)]
mod tests {
    use crate::{
        DataType, IntegerType, ScalarValue,
        catalog::Catalog,
        compiler::{self, CompiledPlan, Resource, snapshot},
        execution::PreparedQuery,
        gpu::{GpuContext, GpuLimits},
        query::{binder::Binder, optimizer::optimizer, physical::PhysicalPlanner},
        storage::{Column, Field, Table},
    };
    use anyhow::Result;
    use sqlparser::{dialect::GenericDialect, parser::Parser};

    fn field(name: &str, scale: u8) -> Field {
        Field {
            name: name.into(),
            data_type: DataType::integer(IntegerType::I32, scale),
        }
    }

    fn compile(catalog: &Catalog, sql: &str, bindings: usize) -> Result<CompiledPlan> {
        let limits = GpuLimits {
            max_storage_bindings: bindings,
            ..Default::default()
        };

        let statement = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let logical = optimizer(Binder::new(catalog).try_bind(&statement)?);
        let plan = PhysicalPlanner::new(catalog)
            .with_limits(limits)
            .plan(&logical)?;

        compiler::compile(&plan, limits)
    }

    fn numbers(gpu: &GpuContext, rows: usize) -> Result<Catalog> {
        let mut catalog = Catalog::default();
        let mut columns = Vec::new();

        for (bit, name) in ["a", "b", "c", "d", "e", "f"].into_iter().enumerate() {
            let values: Vec<_> = (0..rows).map(|i| (i >> bit) as i32 & 1).collect();
            columns.push(Column::upload_fixed(gpu, field(name, 0), &values)?);
        }
        catalog.register("t", Table::new(columns)?)?;

        Ok(catalog)
    }

    const ORDER: &str = "select * from t order by a, b desc, c, d desc, e, f desc";

    #[test]
    #[ignore = "requires a gpu"]
    fn boolean_order_uses_the_next_key_for_all_true_encodings() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let flag = Field {
            name: "flag".into(),
            data_type: DataType::Boolean,
        };

        catalog.register(
            "t",
            Table::new([
                Column::upload_fixed(&gpu, flag, &[2u32, 1, 0])?,
                Column::upload_fixed(&gpu, field("id", 0), &[1i32, 2, 3])?,
            ])?,
        )?;

        for (clause, expected) in [
            ("order by flag, id", vec![3, 1, 2]),
            ("order by flag desc, id desc", vec![2, 1, 3]),
            ("where flag order by flag, id", vec![1, 2]),
        ] {
            let sql = format!("select flag, id from t {clause}");
            let plan = compile(&catalog, &sql, 8)?;
            let result = PreparedQuery::new(&gpu, plan)?.execute()?;
            let ids: Vec<_> = result.columns()[1]
                .iter()
                .map(crate::ScalarValue::from)
                .collect();

            assert_eq!(
                ids,
                expected
                    .into_iter()
                    .map(ScalarValue::from)
                    .collect::<Vec<_>>(),
                "{sql}"
            );
        }

        Ok(())
    }

    #[test]
    fn order_by_accounts_for_the_merge_source_and_previous_rank() -> Result<()> {
        let gpu = GpuContext::noop();

        for (rows, bindings, dispatches) in [(256, 8, 1), (257, 8, 4), (257, 9, 2), (257, 6, 6)] {
            let plan = compile(&numbers(&gpu, rows)?, ORDER, bindings)?;
            assert_eq!(plan.dispatches.len(), dispatches);
            snapshot::render(&plan);
        }

        let err = compile(&numbers(&gpu, 257)?, ORDER, 4).unwrap_err();

        assert!(
            err.to_string()
                .contains("insufficient storage bindings for order by")
        );

        Ok(())
    }

    #[test]
    fn order_by_reuses_aliased_dictionary_and_average_keys() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();

        catalog.register(
            "t",
            Table::new([
                Column::upload_dictionary(&gpu, "label", &["b", "a"].repeat(257))?,
                Column::upload_fixed(&gpu, field("v", 0), &[2i32; 514])?,
            ])?,
        )?;

        let simple = compile(&catalog, "select label from t order by label desc", 8)?;

        let repeated = compile(
            &catalog,
            "select label, label as other from t order by label desc, other, 1, label, label",
            8,
        )?;

        assert_eq!(simple.dispatches, repeated.dispatches);
        assert_eq!(
            repeated
                .resources
                .iter()
                .filter(|r| matches!(r, Resource::Data(_)))
                .count(),
            1
        );

        let plan = compile(
            &catalog,
            "select label, avg(v) as a, avg(v) as b from t group by label order by a, b, label",
            8,
        )?;

        snapshot::render(&plan);

        assert_eq!(
            plan.dispatches
                .iter()
                .filter(|d| d.source.contains("fn average_bits"))
                .count(),
            1
        );

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn order_by_preserves_ties_across_key_passes_and_merges() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;

        for rows in [191, 257, 1031] {
            let catalog = numbers(&gpu, rows)?;
            let mut expected: Vec<_> = (0..rows as i32).collect();

            expected.sort_by_key(|i| {
                let value = |bit: u32| (i >> bit) & 1;

                (
                    value(0),
                    -value(1),
                    value(2),
                    -value(3),
                    value(4),
                    -value(5),
                )
            });

            let expected: Vec<_> = expected
                .iter()
                .map(|i| {
                    (0..6)
                        .map(|bit| ScalarValue::from((i >> bit) & 1))
                        .collect::<Vec<_>>()
                })
                .collect();

            for bindings in [6, 8] {
                let plan = compile(&catalog, ORDER, bindings)?;
                let mut query = PreparedQuery::new(&gpu, plan)?;

                assert_eq!(
                    query.execute()?.to_rows(),
                    expected,
                    "{rows} rows, {bindings} bindings"
                );
            }
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn order_by_uses_returned_float64_averages_including_rounded_ties() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;

        // The first pair reverses order after rounding, the second pair becomes equal.
        let x = 103_000_003i32;
        let y = x + 1;
        let mut a = [x - 1; 10];
        let mut b = [x + 1; 10];

        a[0] = x;
        b[0] = x;
        a[8..].copy_from_slice(&[y, y - 1]);
        b[8..].copy_from_slice(&[y, y + 1]);

        let mut catalog = Catalog::default();

        catalog.register(
            "t",
            Table::new([
                Column::upload_fixed(&gpu, field("k", 0), &[1i32, 2, 2, 2, 2, 2, 2, 2, 3, 4])?,
                Column::upload_fixed(&gpu, field("a", 1), &a)?,
                Column::upload_fixed(&gpu, field("b", 1), &b)?,
            ])?,
        )?;

        for (order, expected) in [
            ("mean, k", [1, 2, 3, 4]),
            ("mean desc, k desc", [4, 3, 2, 1]),
        ] {
            let sql = format!("select k, avg(a*b) as mean from t group by k order by {order}");
            let mut query = PreparedQuery::new(&gpu, compile(&catalog, &sql, 8)?)?;
            let result = query.execute()?;
            let keys: Vec<_> = result.columns()[0]
                .iter()
                .map(crate::ScalarValue::from)
                .collect();

            assert_eq!(
                keys,
                expected.map(ScalarValue::from),
                "{:?}",
                result.to_rows()
            );
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn average_sort_keys_match_rust_float64_bits() -> Result<()> {
        use crate::gpu::{self, Kernel, Readback};
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut inputs = Vec::new();
        let mut expected = Vec::new();

        for scale in [0, 2, 17, 38, 255] {
            let divisor = 10f64.powi(scale);
            let bits = divisor.to_bits();

            for count in [1, 3, 7, 1 << 31, u32::MAX] {
                for sum in [
                    0,
                    1,
                    (1 << 32) - 1,
                    (1 << 53) + 1,
                    (1 << 53) + 3,
                    1 << 63,
                    u64::MAX,
                ] {
                    for signed in [false, true] {
                        let total = if signed {
                            sum as i64 as f64
                        } else {
                            sum as f64
                        };

                        expected.push((total / f64::from(count) / divisor).to_bits());
                        inputs.push([
                            sum as u32,
                            (sum >> 32) as u32,
                            count,
                            u32::from(signed),
                            bits as u32,
                            (bits >> 32) as u32,
                        ]);
                    }
                }
            }
        }

        let input = gpu.upload_buffer(&inputs)?.into_raw();
        let output = gpu.allocate_buffer::<u64>(inputs.len())?.into_raw();

        let shader = concat!(
            include_str!("../average.wgsl"),
            "
        @group(0) @binding(0) var<storage, read> inputs: array<array<u32, 6>>;
        @group(0) @binding(1) var<storage, read_write> keys: array<vec2u>;
        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) id: vec3u) {
            let p = inputs[id.x];
            keys[id.x] = average_bits(vec2u(p[0], p[1]), p[2], p[3] != 0u, vec2u(p[4], p[5]));
        }"
        );

        let kernel = Kernel::new(&gpu, shader.into(), &[&input, &output], inputs.len() as u32)?;
        let readback = Readback::new(&gpu, &[output], [(0, None)].into_iter())?;
        let submission = gpu::submit(&gpu, &[kernel], &[], &readback);

        readback.map(&gpu, submission, |data| {
            assert_eq!(data.len(), 2 * expected.len());

            for (i, pair) in data.as_chunks::<2>().0.iter().enumerate() {
                let actual = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
                assert_eq!(actual, expected[i], "{:?}", inputs[i]);
            }

            Ok(())
        })
    }

    #[test]
    fn intermediate_projection_retains_deferred_columns_and_shares_preparation() -> Result<()> {
        use crate::query::logical::{Assignment, ColumnId, LogicalField, LogicalPlan, OrderKey};
        let gpu = GpuContext::noop();
        let catalog = numbers(&gpu, 257)?;
        let stmt = Parser::parse_sql(
            &GenericDialect,
            "select a, avg(b) as mean from t group by a order by mean",
        )?
        .remove(0);
        let logical = optimizer(Binder::new(&catalog).try_bind(&stmt)?);
        let LogicalPlan::OrderBy { input, .. } = &logical else {
            unreachable!()
        };
        let LogicalPlan::Aggregate { outputs, .. } = input.as_ref() else {
            unreachable!()
        };
        let mean = &outputs[1].field;
        let alias = LogicalField {
            id: ColumnId::test(99),
            field_ref: Field {
                name: "alias".into(),
                data_type: DataType::Float64,
            }
            .into(),
        };
        let assignment = Assignment {
            output: alias.clone(),
            expr: mean.into(),
        };
        let projected = LogicalPlan::Projection {
            input: Box::new(logical),
            assignments: vec![assignment],
        };
        let ordered = LogicalPlan::OrderBy {
            input: Box::new(projected),
            keys: vec![OrderKey {
                column: alias.id,
                descending: true,
            }],
        };
        let mut physical = PhysicalPlanner::new(&catalog).plan(&ordered)?;
        let schemas = physical.schemas()?;
        assert_eq!(schemas.len(), 4);
        assert!(schemas[2].indexed && schemas[2].computed);
        let compiled = compiler::compile(&physical, gpu.limits())?;
        snapshot::render(&compiled);
        assert_eq!(compiled.output.columns.len(), 1);
        assert_eq!(compiled.output.columns[0].field.name, "alias");
        assert!(matches!(
            compiled.output.column(alias.id)?.value,
            compiler::ColumnValue::Average { .. }
        ));
        assert_eq!(
            compiled
                .dispatches
                .iter()
                .filter(|d| d.source.contains("fn average_bits"))
                .count(),
            1
        );
        physical.root = crate::query::physical::PipelineId(0);
        let original = compiler::compile(&physical, gpu.limits())?;
        assert!(original.output.rows.indices.is_none());
        assert_eq!(original.output.columns.len(), 2);
        assert!(
            !original
                .dispatches
                .iter()
                .any(|d| d.source.contains("fn average_bits"))
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn chained_order_composes_permutations_and_preserves_logical_ties() -> Result<()> {
        use crate::query::logical::LogicalPlan;
        let gpu = pollster::block_on(GpuContext::try_new())?;
        for rows in [31, 517] {
            let catalog = numbers(&gpu, rows)?;
            let stmt = Parser::parse_sql(&GenericDialect, ORDER)?.remove(0);
            let LogicalPlan::OrderBy { input, mut keys } =
                optimizer(Binder::new(&catalog).try_bind(&stmt)?)
            else {
                unreachable!()
            };
            let inner = LogicalPlan::OrderBy {
                input,
                keys: keys.split_off(5),
            };
            let logical = LogicalPlan::OrderBy {
                input: Box::new(inner),
                keys,
            };
            let limits = GpuLimits {
                max_storage_bindings: 6,
                ..gpu.limits()
            };
            let physical = PhysicalPlanner::new(&catalog)
                .with_limits(limits)
                .plan(&logical)?;
            let plan = compiler::compile(&physical, limits)?;
            let actual = PreparedQuery::new(&gpu, plan)?.execute()?;
            let baseline = compile(&catalog, ORDER, 6)?;
            let expected = PreparedQuery::new(&gpu, baseline)?.execute()?;
            assert_eq!(actual.to_rows(), expected.to_rows());
        }
        Ok(())
    }

    #[test]
    fn non_adjacent_dependency_skips_an_unrelated_scan() -> Result<()> {
        use crate::query::physical::PipelineId;
        let gpu = GpuContext::noop();
        let catalog = numbers(&gpu, 16)?;
        let planner = PhysicalPlanner::new(&catalog);
        let bind = |sql: &str| -> Result<_> {
            let statement = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
            Ok(optimizer(Binder::new(&catalog).try_bind(&statement)?))
        };
        let ordered = bind("select a from t order by a")?;
        let other = bind("select sum(b) from t")?;
        let mut plan = planner.plan(&ordered)?;
        let baseline = compiler::compile(&plan, gpu.limits())?;
        plan.pipelines
            .insert(1, planner.plan(&other)?.pipelines.remove(0));
        plan.root = PipelineId(2);
        let compiled = compiler::compile(&plan, gpu.limits())?;
        assert_eq!(compiled.resources, baseline.resources);
        assert_eq!(compiled.dispatches, baseline.dispatches);
        assert_eq!(compiled.output.columns[0].field.name, "a");
        plan.root = PipelineId(3);
        assert!(plan.validate().is_err());
        Ok(())
    }

    #[test]
    fn top_k_bounds_candidates_and_falls_back_for_wide_orders() -> Result<()> {
        let gpu = GpuContext::noop();
        let catalog = numbers(&gpu, 100_003)?;
        let plan = compile(&catalog, "select * from t order by a, b desc limit 10", 8)?;
        snapshot::render(&plan);
        assert_eq!(plan.output.rows.capacity, 10);
        assert_eq!(plan.output.rows.count, compiler::RowCount::Known(10));
        assert!(plan.output.rows.indices.is_none());
        assert!(plan.output.rows.source_count.is_none());
        for resource in &plan.resources {
            if let Resource::Scratch { byte_len, .. } = resource {
                assert!(*byte_len <= 100_003u64.div_ceil(256) * 16 * 4);
            }
        }
        for sql in [
            format!("{ORDER} limit 10"),
            "select * from t order by a limit 60000".into(),
            "select * from t where b = 1 order by a limit 0".into(),
        ] {
            let plan = compile(&catalog, &sql, 8)?;
            assert!(plan.output.rows.indices.is_some());
            snapshot::render(&plan);
        }
        let small = numbers(&gpu, 100)?;
        assert!(
            compile(&small, "select a from t order by a limit 1", 3)?
                .output
                .rows
                .indices
                .is_some()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn top_k_preserves_ties_and_winners_from_partial_blocks() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let ids: Vec<i32> = (0..70_003).rev().collect();
        let keys: Vec<_> = ids.iter().map(|id| id % 11).collect();
        catalog.register(
            "t",
            Table::new([
                Column::upload_fixed(&gpu, field("id", 0), &ids)?,
                Column::upload_fixed(&gpu, field("k", 0), &keys)?,
            ])?,
        )?;
        // Known counts use the exact packed tail on every merge level.
        let dense = compile(&catalog, "select id from t order by id limit 1000", 8)?;
        assert_eq!(dense.output.rows.count, compiler::RowCount::Known(1000));
        let result = PreparedQuery::new(&gpu, dense)?.execute()?;
        assert_eq!(result.len(), 1000);
        for (i, row) in result.to_rows().iter().enumerate() {
            assert_eq!(row[0], ScalarValue::from(i as i32));
        }
        for (n, limit) in [
            (0, 10),
            (1, 10),
            (9, 10),
            (17, 10),
            (255, 10),
            (256, 10),
            (257, 1),
            (4097, 64),
            (0, 100),
            (99, 100),
            (100, 100),
            (101, 100),
            (257, 65),
            (4097, 100),
            (65537, 128),
            (65537, 129),
            (513, 256),
            (4097, 257),
            (0, 1000),
            (999, 1000),
            (1000, 1000),
            (1001, 1000),
            (70003, 1000),
            (70003, 16385),
            (65537, 10),
        ] {
            for order in ["k desc", "id"] {
                let sql =
                    format!("select id,k from t where id < {n} order by {order} limit {limit}");
                let plan = compile(&catalog, &sql, 8)?;
                assert!(plan.output.rows.indices.is_none());
                let actual = PreparedQuery::new(&gpu, plan)?.execute()?;
                let mut expected: Vec<_> = (0..n).rev().collect();
                expected.sort_by_key(|&id| if order == "id" { id } else { -(id % 11) });
                let rows = expected
                    .into_iter()
                    .take(limit)
                    .map(|id| vec![ScalarValue::from(id), ScalarValue::from(id % 11)])
                    .collect::<Vec<_>>();
                assert_eq!(actual.to_rows(), rows, "{sql}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn full_sort_gathers_late_text_in_result_order_only() -> Result<()> {
        use crate::query::physical::LateText;
        use compiler::BufferLayout;
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let ids: Vec<i32> = (0..1025).collect();
        let tags: Vec<_> = ids
            .iter()
            .map(|i| if i % 2 == 0 { "a" } else { "b" })
            .collect();
        let notes: Vec<_> = ids
            .iter()
            .map(|i| ["", "李", "café"][*i as usize % 3])
            .collect();
        catalog.register(
            "t",
            Table::new([
                Column::upload_fixed(&gpu, field("id", 0), &ids)?,
                Column::upload_utf8(&gpu, "tag", &tags)?,
                Column::upload_utf8(&gpu, "note", &notes)?,
            ])?,
        )?;
        // The raw text order key forces full sorting even for a tiny limit.
        for limit in [0usize, 3, 129, 1000, 1200] {
            let sql = format!(
                "select id, tag, note, note as copy from t order by tag, id desc limit {limit}"
            );
            let statement = Parser::parse_sql(&GenericDialect, &sql)?.remove(0);
            let mut logical = Binder::new(&catalog).try_bind(&statement)?;
            let text = LateText::extract(&mut logical, &catalog);
            assert_eq!(text.len(), 2);
            let logical = optimizer(logical);
            let mut plan = PhysicalPlanner::new(&catalog)
                .with_limits(gpu.limits())
                .plan(&logical)?;
            plan.late_text = text;
            let compiled = compiler::compile(&plan, gpu.limits())?;
            assert!(compiled.output.rows.indices.is_some());
            let count = limit.min(ids.len());
            if count > 0 {
                let layout = compiled.output.columns[2].value.stored().unwrap().layout;
                let BufferLayout::Utf8 {
                    offsets,
                    values,
                    in_result_order: true,
                    ..
                } = layout
                else {
                    panic!("expected late text");
                };
                for (id, bytes) in [
                    (offsets, (count + 1) * 4),
                    (values, (count * 5).next_multiple_of(4)),
                ] {
                    assert!(
                        matches!(compiled.resources[id.0], Resource::Scratch { byte_len, .. } if byte_len == bytes as u64)
                    );
                }
            }
            let mut query = PreparedQuery::new(&gpu, compiled)?;
            let mut expected: Vec<_> = (0..ids.len()).rev().collect();
            expected.sort_by_key(|&i| tags[i]);
            for _ in 0..2 {
                let rows = query.execute()?.to_rows();
                assert_eq!(rows.len(), count);
                for (row, &i) in rows.iter().zip(&expected) {
                    assert_eq!(row[0], ScalarValue::from(ids[i]));
                    assert_eq!(row[1].to_string(), tags[i]);
                    assert_eq!(row[2].to_string(), notes[i]);
                    assert_eq!(row[2], row[3]);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn top_k_composes_with_a_prior_permutation_and_downstream_aggregate() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let ids: Vec<_> = (0..512i32).collect();
        catalog.register(
            "t",
            Table::new([Column::upload_fixed(&gpu, field("id", 0), &ids)?])?,
        )?;
        // Keep the inner sort as a physical permutation, then gather through
        // it exactly once for both the block and bounded merge strategies.
        for k in [10, 129] {
            let sql = format!(
                "select id, id as alias_id from (select id from t order by id desc limit 300) ranked order by id limit {k}"
            );
            let plan = compile(&catalog, &sql, 8)?;
            assert!(plan.output.rows.indices.is_none());
            let actual = PreparedQuery::new(&gpu, plan)?.execute()?;
            let expected = (212..212 + k)
                .map(|id| vec![ScalarValue::from(id), ScalarValue::from(id)])
                .collect::<Vec<_>>();
            assert_eq!(actual.to_rows(), expected);
        }
        let sql = "select id from (select id from t order by id desc limit 65) ranked
               order by id limit 10";
        let plan = compile(&catalog, sql, 8)?;
        assert!(plan.output.rows.indices.is_none());
        let actual = PreparedQuery::new(&gpu, plan)?.execute()?;
        let expected = (447..457)
            .map(|id| vec![ScalarValue::from(id)])
            .collect::<Vec<_>>();
        assert_eq!(actual.to_rows(), expected);
        let aggregate = compile(&catalog, &format!("select sum(id) from ({sql}) winners"), 8)?;
        let result = PreparedQuery::new(&gpu, aggregate)?.execute()?;
        assert_eq!(result.to_rows(), vec![vec![ScalarValue::from(4515i64)]]);
        Ok(())
    }
}
