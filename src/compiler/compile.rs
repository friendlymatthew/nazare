use std::{collections::HashMap, sync::Arc};

use anyhow::{Context, Result, bail, ensure};

use super::{aggregate, compact, kernel::KernelBuilder, project};
use crate::{
    gpu::{GpuLimits, RawBuffer},
    query::{
        expr::Expr,
        logical::ColumnId,
        physical::{
            AggregateStrategy, Input, Materialization, Operator, Output, PhysicalPlan, Pipeline,
        },
    },
    storage::{Column, ColumnStorage, Dictionary, FieldRef},
};

#[derive(Debug)]
pub struct CompiledPlan {
    pub resources: Vec<Resource>,
    /// ordered by execution dependency
    pub dispatches: Vec<Dispatch>,
    pub output: OutputLayout,
}

/// index into the compiled plan's resources
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferId(pub usize);

#[derive(Debug)]
pub enum Resource {
    Existing(RawBuffer),
    Scratch {
        byte_len: u64,
        initialization: Initialization,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Initialization {
    /// the producer writes every value before it can be read
    Uninitialized,
    Zeroed,
}

#[derive(Debug)]
pub struct Dispatch {
    /// generated wgsl
    pub source: String,
    /// resource ids in shader binding order
    pub bindings: Vec<BufferId>,
    /// nonempty parameters occupy the binding after the resources
    pub parameters: Vec<u32>,
    /// workgroup count along the x axis
    pub workgroups: u32,
}

#[derive(Debug)]
pub struct OutputLayout {
    pub columns: Vec<OutputColumn>,
    pub row_count: RowCount,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowCount {
    Known(usize),
    Computed(BufferId),
}

#[derive(Debug, Clone)]
pub struct OutputColumn {
    pub field: FieldRef,
    pub value: MaterializedColumn,
}

#[derive(Debug, Clone)]
pub struct MaterializedColumn {
    pub layout: BufferLayout,
    pub dictionary: Option<Arc<Dictionary>>,
}

/// physical representation shared by shader generation and readback
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferLayout {
    /// one scalar known at compile time, including null for empty aggregates
    Constant(Option<u64>),
    /// one word offset in the final reduction record, with count at offset zero
    Aggregate { values: BufferId, offset: usize },
    /// fixed values, packed integers or dictionary codes
    Words { values: BufferId, bits: u32 },
    Utf8 {
        offsets: BufferId,
        values: BufferId,
        byte_count: Option<BufferId>,
    },
}

impl BufferLayout {
    pub fn buffers(self) -> impl Iterator<Item = BufferId> {
        let ids = match self {
            Self::Constant(_) => [None; 3],
            Self::Aggregate { values, .. } => [Some(values), None, None],
            Self::Words { values, .. } => [Some(values), None, None],
            Self::Utf8 {
                offsets,
                values,
                byte_count,
            } => [Some(offsets), Some(values), byte_count],
        };
        ids.into_iter().flatten()
    }
}

impl OutputLayout {
    pub fn buffers(&self) -> impl Iterator<Item = BufferId> {
        let count = match self.row_count {
            RowCount::Known(_) => None,
            RowCount::Computed(id) => Some(id),
        };
        count.into_iter().chain(
            self.columns
                .iter()
                .flat_map(|column| column.value.layout.buffers()),
        )
    }
}

pub fn compile(plan: &PhysicalPlan<'_>, limits: GpuLimits) -> Result<CompiledPlan> {
    let [pipeline] = plan.pipelines.as_slice() else {
        bail!("expected a single pipeline");
    };

    let mut compiler = Compiler {
        limits,
        columns: HashMap::new(),
        existing: HashMap::new(),
        resources: Vec::new(),
        dispatches: Vec::new(),
    };
    let output = compiler.compile_pipeline(pipeline)?;

    for dispatch in &compiler.dispatches {
        let bindings = dispatch.bindings.len() + usize::from(!dispatch.parameters.is_empty());
        ensure!(
            bindings <= limits.max_storage_bindings,
            "kernel requires {bindings} storage bindings, device supports {}",
            limits.max_storage_bindings
        );
    }

    Ok(CompiledPlan {
        resources: compiler.resources,
        dispatches: compiler.dispatches,
        output,
    })
}

#[derive(Clone)]
pub(super) enum ColumnValue<'a> {
    Materialized(MaterializedColumn),
    Computed(&'a Expr),
}

pub(super) struct Compiler<'a> {
    existing: HashMap<&'a RawBuffer, BufferId>,
    pub(super) limits: GpuLimits,
    columns: HashMap<ColumnId, ColumnValue<'a>>,
    resources: Vec<Resource>,
    pub(super) dispatches: Vec<Dispatch>,
}

impl<'a> Compiler<'a> {
    fn compile_pipeline(&mut self, pipeline: &Pipeline<'a>) -> Result<OutputLayout> {
        let rows = self.compile_input(&pipeline.input)?;

        let mut predicates = Vec::new();
        for operator in &pipeline.operators {
            self.compile_operator(operator, &mut predicates)?;
        }

        self.compile_output(&pipeline.output, rows, &predicates)
    }

    fn compile_input(&mut self, input: &Input<'a>) -> Result<usize> {
        let Input::Scan { row_count, columns } = input else {
            bail!("intermediate inputs are not supported yet");
        };

        self.columns.reserve(columns.len());
        for input in columns {
            let value = self.register(input.column)?;
            self.columns
                .insert(input.output.id, ColumnValue::Materialized(value));
        }

        Ok(*row_count)
    }

    fn compile_operator(
        &mut self,
        operator: &Operator<'a>,
        predicates: &mut Vec<&'a Expr>,
    ) -> Result<()> {
        match operator {
            Operator::Filter { predicate } => predicates.push(predicate),
            Operator::Project { assignments } => {
                for assignment in *assignments {
                    ensure!(
                        assignment.expr.data_type() == assignment.output.field_ref.data_type,
                        "projection type mismatch"
                    );

                    let value = match &assignment.expr {
                        Expr::Column { id, .. } => self.column(*id)?.clone(),
                        expr => {
                            // only reference earlier definitions so deferred expressions cannot cycle
                            let mut resolved = true;
                            expr.visit_columns(&mut |id| {
                                resolved &= self.columns.contains_key(&id)
                            });
                            ensure!(resolved, "unknown column");
                            ColumnValue::Computed(expr)
                        }
                    };

                    ensure!(
                        self.columns.insert(assignment.output.id, value).is_none(),
                        "duplicate column id"
                    );
                }
            }
        }

        Ok(())
    }

    fn compile_output(
        &mut self,
        output: &Output<'_>,
        rows: usize,
        predicates: &[&Expr],
    ) -> Result<OutputLayout> {
        let (fields, strategy) = match output {
            Output::Aggregate { strategy, outputs } => {
                return match strategy {
                    AggregateStrategy::Global => {
                        aggregate::compile(self, rows, predicates, outputs)
                    }
                    AggregateStrategy::Grouped { .. } => {
                        bail!("grouped aggregation execution is not supported yet")
                    }
                };
            }
            Output::Materialize { fields, strategy } => (fields, strategy),
        };
        ensure!(
            predicates.is_empty() == matches!(strategy, Materialization::Direct),
            "inconsistent materialization strategy"
        );

        let projection = project::prepare(self, rows, fields, *strategy)?;
        let row_count = match strategy {
            Materialization::Direct => {
                project::dispatch(self, rows, &projection.writes, "row", || {
                    Ok(KernelBuilder::row_parallel())
                })?;
                RowCount::Known(rows)
            }
            Materialization::Compact(mode) => {
                compact::compile(self, *mode, predicates, rows, &projection)?
            }
        };
        Ok(OutputLayout {
            columns: projection.columns,
            row_count,
        })
    }

    pub(super) fn capacity(&self, id: BufferId) -> u64 {
        match &self.resources[id.0] {
            Resource::Existing(buffer) => buffer.byte_len(),
            Resource::Scratch { byte_len, .. } => *byte_len,
        }
    }

    pub(super) fn column(&self, id: ColumnId) -> Result<&ColumnValue<'a>> {
        self.columns.get(&id).context("unknown column")
    }

    pub(super) fn scratch(&mut self, bytes: u64) -> BufferId {
        self.allocate(bytes, Initialization::Uninitialized)
    }

    pub(super) fn zeroed_scratch(&mut self, bytes: u64) -> BufferId {
        self.allocate(bytes, Initialization::Zeroed)
    }

    fn allocate(&mut self, byte_len: u64, initialization: Initialization) -> BufferId {
        let id = BufferId(self.resources.len());
        self.resources.push(Resource::Scratch {
            byte_len,
            initialization,
        });
        id
    }

    fn register(&mut self, column: &'a Column) -> Result<MaterializedColumn> {
        let mut bind = |buffer: &'a RawBuffer| {
            *self.existing.entry(buffer).or_insert_with(|| {
                let id = BufferId(self.resources.len());
                self.resources.push(Resource::Existing(buffer.clone()));
                id
            })
        };

        let layout = match column.storage() {
            ColumnStorage::FixedWidth(buffer) => BufferLayout::Words {
                values: bind(buffer),
                bits: column
                    .field()
                    .data_type
                    .fixed_width_bytes()
                    .context("expected fixed-width field")?
                    * 8,
            },
            ColumnStorage::Packed(buffer) | ColumnStorage::Dictionary { codes: buffer, .. } => {
                BufferLayout::Words {
                    values: bind(buffer.words().raw()),
                    bits: buffer.width(),
                }
            }
            ColumnStorage::VariableWidth { offsets, values } => BufferLayout::Utf8 {
                offsets: bind(offsets.raw()),
                values: bind(values.raw()),
                byte_count: None,
            },
        };

        let dictionary = match column.storage() {
            ColumnStorage::Dictionary { dictionary, .. } => Some(dictionary.clone()),
            _ => None,
        };

        Ok(MaterializedColumn { layout, dictionary })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DataType, IntegerType,
        catalog::Catalog,
        gpu::GpuContext,
        query::{binder::Binder, optimizer::optimizer, physical::PhysicalPlanner},
        storage::{Column, Field, Table},
    };
    use sqlparser::{dialect::GenericDialect, parser::Parser};

    fn compile_sql(gpu: &GpuContext, catalog: &Catalog, sql: &str) -> Result<CompiledPlan> {
        let statement = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let logical = optimizer(Binder::new(catalog).try_bind(&statement)?);
        compile(&PhysicalPlanner::new(catalog).plan(&logical)?, gpu.limits())
    }

    #[test]
    fn snapshot_computed_boolean_projection() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let quantity = Field {
            name: "quantity".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        let column = Column::upload_fixed(&gpu, quantity, &[5i32, 15, 20])?;
        catalog.register("orders", Table::new([column])?)?;

        let plan = compile_sql(&gpu, &catalog, "select quantity > 10 as keep from orders")?;
        let (summary, _) = crate::compiler::snapshot::render(&plan);
        insta::assert_snapshot!(summary, @r"
        b0: input 12 bytes
        b1: scratch 12 bytes Uninitialized

        dispatches: 1
        0: shader 0 groups=1 bindings=[b0, b1] params=[3, 10]

        rows: Known(3)
        keep Boolean: Words { values: BufferId(1), bits: 32 }
        ");
        Ok(())
    }

    #[test]
    fn mixed_projections_split_only_when_bindings_run_out() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let qty = Field {
            name: "qty".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        let column = Column::upload_fixed(&gpu, qty, &[5i32, 15, 20])?;
        catalog.register("orders", Table::new([column])?)?;

        for (suffix, overhead) in [("", 0), (" where qty > 5", 2)] {
            let sql =
                format!("select qty, qty > 10 as large, qty < 20 as small from orders{suffix}");
            let stmt = Parser::parse_sql(&GenericDialect, &sql)?.remove(0);
            let logical = optimizer(Binder::new(&catalog).try_bind(&stmt)?);
            let physical = PhysicalPlanner::new(&catalog).plan(&logical)?;
            let plan = compile(&physical, gpu.limits())?;
            let (_, wgsl) = crate::compiler::snapshot::render(&plan);
            assert_eq!(plan.dispatches.len(), overhead + 1);
            if overhead == 0 {
                assert_eq!(plan.resources.len(), 3);
                assert!(wgsl.contains("[row] = select(0u, 1u,"));
            } else {
                assert!(wgsl.contains("[dst] = select(0u, 1u,"));
            }

            // Allow one source, one destination and params, plus stable selection bindings.
            let mut limits = gpu.limits();
            limits.max_storage_bindings = 3 + overhead;
            let split = compile(&physical, limits)?;
            crate::compiler::snapshot::render(&split);
            let batches = &split.dispatches[overhead..];
            assert_eq!(batches.len(), 2 + usize::from(overhead > 0));
            assert_eq!(batches[0].parameters, [3, 10]);
            assert_eq!(batches[1].parameters, [3, 20]);
        }
        Ok(())
    }

    #[test]
    fn snapshot_filtered_utf8_and_packed_output() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        // Cross a workgroup boundary to exercise the recursive scan and its tail.
        let qty = Field {
            name: "qty".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        catalog.register(
            "orders",
            Table::new([
                Column::upload_packed(&gpu, qty, &[12; 257])?,
                Column::upload_utf8(&gpu, "note", &["abc"; 257])?,
            ])?,
        )?;
        let plan = compile_sql(
            &gpu,
            &catalog,
            "select qty, note from orders where qty > 10",
        )?;
        let (summary, wgsl) = crate::compiler::snapshot::render(&plan);
        insta::assert_snapshot!(summary, @r"
        b0: input 132 bytes
        b1: input 1032 bytes
        b2: input 771 bytes
        b3: scratch 132 bytes Zeroed
        b4: scratch 1032 bytes Uninitialized
        b5: scratch 771 bytes Zeroed
        b6: scratch 4 bytes Uninitialized
        b7: scratch 36 bytes Uninitialized
        b8: scratch 8 bytes Uninitialized
        b9: scratch 4 bytes Uninitialized
        b10: scratch 1028 bytes Uninitialized
        b11: scratch 8 bytes Uninitialized

        dispatches: 8
        0: shader 0 groups=2 bindings=[b0, b7, b8] params=[257, 10]
        1: shader 1 groups=1 bindings=[b8, b9] params=[2]
        2: shader 2 groups=2 bindings=[b7, b8, b3, b0] params=[257]
        3: shader 3 groups=2 bindings=[b7, b1, b10] params=[257]
        4: shader 1 groups=2 bindings=[b10, b11] params=[257]
        5: shader 1 groups=1 bindings=[b11, b6] params=[2]
        6: shader 4 groups=2 bindings=[b10, b11] params=[257]
        7: shader 5 groups=2 bindings=[b7, b8, b10, b1, b2, b4, b5] params=[257]

        rows: Computed(BufferId(9))
        qty Integer { kind: I32, scale: 0 }: Words { values: BufferId(3), bits: 4 }
        note Utf8: Utf8 { offsets: BufferId(4), values: BufferId(5), byte_count: Some(BufferId(6)) }
        ");
        crate::compiler::snapshot::assert_filtered_orders_wgsl(&wgsl);
        Ok(())
    }

    #[test]
    fn cloned_handles_share_a_resource_across_filter_and_output() -> Result<()> {
        let gpu = GpuContext::noop();
        let buffer = gpu.upload_buffer(&[1i32, 2, 3])?;
        let field = |name: &str| Field {
            name: name.into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };

        let mut catalog = Catalog::default();
        catalog.register(
            "orders",
            Table::new([
                Column::fixed_width(field("a"), buffer.clone())?,
                Column::fixed_width(field("b"), buffer)?,
            ])?,
        )?;

        let plan = compile_sql(&gpu, &catalog, "select a, b from orders where b > 1")?;

        assert_eq!(
            plan.resources
                .iter()
                .filter(|r| matches!(r, Resource::Existing(_)))
                .count(),
            1
        );
        assert_eq!(plan.dispatches.len(), 3);
        assert_eq!(
            plan.output.columns[0].value.layout,
            plan.output.columns[1].value.layout
        );
        assert_eq!(plan.dispatches[0].bindings[0], BufferId(0));
        assert!(matches!(plan.output.row_count, RowCount::Computed(_)));

        Ok(())
    }

    #[test]
    fn direct_scan_preserves_encodings_and_shares_aliased_buffers() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let integer = |name: &str| Field {
            name: name.into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };

        catalog.register(
            "places",
            Table::new([
                Column::upload_fixed(&gpu, integer("id"), &[1i32, 2])?,
                Column::upload_packed(&gpu, integer("population"), &[5, 10])?,
                Column::upload_utf8(&gpu, "city", &["Paris", "London"])?,
                Column::upload_dictionary(&gpu, "country", &["France", "England"])?,
            ])?,
        )?;

        let compiled = compile_sql(
            &gpu,
            &catalog,
            "select country, city, population, id, country as label from places",
        )?;
        drop(catalog);

        let (summary, wgsl) = crate::compiler::snapshot::render(&compiled);
        insta::assert_snapshot!(summary, @r"
        b0: input 4 bytes
        b1: input 12 bytes
        b2: input 11 bytes
        b3: input 4 bytes
        b4: input 8 bytes

        dispatches: 0

        rows: Known(2)
        country Utf8: dictionary Words { values: BufferId(0), bits: 1 }
        city Utf8: Utf8 { offsets: BufferId(1), values: BufferId(2), byte_count: None }
        population Integer { kind: I32, scale: 0 }: Words { values: BufferId(3), bits: 4 }
        id Integer { kind: I32, scale: 0 }: Words { values: BufferId(4), bits: 32 }
        label Utf8: dictionary Words { values: BufferId(0), bits: 1 }
        ");
        assert!(wgsl.is_empty());
        assert!(compiled.dispatches.is_empty());
        assert_eq!(compiled.resources.len(), 5);
        assert!(
            compiled
                .resources
                .iter()
                .all(|r| matches!(r, Resource::Existing(_)))
        );
        assert_eq!(compiled.output.row_count, RowCount::Known(2));

        let [country, city, population, id, label] = compiled.output.columns.as_slice() else {
            panic!("expected five columns");
        };
        assert_eq!(label.field.name, "label");
        assert!(matches!(
            country.value.layout,
            BufferLayout::Words { bits: 1, .. }
        ));
        assert_eq!(
            country.value.dictionary.as_ref().unwrap().values(),
            &["France", "England"]
        );
        assert_eq!(label.value.layout, country.value.layout);
        assert!(
            matches!(city.value.layout, BufferLayout::Utf8 {offsets,values,..} if offsets != values)
        );

        assert!(matches!(
            population.value.layout,
            BufferLayout::Words { bits: 4, .. }
        ));
        assert!(matches!(
            id.value.layout,
            BufferLayout::Words { bits: 32, .. }
        ));

        Ok(())
    }

    #[test]
    fn rejects_unsupported_text_filters_and_computed_outputs() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        catalog.register(
            "places",
            Table::new([Column::upload_utf8(&gpu, "city", &["Paris"])?])?,
        )?;

        for sql in [
            "select city from places where city = 'Paris'",
            "select city = 'Paris' as local from places",
        ] {
            let error = compile_sql(&gpu, &catalog, sql).unwrap_err();
            assert!(error.to_string().contains("text predicates"), "{error}");
        }

        Ok(())
    }

    fn deferred_filter_plan(gpu: &GpuContext) -> Result<(CompiledPlan, Catalog)> {
        let mut catalog = Catalog::default();
        let qty = Field {
            name: "qty".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        let column = Column::upload_fixed(gpu, qty, &[1i32, 3, 2])?;
        catalog.register("orders", Table::new([column])?)?;

        // consume the projected boolean in a filter and return only the original quantity
        let sql = "select qty, qty > 1 as keep from orders";
        let stmt = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let logical = Binder::new(&catalog).try_bind(&stmt)?;
        let mut physical = PhysicalPlanner::new(&catalog).plan(&logical)?;
        let pipeline = &mut physical.pipelines[0];
        let Output::Materialize { fields, strategy } = &mut pipeline.output else {
            panic!("expected materialization")
        };
        let predicate = Expr::from(fields.pop().unwrap());
        *strategy = Materialization::Compact(Default::default());
        pipeline.operators.push(Operator::Filter {
            predicate: &predicate,
        });

        let plan = compile(&physical, gpu.limits())?;
        Ok((plan, catalog))
    }

    #[test]
    fn deferred_predicate_matches_inline_filter_without_an_intermediate_buffer() -> Result<()> {
        let gpu = GpuContext::noop();
        let (plan, catalog) = deferred_filter_plan(&gpu)?;
        let inline = compile_sql(&gpu, &catalog, "select qty from orders where qty > 1")?;
        let (summary, wgsl) = crate::compiler::snapshot::render(&plan);
        let (inline_summary, inline_wgsl) = crate::compiler::snapshot::render(&inline);
        assert_eq!(summary, inline_summary);
        assert_eq!(wgsl, inline_wgsl);

        // Pin the allocation budget in case both paths start materializing the predicate.
        insta::assert_snapshot!(summary, @r"
        b0: input 12 bytes
        b1: scratch 12 bytes Uninitialized
        b2: scratch 4 bytes Uninitialized
        b3: scratch 4 bytes Uninitialized
        b4: scratch 4 bytes Uninitialized

        dispatches: 3
        0: shader 0 groups=1 bindings=[b0, b2, b3] params=[3, 1]
        1: shader 1 groups=1 bindings=[b3, b4] params=[1]
        2: shader 2 groups=1 bindings=[b2, b3, b1, b0] params=[3]

        rows: Computed(BufferId(4))
        qty Integer { kind: I32, scale: 0 }: Words { values: BufferId(1), bits: 32 }
        ");
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn deferred_predicate_returns_matching_rows() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let (plan, _) = deferred_filter_plan(&gpu)?;
        let result = crate::execution::PreparedQuery::new(&gpu, plan)?.execute()?;
        assert_eq!(
            result.rows,
            [
                [crate::ScalarValue::from(3i32)],
                [crate::ScalarValue::from(2i32)]
            ]
        );

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn filters_around_projection_keep_both_predicates_and_projected_schema() -> Result<()> {
        use crate::query::logical::LogicalPlan;

        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let flag = |name: &str, values: &[u32]| {
            Column::upload_fixed(
                &gpu,
                Field {
                    name: name.into(),
                    data_type: DataType::Boolean,
                },
                values,
            )
        };

        catalog.register(
            "orders",
            Table::new([flag("a", &[1, 1, 0])?, flag("b", &[0, 1, 1])?])?,
        )?;

        let stmt =
            Parser::parse_sql(&GenericDialect, "select b as keep from orders where a")?.remove(0);
        let input = Binder::new(&catalog).try_bind(&stmt)?;
        let LogicalPlan::Projection { assignments, .. } = &input else {
            panic!("expected projection")
        };

        let predicate = Expr::from(&assignments[0].output);
        let logical = LogicalPlan::Filter {
            input: Box::new(input),
            predicate,
        };

        let plan = compile(
            &PhysicalPlanner::new(&catalog).plan(&logical)?,
            gpu.limits(),
        )?;

        assert_eq!(plan.output.columns.len(), 1);
        assert_eq!(plan.output.columns[0].field.name, "keep");

        let result = crate::execution::PreparedQuery::new(&gpu, plan)?.execute()?;
        assert_eq!(result.rows, [[crate::ScalarValue::Boolean(true)]]);

        Ok(())
    }
}
