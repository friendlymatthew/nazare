use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use anyhow::{Context, Result, ensure};

use super::{ColumnValue, Relation, RelationColumn, Rows, aggregate, order, project};
use crate::{
    DataType,
    gpu::{GpuLimits, RawBuffer},
    query::{
        expr::Expr,
        logical::ColumnId,
        physical::{
            Grid, Input, JoinPlan, Output, PhysicalColumn, PhysicalPlan, Pipeline, PipelineId,
            RelationSchema,
        },
    },
    storage::{Column, ColumnBuffers, ColumnStorage, Dictionary, FieldRef},
};

#[derive(Debug)]
pub struct CompiledPlan {
    pub resources: Vec<Resource>,
    /// ordered by execution dependency
    pub dispatches: Vec<Dispatch>,
    pub output: Relation,
}

/// index into the compiled plan's resources
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferId(pub usize);

impl BufferId {
    pub(super) const OVERFLOW: Self = Self(usize::MAX);
}

#[derive(Debug, PartialEq, Eq)]
pub enum Resource {
    Existing(RawBuffer),
    /// Immutable data uploaded once when preparing the query.
    Data(Vec<u8>),
    /// Zeroed and built once from immutable input when the query is prepared.
    Index {
        byte_len: u64,
        build: Dispatch,
    },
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
    /// Zero before use and check word zero for duplicate composite keys.
    CheckedLookup,
    /// Zero on every execution and read back with the result.
    CheckedArithmetic,
}

#[derive(Debug, PartialEq, Eq)]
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
pub struct AggregateKey {
    pub id: ColumnId,
    pub column: OutputColumn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AggregateState {
    pub data_type: DataType,
    pub layout: BufferLayout,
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
    /// word offset and stride in reduction records with count at offset zero
    Aggregate {
        values: BufferId,
        offset: usize,
        stride: usize,
        /// Counts occupy one word and remain zero on empty input.
        is_count: bool,
    },
    /// fixed values, packed integers or dictionary codes
    Words { values: BufferId, bits: u32 },
    Utf8 {
        offsets: BufferId,
        values: BufferId,
        byte_count: Option<BufferId>,
        /// Late strings gathered through a permutation already follow result order.
        in_result_order: bool,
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
                ..
            } => [Some(offsets), Some(values), byte_count],
        };

        ids.into_iter().flatten()
    }
}

struct PipelineInput<'a> {
    input: &'a Input<'a>,
    expansion: Option<&'a JoinPlan<'a>>,
}

fn pipeline_inputs<'a>(
    plan: &'a PhysicalPlan<'_>,
    schemas: &[RelationSchema<'_>],
    limits: GpuLimits,
) -> Vec<Option<PipelineInput<'a>>> {
    // Count only reachable edges. A shared producer must stay materialized.
    let mut uses = vec![0usize; plan.pipelines.len()];
    uses[plan.root.0] = 1;
    for (i, pipeline) in plan.pipelines.iter().enumerate().rev() {
        if uses[i] != 0
            && let Input::Intermediate { pipeline: source } = pipeline.input
        {
            uses[source.0] += 1;
            if let Output::Join(join)
            | Output::DirectJoinAggregate { join, .. }
            | Output::OrderedJoinAggregate { join, .. } = &pipeline.output
            {
                uses[join.build.0] += 1;
            }
        }
    }
    let mut inputs = Vec::with_capacity(plan.pipelines.len());
    for (i, pipeline) in plan.pipelines.iter().enumerate() {
        if uses[i] == 0 {
            inputs.push(None);
            continue;
        }
        let next = if let Output::DirectJoinAggregate { join, aggregate } = &pipeline.output
            && let Input::Intermediate { pipeline: source } = pipeline.input
            && uses[source.0] == 1
            && let Pipeline {
                input,
                output: Output::Join(range),
                ..
            } = &plan.pipelines[source.0]
            && plan.pipelines[source.0].checked.is_empty()
            && range.can_stream_into(join, aggregate, schemas[range.build.0].computed, limits)
        {
            // Read both original inputs directly in the consuming dispatch.
            inputs[source.0] = None;
            PipelineInput {
                input,
                expansion: Some(range),
            }
        } else {
            PipelineInput {
                input: &pipeline.input,
                expansion: None,
            }
        };
        inputs.push(Some(next));
    }
    inputs
}

pub fn compile(plan: &PhysicalPlan<'_>, limits: GpuLimits) -> Result<CompiledPlan> {
    let mut resources = Vec::new();
    let mut dispatches = Vec::new();
    let mut inputs = Vec::new();
    for (layout, inner) in &plan.inputs {
        let relation = compile_into(inner, limits, &inputs, &mut resources, &mut dispatches)?;
        inputs.push(super::subquery::materialize(
            *layout,
            relation,
            &inputs,
            &mut resources,
            &mut dispatches,
        )?);
    }
    let output = compile_into(plan, limits, &inputs, &mut resources, &mut dispatches)?;
    // Validation and empty schedules can lower expressions without emitting
    // a dispatch. Allocate one shared error word only for real consumers.
    let mut overflow = None;
    for dispatch in &mut dispatches {
        for binding in &mut dispatch.bindings {
            if *binding == BufferId::OVERFLOW {
                *binding = *overflow.get_or_insert_with(|| {
                    let id = BufferId(resources.len());
                    resources.push(Resource::Scratch {
                        byte_len: 4,
                        initialization: Initialization::CheckedArithmetic,
                    });
                    id
                });
            }
        }
        let bindings = dispatch.bindings.len() + usize::from(!dispatch.parameters.is_empty());
        ensure!(
            bindings <= limits.max_storage_bindings,
            "kernel requires {bindings} storage bindings, device supports {}",
            limits.max_storage_bindings
        );
    }
    Ok(CompiledPlan {
        resources,
        dispatches,
        output,
    })
}

// Subqueries share the resource namespace and submission with their consumer.
// Scratch lifetimes extend through the last dispatch reading each result.
fn compile_into(
    plan: &PhysicalPlan<'_>,
    limits: GpuLimits,
    inputs: &[super::subquery::Input],
    resources: &mut Vec<Resource>,
    dispatches: &mut Vec<Dispatch>,
) -> Result<Relation> {
    let schemas = plan.schemas()?;
    let mut scans = ScanBuffers::default();
    let mut averages = HashMap::new();
    let mut relations: Vec<Option<Relation>> = vec![None; plan.pipelines.len()];
    let sources = pipeline_inputs(plan, &schemas, limits);
    for (i, (pipeline, schema)) in plan.pipelines.iter().zip(schemas).enumerate() {
        let Some(source) = &sources[i] else { continue };
        let relation = |id: PipelineId| relations[id.0].as_ref().context("missing input relation");
        let scan;
        let input = match source.input {
            Input::Cte { slot, .. } => {
                let Some(super::subquery::Input::Relation(relation)) = inputs.get(*slot) else {
                    anyhow::bail!("missing CTE relation")
                };
                relation
            }
            Input::Scan { columns, row_count } => {
                scan = scans.relation(columns, *row_count, resources)?;
                &scan
            }
            Input::Intermediate { pipeline } => relation(*pipeline)?,
        };
        let mut context = PipelineContext::new(input, &pipeline.definitions, inputs);
        context.checked = &pipeline.checked;
        if let Some(range) = source.expansion {
            context.expansion = Some((relation(range.build)?, range));
        }
        let mut compiler = Compiler {
            limits,
            context,
            probe: None,
            averages: &mut averages,
            resources,
            dispatches,
        };
        let mut result = match &pipeline.output {
            Output::Join(join) => {
                super::join::compile(&mut compiler, relation(join.build)?, join, schema.capacity)?
            }
            Output::DirectJoinAggregate { join, aggregate } => {
                let build = relation(join.build)?;
                let table = super::join::build_table(&mut compiler, build, join)?;
                compiler.context.build = Some(build);
                compiler.probe = Some(super::join::Probe { join, table });
                aggregate::compile(&mut compiler, aggregate, schema.capacity)?
            }
            Output::OrderedJoinAggregate { join, aggregate } => {
                aggregate::ordered_join(&mut compiler, relation(join.build)?, join, aggregate)?
            }
            _ => compiler.compile_pipeline(pipeline, schema.capacity)?,
        };
        if i == plan.root.0 {
            // An indexed LIMIT retains physical capacity for the other columns.
            // Deferred text only needs space for the logical result prefix.
            let text_rows = match pipeline.output {
                Output::Limit(n) | Output::Page { count: n, .. } => {
                    result.rows.capacity.min(n as usize)
                }
                _ => result.rows.capacity,
            };
            for text in &plan.late_text {
                let source = scans.register(text.column, compiler.resources)?;
                super::project::gather_text(
                    &mut compiler,
                    &mut result,
                    text,
                    source.layout,
                    text_rows,
                )?;
            }
            result
                .columns
                .retain(|c| !plan.late_text.iter().any(|t| t.hidden_key && t.key == c.id));
        }
        relations[i] = Some(result);
    }
    relations[plan.root.0]
        .take()
        .context("missing result relation")
}

pub(super) struct PipelineContext<'a> {
    pub(super) input: &'a Relation,
    pub(super) inputs: &'a [super::subquery::Input],
    /// During streamed expansion, row addresses the outer build and fact
    /// addresses the immutable input. The next lookup has its own build_row.
    pub(super) expansion: Option<(&'a Relation, &'a JoinPlan<'a>)>,
    /// A matched build row is available for residuals and fused aggregates.
    pub(super) build: Option<&'a Relation>,
    pub(super) guard: &'a str,
    pub(super) checked: &'a [&'a Expr],
    pub(super) definitions: &'a BTreeMap<ColumnId, &'a Expr>,
}

impl<'a> PipelineContext<'a> {
    pub(super) fn new(
        input: &'a Relation,
        definitions: &'a BTreeMap<ColumnId, &'a Expr>,
        inputs: &'a [super::subquery::Input],
    ) -> Self {
        Self {
            input,
            inputs,
            definitions,
            guard: "true",
            checked: &[],
            build: None,
            expansion: None,
        }
    }

    pub(super) fn for_build(&self, build: &'a Relation) -> Self {
        Self {
            checked: self.checked,
            ..Self::new(build, self.definitions, self.inputs)
        }
    }

    pub(super) fn source(&self, id: ColumnId) -> (&Relation, Option<&'static str>) {
        if let Some(build) = self.build
            && build.columns.iter().any(|c| c.id == id)
        {
            return (build, Some("build_row"));
        }
        if let Some((outer, _)) = self.expansion
            && outer.columns.iter().any(|c| c.id == id)
        {
            return (outer, Some("row"));
        }
        (self.input, None)
    }

    pub(super) fn column(&self, id: ColumnId) -> Result<&MaterializedColumn> {
        self.source(id)
            .0
            .column(id)?
            .value
            .stored()
            .context("expected stored column")
    }

    pub(super) fn load_word(
        &self,
        kernel: &mut super::kernel::KernelBuilder,
        id: ColumnId,
        row: &str,
    ) -> Result<String> {
        let (input, matched_row) = self.source(id);
        let row = matched_row.unwrap_or(row);
        let column = input.column(id)?;
        let value = column.value.stored().context("expected stored column")?;
        if input.rows.capacity == 0 && matches!(value.layout, BufferLayout::Constant(None)) {
            // Empty grouped results carry only the type during expression validation.
            return Ok("0u".into());
        }
        let (word, width) = kernel.load_fixed(value.layout, column.field.data_type, row)?;
        ensure!(width == 1, "expected a single word");
        Ok(word)
    }
}

/// Borrow shared allocations and dispatches for exactly one pipeline.
pub(super) struct Compiler<'a> {
    pub(super) limits: GpuLimits,
    pub(super) context: PipelineContext<'a>,
    pub(super) probe: Option<super::join::Probe<'a>>,
    averages: &'a mut HashMap<(AggregateState, AggregateState), BufferId>,
    pub(super) resources: &'a mut Vec<Resource>,
    pub(super) dispatches: &'a mut Vec<Dispatch>,
}

impl<'a> Compiler<'a> {
    pub(super) fn limit_count(&mut self, count: RowCount, limit: u32) -> Result<RowCount> {
        use super::kernel::{Access, KernelBuilder};
        let src = match count {
            RowCount::Known(n) => return Ok(RowCount::Known(n.min(limit as usize))),
            RowCount::Computed(src) => src,
        };
        let mut kernel = KernelBuilder::new(Grid { rows: 1, lanes: 1 })?;
        let count = self.scratch(4);
        let src = kernel.bind(src, Access::Read)?;
        let dst = kernel.bind(count, Access::ReadWrite)?;
        let limit = kernel.parameter(limit);
        kernel.emit(format_args!("{dst}[0] = min({src}[0], {limit});"));
        self.dispatches.push(kernel.finish()?);
        Ok(RowCount::Computed(count))
    }

    fn compile_pipeline(&mut self, pipeline: &Pipeline<'a>, capacity: usize) -> Result<Relation> {
        let input = self.context.input;
        match &pipeline.output {
            Output::Join(_)
            | Output::DirectJoinAggregate { .. }
            | Output::OrderedJoinAggregate { .. } => {
                unreachable!("handled with both inputs")
            }
            Output::TopK(top) => order::top_k(self, input, top),
            Output::Page {
                grid,
                offset,
                count,
            } => super::compact::page(self, *grid, *offset, *count),
            Output::Limit(limit) => {
                let mut rows = input.rows;
                if rows.indices.is_some() {
                    rows.source_count = Some(rows.physical_count());
                }
                rows.capacity = capacity;
                rows.count = match rows.count {
                    RowCount::Known(n) if rows.indices.is_some() => {
                        let n = (*limit).min(u32::try_from(n)?);
                        RowCount::Computed(self.data(n.to_ne_bytes().to_vec())?)
                    }
                    count => self.limit_count(count, *limit)?,
                };
                Ok(Relation {
                    columns: input.columns.clone(),
                    rows,
                })
            }
            Output::Aggregate(plan) => aggregate::compile(self, plan, capacity),
            Output::Materialize(plan) => project::compile(self, input.rows.capacity, plan),
            Output::Filter { grid, predicates } => super::compact::filter(self, *grid, predicates),
            Output::Order(schedule) => {
                let indices = order::compile(self, input, schedule, None)?;
                Ok(Relation {
                    columns: input.columns.clone(),
                    rows: Rows {
                        indices: Some(indices),
                        ..input.rows
                    },
                })
            }
        }
    }

    /// Deferred values are prepared in physical row order, so aliases and
    /// different permutations of the same relation can share a single dispatch.
    pub(super) fn prepare_column(
        &mut self,
        column: &RelationColumn,
        rows: Rows,
        grid: Grid,
    ) -> Result<OutputColumn> {
        let value = match column.value {
            ColumnValue::Stored(ref value) => value.clone(),
            ColumnValue::SumRatio { .. } => anyhow::bail!("ordering by a SUM ratio is unsupported"),
            ColumnValue::Average { sum, count } => {
                let values = if let Some(id) = self.averages.get(&(sum, count)) {
                    *id
                } else {
                    let id =
                        super::average::prepare(self, grid, rows.physical_count(), &sum, &count)?;
                    self.averages.insert((sum, count), id);
                    id
                };
                MaterializedColumn {
                    layout: BufferLayout::Words { values, bits: 64 },
                    dictionary: None,
                }
            }
        };
        Ok(OutputColumn {
            field: column.field.clone(),
            value,
        })
    }

    pub(super) fn capacity(&self, id: BufferId) -> u64 {
        match &self.resources[id.0] {
            Resource::Existing(buffer) => buffer.byte_len(),
            Resource::Data(bytes) => bytes.len() as u64,
            Resource::Scratch { byte_len, .. } | Resource::Index { byte_len, .. } => *byte_len,
        }
    }

    pub(super) fn input_column(&self, id: ColumnId) -> Result<OutputColumn> {
        let column = self.context.source(id).0.column(id)?;
        Ok(OutputColumn {
            field: column.field.clone(),
            value: self.context.column(id)?.clone(),
        })
    }

    pub(super) fn scratch(&mut self, bytes: u64) -> BufferId {
        self.allocate(bytes, Initialization::Uninitialized)
    }

    pub(super) fn data(&mut self, bytes: Vec<u8>) -> Result<BufferId> {
        ensure!(
            (bytes.len() as u64).next_multiple_of(4) <= self.limits.max_storage_buffer_bytes,
            "constant buffer exceeds storage buffer limit"
        );

        let id = BufferId(self.resources.len());

        self.resources.push(Resource::Data(bytes));

        Ok(id)
    }

    pub(super) fn zeroed_scratch(&mut self, bytes: u64) -> BufferId {
        self.allocate(bytes, Initialization::Zeroed)
    }

    pub(super) fn allocate(&mut self, byte_len: u64, initialization: Initialization) -> BufferId {
        let id = BufferId(self.resources.len());

        self.resources.push(Resource::Scratch {
            byte_len,
            initialization,
        });

        id
    }
}

#[derive(Default)]
struct ScanBuffers<'a> {
    existing: HashMap<&'a RawBuffer, BufferId>,
}

impl<'a> ScanBuffers<'a> {
    fn relation(
        &mut self,
        columns: &[PhysicalColumn<'a>],
        row_count: usize,
        resources: &mut Vec<Resource>,
    ) -> Result<Relation> {
        let mut fields = Vec::with_capacity(columns.len());
        for column in columns {
            let value = self.register(column.column, resources)?;
            fields.push(RelationColumn {
                id: column.output.id,
                field: column.output.field_ref.clone(),
                value: ColumnValue::Stored(value),
            });
        }
        Ok(Relation {
            columns: fields,
            rows: Rows {
                capacity: row_count,
                count: RowCount::Known(row_count),
                indices: None,
                source_count: None,
            },
        })
    }

    fn register(
        &mut self,
        column: &'a Column,
        resources: &mut Vec<Resource>,
    ) -> Result<MaterializedColumn> {
        let bind = |buffer: &'a RawBuffer| {
            *self.existing.entry(buffer).or_insert_with(|| {
                let id = BufferId(resources.len());
                resources.push(Resource::Existing(buffer.clone()));
                id
            })
        };

        let layout = match column.buffers(bind)? {
            ColumnBuffers::Words(values, bits) => BufferLayout::Words { values, bits },
            ColumnBuffers::Text(offsets, values) => BufferLayout::Utf8 {
                offsets,
                values,
                byte_count: None,
                in_result_order: false,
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
        query::{
            binder::Binder, logical::LogicalPlan, optimizer::optimizer, physical::PhysicalPlanner,
        },
        storage::{Column, Field, Table},
    };
    use sqlparser::{dialect::GenericDialect, parser::Parser};

    fn projection(output: &Relation) -> Vec<OutputColumn> {
        output
            .columns
            .iter()
            .map(|c| OutputColumn {
                field: c.field.clone(),
                value: c.value.stored().unwrap().clone(),
            })
            .collect()
    }

    fn compile_sql(gpu: &GpuContext, catalog: &Catalog, sql: &str) -> Result<CompiledPlan> {
        let statement = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let logical = optimizer(Binder::new(catalog).try_bind(&statement)?);

        compile(
            &PhysicalPlanner::new(catalog)
                .with_limits(gpu.limits())
                .plan(&logical)?,
            gpu.limits(),
        )
    }

    #[test]
    fn gpu_order_merges_row_ids_and_preserves_column_storage() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let column = Column::upload_dictionary(&gpu, "label", &["z", "a"].repeat(257))?;
        catalog.register("items", Table::new([column])?)?;

        let plan = compile_sql(&gpu, &catalog, "select label from items order by label")?;
        let (summary, _) = crate::compiler::snapshot::render(&plan);

        insta::assert_snapshot!(summary, @"
        b0: input 68 bytes
        b1: constant 14 bytes
        b2: scratch 2056 bytes Uninitialized
        b3: scratch 2056 bytes Uninitialized
        b4: scratch 2056 bytes Uninitialized

        dispatches: 3
        0: shader 0 groups=3 bindings=[b0, b1, b2] params=[514]
        1: shader 1 groups=3 bindings=[b0, b1, b2, b3] params=[514, 256]
        2: shader 1 groups=3 bindings=[b0, b1, b3, b4] params=[514, 512]

        rows: Known(514)
        order: b4
        label Utf8: dictionary Words { values: BufferId(0), bits: 1 }
        ");

        Ok(())
    }

    #[test]
    fn rejects_invalid_resource_references_before_lowering() -> Result<()> {
        use crate::query::physical::{ProjectionOp, TempId};
        let gpu = GpuContext::noop();
        let (logical, catalog) = deferred_filter_plan(&gpu)?;
        let mut plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
        let Output::Materialize(projection) = &mut plan.pipelines[0].output else {
            unreachable!()
        };

        let ProjectionOp::Scan { totals, .. } = &mut projection.schedule.stages[1].1 else {
            unreachable!()
        };

        *totals = TempId(usize::MAX);

        let error = compile(&plan, gpu.limits()).unwrap_err();
        assert!(error.to_string().contains("temporary"), "{error}");

        Ok(())
    }

    #[test]
    fn only_uncertain_integer_operations_bind_an_error_word() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = Field {
            name: "x".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        let column = Column::upload_fixed(&gpu, field, &[1i32, 50_000])?;
        catalog.register("t", Table::new([column])?)?;

        for (sql, expected) in [
            ("select sum(x*2) from t where x+1 > 1", 0),
            ("select x*x as square from t where x*x < 10", 1),
        ] {
            let plan = compile_sql(&gpu, &catalog, sql)?;
            let flags = plan
                .resources
                .iter()
                .filter(|r| {
                    matches!(
                        r,
                        Resource::Scratch {
                            byte_len: 4,
                            initialization: Initialization::CheckedArithmetic
                        }
                    )
                })
                .count();
            assert_eq!(flags, expected);
            assert_eq!(
                plan.dispatches
                    .iter()
                    .any(|d| d.source.contains("checked_mul_i32")),
                expected == 1
            );
        }
        Ok(())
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
    fn repeated_computed_outputs_share_one_write() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = Field {
            name: "qty".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };

        let column = Column::upload_fixed(&gpu, field, &[1i32, 2, 3])?;
        catalog.register("orders", Table::new([column])?)?;

        for suffix in ["", " where qty > 1"] {
            let sql = format!("select qty * 2 as a, qty * 2 as b from orders{suffix}");
            let plan = compile_sql(&gpu, &catalog, &sql)?;
            let columns = projection(&plan.output);

            assert_eq!(columns[0].field.name, "a");
            assert_eq!(columns[1].field.name, "b");
            assert_eq!(columns[0].value.layout, columns[1].value.layout);
            assert_eq!(plan.resources.len(), if suffix.is_empty() { 2 } else { 5 });

            let (_, wgsl) = crate::compiler::snapshot::render(&plan);
            assert_eq!(wgsl.matches("* i32(params[").count(), 1);
        }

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
            let physical = PhysicalPlanner::new(&catalog)
                .with_limits(gpu.limits())
                .plan(&logical)?;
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
            assert!(compile(&physical, limits).is_err());

            let physical = PhysicalPlanner::new(&catalog)
                .with_limits(limits)
                .plan(&logical)?;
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
        note Utf8: Utf8 { offsets: BufferId(4), values: BufferId(5), byte_count: Some(BufferId(6)), in_result_order: false }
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
            projection(&plan.output)[0].value.layout,
            projection(&plan.output)[1].value.layout
        );
        assert_eq!(plan.dispatches[0].bindings[0], BufferId(0));
        assert!(matches!(plan.output.row_count(), RowCount::Computed(_)));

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
        city Utf8: Utf8 { offsets: BufferId(1), values: BufferId(2), byte_count: None, in_result_order: false }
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
        assert_eq!(compiled.output.row_count(), RowCount::Known(2));

        let columns = projection(&compiled.output);
        let [country, city, population, id, label] = columns.as_slice() else {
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

        for cities in [&["Paris"][..], &[]] {
            let mut catalog = Catalog::default();

            catalog.register(
                "places",
                Table::new([Column::upload_utf8(&gpu, "city", cities)?])?,
            )?;

            for sql in [
                "select city from places where city = 'Paris'",
                "select city = 'Paris' as local from places",
                "select count(*) from places where city = 'Paris'",
            ] {
                let error = compile_sql(&gpu, &catalog, sql).unwrap_err();
                assert!(error.to_string().contains("text predicates"), "{error}");
            }
        }

        Ok(())
    }

    fn deferred_filter_plan(gpu: &GpuContext) -> Result<(LogicalPlan, Catalog)> {
        let mut catalog = Catalog::default();
        let qty = Field {
            name: "qty".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };

        let column = Column::upload_fixed(gpu, qty, &[1i32, 3, 2])?;
        catalog.register("orders", Table::new([column])?)?;

        // move the last output above a filter on the computed boolean
        let sql = "select qty, qty > 1 as keep, qty from orders";
        let stmt = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let mut logical = Binder::new(&catalog).try_bind(&stmt)?;
        let LogicalPlan::Projection { assignments, .. } = &mut logical else {
            panic!("expected projection")
        };

        let mut output = assignments.pop().unwrap();

        output.expr = Expr::from(&assignments[0].output);

        let predicate = Expr::from(&assignments[1].output);

        let logical = LogicalPlan::Projection {
            input: Box::new(LogicalPlan::Filter {
                input: Box::new(logical),
                predicate,
            }),
            assignments: vec![output],
        };

        Ok((logical, catalog))
    }

    #[test]
    fn deferred_predicate_matches_inline_filter_without_an_intermediate_buffer() -> Result<()> {
        let gpu = GpuContext::noop();
        let (logical, catalog) = deferred_filter_plan(&gpu)?;
        let physical = PhysicalPlanner::new(&catalog)
            .with_limits(gpu.limits())
            .plan(&logical)?;

        insta::assert_snapshot!(physical, @"
        Pipeline 0
          Scan rows=3
            #0 = qty
          Let #2 = (#0 > 1)
          Materialize
            Filter #2 + Select bitmap=t0 offsets=t1 rows=3 lanes=256 groups=1
            Scan t1 totals=t2 rows=1 lanes=256 groups=1
            Scatter [w0] rows=3 lanes=256 groups=1
            RowCount t2
            Writes
              w0 = Copy(#0)
            Outputs
              qty = Written(w0)
        ");

        let plan = compile(&physical, gpu.limits())?;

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
        let (logical, catalog) = deferred_filter_plan(&gpu)?;
        let physical = PhysicalPlanner::new(&catalog)
            .with_limits(gpu.limits())
            .plan(&logical)?;
        let plan = compile(&physical, gpu.limits())?;
        let result = crate::execution::PreparedQuery::new(&gpu, plan)?.execute()?;

        assert_eq!(
            result.to_rows(),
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
            &PhysicalPlanner::new(&catalog)
                .with_limits(gpu.limits())
                .plan(&logical)?,
            gpu.limits(),
        )?;

        assert_eq!(projection(&plan.output).len(), 1);
        assert_eq!(projection(&plan.output)[0].field.name, "keep");

        let result = crate::execution::PreparedQuery::new(&gpu, plan)?.execute()?;
        assert_eq!(result.to_rows(), [[crate::ScalarValue::Boolean(true)]]);

        Ok(())
    }
}
