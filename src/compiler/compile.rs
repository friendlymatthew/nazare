use std::{collections::HashMap, sync::Arc};

use anyhow::{Context, Result, bail, ensure};

use super::{compact, kernel::KernelBuilder};
use crate::{
    gpu::{GpuLimits, RawBuffer},
    query::{
        expr::Expr,
        logical::ColumnId,
        physical::{Input, Materialization, Operator, Output, PhysicalPlan, Pipeline},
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
    pub value: CompiledColumn,
}

#[derive(Debug, Clone)]
pub struct CompiledColumn {
    pub layout: BufferLayout,
    pub dictionary: Option<Arc<Dictionary>>,
}

/// physical representation shared by shader generation and readback
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferLayout {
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

pub(super) struct Compiler<'a> {
    existing: HashMap<&'a RawBuffer, BufferId>,
    pub(super) limits: GpuLimits,
    columns: HashMap<ColumnId, CompiledColumn>,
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
            self.columns.insert(input.output.id, value);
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
                    let Expr::Column { id, data_type } = &assignment.expr else {
                        bail!("computed outputs require shader generation");
                    };
                    ensure!(
                        *data_type == assignment.output.field_ref.data_type,
                        "projection type mismatch"
                    );

                    let value = self.column(*id)?.clone();
                    self.columns.insert(assignment.output.id, value);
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
        let Output::Materialize { fields, strategy } = output;
        ensure!(
            predicates.is_empty() == matches!(strategy, Materialization::Direct),
            "inconsistent materialization strategy"
        );

        let mut columns = Vec::with_capacity(fields.len());
        for field in fields {
            columns.push(OutputColumn {
                field: field.field_ref.clone(),
                value: self.column(field.id)?.clone(),
            });
        }

        let row_count = match strategy {
            Materialization::Direct => RowCount::Known(rows),
            Materialization::Compact(mode) => {
                compact::compile(self, *mode, predicates, rows, &mut columns)?
            }
        };

        Ok(OutputLayout { columns, row_count })
    }

    pub(super) fn capacity(&self, id: BufferId) -> u64 {
        match &self.resources[id.0] {
            Resource::Existing(buffer) => buffer.byte_len(),
            Resource::Scratch { byte_len, .. } => *byte_len,
        }
    }

    fn column(&self, id: ColumnId) -> Result<&CompiledColumn> {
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

    pub(super) fn load_column(&self, id: ColumnId, kernel: &mut KernelBuilder) -> Result<String> {
        let CompiledColumn {
            layout: BufferLayout::Words { values, bits },
            dictionary: None,
        } = self.column(id)?
        else {
            bail!("text predicates are not supported yet");
        };

        ensure!(*bits <= 32, "unsupported filter width: {bits}");
        kernel.load(*values, *bits)
    }

    fn register(&mut self, column: &'a Column) -> Result<CompiledColumn> {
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

        Ok(CompiledColumn { layout, dictionary })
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
    #[ignore = "requires a gpu"]
    fn cloned_handles_share_a_resource_across_filter_and_output() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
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
    #[ignore = "requires a gpu"]
    fn direct_scan_preserves_encodings_and_shares_aliased_buffers() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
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
    #[ignore = "requires a gpu"]
    fn rejects_unsupported_text_filters_and_computed_outputs() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        catalog.register(
            "places",
            Table::new([Column::upload_utf8(&gpu, "city", &["Paris"])?])?,
        )?;

        for (sql, reason) in [
            (
                "select city from places where city = 'Paris'",
                "text predicates",
            ),
            (
                "select city = 'Paris' as local from places",
                "computed outputs",
            ),
        ] {
            let error = compile_sql(&gpu, &catalog, sql).unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
        }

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
