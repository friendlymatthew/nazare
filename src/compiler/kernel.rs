use crate::query::physical::Grid;
use std::fmt::{Display, Write};

use anyhow::{Result, ensure};

use super::{BufferId, Dispatch};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Access {
    Read,
    ReadWrite,
    Atomic,
}

#[derive(Clone)]
pub(super) struct KernelBuilder {
    grid: Grid,
    bindings: Vec<(BufferId, Access)>,
    parameters: Vec<u32>,
    functions: Vec<String>,
    body: String,
    pub source_row: &'static str,
}

impl KernelBuilder {
    pub fn new(grid: Grid) -> Result<Self> {
        let workgroup_size = grid.lanes;
        ensure!(
            (1..=256).contains(&workgroup_size),
            "expected 1 to 256 lanes"
        );

        Ok(Self {
            grid,
            bindings: Vec::new(),
            parameters: vec![0],
            functions: Vec::new(),
            body: String::new(),
            source_row: "row",
        })
    }

    pub fn lanes(&self) -> usize {
        self.grid.lanes
    }

    /// return the shader name for a plan resource, reusing its local binding
    pub fn bind(&mut self, id: BufferId, access: Access) -> Result<String> {
        if let Some(i) = self.bindings.iter().position(|&(bound, _)| bound == id) {
            ensure!(
                self.bindings[i].1 == access,
                "conflicting access for {id:?}"
            );

            return Ok(format!("buf{i}"));
        }

        let index = self.bindings.len();

        self.bindings.push((id, access));

        Ok(format!("buf{index}"))
    }

    pub fn load(&mut self, id: BufferId, width: u32) -> Result<String> {
        self.load_at(id, width, self.source_row)
    }

    pub fn load_at(&mut self, id: BufferId, width: u32, row: &str) -> Result<String> {
        let name = self.bind(id, Access::Read)?;

        if width == 32 {
            return Ok(format!("{name}[{row}]"));
        }

        let lanes = 32 / width;
        let mask = (1u32 << width) - 1;

        Ok(format!(
            "(({name}[{row} / {lanes}u] >> (({row} % {lanes}u) * {width}u)) & {mask}u)"
        ))
    }

    /// slot zero is reserved for the row count
    pub fn parameter(&mut self, value: u32) -> String {
        let index = self.parameters.len();
        self.parameters.push(value);
        format!("params[{index}]")
    }

    /// append instructions inside the row loop
    pub fn emit(&mut self, instructions: impl Display) {
        writeln!(self.body, "{instructions}").unwrap();
    }

    pub fn include(&mut self, function: &str) {
        if !self.functions.iter().any(|f| f == function) {
            self.functions.push(function.to_owned());
        }
    }

    fn assemble(mut self, entry: String) -> Result<Dispatch> {
        self.parameters[0] = u32::try_from(self.grid.rows)?;
        let workgroups = self.grid.workgroups();

        let mut source = String::new();
        for (i, (_, access)) in self.bindings.iter().enumerate() {
            let (mode, ty) = match access {
                Access::Read => ("read", "u32"),
                Access::ReadWrite => ("read_write", "u32"),
                Access::Atomic => ("read_write", "atomic<u32>"),
            };

            writeln!(
                source,
                "@group(0) @binding({i}) var<storage, {mode}> buf{i}: array<{ty}>;"
            )
            .unwrap();
        }

        let params = self.bindings.len();

        writeln!(
            source,
            "@group(0) @binding({params}) var<storage, read> params: array<u32>;"
        )
        .unwrap();

        for function in self.functions {
            source.push_str(&function);
        }

        source.push_str(&entry);

        Ok(Dispatch {
            source,
            bindings: self.bindings.into_iter().map(|(id, _)| id).collect(),
            parameters: self.parameters,
            workgroups,
        })
    }

    /// all lanes visit every barrier even in the final partial block
    pub fn finish_blocks(self, globals: &str) -> Result<Dispatch> {
        let lanes = self.grid.lanes;
        let entry = format!(
            "
{globals}
var<workgroup> block_count: u32;
@compute @workgroup_size({lanes})
fn main(@builtin(local_invocation_index) lane: u32,
        @builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u) {{
    if lane == 0u {{
        block_count = (params[0] - 1u) / {lanes}u + 1u;
    }}
    let blocks = workgroupUniformLoad(&block_count);
    for (var block = group.x; block < blocks; block += groups.x) {{
        let row = block * {lanes}u + lane;
        {}
        workgroupBarrier();
    }}
}}",
            self.body
        );

        self.assemble(entry)
    }

    pub fn finish(self) -> Result<Dispatch> {
        let lanes = self.grid.lanes;
        let entry = format!(
            "
@compute @workgroup_size({lanes})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {{
    let stride = groups.x * {lanes}u;
    var row = gid.x;
    loop {{
        if row >= params[0] {{ break; }}
        {}
        continuing {{
            row += stride;
            break if row < stride;
        }}
    }}
}}",
            self.body
        );

        self.assemble(entry)
    }
}

#[cfg(test)]
pub(super) fn validate(dispatch: &Dispatch) {
    use wgpu::naga::{
        front::wgsl,
        valid::{Capabilities, ValidationFlags, Validator},
    };

    let module = wgsl::parse_str(&dispatch.source)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&dispatch.source)));

    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .unwrap();

    let bindings = module
        .global_variables
        .iter()
        .filter(|(_, var)| var.binding.is_some())
        .count();

    assert_eq!(bindings, dispatch.bindings.len() + 1);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bitmap_shader_reuses_bindings_and_keeps_values_out_of_source() -> Result<()> {
        let build = |rows, cutoff| {
            let mut kernel = KernelBuilder::new(Grid { rows, lanes: 256 })?;
            let input = kernel.bind(BufferId(9), Access::Read)?;
            let bitmap = kernel.bind(BufferId(3), Access::Atomic)?;

            assert_eq!(input, kernel.bind(BufferId(9), Access::Read)?);

            let threshold = kernel.parameter(cutoff);

            kernel.emit(format_args!(
                "if {input}[row] <= {threshold} {{ continue; }}"
            ));
            kernel.emit(format_args!(
                "atomicOr(&{bitmap}[row / 32u], 1u << (row % 32u));"
            ));

            kernel.finish()
        };

        let a = build(1_000_000, 10)?;
        let b = build(60_000_000, 20)?;

        validate(&a);
        assert_eq!(a.source, b.source);
        assert_eq!(a.bindings, [BufferId(9), BufferId(3)]);
        assert_eq!(a.parameters, [1_000_000, 10]);
        assert_eq!(b.parameters, [60_000_000, 20]);
        assert_eq!((a.workgroups, b.workgroups), (3907, 65535));

        Ok(())
    }

    #[test]
    fn writable_buffer_and_dispatch_boundaries() -> Result<()> {
        for (rows, groups) in [(0, 0), (1, 1), (64, 1), (65, 2), (u32::MAX as usize, 65535)] {
            let mut kernel = KernelBuilder::new(Grid { rows, lanes: 64 })?;
            let output = kernel.bind(BufferId(0), Access::ReadWrite)?;

            kernel.emit(format_args!("{output}[row] = row;"));

            let dispatch = kernel.finish()?;

            validate(&dispatch);
            assert_eq!(dispatch.workgroups, groups);
            assert_eq!(dispatch.parameters, [rows as u32]);
        }

        Ok(())
    }

    #[test]
    fn rejects_invalid_sizes_and_conflicting_bindings() -> Result<()> {
        assert!(KernelBuilder::new(Grid { rows: 1, lanes: 0 }).is_err());
        assert!(
            KernelBuilder::new(Grid {
                rows: 1,
                lanes: 257
            })
            .is_err()
        );

        let mut kernel = KernelBuilder::new(Grid {
            rows: usize::MAX,
            lanes: 128,
        })?;

        kernel.bind(BufferId(1), Access::Read)?;
        assert!(kernel.bind(BufferId(1), Access::Atomic).is_err());

        if usize::BITS > 32 {
            assert!(kernel.finish().is_err());
        }

        Ok(())
    }
}
