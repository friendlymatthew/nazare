use std::fmt::{Display, Write};

use anyhow::{Result, ensure};

use super::{BufferId, Dispatch};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Access {
    Read,
    ReadWrite,
    Atomic,
}

pub(super) struct KernelBuilder {
    workgroup_size: u32,
    bindings: Vec<(BufferId, Access)>,
    parameters: Vec<u32>,
    body: String,
}

impl KernelBuilder {
    pub fn row_parallel() -> Self {
        Self::new(256).expect("valid default workgroup size")
    }

    pub fn new(workgroup_size: u32) -> Result<Self> {
        ensure!(
            (1..=256).contains(&workgroup_size),
            "expected 1 to 256 lanes"
        );

        Ok(Self {
            workgroup_size,
            bindings: Vec::new(),
            parameters: vec![0],
            body: String::new(),
        })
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
        let name = self.bind(id, Access::Read)?;
        if width == 32 {
            return Ok(format!("{name}[row]"));
        }

        let lanes = 32 / width;
        let mask = (1u32 << width) - 1;
        Ok(format!(
            "(({name}[row / {lanes}u] >> ((row % {lanes}u) * {width}u)) & {mask}u)"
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

    pub fn try_append(
        &mut self,
        limit: usize,
        emit: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<bool> {
        let start = (self.bindings.len(), self.parameters.len(), self.body.len());
        emit(self)?;
        if self.bindings.len() < limit {
            return Ok(true);
        }
        self.bindings.truncate(start.0);
        self.parameters.truncate(start.1);
        self.body.truncate(start.2);
        Ok(false)
    }

    fn assemble(mut self, rows: usize, entry: String) -> Result<Dispatch> {
        self.parameters[0] = u32::try_from(rows)?;
        let workgroups = self.parameters[0].div_ceil(self.workgroup_size).min(65535);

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
        source.push_str(&entry);

        Ok(Dispatch {
            source,
            bindings: self.bindings.into_iter().map(|(id, _)| id).collect(),
            parameters: self.parameters,
            workgroups,
        })
    }

    /// all lanes visit every barrier even in the final partial block
    pub fn finish_blocks(self, rows: usize, globals: &str) -> Result<Dispatch> {
        let lanes = self.workgroup_size;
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

        self.assemble(rows, entry)
    }

    pub fn finish(self, rows: usize) -> Result<Dispatch> {
        let lanes = self.workgroup_size;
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

        self.assemble(rows, entry)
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
            let mut kernel = KernelBuilder::row_parallel();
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
            kernel.finish(rows)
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
            let mut kernel = KernelBuilder::new(64)?;
            let output = kernel.bind(BufferId(0), Access::ReadWrite)?;
            kernel.emit(format_args!("{output}[row] = row;"));
            let dispatch = kernel.finish(rows)?;

            validate(&dispatch);
            assert_eq!(dispatch.workgroups, groups);
            assert_eq!(dispatch.parameters, [rows as u32]);
        }

        Ok(())
    }

    #[test]
    fn rejects_invalid_sizes_and_conflicting_bindings() -> Result<()> {
        assert!(KernelBuilder::new(0).is_err());
        assert!(KernelBuilder::new(257).is_err());

        let mut kernel = KernelBuilder::new(128)?;
        kernel.bind(BufferId(1), Access::Read)?;
        assert!(kernel.bind(BufferId(1), Access::Atomic).is_err());

        if usize::BITS > 32 {
            assert!(kernel.finish(usize::MAX).is_err());
        }

        Ok(())
    }
}
