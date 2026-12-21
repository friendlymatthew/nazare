use crate::query::physical::Grid;
use std::fmt::{Display, Write};

use anyhow::{Result, ensure};

use super::{BufferId, BufferLayout, Dispatch, RowCount};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Access {
    Read,
    ReadWrite,
    Atomic,
}

/// Percent wildcards divide a pattern into ordered, non-overlapping literals.
/// Only the first and last literals may be anchored to a row boundary.
pub(super) struct LikePattern<'a> {
    parts: Vec<&'a str>,
    prefix: bool,
    suffix: bool,
}

impl<'a> LikePattern<'a> {
    pub fn new(pattern: &'a str) -> Self {
        Self {
            parts: pattern.split('%').filter(|s| !s.is_empty()).collect(),
            prefix: !pattern.starts_with('%'),
            suffix: !pattern.ends_with('%'),
        }
    }

    pub fn matches(&self, mut text: &str) -> bool {
        for (i, part) in self.parts.iter().enumerate() {
            let prefix = i == 0 && self.prefix;
            if i + 1 == self.parts.len() && self.suffix {
                return if prefix {
                    text == *part
                } else {
                    text.ends_with(part)
                };
            }
            let Some(pos) = text.find(part) else {
                return false;
            };
            if prefix && pos != 0 {
                return false;
            }
            text = &text[pos + part.len()..];
        }
        !self.suffix || text.is_empty()
    }
}

#[derive(Clone)]
pub(super) struct KernelBuilder {
    grid: Grid,
    bindings: Vec<(BufferId, Access)>,
    parameters: Vec<u32>,
    functions: Vec<String>,
    body: String,
    live_limit: Option<String>,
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
            live_limit: None,
            source_row: "row",
        })
    }

    /// Reuse the same bindings and helper functions for a shorter grid.
    pub fn for_rows(&self, rows: usize) -> Self {
        let mut kernel = self.clone();
        kernel.grid.rows = rows;
        kernel
    }

    pub fn live_count(&mut self, rows: RowCount) -> Result<String> {
        Ok(match rows {
            RowCount::Known(_) => "params[0]".into(),
            RowCount::Computed(id) => format!("{}[0]", self.bind(id, Access::Read)?),
        })
    }

    /// End the grid-stride loop at the live prefix. Block kernels must
    /// still mask the last partial block and participate in every barrier.
    pub fn guard_rows(&mut self, rows: RowCount) -> Result<()> {
        self.guard_prefix(rows, 1)
    }

    /// A scan level processes one entry per `divisor` original rows.
    pub fn guard_prefix(&mut self, rows: RowCount, divisor: usize) -> Result<()> {
        if let RowCount::Computed(_) = rows {
            let n = self.live_count(rows)?;
            let count = if divisor == 1 {
                n
            } else {
                let d = u32::try_from(divisor)?;
                // Scan and top-k levels differ only in their power-of-two stride.
                // Keep it out of the shader source and round up without overflow.
                ensure!(d.is_power_of_two(), "invalid prefix stride");
                let shift = self.parameter(d.trailing_zeros());
                format!("(({n} >> {shift}) + u32(({n} & ((1u << {shift}) - 1u)) != 0u))")
            };
            self.live_limit = Some(format!("min(params[0], {count})"));
        }
        Ok(())
    }

    /// A bounded merge packs each sorted run down to its retained prefix.
    /// Only the last run can contribute fewer than `keep` live rows.
    pub fn guard_runs(&mut self, rows: RowCount, width: u32, keep: u32) -> Result<()> {
        if let RowCount::Computed(_) = rows {
            let n = self.live_count(rows)?;
            let width = self.parameter(width);
            let keep = self.parameter(keep);
            self.live_limit = Some(format!(
                "(({n} / {width}) * {keep} + min({n} % {width}, {keep}))"
            ));
        }
        Ok(())
    }

    pub fn row_limit(&self) -> &str {
        self.live_limit.as_deref().unwrap_or("params[0]")
    }

    /// Resolve the logical lane once for all column reads and aligned writes.
    pub fn map_row(&mut self, indices: Option<BufferId>) -> Result<()> {
        if let Some(indices) = indices {
            let ids = self.bind(indices, Access::Read)?;
            self.emit(format_args!("let source = {ids}[row];"));
            self.source_row = "source";
        }
        Ok(())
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

    /// Read a scalar or a low/high word pair at a physical row. The count
    /// at offset zero occupies one word even though SQL exposes it as u64.
    pub fn load_fixed(
        &mut self,
        layout: BufferLayout,
        ty: crate::DataType,
        row: &str,
    ) -> Result<(String, usize)> {
        match layout {
            BufferLayout::Words { values, bits } => {
                Ok((self.load_at(values, bits, row)?, bits.div_ceil(32) as usize))
            }
            BufferLayout::Aggregate {
                values,
                offset,
                stride,
                is_count,
            } => {
                let data = self.bind(values, Access::Read)?;
                let word = |i| format!("{data}[{row} * {stride}u + {i}u]");
                if !is_count && ty.fixed_width_bytes() == Some(8) {
                    Ok((format!("vec2u({}, {})", word(offset), word(offset + 1)), 2))
                } else {
                    Ok((word(offset), 1))
                }
            }
            BufferLayout::Constant(Some(value)) if ty.fixed_width_bytes() == Some(8) => {
                let low = self.parameter(value as u32);
                let high = self.parameter((value >> 32) as u32);
                Ok((format!("vec2u({low}, {high})"), 2))
            }
            _ => anyhow::bail!("expected a fixed-width buffer"),
        }
    }

    pub fn load(&mut self, id: BufferId, width: u32) -> Result<String> {
        self.load_at(id, width, self.source_row)
    }

    pub fn load_at(&mut self, id: BufferId, width: u32, row: &str) -> Result<String> {
        let name = self.bind(id, Access::Read)?;

        if width == 64 {
            return Ok(format!(
                "vec2u({name}[2u * {row}], {name}[2u * {row} + 1u])"
            ));
        }
        if width == 32 {
            return Ok(format!("{name}[{row}]"));
        }

        let lanes = 32 / width;
        let mask = (1u32 << width) - 1;

        Ok(format!(
            "(({name}[{row} / {lanes}u] >> (({row} % {lanes}u) * {width}u)) & {mask}u)"
        ))
    }

    pub fn text_match(
        &mut self,
        offsets: BufferId,
        values: BufferId,
        row: &str,
        pattern: &LikePattern<'_>,
    ) -> Result<String> {
        let offsets = self.bind(offsets, Access::Read)?;
        if pattern.parts.is_empty() {
            return Ok(if pattern.suffix {
                format!("({offsets}[{row}] == {offsets}[{row} + 1u])")
            } else {
                "true".into()
            });
        }
        let byte = self.load_at(values, 8, "(pos + i)")?;
        let name = format!("text_match_{}", self.parameters.len());
        let mut code = format!(
            "fn {name}(r: u32) -> bool {{
            var cursor = {offsets}[r];
            let end = {offsets}[r + 1u];"
        );
        for (index, part) in pattern.parts.iter().enumerate() {
            let start = self.parameters.len();
            self.parameters.extend(part.bytes().map(u32::from));
            let len = part.len();
            let prefix = index == 0 && pattern.prefix;
            let suffix = index + 1 == pattern.parts.len() && pattern.suffix;
            // For an unanchored literal, reject four candidate starts at once.
            // Five remaining bytes guarantee both aligned words are readable.
            // Verify hits bytewise to handle overlaps and partial boundary words.
            let skip = if !prefix && !suffix && len >= 5 {
                let words = self.bind(values, Access::Read)?;
                let needle = self.parameter(u32::from_le_bytes(part.as_bytes()[..4].try_into()?));
                format!(
                    "let block = pos >> 2u;
                    let lo = {words}[block];
                    let hi = {words}[block + 1u];
                    let starts = vec4u(lo, (lo >> 8u) | (hi << 24u),
                        (lo >> 16u) | (hi << 16u), (lo >> 24u) | (hi << 8u));
                    if all(starts != vec4u({needle})) {{
                        pos = (block + 1u) << 2u;
                        continue;
                    }}"
                )
            } else {
                String::new()
            };
            // A UTF-8 literal can only start at a code point boundary.
            writeln!(
                code,
                "{{
                if end - cursor < {len}u {{ return false; }}
                var pos = select(cursor, end - {len}u, {suffix});
                let last = select(end - {len}u, cursor, {prefix});
                loop {{
                    if pos > last {{ return false; }}
                    {skip}
                    var i = 0u;
                    while i < {len}u && {byte} == params[{start}u + i] {{ i++; }}
                    if i == {len}u {{ cursor = pos + i; break; }}
                    pos++;
                }}
            }}"
            )
            .unwrap();
        }
        code.push_str("return true; }");
        self.include(&code);
        Ok(format!("{name}({row})"))
    }

    /// Dictionary codes are dense but labels need not be sorted.
    pub fn membership(&mut self, code: &str, matches: impl Iterator<Item = bool>) -> String {
        let base = self.parameters.len();
        for (index, matches) in matches.enumerate() {
            if index % 32 == 0 {
                self.parameters.push(0);
            }
            if matches {
                self.parameters[base + index / 32] |= 1 << (index % 32);
            }
        }
        if self.parameters.len() == base {
            return "false".into();
        }
        format!("((params[{base}u + ({code} >> 5u)] & (1u << ({code} & 31u))) != 0u)")
    }

    /// Slot zero is reserved for the row count.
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
        // Run one masked block on empty input so a prefix scan publishes zero.
        let rows = match &self.live_limit {
            Some(n) => format!("max(1u, {n})"),
            None => "params[0]".to_owned(),
        };
        let entry = format!(
            "
{globals}
var<workgroup> block_count: u32;
@compute @workgroup_size({lanes})
fn main(@builtin(local_invocation_index) lane: u32,
        @builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u) {{
    if lane == 0u {{
        block_count = ({rows} - 1u) / {lanes}u + 1u;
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
        self.finish_with_epilogue("")
    }

    /// Every lane reaches the epilogue, including lanes with no live rows.
    pub fn finish_with_epilogue(self, epilogue: &str) -> Result<Dispatch> {
        let rows = self.row_limit();
        let lanes = self.grid.lanes;
        let entry = format!(
            "
@compute @workgroup_size({lanes})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {{
    let stride = groups.x * {lanes}u;
    var row = gid.x;
    loop {{
        if row >= {rows} {{ break; }}
        {}
        continuing {{
            row += stride;
            break if row < stride;
        }}
    }}
{epilogue}}}",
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
    fn like_respects_anchors_and_non_overlapping_segments() {
        for (pattern, text, expected) in [
            ("", "", true),
            ("", "x", false),
            ("%%", "", true),
            ("abc", "abcd", false),
            ("a%%b", "ab", true),
            ("a%b", "aabx", false),
            ("%ab%bc%", "abc", false),
            ("%ab%bc%", "abbc", true),
            ("%é%李", "café 李", true),
            ("ab%ab", "abxabxab", true),
            ("ab%ab", "ab", false),
        ] {
            assert_eq!(
                LikePattern::new(pattern).matches(text),
                expected,
                "{text:?} LIKE {pattern:?}"
            );
        }
    }

    #[test]
    fn text_search_keeps_packed_literals_in_parameters() -> Result<()> {
        let build = |pattern: &str| -> Result<_> {
            let mut kernel = KernelBuilder::new(Grid::block(8))?;
            let matched =
                kernel.text_match(BufferId(0), BufferId(1), "row", &LikePattern::new(pattern))?;
            kernel.emit(format!("if !({matched}) {{ continue; }}"));
            kernel.finish()
        };
        let a = build("%green%forest%")?;
        let b = build("%apple%orange%")?;
        validate(&a);
        assert_eq!(a.source, b.source);
        assert_ne!(a.parameters, b.parameters);
        Ok(())
    }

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
    fn prefix_levels_share_shader_with_different_strides() -> Result<()> {
        let build = |divisor| {
            let mut kernel = KernelBuilder::new(Grid::block(512))?;
            kernel.guard_prefix(RowCount::Computed(BufferId(0)), divisor)?;
            kernel.finish_blocks("")
        };
        let a = build(8)?;
        let b = build(256)?;
        validate(&a);
        assert_eq!(a.source, b.source);
        assert_eq!(a.parameters, [512, 3]);
        assert_eq!(b.parameters, [512, 8]);
        assert!(build(3).is_err());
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
