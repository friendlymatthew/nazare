use super::{CompiledPlan, OutputLayout, Resource, kernel};
use std::fmt::Write;

/// Keep device handles out of snapshots and show each distinct shader only once.
pub(super) fn render(plan: &CompiledPlan) -> (String, String) {
    let mut summary = String::new();
    for (i, resource) in plan.resources.iter().enumerate() {
        match resource {
            Resource::Existing(buffer) => {
                writeln!(summary, "b{i}: input {} bytes", buffer.byte_len()).unwrap();
            }
            Resource::Data(bytes) => {
                writeln!(summary, "b{i}: constant {} bytes", bytes.len()).unwrap();
            }
            Resource::Scratch {
                byte_len,
                initialization,
            } => {
                writeln!(summary, "b{i}: scratch {byte_len} bytes {initialization:?}").unwrap();
            }
        }
    }

    let mut shaders = Vec::new();

    writeln!(summary, "\ndispatches: {}", plan.dispatches.len()).unwrap();

    for (i, dispatch) in plan.dispatches.iter().enumerate() {
        kernel::validate(dispatch);
        let source = dispatch.source.as_str();

        let shader = shaders
            .iter()
            .position(|&s| s == source)
            .unwrap_or_else(|| {
                shaders.push(source);
                shaders.len() - 1
            });

        let bindings = dispatch
            .bindings
            .iter()
            .map(|id| format!("b{}", id.0))
            .collect::<Vec<_>>();

        writeln!(
            summary,
            "{i}: shader {shader} groups={} bindings=[{}] params={:?}",
            dispatch.workgroups,
            bindings.join(", "),
            dispatch.parameters
        )
        .unwrap();
    }

    writeln!(summary, "\nrows: {:?}", plan.output.row_count()).unwrap();

    if let Some(id) = plan.output.order() {
        writeln!(summary, "order: b{}", id.0).unwrap();
    }

    match &plan.output {
        OutputLayout::Projection { columns, .. } => {
            for column in columns {
                let field = &column.field;
                let value = &column.value;

                let encoding = if value.dictionary.is_some() {
                    "dictionary "
                } else {
                    ""
                };

                writeln!(
                    summary,
                    "{} {:?}: {encoding}{:?}",
                    field.name, field.data_type, value.layout
                )
                .unwrap();
            }
        }
        OutputLayout::Aggregate {
            keys,
            states,
            outputs,
            ..
        } => {
            for key in keys {
                writeln!(
                    summary,
                    "key {:?} {:?}: {:?}",
                    key.id, key.column.field.data_type, key.column.value.layout
                )
                .unwrap();
            }

            for (id, state) in states.iter().enumerate() {
                writeln!(summary, "@{id} {:?}: {:?}", state.data_type, state.layout).unwrap();
            }

            for output in outputs {
                writeln!(
                    summary,
                    "{} {:?}: {:?}",
                    output.field.name, output.field.data_type, output.value
                )
                .unwrap();
            }
        }
    }

    let mut wgsl = String::new();
    for (i, source) in shaders.iter().enumerate() {
        if i > 0 {
            wgsl.push('\n');
        }

        writeln!(wgsl, "// shader {i}").unwrap();

        for line in source.lines() {
            writeln!(wgsl, "{}", line.trim_end()).unwrap();
        }
    }

    (summary, wgsl)
}

pub(super) fn assert_filtered_orders_wgsl(wgsl: &str) {
    insta::assert_snapshot!(wgsl, @r"
    // shader 0
    @group(0) @binding(0) var<storage, read> buf0: array<u32>;
    @group(0) @binding(1) var<storage, read_write> buf1: array<u32>;
    @group(0) @binding(2) var<storage, read_write> buf2: array<u32>;
    @group(0) @binding(3) var<storage, read> params: array<u32>;

    var<workgroup> flags: array<atomic<u32>, 8>;
    var<workgroup> block_count: u32;
    @compute @workgroup_size(256)
    fn main(@builtin(local_invocation_index) lane: u32,
            @builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u) {
        if lane == 0u {
            block_count = (params[0] - 1u) / 256u + 1u;
        }
        let blocks = workgroupUniformLoad(&block_count);
        for (var block = group.x; block < blocks; block += groups.x) {
            let row = block * 256u + lane;

            if lane < 8u { atomicStore(&flags[lane], 0u); }
            workgroupBarrier();
            if row < params[0] && ((i32(((buf0[row / 8u] >> ((row % 8u) * 4u)) & 15u)) > i32(params[1]))) {
                atomicOr(&flags[lane / 32u], 1u << (lane % 32u));
            }
            workgroupBarrier();
            if lane == 0u {
                var total = 0u;
                for (var i = 0u; i < 8u; i++) {
                    let word = atomicLoad(&flags[i]);
                    let index = block * 8u + i;
                    if index <= (params[0] - 1u) / 32u { buf1[index] = word; }
                    total += countOneBits(word);
                }
                buf2[block] = total;
            }

            workgroupBarrier();
        }
    }

    // shader 1
    @group(0) @binding(0) var<storage, read_write> buf0: array<u32>;
    @group(0) @binding(1) var<storage, read_write> buf1: array<u32>;
    @group(0) @binding(2) var<storage, read> params: array<u32>;

    var<workgroup> prefix: array<u32, 256>;
    var<workgroup> block_count: u32;
    @compute @workgroup_size(256)
    fn main(@builtin(local_invocation_index) lane: u32,
            @builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u) {
        if lane == 0u {
            block_count = (params[0] - 1u) / 256u + 1u;
        }
        let blocks = workgroupUniformLoad(&block_count);
        for (var block = group.x; block < blocks; block += groups.x) {
            let row = block * 256u + lane;

            var value = 0u;
            if row < params[0] { value = buf0[row]; }
            prefix[lane] = value;
            workgroupBarrier();
            for (var distance = 1u; distance < 256u; distance *= 2u) {
                let i = (lane + 1u) * distance * 2u - 1u;
                if i < 256u { prefix[i] += prefix[i - distance]; }
                workgroupBarrier();
            }
            if lane == 0u {
                buf1[block] = prefix[256u - 1u];
                prefix[256u - 1u] = 0u;
            }
            workgroupBarrier();
            for (var distance = 256u / 2u; distance > 0u; distance /= 2u) {
                let i = (lane + 1u) * distance * 2u - 1u;
                if i < 256u {
                    let left = prefix[i - distance];
                    prefix[i - distance] = prefix[i];
                    prefix[i] += left;
                }
                workgroupBarrier();
            }
            if row < params[0] { buf0[row] = prefix[lane]; }

            workgroupBarrier();
        }
    }

    // shader 2
    @group(0) @binding(0) var<storage, read> buf0: array<u32>;
    @group(0) @binding(1) var<storage, read> buf1: array<u32>;
    @group(0) @binding(2) var<storage, read_write> buf2: array<atomic<u32>>;
    @group(0) @binding(3) var<storage, read> buf3: array<u32>;
    @group(0) @binding(4) var<storage, read> params: array<u32>;

    @compute @workgroup_size(256)
    fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
        let stride = groups.x * 256u;
        var row = gid.x;
        loop {
            if row >= params[0] { break; }

                let word = row / 32u;
                let bit = 1u << (row % 32u);
                let flags = buf0[word];
                if (flags & bit) == 0u { continue; }
                let block = row / 256u;
                var dst = buf1[block] + countOneBits(flags & (bit - 1u));
                for (var i = block * 8u; i < word; i++) {
                    dst += countOneBits(buf0[i]);
                }
    atomicOr(&buf2[dst / 8u], ((buf3[row / 8u] >> ((row % 8u) * 4u)) & 15u) << ((dst % 8u) * 4u));

            continuing {
                row += stride;
                break if row < stride;
            }
        }
    }

    // shader 3
    @group(0) @binding(0) var<storage, read> buf0: array<u32>;
    @group(0) @binding(1) var<storage, read> buf1: array<u32>;
    @group(0) @binding(2) var<storage, read_write> buf2: array<u32>;
    @group(0) @binding(3) var<storage, read> params: array<u32>;

    @compute @workgroup_size(256)
    fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
        let stride = groups.x * 256u;
        var row = gid.x;
        loop {
            if row >= params[0] { break; }

                        let keep = (buf0[row / 32u] & (1u << (row % 32u))) != 0u;
                        buf2[row] = select(0u, buf1[row+1u] - buf1[row], keep);

            continuing {
                row += stride;
                break if row < stride;
            }
        }
    }

    // shader 4
    @group(0) @binding(0) var<storage, read_write> buf0: array<u32>;
    @group(0) @binding(1) var<storage, read> buf1: array<u32>;
    @group(0) @binding(2) var<storage, read> params: array<u32>;

    @compute @workgroup_size(256)
    fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
        let stride = groups.x * 256u;
        var row = gid.x;
        loop {
            if row >= params[0] { break; }
            buf0[row] += buf1[row / 256u];

            continuing {
                row += stride;
                break if row < stride;
            }
        }
    }

    // shader 5
    @group(0) @binding(0) var<storage, read> buf0: array<u32>;
    @group(0) @binding(1) var<storage, read> buf1: array<u32>;
    @group(0) @binding(2) var<storage, read> buf2: array<u32>;
    @group(0) @binding(3) var<storage, read> buf3: array<u32>;
    @group(0) @binding(4) var<storage, read> buf4: array<u32>;
    @group(0) @binding(5) var<storage, read_write> buf5: array<u32>;
    @group(0) @binding(6) var<storage, read_write> buf6: array<atomic<u32>>;
    @group(0) @binding(7) var<storage, read> params: array<u32>;

    @compute @workgroup_size(256)
    fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
        let stride = groups.x * 256u;
        var row = gid.x;
        loop {
            if row >= params[0] { break; }

                let word = row / 32u;
                let bit = 1u << (row % 32u);
                let flags = buf0[word];
                if (flags & bit) == 0u { continue; }
                let block = row / 256u;
                var dst = buf1[block] + countOneBits(flags & (bit - 1u));
                for (var i = block * 8u; i < word; i++) {
                    dst += countOneBits(buf0[i]);
                }

                        let begin = buf3[row];
                        let end = buf3[row+1u];
                        let start = buf2[row];
                        if dst == 0u { buf5[0] = 0u; }
                        buf5[dst+1u] = start + (end - begin);
                        for (var i = begin; i < end; i++) {
                            let byte = (buf4[i/4u] >> ((i%4u)*8u)) & 255u;
                            let j = start + (i - begin);
                            atomicOr(&buf6[j/4u], byte << ((j%4u)*8u));
                        }

            continuing {
                row += stride;
                break if row < stride;
            }
        }
    }
    ");
}
