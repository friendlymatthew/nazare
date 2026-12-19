use super::{GpuContext, RawBuffer, Readback};
use anyhow::{Context, Result, ensure};
use wgpu::ErrorFilter;

pub(crate) struct Kernel {
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    groups: u32,
}

impl Kernel {
    pub fn new(
        gpu: &GpuContext,
        source: String,
        buffers: &[&RawBuffer],
        groups: u32,
    ) -> Result<Self> {
        let device = &gpu.device;
        ensure!(
            buffers.iter().all(|b| b.device == *device),
            "buffer belongs to another gpu"
        );
        ensure!(
            buffers.len() <= gpu.limits().max_storage_bindings,
            "too many storage bindings"
        );

        let scope = device.push_error_scope(ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(error).context("compiling generated kernel");
        }

        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &b.buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(b.aligned_bytes()),
                }),
            })
            .collect();

        let scope = device.push_error_scope(ErrorFilter::Validation);

        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });

        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(error).context("binding kernel resources");
        }

        Ok(Self {
            pipeline,
            bindings,
            groups,
        })
    }
}

pub(crate) fn submit<'a>(
    gpu: &GpuContext,
    kernels: &[Kernel],
    clear: &[RawBuffer],
    readback: impl Into<Option<&'a Readback>>,
) -> Option<wgpu::SubmissionIndex> {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for buffer in clear {
        encoder.clear_buffer(&buffer.buffer, 0, Some(buffer.aligned_bytes()));
    }

    if !kernels.is_empty() {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for kernel in kernels {
            pass.set_pipeline(&kernel.pipeline);
            pass.set_bind_group(0, &kernel.bindings, &[]);
            pass.dispatch_workgroups(kernel.groups, 1, 1);
        }
    }

    if let Some(readback) = readback.into() {
        readback.encode_copies(&mut encoder);
    }

    gpu.queue.submit([encoder.finish()])
}
