use super::{GpuContext, RawBuffer, Readback};
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, sync::Mutex};
use wgpu::ErrorFilter;

pub(crate) struct Kernel {
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    groups: u32,
}

pub(crate) struct Pipelines<'a> {
    gpu: &'a GpuContext,
    by_source: HashMap<&'a str, Mutex<Option<wgpu::ComputePipeline>>>,
}

impl<'a> Pipelines<'a> {
    pub fn new(gpu: &'a GpuContext, sources: impl IntoIterator<Item = &'a str>) -> Self {
        Self {
            gpu,
            by_source: sources.into_iter().map(|s| (s, Mutex::new(None))).collect(),
        }
    }

    fn compile(gpu: &GpuContext, source: &str) -> Result<wgpu::ComputePipeline> {
        let device = &gpu.device;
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

        Ok(pipeline)
    }

    pub fn bind(&self, source: &str, buffers: &[&RawBuffer], groups: u32) -> Result<Kernel> {
        let gpu = self.gpu;
        let device = &gpu.device;
        ensure!(
            buffers.iter().all(|b| b.device == *device),
            "buffer belongs to another gpu"
        );
        ensure!(
            buffers.len() <= gpu.limits().max_storage_bindings,
            "too many storage bindings"
        );

        // Only workers compiling the same source wait for one another.
        // Each dispatch still binds its own buffers outside the lock.
        let pipeline = {
            let slot = self
                .by_source
                .get(source)
                .context("missing shader source")?;
            let mut cached = slot.lock().expect("kernel compiler panicked");
            match cached.as_ref() {
                Some(pipeline) => pipeline.clone(),
                None => cached.insert(Self::compile(gpu, source)?).clone(),
            }
        };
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

        Ok(Kernel {
            pipeline,
            bindings,
            groups,
        })
    }
}

#[cfg(test)]
impl Kernel {
    pub fn new(
        gpu: &GpuContext,
        source: String,
        buffers: &[&RawBuffer],
        groups: u32,
    ) -> Result<Self> {
        Pipelines::new(gpu, [source.as_str()]).bind(&source, buffers, groups)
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

#[cfg(test)]
mod tests {
    use super::*;

    const WRITE: &str = "
        @group(0) @binding(0) var<storage, read_write> dst: array<u32>;
        @compute @workgroup_size(1)
        fn main() { dst[0] = 1u; }
    ";

    #[test]
    fn repeated_shaders_share_only_the_pipeline() -> Result<()> {
        let gpu = GpuContext::noop();
        let other = WRITE.replace("1u", "2u");
        let pipelines = Pipelines::new(&gpu, [WRITE, WRITE, &other]);
        let a = gpu.allocate_buffer::<u32>(1)?;
        let b = gpu.allocate_buffer::<u32>(2)?;
        let (first, second) = std::thread::scope(|scope| -> Result<_> {
            let first = scope.spawn(|| pipelines.bind(WRITE, &[a.raw()], 1));
            let second = pipelines.bind(WRITE, &[b.raw()], 2)?;
            Ok((first.join().unwrap()?, second))
        })?;
        let third = pipelines.bind(&other, &[b.raw()], 1)?;
        assert_eq!(first.pipeline, second.pipeline);
        assert_ne!(first.bindings, second.bindings);
        assert_eq!((first.groups, second.groups), (1, 2));
        assert_ne!(first.pipeline, third.pipeline);
        assert!(pipelines.bind(WRITE, &[], 1).is_err());
        Ok(())
    }

    #[test]
    fn invalid_shader_returns_a_validation_error() {
        let gpu = GpuContext::noop();
        let pipelines = Pipelines::new(&gpu, ["invalid shader"]);
        let result = pipelines.bind("invalid shader", &[], 1);
        assert!(
            pipelines.by_source["invalid shader"]
                .lock()
                .unwrap()
                .is_none()
        );
        assert!(result.is_err());
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn reused_pipeline_keeps_bindings_and_dispatch_sizes_separate() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let source = "
            @group(0) @binding(0) var<storage, read_write> result: array<u32>;
            @compute @workgroup_size(1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                result[id.x] = id.x + 1u;
            }
        ";
        let buffers = [
            gpu.upload_buffer(&[0u32; 2])?.into_raw(),
            gpu.upload_buffer(&[0u32; 2])?.into_raw(),
        ];
        let pipelines = Pipelines::new(&gpu, [source]);
        let kernels = [
            pipelines.bind(source, &[&buffers[0]], 1)?,
            pipelines.bind(source, &[&buffers[1]], 2)?,
        ];
        assert_eq!(kernels[0].pipeline, kernels[1].pipeline);
        let readback = Readback::new(&gpu, &buffers, [(0, None), (1, None)].into_iter())?;
        let index = submit(&gpu, &kernels, &[], &readback);
        readback.map(&gpu, index, |data| {
            assert_eq!(readback.words(data, 0), [1, 0]);
            assert_eq!(readback.words(data, 1), [1, 2]);
            Ok(())
        })
    }
}
