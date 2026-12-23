use super::Buffer;
use anyhow::{Context, Result, ensure};
use bytemuck::Pod;
use wgpu::{
    BufferDescriptor, BufferUsages, COPY_BUFFER_ALIGNMENT, Device, ErrorFilter, Instance,
    InstanceDescriptor, PowerPreference, RequestAdapterOptions,
};

#[derive(Debug, Clone, Copy)]
pub struct GpuLimits {
    pub max_storage_buffer_bytes: u64,
    pub max_storage_bindings: usize,
    pub max_workgroup_storage_bytes: usize,
}

impl From<wgpu::Limits> for GpuLimits {
    fn from(limits: wgpu::Limits) -> Self {
        Self {
            max_storage_buffer_bytes: limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size),
            max_storage_bindings: limits.max_storage_buffers_per_shader_stage as usize,
            max_workgroup_storage_bytes: limits.max_compute_workgroup_storage_size as usize,
        }
    }
}

impl Default for GpuLimits {
    fn default() -> Self {
        wgpu::Limits::default().into()
    }
}

pub struct GpuContext {
    pub(super) scratch: super::scratch::ScratchPool,
    pub(super) device: Device,
    pub(super) queue: wgpu::Queue,
    limits: GpuLimits,
}

impl GpuContext {
    pub(crate) fn owns(&self, buffer: &super::RawBuffer) -> bool {
        self.device == buffer.device
    }

    pub async fn try_new() -> Result<Self> {
        let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .context("selecting a GPU adapter")?;

        let mut descriptor = wgpu::DeviceDescriptor::default();

        // Large fact columns and group tables can exceed WebGPU's portable
        // defaults. Request only limits advertised by this adapter.
        let limits = adapter.limits();
        descriptor.required_limits.max_buffer_size = limits.max_buffer_size;
        descriptor.required_limits.max_storage_buffer_binding_size =
            limits.max_storage_buffer_binding_size;
        descriptor
            .required_limits
            .max_storage_buffers_per_shader_stage =
            limits.max_storage_buffers_per_shader_stage.clamp(8, 16);

        let (device, queue) = adapter
            .request_device(&descriptor)
            .await
            .context("creating a GPU device")?;

        Ok(Self::from_device(device, queue))
    }

    /// For compilation tests only. The no-op backend cannot execute shaders.
    #[cfg(test)]
    pub(crate) fn noop() -> Self {
        let (device, queue) = Device::noop(&Default::default());
        Self::from_device(device, queue)
    }

    fn from_device(device: Device, queue: wgpu::Queue) -> Self {
        Self {
            scratch: Default::default(),
            limits: device.limits().into(),
            device,
            queue,
        }
    }

    pub fn limits(&self) -> GpuLimits {
        self.limits
    }

    pub fn max_storage_buffer_bytes(&self) -> u64 {
        self.limits.max_storage_buffer_bytes
    }

    /// allocate space for `len` elements
    pub fn allocate_buffer<T: Pod>(&self, len: usize) -> Result<Buffer<T>> {
        self.create_buffer(len, &[])
    }

    pub fn upload_buffer<T: Pod>(&self, values: &[T]) -> Result<Buffer<T>> {
        self.create_buffer(values.len(), values)
    }

    /// Submit pending staging copies and wait for all work through this submission.
    pub fn wait_for_uploads(&self) -> Result<()> {
        let index = self.queue.submit([]).context("submitting GPU uploads")?;
        self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: None,
        })?;
        Ok(())
    }

    fn create_buffer<T: Pod>(&self, len: usize, values: &[T]) -> Result<Buffer<T>> {
        let width = size_of::<T>();
        ensure!(width > 0, "buffer elements must have a nonzero size");

        let byte_len = len.checked_mul(width).context("buffer size overflow")? as u64;
        let size = storage_size_bytes(byte_len, self.limits.max_storage_buffer_bytes)?;
        let data: &[u8] = bytemuck::cast_slice(values);

        let oom = self.device.push_error_scope(ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(ErrorFilter::Validation);
        let internal = self.device.push_error_scope(ErrorFilter::Internal);

        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: !data.is_empty(),
        });

        let mut error = None;
        for scope in [internal, validation, oom] {
            error = error.or(pollster::block_on(scope.pop()));
        }

        if let Some(error) = error {
            return Err(error).with_context(|| format!("allocating {size} buffer bytes"));
        }

        if !data.is_empty() {
            buffer
                .get_mapped_range_mut(..)?
                .slice(..data.len())
                .copy_from_slice(data);

            buffer.unmap();
        }

        Ok(Buffer::from_allocation(&self.device, buffer, byte_len))
    }
}

fn storage_size_bytes(byte_len: u64, limit: u64) -> Result<u64> {
    // keep empty buffers bindable without changing their logical length
    let bytes = byte_len
        .max(1)
        .checked_next_multiple_of(COPY_BUFFER_ALIGNMENT)
        .context("storage buffer size overflow")?;
    ensure!(
        bytes <= limit,
        "{bytes} bytes exceed the storage buffer limit of {limit}"
    );

    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a GPU"]
    fn upload_wait_completes_without_a_query() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let _data = gpu.upload_buffer(&[42u32; 4096])?;
        gpu.wait_for_uploads()?;
        assert!(gpu.device.poll(wgpu::PollType::Poll)?.is_queue_empty());
        Ok(())
    }

    #[test]
    fn padding_counts_toward_the_device_limit() {
        assert_eq!(storage_size_bytes(0, 4).unwrap(), 4);
        assert_eq!(storage_size_bytes(3, 4).unwrap(), 4);
        assert_eq!(storage_size_bytes(4, 4).unwrap(), 4);

        assert!(storage_size_bytes(3, 3).is_err());
        assert!(storage_size_bytes(5, 4).is_err());
    }

    #[test]
    fn rejects_alignment_overflow() {
        assert!(storage_size_bytes(u64::MAX, u64::MAX).is_err());
    }
}
