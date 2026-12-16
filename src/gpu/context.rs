use super::Buffer;
use anyhow::{Context, Result, ensure};
use bytemuck::Pod;
use wgpu::{
    BufferDescriptor, BufferUsages, COPY_BUFFER_ALIGNMENT, Device, ErrorFilter, Instance,
    InstanceDescriptor, PowerPreference, RequestAdapterOptions,
};

pub struct GpuContext {
    device: Device,
    max_storage_buffer_bytes: u64,
}

impl GpuContext {
    pub async fn try_new() -> Result<Self> {
        let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .context("selecting a GPU adapter")?;

        let (device, _) = adapter
            .request_device(&Default::default())
            .await
            .context("creating a GPU device")?;

        let limits = device.limits();

        let max_storage_buffer_bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);

        Ok(Self {
            device,
            max_storage_buffer_bytes,
        })
    }

    pub fn max_storage_buffer_bytes(&self) -> u64 {
        self.max_storage_buffer_bytes
    }

    /// allocate space for `len` elements
    pub fn allocate_buffer<T: Pod>(&self, len: usize) -> Result<Buffer<T>> {
        self.create_buffer(len, &[])
    }

    pub fn upload_buffer<T: Pod>(&self, values: &[T]) -> Result<Buffer<T>> {
        self.create_buffer(values.len(), values)
    }

    fn create_buffer<T: Pod>(&self, len: usize, values: &[T]) -> Result<Buffer<T>> {
        let width = size_of::<T>();
        ensure!(width > 0, "buffer elements must have a nonzero size");
        let byte_len = len.checked_mul(width).context("buffer size overflow")? as u64;
        let size = storage_size_bytes(byte_len, self.max_storage_buffer_bytes)?;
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
