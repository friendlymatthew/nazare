use std::marker::PhantomData;

/// a gpu allocation with a logical length in bytes
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RawBuffer {
    pub(super) buffer: wgpu::Buffer,
    pub(super) device: wgpu::Device,
    byte_len: u64,
}

impl RawBuffer {
    pub(crate) fn view(&self, byte_len: u64) -> Self {
        assert!(byte_len <= self.allocated_bytes());

        Self {
            byte_len,
            ..self.clone()
        }
    }

    pub(crate) fn same_device(&self, other: &Self) -> bool {
        self.device == other.device
    }

    /// requested or uploaded bytes, excluding padding
    pub fn byte_len(&self) -> u64 {
        self.byte_len
    }

    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    // storage is padded to whole words and empty bindings need one word
    pub(super) fn aligned_bytes(&self) -> u64 {
        self.byte_len
            .max(1)
            .next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
    }

    /// allocation size including alignment padding
    pub fn allocated_bytes(&self) -> u64 {
        self.buffer.size()
    }
}

#[derive(Debug, Clone)]
pub struct Buffer<T> {
    raw: RawBuffer,
    element: PhantomData<T>,
}

impl<T> Buffer<T> {
    pub(super) fn from_allocation(
        device: &wgpu::Device,
        buffer: wgpu::Buffer,
        byte_len: u64,
    ) -> Self {
        Self {
            raw: RawBuffer {
                buffer,
                byte_len,
                device: device.clone(),
            },
            element: PhantomData,
        }
    }

    pub fn len(&self) -> usize {
        self.raw.byte_len as usize / size_of::<T>()
    }

    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    pub fn raw(&self) -> &RawBuffer {
        &self.raw
    }

    pub fn into_raw(self) -> RawBuffer {
        self.raw
    }
}

#[cfg(test)]
mod tests {
    use super::{Buffer, RawBuffer};
    use crate::gpu::GpuContext;
    use anyhow::Result;

    #[test]
    #[ignore = "requires a GPU"]
    fn erase_type_without_copying() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let input: Buffer<u16> = gpu.upload_buffer(&[1u16, 2, 3])?;
        let output = gpu.allocate_buffer::<u32>(input.len())?;

        assert_eq!(input.len(), 3);
        assert_eq!(output.len(), 3);

        let handle = input.raw().buffer.clone();
        let buffers: [RawBuffer; 2] = [input.into_raw(), output.into_raw()];

        assert_eq!(buffers[0].buffer, handle);
        assert_eq!(buffers[0].byte_len(), 6);
        assert_eq!(buffers[0].allocated_bytes(), 8);
        assert_eq!(buffers[1].byte_len(), 12);

        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn handles_empty_and_invalid_sizes() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;

        for empty in [
            gpu.upload_buffer::<u64>(&[])?,
            gpu.allocate_buffer::<u64>(0)?,
        ] {
            assert!(empty.is_empty());
            assert_eq!(empty.len(), 0);
            assert_eq!(empty.into_raw().byte_len(), 0);
        }

        assert!(gpu.upload_buffer(&[()]).is_err());
        assert!(gpu.allocate_buffer::<()>(1).is_err());
        assert!(gpu.allocate_buffer::<u32>(usize::MAX).is_err());
        assert!(
            gpu.allocate_buffer::<u8>(gpu.max_storage_buffer_bytes() as usize + 1)
                .is_err()
        );

        Ok(())
    }
}
