use std::marker::PhantomData;

/// a gpu allocation holding a logical sequence of elements
#[derive(Debug, Clone)]
pub struct Buffer<T> {
    buffer: wgpu::Buffer,
    len: usize,
    element: PhantomData<T>,
}

impl<T> Buffer<T> {
    pub(super) fn from_raw(buffer: wgpu::Buffer, len: usize) -> Self {
        Self {
            buffer,
            len,
            element: PhantomData,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// allocation size including alignment
    pub fn allocated_bytes(&self) -> u64 {
        self.buffer.size()
    }
}

#[cfg(test)]
mod tests {
    use crate::gpu::GpuContext;
    use anyhow::Result;

    #[test]
    #[ignore = "requires a GPU"]
    fn create_typed_buffers() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let input = gpu.upload_buffer(&[1u8, 2, 3])?;
        let output = gpu.allocate_buffer::<u32>(input.len())?;
        assert_eq!(input.len(), 3);
        assert_eq!(input.allocated_bytes(), 4);
        assert_eq!(output.len(), 3);
        assert_eq!(output.allocated_bytes(), 12);
        assert!(gpu.upload_buffer::<u32>(&[])?.is_empty());
        assert!(gpu.allocate_buffer::<u32>(0)?.is_empty());
        assert!(
            gpu.allocate_buffer::<u8>(gpu.max_storage_buffer_bytes() as usize + 1)
                .is_err()
        );
        Ok(())
    }
}
