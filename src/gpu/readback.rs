use super::{GpuContext, RawBuffer};
use anyhow::{Context, Result, ensure};
use std::ops::Range;
use wgpu::{BufferUsages, ErrorFilter};

pub(crate) struct Readback {
    staging: wgpu::Buffer,
    copies: Vec<Option<(wgpu::Buffer, Range<u64>)>>,
}

impl Readback {
    pub fn new(
        gpu: &GpuContext,
        buffers: &[RawBuffer],
        outputs: impl Iterator<Item = (usize, Option<u64>)>,
    ) -> Result<Self> {
        let mut copies = vec![None; buffers.len()];
        let mut size = 0u64;

        for (id, requested) in outputs {
            let copy = copies.get_mut(id).context("unknown output buffer")?;

            if copy.is_some() {
                continue;
            }

            let buffer = &buffers[id];

            ensure!(buffer.device == gpu.device, "buffer belongs to another gpu");

            let bytes = requested.unwrap_or(buffer.byte_len());

            ensure!(
                bytes <= buffer.byte_len(),
                "readback exceeds buffer capacity"
            );

            let end = size
                .checked_add(bytes.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT))
                .context("readback size overflow")?;

            *copy = Some((buffer.buffer.clone(), size..end));
            size = end;
        }

        ensure!(
            size > 0 && size <= gpu.device.limits().max_buffer_size,
            "invalid readback size: {size}"
        );

        let scope = gpu.device.push_error_scope(ErrorFilter::OutOfMemory);

        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(error).context("creating readback buffer");
        }

        Ok(Self { staging, copies })
    }

    pub(super) fn encode_copies(&self, encoder: &mut wgpu::CommandEncoder) {
        for (buffer, range) in self.copies.iter().flatten() {
            if range.is_empty() {
                continue;
            }

            encoder.copy_buffer_to_buffer(
                buffer,
                0,
                &self.staging,
                range.start,
                range.end - range.start,
            );
        }
    }

    pub fn map<T>(
        &self,
        gpu: &GpuContext,
        index: Option<wgpu::SubmissionIndex>,
        decode: impl FnOnce(&[u32]) -> Result<T>,
    ) -> Result<T> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);

        self.staging
            .map_async(wgpu::MapMode::Read, .., move |result| {
                let _ = tx.send(result);
            });
        gpu.device.poll(wgpu::PollType::Wait {
            submission_index: index,
            timeout: None,
        })?;
        rx.recv()??;

        let result = self
            .staging
            .get_mapped_range(..)
            .map_err(anyhow::Error::from)
            .and_then(|bytes| decode(bytemuck::cast_slice(&bytes)));

        self.staging.unmap();

        result
    }

    #[cfg(test)]
    pub fn size(&self) -> u64 {
        self.staging.size()
    }

    pub fn slices<'a>(&self, data: &'a [u32]) -> Vec<&'a [u32]> {
        self.copies
            .iter()
            .enumerate()
            .map(|(id, copy)| copy.as_ref().map_or(&[][..], |_| self.words(data, id)))
            .collect()
    }

    pub fn words<'a>(&self, data: &'a [u32], id: usize) -> &'a [u32] {
        let (_, range) = self.copies[id].as_ref().expect("missing readback buffer");
        &data[range.start as usize / 4..range.end as usize / 4]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{Buffer, Kernel, submit};

    #[test]
    #[ignore = "requires a gpu"]
    fn bounds_bindings_clears_and_copies_to_the_requested_range() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let full = gpu.upload_buffer(&[7u32; 4])?.into_raw();
        let view = Buffer::<u8>::from_allocation(&gpu.device, full.buffer.clone(), 5).into_raw();
        let size = gpu.allocate_buffer::<u32>(1)?.into_raw();

        let source = "
            @group(0) @binding(0) var<storage, read> values: array<u32>;
            @group(0) @binding(1) var<storage, read_write> result: array<u32>;
            @compute @workgroup_size(1)
            fn main() { result[0] = arrayLength(&values); }
        ";

        let kernel = Kernel::new(&gpu, source.into(), &[&view, &size], 1)?;

        let buffers = [full, view, size];

        let readback = Readback::new(
            &gpu,
            &buffers,
            [2, 1, 0, 1].into_iter().map(|id| (id, None)),
        )?;

        assert_eq!(readback.staging.size(), 28);

        let index = submit(&gpu, &[kernel], &buffers[1..2], &readback);

        readback.map(&gpu, index, |data| {
            assert_eq!(readback.words(data, 0), [0, 0, 7, 7]);
            assert_eq!(readback.words(data, 1), [0, 0]);
            assert_eq!(readback.words(data, 2), [2]);

            Ok(())
        })
    }
}
