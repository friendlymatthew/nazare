use super::{GpuContext, RawBuffer};
use anyhow::Result;
use std::sync::Mutex;

// bound retained memory independently of active queries
const MAX_BYTES: u64 = 128 << 20;
const MAX_BUFFERS: usize = 64;

#[derive(Default)]
pub(super) struct ScratchPool {
    idle: Mutex<Vec<RawBuffer>>,
}

/// a prepared query owns its allocations until all its dispatches have been submitted
pub(crate) struct Scratch<'a> {
    pool: &'a ScratchPool,
    pub buffer: RawBuffer,
}

/// choose the smallest eligible allocation that can hold the requested bytes
pub(crate) fn best_fit<'a>(
    bytes: u64,
    candidates: impl Iterator<Item = (usize, &'a RawBuffer)>,
) -> Option<usize> {
    candidates
        .filter(|(_, buffer)| buffer.allocated_bytes() >= bytes)
        .min_by_key(|(_, buffer)| buffer.allocated_bytes())
        .map(|(index, _)| index)
}

impl<'a> Scratch<'a> {
    pub fn acquire(gpu: &'a GpuContext, bytes: u64) -> Result<Self> {
        let pool = &gpu.scratch;
        let reuse = {
            let mut idle = pool.idle.lock().unwrap();
            best_fit(bytes, idle.iter().enumerate()).map(|i| idle.swap_remove(i))
        };

        let buffer = match reuse {
            Some(buffer) => buffer.view(bytes),
            None => gpu
                .allocate_buffer::<u8>(usize::try_from(bytes)?)?
                .into_raw(),
        };

        Ok(Self { pool, buffer })
    }
}

impl Drop for Scratch<'_> {
    fn drop(&mut self) {
        let mut idle = self.pool.idle.lock().unwrap();

        if idle.len() < MAX_BUFFERS
            && idle.iter().map(RawBuffer::allocated_bytes).sum::<u64>()
                + self.buffer.allocated_bytes()
                <= MAX_BYTES
        {
            idle.push(self.buffer.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a gpu"]
    fn best_fit_reuses_only_idle_allocations() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let big = Scratch::acquire(&gpu, 128)?;
        let small = Scratch::acquire(&gpu, 64)?;
        let first = small.buffer.buffer.clone();

        drop(big);
        drop(small);

        let reused = Scratch::acquire(&gpu, 33)?;
        let other = Scratch::acquire(&gpu, 32)?;

        assert_eq!(reused.buffer.buffer, first);
        assert_eq!(reused.buffer.aligned_bytes(), 36);
        assert_eq!(reused.buffer.allocated_bytes(), 64);
        assert_ne!(other.buffer.buffer, first);
        assert_eq!(other.buffer.allocated_bytes(), 128);

        Ok(())
    }
}
