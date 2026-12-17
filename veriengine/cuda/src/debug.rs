//! Offline GPU debugging, differential span replay, synchronous buffer/VMM host I/O, and cold-L2
//! cache flushing.
//!
//! Strictly confined outside the online inference hot path (`veriengine-runtime` / `veriengine-serve` /
//! `veriengine` forbid types in this module via `clippy.toml` and `ast-grep`).

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use crate::engine::{Engine, ProgramHandle};
use crate::error::CudaError;
use crate::state_pool::{StateSpan, VmmStatePool};
use crate::sys::{CudaContext, CudaStream, DeviceBuffer};

/// Offline debug & inspection view borrowing an [`Engine`].
pub struct EngineDebug<'a> {
    engine: &'a Engine,
}

impl<'a> EngineDebug<'a> {
    /// Creates an offline debug view over `engine`.
    pub fn new(engine: &'a Engine) -> Self {
        Self { engine }
    }

    /// Returns allocated device capacity in bytes for a mutable buffer or resident `Carry` buffer.
    pub fn buffer_size_bytes(&self, name: &str) -> Result<usize, CudaError> {
        self.engine.debug_buffer_size_bytes(name)
    }

    /// Synchronously reads `[byte_offset..byte_offset + dst.len())` from any readable buffer.
    pub fn read_buffer(
        &self,
        name: &str,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), CudaError> {
        self.engine.debug_read_buffer(name, byte_offset, dst)
    }

    /// Synchronously writes `src` into `[byte_offset..byte_offset + src.len())` of any mutable buffer.
    pub fn write_buffer(
        &self,
        name: &str,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        self.engine.debug_write_buffer(name, byte_offset, src)
    }

    /// Zero-fills all `Workspace` and `Output` buffers in the active graph and synchronizes.
    pub fn zero_workspaces(&self) -> Result<(), CudaError> {
        self.engine.debug_zero_workspaces()
    }

    /// Returns `(freed_derive_source_count, peak_live_derive_source_bytes)`.
    #[must_use]
    pub fn derive_stats(&self) -> (usize, usize) {
        self.engine.debug_derive_stats()
    }

    /// Returns `(workspace_allocated_bytes, workspace_unshared_bytes)`.
    #[must_use]
    pub fn workspace_memory_stats(&self) -> (usize, usize) {
        self.engine.debug_workspace_memory_stats()
    }

    /// Number of captured CUDA Graph buckets currently cached on the active graph.
    #[must_use]
    pub fn captured_graph_count(&self) -> usize {
        self.engine.debug_captured_graph_count()
    }

    /// Permanent device address and byte capacity of the shared `workspace_arena`, if allocated.
    #[must_use]
    pub fn workspace_arena_ptr(&self) -> Option<(u64, usize)> {
        self.engine.debug_workspace_arena_ptr()
    }
}

impl EngineDebug<'_> {
    /// Executes a contiguous call sub-range `call_range` (`start..end`) of `program` eagerly and
    /// synchronizes `lane 0` before returning (used by Span differential replay and layer dumps).
    pub fn run_call_range_eager(
        engine: &mut Engine,
        program: ProgramHandle,
        vars: &BTreeMap<String, u64>,
        call_range: Range<usize>,
    ) -> Result<(), CudaError> {
        engine.debug_run_call_range_eager(program, vars, call_range)
    }
}

/// Offline synchronous host read/write helpers over a [`VmmStatePool`].
pub struct StatePoolDebug<'a> {
    pool: &'a VmmStatePool,
}

impl<'a> StatePoolDebug<'a> {
    /// Creates an offline host I/O view over `pool`.
    pub fn new(pool: &'a VmmStatePool) -> Self {
        Self { pool }
    }

    /// Synchronously downloads the full byte extent of `span` into host memory.
    pub fn read_span(&self, span: StateSpan<'_>) -> Result<Vec<u8>, CudaError> {
        self.pool.read_span_to_host(span)
    }

    /// Synchronously uploads `src` at `byte_offset` inside `span`.
    pub fn write_span_slice(
        &self,
        span: StateSpan<'_>,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        self.pool.write_span_slice_from_host(span, byte_offset, src)
    }
}

/// Standalone cold-cache L2 flusher for in-situ benchmarking (`8× L2` device fill).
///
/// Kept external to [`Engine`] so production online serving carries zero benchmark scratch state.
pub struct L2CacheFlusher {
    ctx: Arc<CudaContext>,
    stream: CudaStream,
    buf: Option<DeviceBuffer>,
    pattern: u8,
}

impl L2CacheFlusher {
    /// Creates a lazy L2 flusher bound to `ctx` (allocates the `8× L2` scratch buffer on first flush).
    pub fn new(ctx: Arc<CudaContext>) -> Result<Self, CudaError> {
        let stream = CudaStream::new(Arc::clone(&ctx))?;
        Ok(Self {
            ctx,
            stream,
            buf: None,
            pattern: 0xA5,
        })
    }

    /// Synchronizes `engine`, overwrites an `8× L2` device buffer to evict resident L2 cache lines,
    /// and returns the flushed byte count.
    pub fn flush(&mut self, engine: &Engine) -> Result<usize, CudaError> {
        engine.synchronize_all_lanes()?;
        let l2_bytes = self.ctx.l2_cache_size_bytes();
        let flush_bytes = l2_bytes.saturating_mul(8).max(8 * 1024 * 1024);
        if self
            .buf
            .as_ref()
            .is_none_or(|b| b.size_bytes() < flush_bytes)
        {
            self.buf = Some(DeviceBuffer::alloc_zeroed(
                Arc::clone(&self.ctx),
                flush_bytes,
            )?);
        }
        self.pattern = self.pattern.wrapping_add(0x5A);
        if let Some(ref buf) = self.buf {
            buf.fill_byte_on_stream(self.pattern, &self.stream)?;
            self.stream.synchronize()?;
        }
        Ok(flush_bytes)
    }
}
