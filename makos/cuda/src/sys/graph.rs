//! Thread-local CUDA Graph stream capture, instantiation, replay, and RAII teardown.

use std::sync::Arc;

use super::context::CudaContext;
use super::cupti::GraphCaptureFlagGuard;
use super::dlopen::{
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CUgraph, CUgraphExec, CUresult, CUstream, CudaDriver,
};
use super::stream::CudaStream;
use crate::error::CudaError;

/// Instantiated executable CUDA Graph (`CUgraphExec`) owned by a [`CudaContext`].
pub(crate) struct CudaGraphExec {
    ctx: Arc<CudaContext>,
    exec: CUgraphExec,
}

// SAFETY: `CUgraphExec` belongs to `self.ctx` (`Send + Sync`) and is exclusively owned by
// `CudaGraphExec`; every launch and `cuGraphExecDestroy` binds `self.ctx`.
unsafe impl Send for CudaGraphExec {}

impl CudaGraphExec {
    /// Launches this executable CUDA Graph asynchronously on `stream`.
    pub(crate) fn launch(&self, stream: &CudaStream) -> Result<(), CudaError> {
        self.ctx
            .ensure_same_device(stream.context(), "CudaGraphExec::launch")?;
        self.ctx.bind_current()?;
        // SAFETY: `self.exec` is a valid instantiated `CUgraphExec` and `stream` is live on `self.ctx`.
        let rc = unsafe { (self.ctx.driver().cuGraphLaunch)(self.exec, stream.raw()) };
        self.ctx.driver().check(rc, "cuGraphLaunch")
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        let _lifecycle = self.ctx.lock_context_lifecycle();
        if self.ctx.bind_current().is_ok() {
            // SAFETY: `self.exec` was created by `cuGraphInstantiateWithFlags` and destroyed once.
            unsafe {
                let _ = (self.ctx.driver().cuGraphExecDestroy)(self.exec);
            }
        }
    }
}

/// Captures work emitted by `emit_fn` onto `stream` using thread-local stream capture and
/// instantiates an executable [`CudaGraphExec`].
///
/// Acquires the exclusive per-device capture lock across `cuStreamBeginCapture` ..
/// `cuStreamEndCapture` and guarantees stream capture is cleanly ended even on error or unwind.
pub(crate) fn capture_graph<F>(stream: &CudaStream, emit_fn: F) -> Result<CudaGraphExec, CudaError>
where
    F: FnOnce() -> Result<(), CudaError>,
{
    struct OwnedCuGraph {
        driver: &'static CudaDriver,
        raw: CUgraph,
    }
    impl Drop for OwnedCuGraph {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was returned by `cuStreamEndCapture` and is destroyed once.
                let _ = unsafe { (self.driver.cuGraphDestroy)(self.raw) };
            }
        }
    }

    struct StreamCaptureGuard<'a> {
        driver: &'static CudaDriver,
        stream: CUstream,
        active: bool,
        _marker: std::marker::PhantomData<&'a ()>,
    }
    impl<'a> StreamCaptureGuard<'a> {
        fn finish(mut self) -> (CUresult, OwnedCuGraph) {
            self.active = false;
            let mut graph: CUgraph = std::ptr::null_mut();
            // SAFETY: Always end stream capture on the active capturing stream.
            let end_rc = unsafe { (self.driver.cuStreamEndCapture)(self.stream, &mut graph) };
            (
                end_rc,
                OwnedCuGraph {
                    driver: self.driver,
                    raw: graph,
                },
            )
        }
    }
    impl Drop for StreamCaptureGuard<'_> {
        fn drop(&mut self) {
            if self.active {
                let mut graph: CUgraph = std::ptr::null_mut();
                // SAFETY: End stream capture on unwind so `stream` never stays stuck capturing.
                let _ = unsafe { (self.driver.cuStreamEndCapture)(self.stream, &mut graph) };
                let _owned = OwnedCuGraph {
                    driver: self.driver,
                    raw: graph,
                };
            }
        }
    }

    let ctx = stream.context();
    let driver = ctx.driver();
    let (emit_res, end_rc, graph) = {
        let _capture_guard = ctx.lock_graph_capture();
        let _cupti_capture_flag = GraphCaptureFlagGuard::enter();
        ctx.bind_current()?;

        // SAFETY: Beginning thread-local stream capture on non-blocking `stream`.
        let rc = unsafe {
            (driver.cuStreamBeginCapture)(stream.raw(), CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        };
        driver.check(rc, "cuStreamBeginCapture")?;
        let capture = StreamCaptureGuard {
            driver,
            stream: stream.raw(),
            active: true,
            _marker: std::marker::PhantomData,
        };

        let emit_res = emit_fn();
        let (end_rc, graph) = capture.finish();
        (emit_res, end_rc, graph)
    };

    let _lifecycle = ctx.lock_context_lifecycle();
    emit_res?;
    driver.check(end_rc, "cuStreamEndCapture")?;

    let mut exec: CUgraphExec = std::ptr::null_mut();
    // SAFETY: `graph.raw` is a valid captured `CUgraph` returned by `cuStreamEndCapture`.
    let inst_rc = unsafe { (driver.cuGraphInstantiateWithFlags)(&mut exec, graph.raw, 0) };
    drop(graph);
    driver.check(inst_rc, "cuGraphInstantiateWithFlags")?;

    Ok(CudaGraphExec {
        ctx: Arc::clone(ctx),
        exec,
    })
}
