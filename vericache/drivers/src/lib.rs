//! Verified driver gate and pure-Rust FFI drivers for VeriCache.
#![cfg_attr(
    not(verus_only),
    allow(
        unused_variables,
        unused_imports,
        unused_mut,
        dead_code,
        non_shorthand_field_patterns,
    )
)]

pub mod sys;

pub use sys::bootstrap_ffi::{
    try_bootstrap_node, try_bootstrap_process, DmaKeepAlive, NodeBootstrap,
};
pub use sys::cuda_ffi::{
    CudaCtx, CudaDeviceSlab, CudaEvent, CudaHostRegistration, CudaStream, DeviceAddr,
    ExternalDeviceSlab, ExternalStream, GdrWritesOrdering,
};
pub use sys::host_ffi::{ExternalHostSlab, HostAddr, HostSlab, HOST_PAGE_ALIGN};
pub use sys::nvme_ffi::{DirectFile, UringHandle, DIRECT_IO_ALIGNMENT};
pub use sys::rdma_ffi::{
    ControlFrame, GrantCapFrame, QpEndpointFrame, RdmaCompletion, RdmaCq, RdmaDevice,
    RdmaDeviceCaps, RdmaMr, RdmaMw, RdmaPd, RdmaPortInfo, RdmaQp, ReleaseCapFrame,
    RevokeFenceFrame, TcpChannel, WrKind,
};
pub use sys::DriverError;
