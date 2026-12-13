//! Pure-Rust runtime-loaded `libibverbs.so.1` FFI (zero C shims, zero build-time `ibverbs` linkage)
//! plus strictly non-blocking CRC32-framed `TcpChannel` for QP bootstrap and capability control frames.
use super::bootstrap_ffi::DmaKeepAlive;
use super::cuda_ffi::CudaDeviceSlab;
use super::host_ffi::HostSlab;
use super::DriverError;
use std::ffi::{c_char, c_void, CStr};
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Arc;
use vstd::prelude::*;

pub const IBV_DEVICE_MEM_WINDOW_TYPE_2B: u32 = 0x0100_0000;
pub const IBV_LINK_LAYER_ETHERNET: u8 = 2;
pub const IBV_PORT_ACTIVE: u32 = 4;
pub const IBV_GID_TYPE_ROCE_V2: u32 = 2;
pub const IBV_ACCESS_LOCAL_WRITE: u32 = 1 << 0;
pub const IBV_ACCESS_REMOTE_WRITE: u32 = 1 << 1;
pub const IBV_ACCESS_REMOTE_READ: u32 = 1 << 2;
pub const IBV_ACCESS_MW_BIND: u32 = 1 << 4;
pub const IBV_MW_TYPE_2: u32 = 2;
pub const IBV_QPT_RC: u32 = 2;
pub const IBV_QPS_RESET: u32 = 0;
pub const IBV_QPS_INIT: u32 = 1;
pub const IBV_QPS_RTR: u32 = 2;
pub const IBV_QPS_RTS: u32 = 3;
pub const IBV_QPS_ERR: u32 = 6;
pub const IBV_QP_STATE: i32 = 1 << 0;
pub const IBV_QP_ACCESS_FLAGS: i32 = 1 << 3;
pub const IBV_QP_PKEY_INDEX: i32 = 1 << 4;
pub const IBV_QP_PORT: i32 = 1 << 5;
pub const IBV_QP_AV: i32 = 1 << 7;
pub const IBV_QP_PATH_MTU: i32 = 1 << 8;
pub const IBV_QP_TIMEOUT: i32 = 1 << 9;
pub const IBV_QP_RETRY_CNT: i32 = 1 << 10;
pub const IBV_QP_RNR_RETRY: i32 = 1 << 11;
pub const IBV_QP_RQ_PSN: i32 = 1 << 12;
pub const IBV_QP_MAX_QP_RD_ATOMIC: i32 = 1 << 13;
pub const IBV_QP_MIN_RNR_TIMER: i32 = 1 << 15;
pub const IBV_QP_SQ_PSN: i32 = 1 << 16;
pub const IBV_QP_MAX_DEST_RD_ATOMIC: i32 = 1 << 17;
pub const IBV_QP_DEST_QPN: i32 = 1 << 20;
pub const IBV_WR_RDMA_WRITE: u32 = 0;
pub const IBV_WR_RDMA_READ: u32 = 4;
pub const IBV_WR_LOCAL_INV: u32 = 7;
pub const IBV_WR_BIND_MW: u32 = 8;
pub const IBV_SEND_FENCE: u32 = 1 << 0;
pub const IBV_SEND_SIGNALED: u32 = 1 << 1;

const MAX_TCP_FRAME_LEN: usize = 32 * 1024 * 1024;
const TCP_READ_CHUNK: usize = 16 * 1024;
const TCP_READ_DRAIN_CAP: usize = 64 * 1024;
const TCP_COMPACT_THRESHOLD: usize = 64 * 1024;
const FRAME_MAGIC: [u8; 4] = *b"VCRD";
const TAG_QP_ENDPOINT: u8 = 1;
const TAG_GRANT_CAP: u8 = 2;
const TAG_RELEASE_CAP: u8 = 3;
const TAG_REVOKE_FENCE: u8 = 4;

// --- Exact x86_64 `libibverbs.so.1` ABI structs (verified against `/usr/include/infiniband/verbs.h`) ---

#[repr(C)]
pub struct IbvPd {
    pub context: *mut IbvContext,
    pub handle: u32,
    pub _pad: u32,
}

#[repr(C)]
pub struct IbvContextOps {
    pub _compat_head: [*mut c_void; 7],
    pub alloc_mw: Option<unsafe extern "C" fn(*mut IbvPd, u32) -> *mut IbvMw>,
    pub bind_mw: Option<unsafe extern "C" fn(*mut IbvQp, *mut IbvMw, *mut IbvMwBind) -> i32>,
    pub dealloc_mw: Option<unsafe extern "C" fn(*mut IbvMw) -> i32>,
    pub _compat_create_cq: *mut c_void,
    pub poll_cq: Option<unsafe extern "C" fn(*mut IbvCq, i32, *mut IbvWc) -> i32>,
    pub _compat_mid: [*mut c_void; 13],
    pub post_send:
        Option<unsafe extern "C" fn(*mut IbvQp, *mut IbvSendWr, *mut *mut IbvSendWr) -> i32>,
    pub post_recv: *mut c_void,
    pub _compat_tail: [*mut c_void; 5],
}

#[repr(C)]
pub struct IbvContext {
    pub device: *mut c_void,
    pub ops: IbvContextOps,
    pub cmd_fd: i32,
    pub async_fd: i32,
    pub num_comp_vectors: i32,
    pub _pad: u32,
    pub mutex: [u64; 5],
    pub abi_compat: *mut c_void,
}

#[repr(C)]
pub struct IbvQp {
    pub context: *mut IbvContext,
    pub qp_context: *mut c_void,
    pub pd: *mut IbvPd,
    pub send_cq: *mut IbvCq,
    pub recv_cq: *mut IbvCq,
    pub srq: *mut c_void,
    pub handle: u32,
    pub qp_num: u32,
    pub state: u32,
    pub qp_type: u32,
    pub _sync_tail: [u64; 12],
}

#[repr(C)]
pub struct IbvCq {
    pub context: *mut IbvContext,
    pub channel: *mut c_void,
    pub cq_context: *mut c_void,
    pub handle: u32,
    pub cqe: i32,
    pub _sync_tail: [u64; 12],
}

#[repr(C)]
pub struct IbvMr {
    pub context: *mut IbvContext,
    pub pd: *mut IbvPd,
    pub addr: *mut c_void,
    pub length: usize,
    pub handle: u32,
    pub lkey: u32,
    pub rkey: u32,
    pub _pad: u32,
}

#[repr(C)]
pub struct IbvMw {
    pub context: *mut IbvContext,
    pub pd: *mut IbvPd,
    pub rkey: u32,
    pub handle: u32,
    pub mw_type: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvMwBindInfo {
    pub mr: *mut IbvMr,
    pub addr: u64,
    pub length: u64,
    pub mw_access_flags: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvMwBind {
    pub wr_id: u64,
    pub send_flags: u32,
    pub _pad: u32,
    pub bind_info: IbvMwBindInfo,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvSendWrRdma {
    pub remote_addr: u64,
    pub rkey: u32,
    pub _pad: [u32; 5],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvSendWrBindMw {
    pub mw: *mut IbvMw,
    pub rkey: u32,
    pub _pad: u32,
    pub bind_info: IbvMwBindInfo,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvSendWr {
    pub wr_id: u64,
    pub next: *mut IbvSendWr,
    pub sg_list: *mut IbvSge,
    pub num_sge: i32,
    pub opcode: u32,
    pub send_flags: u32,
    pub invalidate_rkey: u32,
    pub wr: IbvSendWrRdma,
    pub qp_type_xrc_srqn: u32,
    pub _pad_before_bind: u32,
    pub bind_mw: IbvSendWrBindMw,
}

impl Default for IbvSendWr {
    fn default() -> Self {
        Self {
            wr_id: 0,
            next: ptr::null_mut(),
            sg_list: ptr::null_mut(),
            num_sge: 0,
            opcode: 0,
            send_flags: 0,
            invalidate_rkey: 0,
            wr: IbvSendWrRdma::default(),
            qp_type_xrc_srqn: 0,
            _pad_before_bind: 0,
            bind_mw: IbvSendWrBindMw {
                mw: ptr::null_mut(),
                rkey: 0,
                _pad: 0,
                bind_info: IbvMwBindInfo {
                    mr: ptr::null_mut(),
                    addr: 0,
                    length: 0,
                    mw_access_flags: 0,
                    _pad: 0,
                },
            },
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvWc {
    pub wr_id: u64,
    pub status: u32,
    pub opcode: u32,
    pub vendor_err: u32,
    pub byte_len: u32,
    pub imm_data: u32,
    pub qp_num: u32,
    pub src_qp: u32,
    pub wc_flags: u32,
    pub pkey_index: u16,
    pub slid: u16,
    pub sl: u8,
    pub dlid_path_bits: u8,
    pub _pad: u16,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Default)]
pub struct IbvGid {
    pub raw: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvGidEntry {
    pub gid: IbvGid,
    pub gid_index: u32,
    pub port_num: u32,
    pub gid_type: u32,
    pub ndev_ifindex: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvDeviceAttr {
    pub fw_ver: [u8; 64],
    pub node_guid: u64,
    pub sys_image_guid: u64,
    pub max_mr_size: u64,
    pub page_size_cap: u64,
    pub _ids: [u32; 4],
    pub max_qp_wr: i32,
    pub device_cap_flags: u32,
    pub max_sge: i32,
    pub max_sge_rd: i32,
    pub _limits_a: [i32; 4],
    pub max_qp_rd_atom: i32,
    pub _limits_b: [i32; 2],
    pub max_qp_init_rd_atom: i32,
    pub _limits_c: [i32; 16],
    pub max_pkeys: u16,
    pub local_ca_ack_delay: u8,
    pub phys_port_cnt: u8,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvPortAttr {
    pub state: u32,
    pub max_mtu: u32,
    pub active_mtu: u32,
    pub gid_tbl_len: i32,
    pub port_cap_flags: u32,
    pub max_msg_sz: u32,
    pub bad_pkey_cntr: u32,
    pub qkey_viol_cntr: u32,
    pub pkey_tbl_len: u16,
    pub lid: u16,
    pub sm_lid: u16,
    pub lmc: u8,
    pub max_vl_num: u8,
    pub sm_sl: u8,
    pub subnet_timeout: u8,
    pub init_type_reply: u8,
    pub active_width: u8,
    pub active_speed: u8,
    pub phys_state: u8,
    pub link_layer: u8,
    pub flags: u8,
    pub port_cap_flags2: u16,
    pub _pad: u16,
    pub active_speed_ex: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvQpCap {
    pub max_send_wr: u32,
    pub max_recv_wr: u32,
    pub max_send_sge: u32,
    pub max_recv_sge: u32,
    pub max_inline_data: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvQpInitAttr {
    pub qp_context: *mut c_void,
    pub send_cq: *mut IbvCq,
    pub recv_cq: *mut IbvCq,
    pub srq: *mut c_void,
    pub cap: IbvQpCap,
    pub qp_type: u32,
    pub sq_sig_all: i32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvGlobalRoute {
    pub dgid: IbvGid,
    pub flow_label: u32,
    pub sgid_index: u8,
    pub hop_limit: u8,
    pub traffic_class: u8,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvAhAttr {
    pub grh: IbvGlobalRoute,
    pub dlid: u16,
    pub sl: u8,
    pub src_path_bits: u8,
    pub static_rate: u8,
    pub is_global: u8,
    pub port_num: u8,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvQpAttr {
    pub qp_state: u32,
    pub cur_qp_state: u32,
    pub path_mtu: u32,
    pub path_mig_state: u32,
    pub qkey: u32,
    pub rq_psn: u32,
    pub sq_psn: u32,
    pub dest_qp_num: u32,
    pub qp_access_flags: u32,
    pub cap: IbvQpCap,
    pub ah_attr: IbvAhAttr,
    pub alt_ah_attr: IbvAhAttr,
    pub pkey_index: u16,
    pub alt_pkey_index: u16,
    pub en_sqd_async_notify: u8,
    pub sq_draining: u8,
    pub max_rd_atomic: u8,
    pub max_dest_rd_atomic: u8,
    pub min_rnr_timer: u8,
    pub port_num: u8,
    pub timeout: u8,
    pub retry_cnt: u8,
    pub rnr_retry: u8,
    pub alt_port_num: u8,
    pub alt_timeout: u8,
    pub _pad1: u8,
    pub rate_limit: u32,
    pub _pad2: u32,
}

mod verbs_loader {
    use super::*;
    #[cfg(feature = "rdma")]
    use std::sync::OnceLock;

    pub struct IbvApi {
        pub get_device_list: unsafe extern "C" fn(*mut i32) -> *mut *mut c_void,
        pub free_device_list: unsafe extern "C" fn(*mut *mut c_void),
        pub get_device_name: unsafe extern "C" fn(*mut c_void) -> *const c_char,
        pub open_device: unsafe extern "C" fn(*mut c_void) -> *mut IbvContext,
        pub close_device: unsafe extern "C" fn(*mut IbvContext) -> i32,
        pub query_device: unsafe extern "C" fn(*mut IbvContext, *mut IbvDeviceAttr) -> i32,
        pub query_port: unsafe extern "C" fn(*mut IbvContext, u8, *mut IbvPortAttr) -> i32,
        pub query_gid: unsafe extern "C" fn(*mut IbvContext, u8, i32, *mut IbvGid) -> i32,
        pub query_gid_ex: Option<
            unsafe extern "C" fn(*mut IbvContext, u32, u32, *mut IbvGidEntry, u32, usize) -> i32,
        >,
        pub alloc_pd: unsafe extern "C" fn(*mut IbvContext) -> *mut IbvPd,
        pub dealloc_pd: unsafe extern "C" fn(*mut IbvPd) -> i32,
        pub reg_mr: unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, i32) -> *mut IbvMr,
        pub dereg_mr: unsafe extern "C" fn(*mut IbvMr) -> i32,
        pub create_cq:
            unsafe extern "C" fn(*mut IbvContext, i32, *mut c_void, *mut c_void, i32) -> *mut IbvCq,
        pub destroy_cq: unsafe extern "C" fn(*mut IbvCq) -> i32,
        pub create_qp: unsafe extern "C" fn(*mut IbvPd, *mut IbvQpInitAttr) -> *mut IbvQp,
        pub destroy_qp: unsafe extern "C" fn(*mut IbvQp) -> i32,
        pub modify_qp: unsafe extern "C" fn(*mut IbvQp, *mut IbvQpAttr, i32) -> i32,
    }

    #[cfg(feature = "rdma")]
    static IBV_API: OnceLock<Result<IbvApi, DriverError>> = OnceLock::new();

    #[cfg(feature = "rdma")]
    unsafe fn load_ver<T: Copy>(
        h: *mut c_void,
        sym: &'static [u8],
        ver: &'static [u8],
    ) -> Option<T> {
        // SAFETY: `h` is an open `dlopen` handle and `sym`/`ver` are NUL-terminated static strings.
        let mut p = unsafe { libc::dlvsym(h, sym.as_ptr().cast(), ver.as_ptr().cast()) };
        if p.is_null() {
            // SAFETY: Fallback to unversioned `dlsym` when versioned symbol is absent.
            p = unsafe { libc::dlsym(h, sym.as_ptr().cast()) };
        }
        if p.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy(&p) })
        }
    }

    #[cfg(feature = "rdma")]
    fn load_ibverbs() -> Result<IbvApi, DriverError> {
        // SAFETY: Static NUL-terminated SONAME; `RTLD_LAZY | RTLD_LOCAL` avoids build-time linkage.
        let h = unsafe {
            libc::dlopen(
                c"libibverbs.so.1".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            )
        };
        if h.is_null() {
            return Err(DriverError::DriverUnavailable);
        }
        let v11 = b"IBVERBS_1.1\0";
        // SAFETY: Every symbol name and version tag is NUL-terminated and matches `libibverbs.so.1`.
        unsafe {
            Ok(IbvApi {
                get_device_list: load_ver(h, b"ibv_get_device_list\0", v11)
                    .ok_or(DriverError::NotSupported)?,
                free_device_list: load_ver(h, b"ibv_free_device_list\0", v11)
                    .ok_or(DriverError::NotSupported)?,
                get_device_name: load_ver(h, b"ibv_get_device_name\0", v11)
                    .ok_or(DriverError::NotSupported)?,
                open_device: load_ver(h, b"ibv_open_device\0", v11)
                    .ok_or(DriverError::NotSupported)?,
                close_device: load_ver(h, b"ibv_close_device\0", v11)
                    .ok_or(DriverError::NotSupported)?,
                query_device: load_ver(h, b"ibv_query_device\0", v11)
                    .ok_or(DriverError::NotSupported)?,
                query_port: load_ver(h, b"ibv_query_port\0", v11)
                    .ok_or(DriverError::NotSupported)?,
                query_gid: load_ver(h, b"ibv_query_gid\0", v11).ok_or(DriverError::NotSupported)?,
                query_gid_ex: load_ver(h, b"_ibv_query_gid_ex\0", b"IBVERBS_1.11\0"),
                alloc_pd: load_ver(h, b"ibv_alloc_pd\0", v11).ok_or(DriverError::NotSupported)?,
                dealloc_pd: load_ver(h, b"ibv_dealloc_pd\0", v11)
                    .ok_or(DriverError::NotSupported)?,
                reg_mr: load_ver(h, b"ibv_reg_mr\0", v11).ok_or(DriverError::NotSupported)?,
                dereg_mr: load_ver(h, b"ibv_dereg_mr\0", v11).ok_or(DriverError::NotSupported)?,
                create_cq: load_ver(h, b"ibv_create_cq\0", v11).ok_or(DriverError::NotSupported)?,
                destroy_cq: load_ver(h, b"ibv_destroy_cq\0", v11)
                    .ok_or(DriverError::NotSupported)?,
                create_qp: load_ver(h, b"ibv_create_qp\0", v11).ok_or(DriverError::NotSupported)?,
                destroy_qp: load_ver(h, b"ibv_destroy_qp\0", v11)
                    .ok_or(DriverError::NotSupported)?,
                modify_qp: load_ver(h, b"ibv_modify_qp\0", v11).ok_or(DriverError::NotSupported)?,
            })
        }
    }

    pub fn api() -> Result<&'static IbvApi, DriverError> {
        #[cfg(feature = "rdma")]
        {
            IBV_API.get_or_init(load_ibverbs).as_ref().map_err(|&e| e)
        }
        #[cfg(not(feature = "rdma"))]
        {
            Err(DriverError::FeatureDisabled)
        }
    }

    pub fn last_rdma_err() -> DriverError {
        DriverError::Rdma(
            std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO),
        )
    }

    pub fn check_rc(rc: i32) -> Result<(), DriverError> {
        if rc == 0 {
            Ok(())
        } else {
            Err(DriverError::Rdma(if rc > 0 { rc } else { -rc }))
        }
    }
}

struct RawDevice {
    ctx: AtomicPtr<IbvContext>,
}
// SAFETY: `ibv_context` handles are thread-safe to retain and close across threads.
unsafe impl Send for RawDevice {}
// SAFETY: `ibv_context` supports concurrent child object creation in libibverbs.
unsafe impl Sync for RawDevice {}
impl Drop for RawDevice {
    fn drop(&mut self) {
        let p = self.ctx.swap(ptr::null_mut(), Ordering::AcqRel);
        if !p.is_null() {
            if let Ok(api) = verbs_loader::api() {
                // SAFETY: `p` is an open `ibv_context` closed once on final `Arc` drop.
                let _ = unsafe { (api.close_device)(p) };
            }
        }
    }
}

struct RawPd {
    pd: AtomicPtr<IbvPd>,
    _dev: RdmaDevice,
}
// SAFETY: `ibv_pd` retains `_dev` until after `ibv_dealloc_pd`.
unsafe impl Send for RawPd {}
// SAFETY: `ibv_pd` is thread-safe for concurrent MR/MW/QP registration.
unsafe impl Sync for RawPd {}
impl Drop for RawPd {
    fn drop(&mut self) {
        let p = self.pd.swap(ptr::null_mut(), Ordering::AcqRel);
        if !p.is_null() {
            if let Ok(api) = verbs_loader::api() {
                // SAFETY: `p` is a live `ibv_pd` deallocated before `_dev` drops.
                let _ = unsafe { (api.dealloc_pd)(p) };
            }
        }
    }
}

struct RawMr {
    mr: AtomicPtr<IbvMr>,
    lkey: u32,
    rkey: u32,
    _pd: RdmaPd,
    _keep_alive: Option<DmaKeepAlive>,
}
// SAFETY: `ibv_mr` retains `_pd` and `_keep_alive` until after `ibv_dereg_mr`.
unsafe impl Send for RawMr {}
// SAFETY: `&RawMr` exposes only immutable keys and atomic teardown state.
unsafe impl Sync for RawMr {}
impl Drop for RawMr {
    fn drop(&mut self) {
        let p = self.mr.swap(ptr::null_mut(), Ordering::AcqRel);
        if !p.is_null() {
            if let Ok(api) = verbs_loader::api() {
                // SAFETY: `p` is deregistered before `_keep_alive` and `_pd` drop.
                let _ = unsafe { (api.dereg_mr)(p) };
            }
        }
    }
}

struct RawMw {
    mw: AtomicPtr<IbvMw>,
    rkey: u32,
    _pd: RdmaPd,
}
// SAFETY: `ibv_mw` retains `_pd` until after `dealloc_mw`.
unsafe impl Send for RawMw {}
// SAFETY: `&RawMw` exposes only immutable metadata and atomic teardown state.
unsafe impl Sync for RawMw {}
impl Drop for RawMw {
    fn drop(&mut self) {
        let p = self.mw.swap(ptr::null_mut(), Ordering::AcqRel);
        if !p.is_null() {
            // SAFETY: `p` is a live `ibv_mw`; `context->ops.dealloc_mw` matches `ibv_dealloc_mw`.
            unsafe {
                if let Some(f) = (*(*p).context).ops.dealloc_mw {
                    let _ = f(p);
                }
            }
        }
    }
}

struct RawCq {
    cq: AtomicPtr<IbvCq>,
    _dev: RdmaDevice,
}
// SAFETY: `ibv_cq` retains `_dev` until after `ibv_destroy_cq`.
unsafe impl Send for RawCq {}
// SAFETY: `ibv_cq` is synchronized by caller ownership / provider locks.
unsafe impl Sync for RawCq {}
impl Drop for RawCq {
    fn drop(&mut self) {
        let p = self.cq.swap(ptr::null_mut(), Ordering::AcqRel);
        if !p.is_null() {
            if let Ok(api) = verbs_loader::api() {
                // SAFETY: `p` is destroyed before `_dev` drops.
                let _ = unsafe { (api.destroy_cq)(p) };
            }
        }
    }
}

struct RawQp {
    qp: AtomicPtr<IbvQp>,
    qpn: u32,
    _pd: RdmaPd,
    _cq: RdmaCq,
}
// SAFETY: `ibv_qp` retains `_pd` and `_cq` until after `ibv_destroy_qp`.
unsafe impl Send for RawQp {}
// SAFETY: `&RawQp` exposes only immutable QPN and atomic teardown state.
unsafe impl Sync for RawQp {}
impl Drop for RawQp {
    fn drop(&mut self) {
        let p = self.qp.swap(ptr::null_mut(), Ordering::AcqRel);
        if !p.is_null() {
            if let Ok(api) = verbs_loader::api() {
                // SAFETY: `p` is destroyed before `_pd` and `_cq` drop.
                let _ = unsafe { (api.destroy_qp)(p) };
            }
        }
    }
}

impl Clone for RdmaDevice {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}
impl Clone for RdmaPd {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}
impl Clone for RdmaMr {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}
impl Clone for RdmaMw {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}
impl Clone for RdmaCq {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}
impl Clone for RdmaQp {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl TcpChannel {
    /// Wrap a TCP connection in strictly non-blocking mode (`TCP_NODELAY`, zero sleep/spin).
    pub fn new(stream: TcpStream) -> Result<Self, DriverError> {
        stream
            .set_nodelay(true)
            .map_err(|e| DriverError::from_errno(e.raw_os_error().unwrap_or(5)))?;
        stream
            .set_nonblocking(true)
            .map_err(|e| DriverError::from_errno(e.raw_os_error().unwrap_or(5)))?;
        Ok(Self {
            stream,
            rx_buf: Vec::with_capacity(TCP_READ_CHUNK),
            rx_head: 0,
            tx_buf: Vec::with_capacity(256),
            tx_head: 0,
            peer_eof: false,
        })
    }
}

/// Standard IEEE 802.3 CRC32 (polynomial `0xedb8_8320`).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

fn post_send_one(qp: &RdmaQp, wr: &mut IbvSendWr) -> Result<(), DriverError> {
    let _ = verbs_loader::api()?;
    let raw_qp = qp.inner.qp.load(Ordering::Acquire);
    if raw_qp.is_null() {
        return Err(DriverError::Closed);
    }
    // SAFETY: `raw_qp` is live; `context->ops.post_send` matches `ibv_post_send`.
    let post_fn = unsafe { (*(*raw_qp).context).ops.post_send }.ok_or(DriverError::NotSupported)?;
    let mut bad: *mut IbvSendWr = ptr::null_mut();
    // SAFETY: `wr` is a single-element WR chain (`wr.next == null`).
    verbs_loader::check_rc(unsafe { post_fn(raw_qp, wr as *mut IbvSendWr, &mut bad) })
}

verus! {

/// Successful RDMA work completion status (`IBV_WC_SUCCESS = 0`).
pub const IBV_WC_SUCCESS: u32 = 0;

/// Maximum 62-bit caller cookie that fits inline alongside the 2-bit `WrKind` tag.
pub const MAX_INLINE_WR_COOKIE: u64 = u64::MAX >> 2;

/// Exact Linux `struct ibv_sge` (16 bytes, 8-byte aligned) for scatter-gather RDMA ops.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IbvSge {
    pub addr: u64,
    pub length: u32,
    pub lkey: u32,
}

/// Two-bit inline work-request tag stored in the low bits of `ibv_send_wr.wr_id`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WrKind {
    Data = 0,
    BindMw = 1,
    LocalInv = 2,
}

/// Decoded RDMA work completion entry returned by `poll_cq_batch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RdmaCompletion {
    pub cookie_id: u64,
    pub status: u32,
    pub kind: WrKind,
}

impl Default for RdmaCompletion {
    #[verifier::external_body]
    fn default() -> Self {
        Self { cookie_id: 0, status: 0, kind: WrKind::Data }
    }
}

/// Pack a 62-bit caller cookie and 2-bit `WrKind` inline into `wr_id` (zero heap allocation).
#[verifier::external_body]
pub fn pack_wr_cookie(cookie_id: u64, kind: WrKind) -> (r: Result<u64, DriverError>)
    ensures
        cookie_id <= MAX_INLINE_WR_COOKIE <==> r is Ok,
{
    if cookie_id > MAX_INLINE_WR_COOKIE {
        return Err(DriverError::InvalidArgument);
    }
    Ok((cookie_id << 2) | (kind as u64))
}

/// Decode a 62-bit inline `wr_id` back into `(cookie_id, WrKind)`.
#[verifier::external_body]
pub fn unpack_wr_cookie(wr_id: u64) -> (u64, WrKind) {
    let kind = match wr_id & 0x3 {
        0 => WrKind::Data,
        1 => WrKind::BindMw,
        _ => WrKind::LocalInv,
    };
    (wr_id >> 2, kind)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RdmaDeviceCaps {
    pub supports_type2b: bool,
    pub max_qp_wr: u32,
    pub max_sge: u32,
    pub max_sge_rd: u32,
    pub max_qp_rd_atom: u8,
    pub max_qp_init_rd_atom: u8,
    pub phys_port_cnt: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RdmaPortInfo {
    pub lid: u16,
    pub active_mtu: u8,
    pub state: u8,
    pub is_active: bool,
    pub is_ethernet: bool,
}

#[verifier::external_body]
pub struct RdmaDevice {
    inner: Arc<RawDevice>,
}

#[verifier::external_body]
pub struct RdmaPd {
    inner: Arc<RawPd>,
}

#[verifier::external_body]
pub struct RdmaMr {
    inner: Arc<RawMr>,
}

#[verifier::external_body]
pub struct RdmaMw {
    inner: Arc<RawMw>,
}

#[verifier::external_body]
pub struct RdmaCq {
    inner: Arc<RawCq>,
}

#[verifier::external_body]
pub struct RdmaQp {
    inner: Arc<RawQp>,
}

impl RdmaMr {
    #[verifier::external_body]
    pub fn lkey(&self) -> u32 {
        self.inner.lkey
    }

    #[verifier::external_body]
    pub fn rkey(&self) -> u32 {
        self.inner.rkey
    }
}

impl RdmaMw {
    #[verifier::external_body]
    pub fn rkey(&self) -> u32 {
        self.inner.rkey
    }
}

impl RdmaQp {
    #[verifier::external_body]
    pub fn qpn(&self) -> u32 {
        self.inner.qpn
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QpEndpointFrame {
    pub node_id: u64,
    pub qpn: u32,
    pub psn: u32,
    pub lid: u16,
    pub mtu: u8,
    pub max_rd_atomic: u8,
    pub is_global: bool,
    pub gid: [u8; 16],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrantCapFrame {
    pub grant_tag: u64,
    pub slot_id: u64,
    pub remote_addr: u64,
    pub byte_len: u64,
    pub rkey: u32,
    pub writable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReleaseCapFrame {
    pub grant_tag: u64,
    pub slot_id: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RevokeFenceFrame {
    pub grant_tag: u64,
    pub fence_seq: u64,
    pub rkey: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlFrame {
    QpEndpoint(QpEndpointFrame),
    GrantCap(GrantCapFrame),
    ReleaseCap(ReleaseCapFrame),
    RevokeFence(RevokeFenceFrame),
}

impl ControlFrame {
    #[verifier::external_body]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(48);
        out.extend_from_slice(&FRAME_MAGIC);
        match *self {
            Self::QpEndpoint(f) => {
                out.push(TAG_QP_ENDPOINT);
                out.extend_from_slice(&f.node_id.to_le_bytes());
                out.extend_from_slice(&f.qpn.to_le_bytes());
                out.extend_from_slice(&f.psn.to_le_bytes());
                out.extend_from_slice(&f.lid.to_le_bytes());
                out.extend_from_slice(&[f.mtu, f.max_rd_atomic, u8::from(f.is_global)]);
                out.extend_from_slice(&f.gid);
            },
            Self::GrantCap(f) => {
                out.push(TAG_GRANT_CAP);
                out.extend_from_slice(&f.grant_tag.to_le_bytes());
                out.extend_from_slice(&f.slot_id.to_le_bytes());
                out.extend_from_slice(&f.remote_addr.to_le_bytes());
                out.extend_from_slice(&f.byte_len.to_le_bytes());
                out.extend_from_slice(&f.rkey.to_le_bytes());
                out.push(u8::from(f.writable));
            },
            Self::ReleaseCap(f) => {
                out.push(TAG_RELEASE_CAP);
                out.extend_from_slice(&f.grant_tag.to_le_bytes());
                out.extend_from_slice(&f.slot_id.to_le_bytes());
            },
            Self::RevokeFence(f) => {
                out.push(TAG_REVOKE_FENCE);
                out.extend_from_slice(&f.grant_tag.to_le_bytes());
                out.extend_from_slice(&f.fence_seq.to_le_bytes());
                out.extend_from_slice(&f.rkey.to_le_bytes());
            },
        }
        out
    }

    #[verifier::external_body]
    pub fn decode(bytes: &[u8]) -> Result<Self, DriverError> {
        if bytes.len() < 5 || bytes[..4] != FRAME_MAGIC {
            return Err(DriverError::Protocol);
        }
        let b = &bytes[5..];
        let u64_at = |o: usize| -> Result<u64, DriverError>
            {
                Ok(
                    u64::from_le_bytes(
                        b.get(o..o + 8).ok_or(DriverError::Protocol)?.try_into().map_err(
                            |_| DriverError::Protocol,
                        )?,
                    ),
                )
            };
        let u32_at = |o: usize| -> Result<u32, DriverError>
            {
                Ok(
                    u32::from_le_bytes(
                        b.get(o..o + 4).ok_or(DriverError::Protocol)?.try_into().map_err(
                            |_| DriverError::Protocol,
                        )?,
                    ),
                )
            };
        let u16_at = |o: usize| -> Result<u16, DriverError>
            {
                Ok(
                    u16::from_le_bytes(
                        b.get(o..o + 2).ok_or(DriverError::Protocol)?.try_into().map_err(
                            |_| DriverError::Protocol,
                        )?,
                    ),
                )
            };
        match bytes[4] {
            TAG_QP_ENDPOINT if b.len() == 37 => {
                let mut gid = [0u8;16];
                gid.copy_from_slice(&b[21..37]);
                Ok(
                    Self::QpEndpoint(
                        QpEndpointFrame {
                            node_id: u64_at(0)?,
                            qpn: u32_at(8)?,
                            psn: u32_at(12)?,
                            lid: u16_at(16)?,
                            mtu: b[18],
                            max_rd_atomic: b[19],
                            is_global: b[20] != 0,
                            gid,
                        },
                    ),
                )
            },
            TAG_GRANT_CAP if b.len() == 37 => Ok(
                Self::GrantCap(
                    GrantCapFrame {
                        grant_tag: u64_at(0)?,
                        slot_id: u64_at(8)?,
                        remote_addr: u64_at(16)?,
                        byte_len: u64_at(24)?,
                        rkey: u32_at(32)?,
                        writable: b[36] != 0,
                    },
                ),
            ),
            TAG_RELEASE_CAP if b.len() == 16 => Ok(
                Self::ReleaseCap(ReleaseCapFrame { grant_tag: u64_at(0)?, slot_id: u64_at(8)? }),
            ),
            TAG_REVOKE_FENCE if b.len() == 20 => Ok(
                Self::RevokeFence(
                    RevokeFenceFrame {
                        grant_tag: u64_at(0)?,
                        fence_seq: u64_at(8)?,
                        rkey: u32_at(16)?,
                    },
                ),
            ),
            _ => Err(DriverError::Protocol),
        }
    }
}

/// Strictly non-blocking CRC32-framed TCP control channel with partial-read/write buffers.
#[verifier::external_body]
pub struct TcpChannel {
    stream: TcpStream,
    rx_buf: Vec<u8>,
    rx_head: usize,
    tx_buf: Vec<u8>,
    tx_head: usize,
    peer_eof: bool,
}

impl TcpChannel {
    #[verifier::external_body]
    pub fn has_pending_tx(&self) -> bool {
        self.tx_head < self.tx_buf.len()
    }

    #[verifier::external_body]
    pub fn enqueue_frame(&mut self, payload: &[u8]) -> Result<bool, DriverError> {
        if payload.len() > MAX_TCP_FRAME_LEN {
            return Err(DriverError::InvalidArgument);
        }
        let crc = crc32_ieee(payload);
        self.tx_buf.reserve(4 + payload.len() + 4);
        self.tx_buf.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        self.tx_buf.extend_from_slice(payload);
        self.tx_buf.extend_from_slice(&crc.to_le_bytes());
        self.flush_tx()
    }

    #[verifier::external_body]
    pub fn flush_tx(&mut self) -> Result<bool, DriverError> {
        while self.tx_head < self.tx_buf.len() {
            match self.stream.write(&self.tx_buf[self.tx_head..]) {
                Ok(0) => return Err(DriverError::Closed),
                Ok(n) => self.tx_head += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if self.tx_head >= TCP_COMPACT_THRESHOLD && self.tx_head * 2
                        >= self.tx_buf.len() {
                        self.tx_buf.drain(..self.tx_head);
                        self.tx_head = 0;
                    }
                    return Ok(false);
                },
                Err(e) => return Err(DriverError::from_errno(e.raw_os_error().unwrap_or(5))),
            }
        }
        self.tx_buf.clear();
        self.tx_head = 0;
        Ok(true)
    }

    #[verifier::external_body]
    pub fn try_recv_frame(&mut self) -> Result<Option<Vec<u8>>, DriverError> {
        if let Some(frame) = Self::extract_frame(&mut self.rx_buf, &mut self.rx_head)? {
            return Ok(Some(frame));
        }
        let (mut tmp, mut drained) = ([0u8;TCP_READ_CHUNK], 0usize);
        while !self.peer_eof && drained < TCP_READ_DRAIN_CAP {
            match self.stream.read(&mut tmp) {
                Ok(0) => {
                    self.peer_eof = true;
                    break;
                },
                Ok(k) => {
                    self.rx_buf.extend_from_slice(&tmp[..k]);
                    drained += k;
                    if k < tmp.len() {
                        break;
                    }
                },
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(DriverError::from_errno(e.raw_os_error().unwrap_or(5))),
            }
        }
        if let Some(frame) = Self::extract_frame(&mut self.rx_buf, &mut self.rx_head)? {
            return Ok(Some(frame));
        }
        if self.peer_eof {
            return Err(
                if self.rx_buf.len() > self.rx_head {
                    DriverError::Protocol
                } else {
                    DriverError::Closed
                },
            );
        }
        Ok(None)
    }

    #[verifier::external_body]
    fn extract_frame(buf: &mut Vec<u8>, head: &mut usize) -> Result<Option<Vec<u8>>, DriverError> {
        let avail = buf.len() - *head;
        if avail < 4 {
            return Ok(None);
        }
        let n = u32::from_be_bytes(
            [buf[*head], buf[*head + 1], buf[*head + 2], buf[*head + 3]],
        ) as usize;
        if n > MAX_TCP_FRAME_LEN {
            return Err(DriverError::Protocol);
        }
        let total = 4 + n + 4;
        if avail < total {
            return Ok(None);
        }
        let (ps, pe) = (*head + 4, *head + 4 + n);
        let ok = crc32_ieee(&buf[ps..pe]) == u32::from_le_bytes(
            [buf[pe], buf[pe + 1], buf[pe + 2], buf[pe + 3]],
        );
        let payload = if ok {
            Some(buf[ps..pe].to_vec())
        } else {
            None
        };
        *head += total;
        if *head == buf.len() {
            buf.clear();
            *head = 0;
        } else if *head >= TCP_COMPACT_THRESHOLD && *head * 2 >= buf.len() {
            buf.drain(..*head);
            *head = 0;
        }
        payload.map(Some).ok_or(DriverError::Protocol)
    }

    #[verifier::external_body]
    pub fn send_control(&mut self, frame: &ControlFrame) -> Result<bool, DriverError> {
        self.enqueue_frame(&frame.encode())
    }

    #[verifier::external_body]
    pub fn try_recv_control(&mut self) -> Result<Option<ControlFrame>, DriverError> {
        match self.try_recv_frame()? {
            Some(b) => Ok(Some(ControlFrame::decode(&b)?)),
            None => Ok(None),
        }
    }
}

#[verifier::external_body]
pub fn open_device(name: Option<&str>) -> Result<RdmaDevice, DriverError> {
    let api = verbs_loader::api()?;
    let mut count = 0i32;
    // SAFETY: `count` is a valid out-pointer; `list` is freed below via `ibv_free_device_list`.
    let list = unsafe { (api.get_device_list)(&mut count) };
    if list.is_null() {
        return Err(verbs_loader::last_rdma_err());
    }
    let mut chosen: *mut c_void = ptr::null_mut();
    for i in 0..count.max(0) as usize {
        // SAFETY: `i < count` within the NULL-terminated device list.
        let dev = unsafe { *list.add(i) };
        if dev.is_null() {
            break;
        }
        match name {
            None => {
                chosen = dev;
                break;
            },
            Some(want) => {
                // SAFETY: `ibv_get_device_name` returns a NUL-terminated C string valid while `list` is live.
                let p = unsafe { (api.get_device_name)(dev) };
                if !p.is_null() && unsafe { CStr::from_ptr(p) }.to_str().ok() == Some(want) {
                    chosen = dev;
                    break;
                }
            },
        }
    }
    let res = if chosen.is_null() {
        Err(DriverError::NotFound)
    } else {
        // SAFETY: `chosen` is a live `ibv_device *` inside `list`.
        let ctx = unsafe { (api.open_device)(chosen) };
        if ctx.is_null() {
            Err(verbs_loader::last_rdma_err())
        } else {
            Ok(RdmaDevice { inner: Arc::new(RawDevice { ctx: AtomicPtr::new(ctx) }) })
        }
    };
    // SAFETY: Matches the `ibv_get_device_list` call above.
    unsafe { (api.free_device_list)(list) };
    res
}

#[verifier::external_body]
pub fn query_device_caps(dev: &RdmaDevice) -> Result<RdmaDeviceCaps, DriverError> {
    let api = verbs_loader::api()?;
    let ctx = dev.inner.ctx.load(Ordering::Acquire);
    if ctx.is_null() {
        return Err(DriverError::Closed);
    }
    // SAFETY: Zeroed `IbvDeviceAttr` populated by `ibv_query_device`.

    let mut attr: IbvDeviceAttr = unsafe { std::mem::zeroed() };
    // SAFETY: `ctx` is an open `ibv_context` and `attr` is a valid out-pointer.
    verbs_loader::check_rc(unsafe { (api.query_device)(ctx, &mut attr) })?;
    let max_sge = attr.max_sge.max(0) as u32;
    Ok(
        RdmaDeviceCaps {
            supports_type2b: (attr.device_cap_flags & IBV_DEVICE_MEM_WINDOW_TYPE_2B) != 0,
            max_qp_wr: attr.max_qp_wr.max(0) as u32,
            max_sge,
            max_sge_rd: if attr.max_sge_rd > 0 {
                attr.max_sge_rd as u32
            } else {
                max_sge
            },
            max_qp_rd_atom: attr.max_qp_rd_atom.clamp(0, 255) as u8,
            max_qp_init_rd_atom: attr.max_qp_init_rd_atom.clamp(0, 255) as u8,
            phys_port_cnt: attr.phys_port_cnt,
        },
    )
}

#[verifier::external_body]
pub fn query_port(dev: &RdmaDevice, port: u8) -> Result<RdmaPortInfo, DriverError> {
    let api = verbs_loader::api()?;
    let ctx = dev.inner.ctx.load(Ordering::Acquire);
    if ctx.is_null() {
        return Err(DriverError::Closed);
    }
    let mut attr = IbvPortAttr::default();
    // SAFETY: `ctx` is an open `ibv_context` and `attr` covers `struct ibv_port_attr`.
    verbs_loader::check_rc(unsafe { (api.query_port)(ctx, port, &mut attr) })?;
    Ok(
        RdmaPortInfo {
            lid: attr.lid,
            active_mtu: attr.active_mtu as u8,
            state: attr.state as u8,
            is_active: attr.state == IBV_PORT_ACTIVE,
            is_ethernet: attr.link_layer == IBV_LINK_LAYER_ETHERNET,
        },
    )
}

#[verifier::external_body]
pub fn query_roce_v2_gid(dev: &RdmaDevice, port: u8, gid_index: u32) -> Result<
    [u8; 16],
    DriverError,
> {
    let api = verbs_loader::api()?;
    let ctx = dev.inner.ctx.load(Ordering::Acquire);
    if ctx.is_null() {
        return Err(DriverError::Closed);
    }
    if let Some(qex) = api.query_gid_ex {
        let mut entry = IbvGidEntry::default();
        // SAFETY: `ctx` is open and `entry` matches `sizeof(struct ibv_gid_entry)`.
        let rc = unsafe {
            qex(ctx, port as u32, gid_index, &mut entry, 0, std::mem::size_of::<IbvGidEntry>())
        };
        if rc == 0 {
            return if entry.gid_type == IBV_GID_TYPE_ROCE_V2 {
                Ok(entry.gid.raw)
            } else {
                Err(DriverError::InvalidArgument)
            };
        }
        let err = if rc < 0 {
            std::io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO)
        } else {
            rc
        };
        if err != libc::EOPNOTSUPP && err != libc::ENOSYS {
            return Err(DriverError::Rdma(err));
        }
    }
    let idx = i32::try_from(gid_index).map_err(|_| DriverError::InvalidArgument)?;
    let mut gid = IbvGid::default();
    // SAFETY: `ctx` is open and `gid` is a valid 16-byte `union ibv_gid`.
    verbs_loader::check_rc(unsafe { (api.query_gid)(ctx, port, idx, &mut gid) })?;
    Ok(gid.raw)
}

#[verifier::external_body]
pub fn alloc_pd(dev: &RdmaDevice) -> Result<RdmaPd, DriverError> {
    let api = verbs_loader::api()?;
    let ctx = dev.inner.ctx.load(Ordering::Acquire);
    if ctx.is_null() {
        return Err(DriverError::Closed);
    }
    // SAFETY: `ctx` is an open `ibv_context`.

    let pd = unsafe { (api.alloc_pd)(ctx) };
    if pd.is_null() {
        return Err(verbs_loader::last_rdma_err());
    }
    Ok(RdmaPd { inner: Arc::new(RawPd { pd: AtomicPtr::new(pd), _dev: dev.clone() }) })
}

#[verifier::external_body]
pub fn dealloc_pd(pd: RdmaPd) -> Result<(), DriverError> {
    let api = verbs_loader::api()?;
    let inner = Arc::try_unwrap(pd.inner).map_err(|_| DriverError::Busy)?;
    let raw = inner.pd.swap(ptr::null_mut(), Ordering::AcqRel);
    // SAFETY: `raw` is exclusively owned by this final reference.
    if !raw.is_null() {
        verbs_loader::check_rc(unsafe { (api.dealloc_pd)(raw) })?;
    }
    Ok(())
}

/// Register `[addr, addr + len)` with `pd`, retaining `keep_alive` until after `ibv_dereg_mr`.
///
/// # Safety
/// `[addr, addr + len)` must remain valid mapped host or device memory until `keep_alive` drops.
#[verifier::external_body]
pub unsafe fn reg_mr(
    pd: &RdmaPd,
    addr: *mut u8,
    len: usize,
    local_write: bool,
    mw_bind: bool,
    keep_alive: Option<DmaKeepAlive>,
) -> Result<RdmaMr, DriverError> {
    let api = verbs_loader::api()?;
    if addr.is_null() || len == 0 {
        return Err(DriverError::InvalidArgument);
    }
    let raw_pd = pd.inner.pd.load(Ordering::Acquire);
    if raw_pd.is_null() {
        return Err(DriverError::Closed);
    }
    let access = (if local_write {
        IBV_ACCESS_LOCAL_WRITE
    } else {
        0
    }) | (if mw_bind {
        IBV_ACCESS_MW_BIND
    } else {
        0
    });
    // SAFETY: `raw_pd` is live and `addr..addr+len` is pinned by `keep_alive` until dereg.
    let mr = unsafe { (api.reg_mr)(raw_pd, addr.cast(), len, access as i32) };
    if mr.is_null() {
        return Err(verbs_loader::last_rdma_err());
    }
    // SAFETY: `mr` is a valid newly registered `ibv_mr`.

    let (lkey, rkey) = unsafe { ((*mr).lkey, (*mr).rkey) };
    Ok(
        RdmaMr {
            inner: Arc::new(
                RawMr {
                    mr: AtomicPtr::new(mr),
                    lkey,
                    rkey,
                    _pd: pd.clone(),
                    _keep_alive: keep_alive,
                },
            ),
        },
    )
}

/// Safe bounds-checked MR registration over a `HostSlab`, pinning its `DmaKeepAlive`.
#[verifier::external_body]
pub fn reg_host_mr(pd: &RdmaPd, slab: &HostSlab, local_write: bool, mw_bind: bool) -> Result<
    RdmaMr,
    DriverError,
> {
    if local_write && slab.is_read_only() {
        return Err(DriverError::InvalidArgument);
    }
    // SAFETY: `slab` is live and pinned via `slab.keep_alive()` until after `ibv_dereg_mr`.

    unsafe {
        reg_mr(
            pd,
            slab.as_ptr().cast_mut(),
            slab.byte_len(),
            local_write,
            mw_bind,
            Some(slab.keep_alive()),
        )
    }
}

/// Safe bounds-checked MR registration over a `CudaDeviceSlab`, pinning its `DmaKeepAlive`.
#[verifier::external_body]
pub fn reg_device_mr(
    pd: &RdmaPd,
    slab: &CudaDeviceSlab,
    local_write: bool,
    mw_bind: bool,
) -> Result<RdmaMr, DriverError> {
    let base = slab.base_addr()?.get() as usize;
    // SAFETY: `slab` device memory is live and pinned via `slab.keep_alive()` until dereg.
    unsafe {
        reg_mr(
            pd,
            ptr::without_provenance_mut(base),
            slab.byte_len(),
            local_write,
            mw_bind,
            Some(slab.keep_alive()),
        )
    }
}

#[verifier::external_body]
pub fn dereg_mr(mr: RdmaMr) -> Result<(), DriverError> {
    let api = verbs_loader::api()?;
    let inner = Arc::try_unwrap(mr.inner).map_err(|_| DriverError::Busy)?;
    let raw = inner.mr.swap(ptr::null_mut(), Ordering::AcqRel);
    // SAFETY: `raw` is exclusively owned; `_keep_alive` drops only after dereg completes.
    if !raw.is_null() {
        verbs_loader::check_rc(unsafe { (api.dereg_mr)(raw) })?;
    }
    Ok(())
}

#[verifier::external_body]
pub fn alloc_mw_type2(pd: &RdmaPd) -> Result<RdmaMw, DriverError> {
    let _ = verbs_loader::api()?;
    let raw_pd = pd.inner.pd.load(Ordering::Acquire);
    if raw_pd.is_null() {
        return Err(DriverError::Closed);
    }
    // SAFETY: `raw_pd` is live; `pd->context->ops.alloc_mw` matches `ibv_alloc_mw`.

    let alloc_fn = unsafe { (*(*raw_pd).context).ops.alloc_mw }.ok_or(DriverError::NotSupported)?;
    // SAFETY: Request Type-2 memory window on `raw_pd`.
    let mw = unsafe { alloc_fn(raw_pd, IBV_MW_TYPE_2) };
    if mw.is_null() {
        return Err(verbs_loader::last_rdma_err());
    }
    // SAFETY: `mw` is a valid newly allocated `ibv_mw`.

    let raw_rkey = unsafe { (*mw).rkey };
    let rkey = (raw_rkey & !0xffu32) | ((raw_rkey.wrapping_add(1)) & 0xffu32);
    Ok(RdmaMw { inner: Arc::new(RawMw { mw: AtomicPtr::new(mw), rkey, _pd: pd.clone() }) })
}

#[verifier::external_body]
pub fn dealloc_mw(mw: RdmaMw) -> Result<(), DriverError> {
    let _ = verbs_loader::api()?;
    let inner = Arc::try_unwrap(mw.inner).map_err(|_| DriverError::Busy)?;
    let raw = inner.mw.swap(ptr::null_mut(), Ordering::AcqRel);
    if !raw.is_null() {
        // SAFETY: `raw` is exclusively owned; `mw->context->ops.dealloc_mw` matches `ibv_dealloc_mw`.
        let f = unsafe { (*(*raw).context).ops.dealloc_mw }.ok_or(DriverError::NotSupported)?;
        verbs_loader::check_rc(unsafe { f(raw) })?;
    }
    Ok(())
}

#[verifier::external_body]
pub fn create_cq(dev: &RdmaDevice, depth: i32) -> Result<RdmaCq, DriverError> {
    let api = verbs_loader::api()?;
    if depth <= 0 {
        return Err(DriverError::InvalidArgument);
    }
    let ctx = dev.inner.ctx.load(Ordering::Acquire);
    if ctx.is_null() {
        return Err(DriverError::Closed);
    }
    // SAFETY: `ctx` is an open `ibv_context`.

    let cq = unsafe { (api.create_cq)(ctx, depth, ptr::null_mut(), ptr::null_mut(), 0) };
    if cq.is_null() {
        return Err(verbs_loader::last_rdma_err());
    }
    Ok(RdmaCq { inner: Arc::new(RawCq { cq: AtomicPtr::new(cq), _dev: dev.clone() }) })
}

#[verifier::external_body]
pub fn destroy_cq(cq: RdmaCq) -> Result<(), DriverError> {
    let api = verbs_loader::api()?;
    let inner = Arc::try_unwrap(cq.inner).map_err(|_| DriverError::Busy)?;
    let raw = inner.cq.swap(ptr::null_mut(), Ordering::AcqRel);
    // SAFETY: `raw` is exclusively owned by this final reference.
    if !raw.is_null() {
        verbs_loader::check_rc(unsafe { (api.destroy_cq)(raw) })?;
    }
    Ok(())
}

#[verifier::external_body]
pub fn create_rc_qp(pd: &RdmaPd, cq: &RdmaCq, max_send_wr: u32, max_send_sge: u32) -> Result<
    RdmaQp,
    DriverError,
> {
    let api = verbs_loader::api()?;
    if max_send_wr == 0 || max_send_sge == 0 {
        return Err(DriverError::InvalidArgument);
    }
    let (raw_pd, raw_cq) = (
        pd.inner.pd.load(Ordering::Acquire),
        cq.inner.cq.load(Ordering::Acquire),
    );
    if raw_pd.is_null() || raw_cq.is_null() {
        return Err(DriverError::Closed);
    }
    let mut init = IbvQpInitAttr {
        qp_context: ptr::null_mut(),
        send_cq: raw_cq,
        recv_cq: raw_cq,
        srq: ptr::null_mut(),
        cap: IbvQpCap {
            max_send_wr,
            max_recv_wr: 1,
            max_send_sge,
            max_recv_sge: 1,
            max_inline_data: 0,
        },
        qp_type: IBV_QPT_RC,
        sq_sig_all: 0,
        _pad: 0,
    };
    // SAFETY: `raw_pd` and `raw_cq` are live handles on the same device context.
    let qp = unsafe { (api.create_qp)(raw_pd, &mut init) };
    if qp.is_null() {
        return Err(verbs_loader::last_rdma_err());
    }
    // SAFETY: `qp` is a valid newly created `ibv_qp`.

    let qpn = unsafe { (*qp).qp_num };
    Ok(
        RdmaQp {
            inner: Arc::new(
                RawQp { qp: AtomicPtr::new(qp), qpn, _pd: pd.clone(), _cq: cq.clone() },
            ),
        },
    )
}

#[verifier::external_body]
pub fn destroy_qp(qp: RdmaQp) -> Result<(), DriverError> {
    let api = verbs_loader::api()?;
    let inner = Arc::try_unwrap(qp.inner).map_err(|_| DriverError::Busy)?;
    let raw = inner.qp.swap(ptr::null_mut(), Ordering::AcqRel);
    // SAFETY: `raw` is exclusively owned by this final reference.
    if !raw.is_null() {
        verbs_loader::check_rc(unsafe { (api.destroy_qp)(raw) })?;
    }
    Ok(())
}

#[verifier::external_body]
pub fn modify_qp_init(qp: &RdmaQp, port: u8) -> Result<(), DriverError> {
    let api = verbs_loader::api()?;
    let raw = qp.inner.qp.load(Ordering::Acquire);
    if raw.is_null() {
        return Err(DriverError::Closed);
    }
    let mut attr = IbvQpAttr {
        qp_state: IBV_QPS_INIT,
        port_num: port,
        pkey_index: 0,
        qp_access_flags: IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE,
        ..IbvQpAttr::default()
    };
    // SAFETY: `raw` is a live `ibv_qp` and `attr` matches `struct ibv_qp_attr`.
    verbs_loader::check_rc(
        unsafe {
            (api.modify_qp)(
                raw,
                &mut attr,
                IBV_QP_STATE | IBV_QP_PORT | IBV_QP_PKEY_INDEX | IBV_QP_ACCESS_FLAGS,
            )
        },
    )
}

#[verifier::external_body]
#[allow(clippy::too_many_arguments)]
pub fn modify_qp_rtr(
    qp: &RdmaQp,
    port: u8,
    dest_qpn: u32,
    rq_psn: u32,
    dlid: u16,
    path_mtu: u8,
    is_global: bool,
    sgid_index: u8,
    dgid: [u8; 16],
    max_dest_rd_atomic: u8,
) -> Result<(), DriverError> {
    let api = verbs_loader::api()?;
    let raw = qp.inner.qp.load(Ordering::Acquire);
    if raw.is_null() {
        return Err(DriverError::Closed);
    }
    let mut attr = IbvQpAttr {
        qp_state: IBV_QPS_RTR,
        path_mtu: path_mtu as u32,
        dest_qp_num: dest_qpn,
        rq_psn,
        max_dest_rd_atomic,
        min_rnr_timer: 12,
        ah_attr: IbvAhAttr {
            grh: IbvGlobalRoute {
                dgid: IbvGid { raw: dgid },
                sgid_index,
                hop_limit: 64,
                ..IbvGlobalRoute::default()
            },
            dlid,
            is_global: u8::from(is_global),
            port_num: port,
            ..IbvAhAttr::default()
        },
        ..IbvQpAttr::default()
    };
    let mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN
        | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    // SAFETY: `raw` is a live `ibv_qp` and `attr` matches `struct ibv_qp_attr`.
    verbs_loader::check_rc(unsafe { (api.modify_qp)(raw, &mut attr, mask) })
}

#[verifier::external_body]
pub fn modify_qp_rts(qp: &RdmaQp, sq_psn: u32, max_rd_atomic: u8) -> Result<(), DriverError> {
    let api = verbs_loader::api()?;
    let raw = qp.inner.qp.load(Ordering::Acquire);
    if raw.is_null() {
        return Err(DriverError::Closed);
    }
    let mut attr = IbvQpAttr {
        qp_state: IBV_QPS_RTS,
        sq_psn,
        timeout: 14,
        retry_cnt: 7,
        rnr_retry: 7,
        max_rd_atomic,
        ..IbvQpAttr::default()
    };
    let mask = IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY
        | IBV_QP_MAX_QP_RD_ATOMIC;
    // SAFETY: `raw` is a live `ibv_qp` and `attr` matches `struct ibv_qp_attr`.
    verbs_loader::check_rc(unsafe { (api.modify_qp)(raw, &mut attr, mask) })
}

#[verifier::external_body]
pub fn modify_qp_err(qp: &RdmaQp) -> Result<(), DriverError> {
    let api = verbs_loader::api()?;
    let raw = qp.inner.qp.load(Ordering::Acquire);
    if raw.is_null() {
        return Err(DriverError::Closed);
    }
    let mut attr = IbvQpAttr { qp_state: IBV_QPS_ERR, ..IbvQpAttr::default() };
    // SAFETY: `raw` is a live `ibv_qp`.
    verbs_loader::check_rc(unsafe { (api.modify_qp)(raw, &mut attr, IBV_QP_STATE) })
}

#[verifier::external_body]
pub fn modify_qp_reset(qp: &RdmaQp) -> Result<(), DriverError> {
    let api = verbs_loader::api()?;
    let raw = qp.inner.qp.load(Ordering::Acquire);
    if raw.is_null() {
        return Err(DriverError::Closed);
    }
    let mut attr = IbvQpAttr { qp_state: IBV_QPS_RESET, ..IbvQpAttr::default() };
    // SAFETY: `raw` is a live `ibv_qp`.
    verbs_loader::check_rc(unsafe { (api.modify_qp)(raw, &mut attr, IBV_QP_STATE) })
}

#[verifier::external_body]
#[allow(clippy::too_many_arguments)]
pub fn post_bind_mw(
    qp: &RdmaQp,
    mw: &RdmaMw,
    mr: &RdmaMr,
    addr: u64,
    len: u64,
    rkey: u32,
    remote_write: bool,
    cookie_id: u64,
) -> Result<(), DriverError> {
    let (raw_mw, raw_mr) = (
        mw.inner.mw.load(Ordering::Acquire),
        mr.inner.mr.load(Ordering::Acquire),
    );
    if raw_mw.is_null() || raw_mr.is_null() || len == 0 {
        return Err(DriverError::InvalidArgument);
    }
    let mut wr = IbvSendWr {
        wr_id: pack_wr_cookie(cookie_id, WrKind::BindMw)?,
        opcode: IBV_WR_BIND_MW,
        send_flags: IBV_SEND_SIGNALED,
        bind_mw: IbvSendWrBindMw {
            mw: raw_mw,
            rkey,
            _pad: 0,
            bind_info: IbvMwBindInfo {
                mr: raw_mr,
                addr,
                length: len,
                _pad: 0,
                mw_access_flags: IBV_ACCESS_REMOTE_READ | if remote_write {
                    IBV_ACCESS_REMOTE_WRITE
                } else {
                    0
                },
            },
        },
        ..IbvSendWr::default()
    };
    post_send_one(qp, &mut wr)
}

#[verifier::external_body]
pub fn post_local_inv(qp: &RdmaQp, rkey: u32, cookie_id: u64) -> Result<(), DriverError> {
    let mut wr = IbvSendWr {
        wr_id: pack_wr_cookie(cookie_id, WrKind::LocalInv)?,
        opcode: IBV_WR_LOCAL_INV,
        send_flags: IBV_SEND_SIGNALED,
        invalidate_rkey: rkey,
        ..IbvSendWr::default()
    };
    post_send_one(qp, &mut wr)
}

/// Post an IBTA Option-A fenced `IBV_WR_LOCAL_INV` (`IBV_SEND_SIGNALED | IBV_SEND_FENCE`).
#[verifier::external_body]
pub fn post_local_inv_fenced(qp: &RdmaQp, rkey: u32, cookie_id: u64) -> Result<(), DriverError> {
    let mut wr = IbvSendWr {
        wr_id: pack_wr_cookie(cookie_id, WrKind::LocalInv)?,
        opcode: IBV_WR_LOCAL_INV,
        send_flags: IBV_SEND_SIGNALED | IBV_SEND_FENCE,
        invalidate_rkey: rkey,
        ..IbvSendWr::default()
    };
    post_send_one(qp, &mut wr)
}

/// Post a signaled single-SGE RDMA READ work request (safe slice-free wrapper).
#[verifier::external_body]
#[allow(clippy::too_many_arguments)]
pub fn post_rdma_read_single(
    qp: &RdmaQp,
    local_addr: u64,
    length: u32,
    lkey: u32,
    remote_addr: u64,
    rkey: u32,
    cookie_id: u64,
    fence: bool,
) -> Result<(), DriverError> {
    if local_addr == 0 || remote_addr == 0 || length == 0 {
        return Err(DriverError::InvalidArgument);
    }
    let sge = [IbvSge { addr: local_addr, length, lkey }];
    post_rdma_read_sges(qp, &sge, remote_addr, rkey, cookie_id, fence)
}

/// Post a signaled multi-SGE RDMA READ work request (supports `SubRange` & optional `IBV_SEND_FENCE`).
#[verifier::external_body]
pub fn post_rdma_read_sges(
    qp: &RdmaQp,
    sges: &[IbvSge],
    remote_addr: u64,
    rkey: u32,
    cookie_id: u64,
    fence: bool,
) -> Result<(), DriverError> {
    if sges.is_empty() || sges.len() > i32::MAX as usize {
        return Err(DriverError::InvalidArgument);
    }
    let mut wr = IbvSendWr {
        wr_id: pack_wr_cookie(cookie_id, WrKind::Data)?,
        sg_list: sges.as_ptr().cast_mut(),
        num_sge: sges.len() as i32,
        opcode: IBV_WR_RDMA_READ,
        send_flags: IBV_SEND_SIGNALED | if fence {
            IBV_SEND_FENCE
        } else {
            0
        },
        wr: IbvSendWrRdma { remote_addr, rkey, _pad: [0;5] },
        ..IbvSendWr::default()
    };
    post_send_one(qp, &mut wr)
}

/// Non-blocking CQ batch poll decoding 62-bit inline WR cookies with zero heap allocation.
#[verifier::external_body]
pub fn poll_cq_batch(cq: &RdmaCq, out: &mut [RdmaCompletion]) -> Result<usize, DriverError> {
    let _ = verbs_loader::api()?;
    if out.is_empty() {
        return Ok(0);
    }
    let raw_cq = cq.inner.cq.load(Ordering::Acquire);
    if raw_cq.is_null() {
        return Err(DriverError::Closed);
    }
    // SAFETY: `raw_cq` is live; `context->ops.poll_cq` matches `ibv_poll_cq`.

    let poll_fn = unsafe { (*(*raw_cq).context).ops.poll_cq }.ok_or(DriverError::NotSupported)?;
    let (mut scratch, mut total) = ([IbvWc::default();64], 0usize);
    while total < out.len() {
        let chunk = (out.len() - total).min(scratch.len());
        // SAFETY: `scratch` holds at least `chunk` `IbvWc` slots.
        let n = unsafe { poll_fn(raw_cq, chunk as i32, scratch.as_mut_ptr()) };
        if n < 0 {
            return Err(DriverError::Rdma(-n));
        }
        if n == 0 {
            break;
        }
        let got = (n as usize).min(chunk);
        for i in 0..got {
            let (cookie_id, kind) = unpack_wr_cookie(scratch[i].wr_id);
            out[total + i] = RdmaCompletion { cookie_id, status: scratch[i].status, kind };
        }
        total += got;
        if got < chunk {
            break;
        }
    }
    Ok(total)
}

/// Non-blocking CQ drain returning up to `max_batch` decoded `RdmaCompletion` entries.
#[verifier::external_body]
pub fn poll_cq_vec(cq: &RdmaCq, max_batch: usize) -> Result<Vec<RdmaCompletion>, DriverError> {
    if max_batch == 0 {
        return Ok(Vec::new());
    }
    let mut buf = vec![RdmaCompletion::default(); max_batch];
    let n = poll_cq_batch(cq, &mut buf)?;
    buf.truncate(n);
    Ok(buf)
}

} // verus!
