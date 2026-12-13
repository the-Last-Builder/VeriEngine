//! Pure-Rust Linux `io_uring` and `O_DIRECT` file/block driver (zero C shims, zero `liburing`).
use super::host_ffi::HostSlab;
use super::DriverError;
use std::collections::BTreeMap;
use std::ffi::{c_void, CString};
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use vstd::prelude::*;

pub const IORING_OFF_SQ_RING: i64 = 0;
pub const IORING_OFF_CQ_RING: i64 = 0x0800_0000;
pub const IORING_OFF_SQES: i64 = 0x1000_0000;
pub const IORING_OP_READ: u8 = 22;
pub const IORING_OP_WRITE: u8 = 23;
pub const IORING_ENTER_GETEVENTS: u32 = 1;
pub const STATX_DIOALIGN: u32 = 0x2000;
pub const BLKGETSIZE64: libc::c_ulong = 0x8008_1272;

/// Frozen Linux UAPI `struct io_uring_sqe` (64 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IoUringSqe {
    pub opcode: u8,
    pub flags: u8,
    pub ioprio: u16,
    pub fd: i32,
    pub off: u64,
    pub addr: u64,
    pub len: u32,
    pub rw_flags: u32,
    pub user_data: u64,
    pub buf_index: u16,
    pub personality: u16,
    pub splice_fd_in: i32,
    pub addr3: u64,
    pub _pad2: [u64; 1],
}

/// Frozen Linux UAPI `struct io_uring_cqe` (16 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IoUringCqe {
    pub user_data: u64,
    pub res: i32,
    pub flags: u32,
}

/// Frozen Linux UAPI `struct io_sqring_offsets` (40 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IoSqringOffsets {
    pub head: u32,
    pub tail: u32,
    pub ring_mask: u32,
    pub ring_entries: u32,
    pub flags: u32,
    pub dropped: u32,
    pub array: u32,
    pub resv1: u32,
    pub user_addr: u64,
}

/// Frozen Linux UAPI `struct io_cqring_offsets` (40 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IoCqringOffsets {
    pub head: u32,
    pub tail: u32,
    pub ring_mask: u32,
    pub ring_entries: u32,
    pub overflow: u32,
    pub cqes: u32,
    pub flags: u32,
    pub resv1: u32,
    pub user_addr: u64,
}

/// Frozen Linux UAPI `struct io_uring_params` (120 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IoUringParams {
    pub sq_entries: u32,
    pub cq_entries: u32,
    pub flags: u32,
    pub sq_thread_cpu: u32,
    pub sq_thread_idle: u32,
    pub features: u32,
    pub wq_fd: u32,
    pub resv: [u32; 3],
    pub sq_off: IoSqringOffsets,
    pub cq_off: IoCqringOffsets,
}

/// Frozen Linux UAPI `struct statx` (256 bytes, 8-byte aligned) for `STATX_DIOALIGN`.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct Statx {
    pub stx_mask: u32,
    pub _head: [u32; 37],
    pub stx_dio_mem_align: u32,
    pub stx_dio_offset_align: u32,
    pub _tail: [u64; 12],
}

impl Default for Statx {
    fn default() -> Self {
        Self {
            stx_mask: 0,
            _head: [0; 37],
            stx_dio_mem_align: 0,
            stx_dio_offset_align: 0,
            _tail: [0; 12],
        }
    }
}

#[derive(Clone, Copy)]
struct CookieEntry {
    id: u64,
    next: u32,
}
type RegionRecord = (u64, u64, u64, u64, bool);
type RegionMap = BTreeMap<(u64, u64), Vec<(u64, u64, bool)>>;

static OPEN_REGIONS: OnceLock<Mutex<RegionMap>> = OnceLock::new();
static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

fn ensure_nvme_enabled() -> Result<(), DriverError> {
    #[cfg(feature = "nvme")]
    {
        Ok(())
    }
    #[cfg(not(feature = "nvme"))]
    {
        Err(DriverError::FeatureDisabled)
    }
}

fn regions_map() -> &'static Mutex<RegionMap> {
    OPEN_REGIONS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn last_errno() -> i32 {
    std::io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or(libc::EIO)
}

fn register_region(
    dev: u64,
    ino: u64,
    base: u64,
    len: u64,
    ro: bool,
) -> Result<RegionRecord, DriverError> {
    let end = base.checked_add(len).ok_or(DriverError::InvalidArgument)?;
    let mut guard = regions_map().lock().unwrap_or_else(|e| e.into_inner());
    let intervals = guard.entry((dev, ino)).or_default();
    if intervals
        .iter()
        .any(|&(s, e, ero)| base < e && s < end && !(ro && ero))
    {
        return Err(DriverError::Busy);
    }
    intervals.push((base, end, ro));
    Ok((dev, ino, base, end, ro))
}

fn unregister_region(rec: Option<RegionRecord>) {
    let Some((dev, ino, start, end, ro)) = rec else {
        return;
    };
    let mut guard = regions_map().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(intervals) = guard.get_mut(&(dev, ino)) {
        if let Some(pos) = intervals.iter().position(|&item| item == (start, end, ro)) {
            intervals.swap_remove(pos);
        }
        if intervals.is_empty() {
            guard.remove(&(dev, ino));
        }
    }
}

fn verify_dio_align(fd: i32) -> Result<(), DriverError> {
    let mut stx = Statx::default();
    // SAFETY: `SYS_statx` writes at most `sizeof(Statx)` bytes into `stx`; empty path uses `AT_EMPTY_PATH`.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_statx,
            fd,
            c"".as_ptr(),
            libc::AT_EMPTY_PATH,
            STATX_DIOALIGN,
            &mut stx as *mut Statx,
        )
    };
    if rc == 0 && (stx.stx_mask & STATX_DIOALIGN) != 0 {
        let a = DIRECT_IO_ALIGNMENT as u32;
        if (stx.stx_dio_mem_align != 0
            && (stx.stx_dio_mem_align > a || !a.is_multiple_of(stx.stx_dio_mem_align)))
            || (stx.stx_dio_offset_align != 0
                && (stx.stx_dio_offset_align > a || !a.is_multiple_of(stx.stx_dio_offset_align)))
        {
            return Err(DriverError::InvalidArgument);
        }
    }
    Ok(())
}

fn ensure_regular_size(fd: i32, byte_len: u64) -> Result<(), DriverError> {
    let len_off = i64::try_from(byte_len).map_err(|_| DriverError::InvalidArgument)?;
    // SAFETY: `fd` is a live writable regular file descriptor.
    if unsafe { libc::fallocate(fd, 0, 0, len_off) } == 0 {
        return Ok(());
    }
    let err = last_errno();
    if err == libc::EOPNOTSUPP {
        // SAFETY: Fallback when filesystem lacks `fallocate` support.
        if unsafe { libc::ftruncate(fd, len_off) } == 0 {
            return Ok(());
        }
        return Err(DriverError::from_errno(last_errno()));
    }
    Err(DriverError::from_errno(err))
}

fn named_temp_direct(dir_c: &CString) -> Result<i32, DriverError> {
    // SAFETY: `dir_c` is a valid NUL-terminated directory path.
    let parent = unsafe {
        libc::open(
            dir_c.as_ptr(),
            libc::O_DIRECTORY | libc::O_PATH | libc::O_CLOEXEC,
        )
    };
    if parent < 0 {
        return Err(DriverError::from_errno(last_errno()));
    }
    // SAFETY: `getpid` is always safe.
    let pid = unsafe { libc::getpid() };
    let (mut fd, mut err) = (-1i32, libc::EEXIST);
    for _ in 0..1024 {
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let Ok(name) = CString::new(format!(".vericache-{pid}-{seq}")) else {
            err = libc::EINVAL;
            break;
        };
        // SAFETY: `parent` is a live directory fd and `name` is NUL-terminated.
        fd = unsafe {
            libc::openat(
                parent,
                name.as_ptr(),
                libc::O_CREAT | libc::O_EXCL | libc::O_RDWR | libc::O_DIRECT | libc::O_CLOEXEC,
                0o600,
            )
        };
        if fd >= 0 {
            // SAFETY: Unlink temporary file immediately while keeping `fd` open.
            if unsafe { libc::unlinkat(parent, name.as_ptr(), 0) } < 0 {
                err = last_errno();
                // SAFETY: Close `fd` on unlink failure.
                unsafe { libc::close(fd) };
                fd = -1;
            }
            break;
        }
        err = last_errno();
        if err != libc::EEXIST {
            break;
        }
    }
    // SAFETY: Always close `parent` before returning.
    unsafe { libc::close(parent) };
    if fd < 0 {
        Err(DriverError::from_errno(err))
    } else {
        Ok(fd)
    }
}

fn load_acquire_u32(base: *mut u8, offset: u32) -> u32 {
    // SAFETY: `base + offset` points to a 4-byte-aligned `u32` in the kernel-mapped ring.
    unsafe { (&*(base.add(offset as usize).cast::<AtomicU32>())).load(Ordering::Acquire) }
}

fn store_release_u32(base: *mut u8, offset: u32, value: u32) {
    // SAFETY: `base + offset` points to a 4-byte-aligned `u32` in the kernel-mapped ring.
    unsafe { (&*(base.add(offset as usize).cast::<AtomicU32>())).store(value, Ordering::Release) }
}

impl Drop for DirectFile {
    fn drop(&mut self) {
        unregister_region(self.region.take());
        if self.fd >= 0 {
            // SAFETY: `self.fd` is an exclusively owned file descriptor closed once on drop.
            unsafe { libc::close(self.fd) };
            self.fd = -1;
        }
    }
}

// SAFETY: `UringHandle` exclusively owns its `io_uring` fd, mmap'd rings, and cookie table.
unsafe impl Send for UringHandle {}

impl Drop for UringHandle {
    fn drop(&mut self) {
        if !self.sqes_ptr.is_null() {
            // SAFETY: `sqes_ptr` was mapped with `sqes_size` in `UringHandle::new`.
            unsafe { libc::munmap(self.sqes_ptr.cast::<c_void>(), self.sqes_size) };
            self.sqes_ptr = ptr::null_mut();
        }
        if !self.cq_ptr.is_null() {
            // SAFETY: `cq_ptr` was mapped with `cq_size` in `UringHandle::new`.
            unsafe { libc::munmap(self.cq_ptr.cast::<c_void>(), self.cq_size) };
            self.cq_ptr = ptr::null_mut();
        }
        if !self.sq_ptr.is_null() {
            // SAFETY: `sq_ptr` was mapped with `sq_size` in `UringHandle::new`.
            unsafe { libc::munmap(self.sq_ptr.cast::<c_void>(), self.sq_size) };
            self.sq_ptr = ptr::null_mut();
        }
        if self.fd >= 0 {
            // SAFETY: `self.fd` is an exclusively owned `io_uring` fd.
            unsafe { libc::close(self.fd) };
            self.fd = -1;
        }
    }
}

verus! {

/// Required alignment (bytes) for `O_DIRECT` buffers, offsets, and transfer lengths.
pub const DIRECT_IO_ALIGNMENT: u64 = 4096;

/// Maximum single Linux read/write transfer size aligned to 4 KiB (`MAX_RW_COUNT`).
pub const MAX_IO_LEN: u32 = 0x7fff_f000;

/// Process-exclusive `O_DIRECT` file or block-device descriptor with RAII close and region tracking.
#[verifier::external_body]
pub struct DirectFile {
    fd: i32,
    base_offset: u64,
    byte_len: u64,
    read_only: bool,
    region: Option<RegionRecord>,
}

impl DirectFile {
    #[verifier::external_body]
    pub fn fd(&self) -> i32 {
        self.fd
    }

    #[verifier::external_body]
    pub fn base_offset(&self) -> u64 {
        self.base_offset
    }

    #[verifier::external_body]
    pub fn byte_len(&self) -> u64 {
        self.byte_len
    }

    #[verifier::external_body]
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }
}

/// Create an anonymous unlinked `O_DIRECT` backing file of `byte_len` bytes inside `dir`.
#[verifier::external_body]
pub fn create_temp_direct(dir: &str, byte_len: u64) -> Result<DirectFile, DriverError> {
    ensure_nvme_enabled()?;
    if byte_len == 0 || !byte_len.is_multiple_of(DIRECT_IO_ALIGNMENT) || byte_len
        > i64::MAX as u64 {
        return Err(DriverError::InvalidArgument);
    }
    let dir_c = CString::new(dir).map_err(|_| DriverError::InvalidArgument)?;
    // SAFETY: `dir_c` is a valid NUL-terminated path for `O_TMPFILE` creation.
    let mut fd = unsafe {
        libc::open(
            dir_c.as_ptr(),
            libc::O_TMPFILE | libc::O_RDWR | libc::O_DIRECT | libc::O_CLOEXEC,
            0o600,
        )
    };
    if fd < 0 {
        let err = last_errno();
        if err == libc::EOPNOTSUPP || err == libc::EISDIR || err == libc::EINVAL {
            fd = named_temp_direct(&dir_c)?;
        } else {
            return Err(DriverError::from_errno(err));
        }
    }
    let mut file = DirectFile { fd, base_offset: 0, byte_len, read_only: false, region: None };
    verify_dio_align(file.fd)?;
    ensure_regular_size(file.fd, byte_len)?;
    // SAFETY: Zeroed `libc::stat` filled by `fstat`.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `file.fd` is open and `st` is a valid out-pointer.
    if unsafe { libc::fstat(file.fd, &mut st) } < 0 {
        return Err(DriverError::from_errno(last_errno()));
    }
    file.region = Some(register_region(st.st_dev, st.st_ino, 0, byte_len, false)?);
    Ok(file)
}

/// Open a persistent `O_DIRECT` regular file or block device covering `[base_offset, base_offset + byte_len)`.
/// Supports `read_only = true` for shared immutable tables and `BLKGETSIZE64` for block devices.
#[verifier::external_body]
pub fn open_path_direct(
    path: &str,
    base_offset: u64,
    byte_len: u64,
    read_only: bool,
    create_if_missing: bool,
) -> Result<DirectFile, DriverError> {
    ensure_nvme_enabled()?;
    if (read_only && create_if_missing) || byte_len == 0 || !base_offset.is_multiple_of(
        DIRECT_IO_ALIGNMENT,
    ) || !byte_len.is_multiple_of(DIRECT_IO_ALIGNMENT) {
        return Err(DriverError::InvalidArgument);
    }
    let required_end = base_offset.checked_add(byte_len).ok_or(DriverError::InvalidArgument)?;
    if required_end > i64::MAX as u64 {
        return Err(DriverError::InvalidArgument);
    }
    let path_c = CString::new(path).map_err(|_| DriverError::InvalidArgument)?;
    let flags = (if read_only {
        libc::O_RDONLY
    } else {
        libc::O_RDWR
    }) | (if create_if_missing {
        libc::O_CREAT
    } else {
        0
    }) | libc::O_DIRECT | libc::O_CLOEXEC;
    // SAFETY: `path_c` is a valid NUL-terminated path.
    let fd = unsafe { libc::open(path_c.as_ptr(), flags, 0o600) };
    if fd < 0 {
        return Err(DriverError::from_errno(last_errno()));
    }
    let mut file = DirectFile { fd, base_offset, byte_len, read_only, region: None };
    verify_dio_align(file.fd)?;
    // SAFETY: Zeroed `libc::stat` filled by `fstat`.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `file.fd` is open and `st` is a valid out-pointer.
    if unsafe { libc::fstat(file.fd, &mut st) } < 0 {
        return Err(DriverError::from_errno(last_errno()));
    }
    let mode = st.st_mode & libc::S_IFMT;
    if mode != libc::S_IFBLK && mode != libc::S_IFREG {
        return Err(DriverError::InvalidArgument);
    }
    file.region = Some(register_region(st.st_dev, st.st_ino, base_offset, byte_len, read_only)?);
    if mode == libc::S_IFBLK {
        let mut dev_bytes = 0u64;
        // SAFETY: `BLKGETSIZE64` writes a `u64` byte capacity into `dev_bytes`.
        if unsafe { libc::ioctl(file.fd, BLKGETSIZE64, &mut dev_bytes as *mut u64) } < 0 {
            return Err(DriverError::from_errno(last_errno()));
        }
        if dev_bytes < required_end {
            return Err(DriverError::from_errno(libc::ENOSPC));
        }
    } else if st.st_size < 0 || (st.st_size as u64) < required_end {
        if read_only {
            return Err(DriverError::InvalidArgument);
        }
        ensure_regular_size(file.fd, required_end)?;
    }
    Ok(file)
}

/// Single-owner Linux `io_uring` ring mapped directly via raw syscalls and `mmap`.
#[verifier::external_body]
pub struct UringHandle {
    fd: i32,
    sq_ptr: *mut u8,
    cq_ptr: *mut u8,
    sqes_ptr: *mut IoUringSqe,
    sq_size: usize,
    cq_size: usize,
    sqes_size: usize,
    params: IoUringParams,
    sq_mask: u32,
    cq_mask: u32,
    sq_tail: u32,
    free_cookie: u32,
    cookies: Box<[CookieEntry]>,
}

impl UringHandle {
    #[verifier::external_body]
    pub fn new(depth: u32) -> Result<Self, DriverError> {
        ensure_nvme_enabled()?;
        if depth == 0 {
            return Err(DriverError::InvalidArgument);
        }
        let mut params = IoUringParams::default();
        // SAFETY: `SYS_io_uring_setup` initializes `params` and returns the ring fd or `-1`.
        let fd = unsafe {
            libc::syscall(libc::SYS_io_uring_setup, depth, &mut params as *mut IoUringParams)
        } as i32;
        if fd < 0 {
            return Err(DriverError::from_errno(last_errno()));
        }
        if params.sq_entries == 0 || params.cq_entries < params.sq_entries {
            // SAFETY: Close invalid ring fd before returning.
            unsafe { libc::close(fd) };
            return Err(DriverError::InvalidArgument);
        }
        let sq_size = params.sq_off.array as usize + (params.sq_entries as usize)
            * std::mem::size_of::<u32>();
        let cq_size = params.cq_off.cqes as usize + (params.cq_entries as usize)
            * std::mem::size_of::<IoUringCqe>();
        let sqes_size = (params.sq_entries as usize) * std::mem::size_of::<IoUringSqe>();
        let cookies: Vec<CookieEntry> = (0..params.cq_entries).map(
            |i| CookieEntry { id: 0, next: i + 1 },
        ).collect();
        let mut ring = Self {
            fd,
            sq_ptr: ptr::null_mut(),
            cq_ptr: ptr::null_mut(),
            sqes_ptr: ptr::null_mut(),
            sq_size,
            cq_size,
            sqes_size,
            params,
            sq_mask: 0,
            cq_mask: 0,
            sq_tail: 0,
            free_cookie: 0,
            cookies: cookies.into_boxed_slice(),
        };
        let rw = libc::PROT_READ | libc::PROT_WRITE;
        // SAFETY: Map kernel SQ ring, CQ ring, and SQE array with `MAP_SHARED`.
        let sq = unsafe {
            libc::mmap(ptr::null_mut(), sq_size, rw, libc::MAP_SHARED, ring.fd, IORING_OFF_SQ_RING)
        };
        if sq == libc::MAP_FAILED {
            return Err(DriverError::from_errno(last_errno()));
        }
        ring.sq_ptr = sq.cast::<u8>();
        let cq = unsafe {
            libc::mmap(ptr::null_mut(), cq_size, rw, libc::MAP_SHARED, ring.fd, IORING_OFF_CQ_RING)
        };
        if cq == libc::MAP_FAILED {
            return Err(DriverError::from_errno(last_errno()));
        }
        ring.cq_ptr = cq.cast::<u8>();
        let sqes = unsafe {
            libc::mmap(ptr::null_mut(), sqes_size, rw, libc::MAP_SHARED, ring.fd, IORING_OFF_SQES)
        };
        if sqes == libc::MAP_FAILED {
            return Err(DriverError::from_errno(last_errno()));
        }
        ring.sqes_ptr = sqes.cast::<IoUringSqe>();
        ring.sq_mask = load_acquire_u32(ring.sq_ptr, ring.params.sq_off.ring_mask);
        ring.cq_mask = load_acquire_u32(ring.cq_ptr, ring.params.cq_off.ring_mask);
        Ok(ring)
    }

    #[verifier::external_body]
    pub fn sq_capacity(&self) -> u32 {
        self.params.sq_entries
    }

    #[verifier::external_body]
    pub fn cq_capacity(&self) -> u32 {
        self.params.cq_entries
    }

    /// Stage one aligned `O_DIRECT` read or write SQE without publishing the SQ tail.
    ///
    /// # Safety
    /// `[buf_ptr, buf_ptr + len)` must remain live and 4 KiB-aligned until its CQE is reaped.
    #[verifier::external_body]
    pub unsafe fn stage_io(
        &mut self,
        fd: i32,
        abs_offset: u64,
        buf_ptr: *mut u8,
        len: u32,
        cookie_id: u64,
        is_write: bool,
    ) -> Result<(), DriverError> {
        ensure_nvme_enabled()?;
        if fd < 0 || len == 0 || len > MAX_IO_LEN || !(len as u64).is_multiple_of(
            DIRECT_IO_ALIGNMENT,
        ) || !abs_offset.is_multiple_of(DIRECT_IO_ALIGNMENT) || buf_ptr.is_null()
            || !buf_ptr.addr().is_multiple_of(DIRECT_IO_ALIGNMENT as usize)
            || abs_offset.checked_add(len as u64).is_none_or(|end| end > i64::MAX as u64) {
            return Err(DriverError::InvalidArgument);
        }
        let head = load_acquire_u32(self.sq_ptr, self.params.sq_off.head);
        if self.sq_tail.wrapping_sub(head) >= self.params.sq_entries || self.free_cookie
            >= self.params.cq_entries {
            return Err(DriverError::WouldBlock);
        }
        let slot = self.sq_tail & self.sq_mask;
        let cookie_idx = self.free_cookie;
        self.free_cookie = self.cookies[cookie_idx as usize].next;
        self.cookies[cookie_idx as usize].id = cookie_id;
        let sqe = IoUringSqe {
            opcode: if is_write {
                IORING_OP_WRITE
            } else {
                IORING_OP_READ
            },
            fd,
            off: abs_offset,
            addr: buf_ptr.addr() as u64,
            len,
            user_data: cookie_idx as u64,
            ..IoUringSqe::default()
        };
        // SAFETY: `slot < sq_entries` via `sq_mask`; SQE slot is exclusively owned until tail publish.
        unsafe {
            self.sqes_ptr.add(slot as usize).write(sqe);
            self.sq_ptr.add(self.params.sq_off.array as usize).cast::<u32>().add(
                slot as usize,
            ).write(slot);
        }
        self.sq_tail = self.sq_tail.wrapping_add(1);
        Ok(())
    }

    /// Safe bounds-checked `O_DIRECT` read SQE from `file` into a writable `HostSlab`.
    #[verifier::external_body]
    pub fn stage_host_read(
        &mut self,
        file: &DirectFile,
        rel_offset: u64,
        dst: &HostSlab,
        dst_offset: usize,
        len: u32,
        cookie_id: u64,
    ) -> Result<(), DriverError> {
        if dst.is_read_only() {
            return Err(DriverError::InvalidArgument);
        }
        let file_end = rel_offset.checked_add(len as u64).ok_or(DriverError::InvalidArgument)?;
        if file_end > file.byte_len() {
            return Err(DriverError::InvalidArgument);
        }
        let abs_offset = file.base_offset().checked_add(rel_offset).ok_or(
            DriverError::InvalidArgument,
        )?;
        let dst_end = dst_offset.checked_add(len as usize).ok_or(DriverError::InvalidArgument)?;
        if dst_end > dst.byte_len() {
            return Err(DriverError::InvalidArgument);
        }
        let base_ptr = dst.as_mut_ptr()?;
        // SAFETY: `dst_offset + len <= dst.byte_len()`, `file` and `dst` are bounds-checked above.
        unsafe {
            self.stage_io(file.fd(), abs_offset, base_ptr.add(dst_offset), len, cookie_id, false)
        }
    }

    /// Safe bounds-checked `O_DIRECT` write SQE from a `HostSlab` into a writable `DirectFile`.
    #[verifier::external_body]
    pub fn stage_host_write(
        &mut self,
        file: &DirectFile,
        rel_offset: u64,
        src: &HostSlab,
        src_offset: usize,
        len: u32,
        cookie_id: u64,
    ) -> Result<(), DriverError> {
        if file.is_read_only() {
            return Err(DriverError::InvalidArgument);
        }
        let file_end = rel_offset.checked_add(len as u64).ok_or(DriverError::InvalidArgument)?;
        if file_end > file.byte_len() {
            return Err(DriverError::InvalidArgument);
        }
        let abs_offset = file.base_offset().checked_add(rel_offset).ok_or(
            DriverError::InvalidArgument,
        )?;
        let src_end = src_offset.checked_add(len as usize).ok_or(DriverError::InvalidArgument)?;
        if src_end > src.byte_len() {
            return Err(DriverError::InvalidArgument);
        }
        let base_ptr = src.as_ptr().cast_mut();
        // SAFETY: `src_offset + len <= src.byte_len()` and `IORING_OP_WRITE` only reads from `src`.
        unsafe {
            self.stage_io(file.fd(), abs_offset, base_ptr.add(src_offset), len, cookie_id, true)
        }
    }

    /// Non-blocking CQE drain returning up to `max_batch` `(cookie_id, cqe_res)` entries.
    #[verifier::external_body]
    pub fn poll_cqes_vec(&mut self, max_batch: usize) -> Vec<(u64, i32)> {
        if max_batch == 0 {
            return Vec::new();
        }
        let mut buf = vec![(0u64, 0i32); max_batch];
        let n = self.poll_cqes(&mut buf);
        buf.truncate(n);
        buf
    }

    /// Publish staged SQEs and submit `count` entries to the kernel via `io_uring_enter`.
    #[verifier::external_body]
    pub fn submit(&mut self, count: u32) -> Result<u32, DriverError> {
        ensure_nvme_enabled()?;
        store_release_u32(self.sq_ptr, self.params.sq_off.tail, self.sq_tail);
        loop {
            // SAFETY: `self.fd` is a valid `io_uring` fd; null sigmask with 0 size.
            let n = unsafe {
                libc::syscall(
                    libc::SYS_io_uring_enter,
                    self.fd,
                    count,
                    0u32,
                    0u32,
                    ptr::null::<c_void>(),
                    0usize,
                )
            };
            if n >= 0 {
                return Ok(n as u32);
            }
            let err = last_errno();
            if err != libc::EINTR {
                return Err(DriverError::from_errno(err));
            }
        }
    }

    /// Wait in-kernel (`IORING_ENTER_GETEVENTS`) until at least one CQE is available.
    #[verifier::external_body]
    pub fn wait_one(&self) -> Result<(), DriverError> {
        ensure_nvme_enabled()?;
        loop {
            // SAFETY: `self.fd` is a valid `io_uring` fd; blocks in kernel without spinning.
            let n = unsafe {
                libc::syscall(
                    libc::SYS_io_uring_enter,
                    self.fd,
                    0u32,
                    1u32,
                    IORING_ENTER_GETEVENTS,
                    ptr::null::<c_void>(),
                    0usize,
                )
            };
            if n >= 0 {
                return Ok(());
            }
            let err = last_errno();
            if err != libc::EINTR {
                return Err(DriverError::from_errno(err));
            }
        }
    }

    /// Non-blocking CQE drain into `out` as `(cookie_id, cqe_res)` pairs; returns count reaped.
    #[verifier::external_body]
    pub fn poll_cqes(&mut self, out: &mut [(u64, i32)]) -> usize {
        if out.is_empty() || ensure_nvme_enabled().is_err() {
            return 0;
        }
        let mut head = load_acquire_u32(self.cq_ptr, self.params.cq_off.head);
        let tail = load_acquire_u32(self.cq_ptr, self.params.cq_off.tail);
        // SAFETY: `cq_off.cqes` points to the kernel-mapped `IoUringCqe` array.
        let cqes = unsafe { self.cq_ptr.add(self.params.cq_off.cqes as usize).cast::<IoUringCqe>()
        };
        let mut reaped = 0usize;
        while reaped < out.len() && head != tail {
            let idx = (head & self.cq_mask) as usize;
            // SAFETY: `idx < cq_entries` and `head != tail` guarantees kernel publication.
            let cqe = unsafe { cqes.add(idx).read() };
            let cidx = cqe.user_data as usize;
            let cid = if cidx < self.cookies.len() {
                let id = self.cookies[cidx].id;
                self.cookies[cidx].next = self.free_cookie;
                self.free_cookie = cidx as u32;
                id
            } else {
                cqe.user_data
            };
            out[reaped] = (cid, cqe.res);
            head = head.wrapping_add(1);
            reaped += 1;
        }
        if reaped > 0 {
            store_release_u32(self.cq_ptr, self.params.cq_off.head, head);
        }
        reaped
    }
}

} // verus!
