//! Concrete star-topology Unix domain socket group bootstrap (`UnixGroupBootstrap`) and
//! pure-Rust `SCM_RIGHTS` file-descriptor passing for cross-process CUDA VMM / NVLS / NCCL setup.

use std::fmt;
use std::io::{self, Read, Write};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::error::CudaError;

const BOOTSTRAP_ACK: u8 = 0x55;
const BARRIER_TOKEN: u8 = 0xA5;
const MAX_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Star-topology Unix domain socket group bootstrap shared across multi-process GPU workers.
///
/// Rank `0` accepts `world_size - 1` connections indexed deterministically by peer rank; non-root
/// ranks connect to rank `0`. Supports byte all-gather, barriers, pairwise `SCM_RIGHTS` FD
/// exchange (`BufferKind::Peer`), and root-to-all FD broadcast (`BufferKind::Multicast`).
pub struct UnixGroupBootstrap {
    group_name: String,
    rank: u32,
    world_size: u32,
    role: BootstrapRole,
    socket_path_to_unlink: Option<PathBuf>,
}

enum BootstrapRole {
    Single,
    Root {
        /// Indexed by `peer_rank - 1` (`0..world_size - 1`).
        peers: Vec<UnixStream>,
    },
    Peer {
        root: UnixStream,
    },
}

impl fmt::Debug for UnixGroupBootstrap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnixGroupBootstrap")
            .field("group_name", &self.group_name)
            .field("rank", &self.rank)
            .field("world_size", &self.world_size)
            .finish()
    }
}

impl Drop for UnixGroupBootstrap {
    fn drop(&mut self) {
        if let Some(ref path) = self.socket_path_to_unlink {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl UnixGroupBootstrap {
    /// Connects a multi-process group in star topology via `<socket_dir>/veriengine-bootstrap-<group>.sock`.
    pub fn bind_or_connect(
        socket_dir: &Path,
        group_name: impl Into<String>,
        rank: u32,
        world_size: u32,
        timeout: Duration,
    ) -> Result<Self, CudaError> {
        let group_name = group_name.into();
        if world_size == 0 || rank >= world_size {
            return Err(CudaError::caller_api(
                format!("UnixGroupBootstrap({group_name})"),
                "world_size >= 1 and 0 <= rank < world_size",
                format!("rank={rank}, world_size={world_size}"),
                "invalid rank or world_size for UnixGroupBootstrap",
            ));
        }
        if world_size == 1 {
            return Ok(Self {
                group_name,
                rank: 0,
                world_size: 1,
                role: BootstrapRole::Single,
                socket_path_to_unlink: None,
            });
        }

        let sock_path = socket_dir.join(format!("veriengine-bootstrap-{group_name}.sock"));
        let deadline = Instant::now() + timeout;

        if rank == 0 {
            let _ = std::fs::remove_file(&sock_path);
            let listener = UnixListener::bind(&sock_path).map_err(|err| {
                CudaError::cuda_driver(
                    format!("UnixGroupBootstrap({group_name}).bind"),
                    format!("bindable unix socket at `{}`", sock_path.display()),
                    err.to_string(),
                    "failed to bind group bootstrap UnixListener",
                )
            })?;
            listener.set_nonblocking(true).map_err(|err| {
                CudaError::cuda_driver(
                    format!("UnixGroupBootstrap({group_name}).set_nonblocking"),
                    "nonblocking accept loop",
                    err.to_string(),
                    "failed to configure bootstrap listener",
                )
            })?;
            let expected_peers = (world_size - 1) as usize;
            let mut slots: Vec<Option<UnixStream>> = (0..expected_peers).map(|_| None).collect();
            let mut connected = 0usize;
            while connected < expected_peers {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        configure_stream_timeouts(&stream, timeout, &group_name)?;
                        let mut rank_buf = [0u8; 4];
                        read_exact_io(&mut stream, &mut rank_buf, &group_name, "handshake.rank")?;
                        let peer_rank = u32::from_le_bytes(rank_buf);
                        if peer_rank == 0 || peer_rank >= world_size {
                            return Err(CudaError::caller_api(
                                format!("UnixGroupBootstrap({group_name}).handshake"),
                                format!("peer rank in 1..{world_size}"),
                                peer_rank.to_string(),
                                "received out-of-range peer rank during bootstrap handshake",
                            ));
                        }
                        let slot = (peer_rank - 1) as usize;
                        if slots[slot].is_some() {
                            return Err(CudaError::caller_api(
                                format!("UnixGroupBootstrap({group_name}).handshake"),
                                format!("unique peer rank {peer_rank}"),
                                format!("duplicate rank {peer_rank}"),
                                "duplicate peer rank connected to group bootstrap",
                            ));
                        }
                        write_all_io(&mut stream, &[BOOTSTRAP_ACK], &group_name, "handshake.ack")?;
                        slots[slot] = Some(stream);
                        connected += 1;
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        if Instant::now() >= deadline {
                            let _ = std::fs::remove_file(&sock_path);
                            return Err(CudaError::cuda_driver(
                                format!("UnixGroupBootstrap({group_name}).accept"),
                                format!("{expected_peers} peer connections within {timeout:?}"),
                                format!("{connected} connected before timeout"),
                                "timed out waiting for peer workers to join group bootstrap",
                            ));
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(err) => {
                        let _ = std::fs::remove_file(&sock_path);
                        return Err(CudaError::cuda_driver(
                            format!("UnixGroupBootstrap({group_name}).accept"),
                            "peer UnixStream connection",
                            err.to_string(),
                            "accept failed on group bootstrap UnixListener",
                        ));
                    }
                }
            }
            let peers: Vec<UnixStream> = slots.into_iter().flatten().collect();
            Ok(Self {
                group_name,
                rank: 0,
                world_size,
                role: BootstrapRole::Root { peers },
                socket_path_to_unlink: Some(sock_path),
            })
        } else {
            let mut root = loop {
                match UnixStream::connect(&sock_path) {
                    Ok(s) => break s,
                    Err(_) if Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(err) => {
                        return Err(CudaError::cuda_driver(
                            format!("UnixGroupBootstrap({group_name}).connect"),
                            format!("reachable bootstrap socket `{}`", sock_path.display()),
                            err.to_string(),
                            "timed out connecting peer worker to group bootstrap socket",
                        ));
                    }
                }
            };
            configure_stream_timeouts(&root, timeout, &group_name)?;
            write_all_io(
                &mut root,
                &rank.to_le_bytes(),
                &group_name,
                "handshake.send_rank",
            )?;
            let mut ack = [0u8; 1];
            read_exact_io(&mut root, &mut ack, &group_name, "handshake.recv_ack")?;
            if ack[0] != BOOTSTRAP_ACK {
                return Err(CudaError::cuda_driver(
                    format!("UnixGroupBootstrap({group_name}).handshake"),
                    format!("ack 0x{BOOTSTRAP_ACK:02x}"),
                    format!("0x{:02x}", ack[0]),
                    "unexpected ack byte from bootstrap root",
                ));
            }
            Ok(Self {
                group_name,
                rank,
                world_size,
                role: BootstrapRole::Peer { root },
                socket_path_to_unlink: None,
            })
        }
    }

    /// Creates a [`UnixGroupBootstrap`] directly from pre-connected star-topology `UnixStream`s.
    pub fn from_streams_root(
        group_name: impl Into<String>,
        peers: Vec<UnixStream>,
    ) -> Result<Self, CudaError> {
        let group_name = group_name.into();
        let world_size = u32::try_from(peers.len() + 1).map_err(|_| {
            CudaError::caller_api(
                format!("UnixGroupBootstrap({group_name})"),
                "world_size fitting in u32",
                (peers.len() + 1).to_string(),
                "peer count overflow",
            )
        })?;
        let role = if world_size == 1 {
            BootstrapRole::Single
        } else {
            BootstrapRole::Root { peers }
        };
        Ok(Self {
            group_name,
            rank: 0,
            world_size,
            role,
            socket_path_to_unlink: None,
        })
    }

    /// Creates a non-root [`UnixGroupBootstrap`] from a pre-connected `UnixStream` to rank 0.
    pub fn from_stream_peer(
        group_name: impl Into<String>,
        rank: u32,
        world_size: u32,
        root: UnixStream,
    ) -> Result<Self, CudaError> {
        let group_name = group_name.into();
        if rank == 0 || rank >= world_size {
            return Err(CudaError::caller_api(
                format!("UnixGroupBootstrap({group_name})"),
                format!("peer rank in 1..{world_size}"),
                format!("rank={rank}, world_size={world_size}"),
                "invalid peer rank for UnixGroupBootstrap",
            ));
        }
        Ok(Self {
            group_name,
            rank,
            world_size,
            role: BootstrapRole::Peer { root },
            socket_path_to_unlink: None,
        })
    }

    /// Rank of this worker within the group (`0..world_size`).
    #[must_use]
    pub fn rank(&self) -> u32 {
        self.rank
    }

    /// Number of workers in this topology group.
    #[must_use]
    pub fn world_size(&self) -> u32 {
        self.world_size
    }

    /// Gathers variable-length byte slices from all ranks in rank order `0..world_size`.
    pub fn all_gather_bytes(&mut self, local: &[u8]) -> Result<Vec<Vec<u8>>, CudaError> {
        let group = self.group_name.clone();
        match &mut self.role {
            BootstrapRole::Single => Ok(vec![local.to_vec()]),
            BootstrapRole::Root { peers } => {
                let mut gathered = Vec::with_capacity(self.world_size as usize);
                gathered.push(local.to_vec());
                for peer in peers.iter_mut() {
                    gathered.push(recv_frame(peer, &group, "all_gather.recv")?);
                }
                for peer in peers.iter_mut() {
                    for item in &gathered {
                        send_frame(peer, item, &group, "all_gather.bcast")?;
                    }
                }
                Ok(gathered)
            }
            BootstrapRole::Peer { root } => {
                send_frame(root, local, &group, "all_gather.send")?;
                let mut gathered = Vec::with_capacity(self.world_size as usize);
                for _ in 0..self.world_size {
                    gathered.push(recv_frame(root, &group, "all_gather.recv_bcast")?);
                }
                Ok(gathered)
            }
        }
    }

    /// Host-side group synchronization barrier across all ranks.
    pub fn barrier(&mut self) -> Result<(), CudaError> {
        let group = self.group_name.clone();
        match &mut self.role {
            BootstrapRole::Single => Ok(()),
            BootstrapRole::Root { peers } => {
                for peer in peers.iter_mut() {
                    let mut b = [0u8; 1];
                    read_exact_io(peer, &mut b, &group, "barrier.recv")?;
                }
                for peer in peers.iter_mut() {
                    write_all_io(peer, &[BARRIER_TOKEN], &group, "barrier.release")?;
                }
                Ok(())
            }
            BootstrapRole::Peer { root } => {
                write_all_io(root, &[BARRIER_TOKEN], &group, "barrier.enter")?;
                let mut b = [0u8; 1];
                read_exact_io(root, &mut b, &group, "barrier.wait")?;
                Ok(())
            }
        }
    }

    /// Exchanges one POSIX file descriptor per rank across the group via `SCM_RIGHTS`.
    ///
    /// Returns a vector of length `world_size` where entry `[self.rank]` is `None` and every
    /// peer entry `[other]` holds an imported `OwnedFd` referencing `other`'s exported object.
    pub fn exchange_fds(
        &mut self,
        local_fd: BorrowedFd<'_>,
    ) -> Result<Vec<Option<OwnedFd>>, CudaError> {
        let group = self.group_name.clone();
        let w = self.world_size as usize;
        match &mut self.role {
            BootstrapRole::Single => Ok(vec![None]),
            BootstrapRole::Root { peers } => {
                let mut peer_fds: Vec<OwnedFd> = Vec::with_capacity(w - 1);
                for peer in peers.iter_mut() {
                    peer_fds.push(recv_fd(peer, &group, "exchange_fds.root_recv")?);
                }
                for (dst_idx, peer) in peers.iter_mut().enumerate() {
                    let dst_rank = dst_idx + 1;
                    send_fd(peer, local_fd, &group, "exchange_fds.root_send_r0")?;
                    for (src_idx, fd) in peer_fds.iter().enumerate() {
                        let src_rank = src_idx + 1;
                        if src_rank != dst_rank {
                            send_fd(peer, fd.as_fd(), &group, "exchange_fds.root_relay")?;
                        }
                    }
                }
                let mut out: Vec<Option<OwnedFd>> = Vec::with_capacity(w);
                out.push(None);
                for fd in peer_fds {
                    out.push(Some(fd));
                }
                Ok(out)
            }
            BootstrapRole::Peer { root } => {
                send_fd(root, local_fd, &group, "exchange_fds.peer_send")?;
                let mut out: Vec<Option<OwnedFd>> = Vec::with_capacity(w);
                for src_rank in 0..w {
                    if src_rank == self.rank as usize {
                        out.push(None);
                    } else {
                        out.push(Some(recv_fd(root, &group, "exchange_fds.peer_recv")?));
                    }
                }
                Ok(out)
            }
        }
    }

    /// Broadcasts a single POSIX file descriptor from rank `0` to all non-root ranks via `SCM_RIGHTS`.
    ///
    /// Rank `0` passes `Some(fd)` and receives `Ok(None)`; non-root ranks pass `None` and receive
    /// `Ok(Some(imported_fd))`.
    pub fn broadcast_fd_from_root(
        &mut self,
        root_fd: Option<BorrowedFd<'_>>,
    ) -> Result<Option<OwnedFd>, CudaError> {
        let group = self.group_name.clone();
        match &mut self.role {
            BootstrapRole::Single => Ok(None),
            BootstrapRole::Root { peers } => {
                let fd = root_fd.ok_or_else(|| {
                    CudaError::caller_api(
                        format!("UnixGroupBootstrap({group}).broadcast_fd_from_root"),
                        "Some(root_fd) on rank 0",
                        "None",
                        "rank 0 must supply a file descriptor to broadcast",
                    )
                })?;
                for peer in peers.iter_mut() {
                    send_fd(peer, fd, &group, "broadcast_fd.send")?;
                }
                Ok(None)
            }
            BootstrapRole::Peer { root } => {
                let fd = recv_fd(root, &group, "broadcast_fd.recv")?;
                Ok(Some(fd))
            }
        }
    }
}

fn configure_stream_timeouts(
    stream: &UnixStream,
    timeout: Duration,
    group: &str,
) -> Result<(), CudaError> {
    stream.set_nonblocking(false).map_err(|err| {
        CudaError::cuda_driver(
            format!("UnixGroupBootstrap({group}).set_blocking"),
            "blocking UnixStream",
            err.to_string(),
            "failed to set bootstrap socket to blocking mode",
        )
    })?;
    stream.set_read_timeout(Some(timeout)).map_err(|err| {
        CudaError::cuda_driver(
            format!("UnixGroupBootstrap({group}).set_read_timeout"),
            "configured read timeout",
            err.to_string(),
            "failed to set bootstrap socket read timeout",
        )
    })?;
    stream.set_write_timeout(Some(timeout)).map_err(|err| {
        CudaError::cuda_driver(
            format!("UnixGroupBootstrap({group}).set_write_timeout"),
            "configured write timeout",
            err.to_string(),
            "failed to set bootstrap socket write timeout",
        )
    })
}

fn write_all_io(
    stream: &mut UnixStream,
    buf: &[u8],
    group: &str,
    step: &str,
) -> Result<(), CudaError> {
    stream.write_all(buf).map_err(|err| {
        CudaError::cuda_driver(
            format!("UnixGroupBootstrap({group}).{step}"),
            format!("write {} bytes", buf.len()),
            err.to_string(),
            "bootstrap socket write failed",
        )
    })
}

fn read_exact_io(
    stream: &mut UnixStream,
    buf: &mut [u8],
    group: &str,
    step: &str,
) -> Result<(), CudaError> {
    stream.read_exact(buf).map_err(|err| {
        CudaError::cuda_driver(
            format!("UnixGroupBootstrap({group}).{step}"),
            format!("read {} bytes", buf.len()),
            err.to_string(),
            "bootstrap socket read failed",
        )
    })
}

fn send_frame(
    stream: &mut UnixStream,
    payload: &[u8],
    group: &str,
    step: &str,
) -> Result<(), CudaError> {
    let len = u32::try_from(payload.len()).map_err(|_| {
        CudaError::caller_api(
            format!("UnixGroupBootstrap({group}).{step}"),
            "payload length fitting in u32",
            payload.len().to_string(),
            "bootstrap payload too large",
        )
    })?;
    write_all_io(stream, &len.to_le_bytes(), group, step)?;
    if !payload.is_empty() {
        write_all_io(stream, payload, group, step)?;
    }
    Ok(())
}

fn recv_frame(stream: &mut UnixStream, group: &str, step: &str) -> Result<Vec<u8>, CudaError> {
    let mut len_buf = [0u8; 4];
    read_exact_io(stream, &mut len_buf, group, step)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_PAYLOAD_BYTES {
        return Err(CudaError::cuda_driver(
            format!("UnixGroupBootstrap({group}).{step}"),
            format!("payload <= {MAX_PAYLOAD_BYTES} bytes"),
            format!("{len} bytes"),
            "bootstrap frame exceeds maximum payload size",
        ));
    }
    let mut out = vec![0u8; len];
    if len > 0 {
        read_exact_io(stream, &mut out, group, step)?;
    }
    Ok(out)
}

#[repr(C, align(8))]
struct CmsgStorage([u8; 64]);

fn send_fd(
    stream: &UnixStream,
    fd: BorrowedFd<'_>,
    group: &str,
    step: &str,
) -> Result<(), CudaError> {
    let raw_fd: RawFd = fd.as_raw_fd();
    let mut dummy = [0x46u8; 1];
    let mut iov = libc::iovec {
        iov_base: dummy.as_mut_ptr().cast::<libc::c_void>(),
        iov_len: dummy.len(),
    };
    let fd_size = u32::try_from(std::mem::size_of::<RawFd>()).map_err(|_| {
        CudaError::cuda_driver(step, "RawFd size in u32", "overflow", "RawFd size overflow")
    })?;
    // SAFETY: `CMSG_SPACE` is a pure size calculation for one `RawFd`.
    let cmsg_space = usize::try_from(unsafe { libc::CMSG_SPACE(fd_size) }).map_err(|_| {
        CudaError::cuda_driver(step, "CMSG_SPACE in usize", "overflow", "cmsg size error")
    })?;
    // SAFETY: `CMSG_LEN` is a pure size calculation for one `RawFd`.
    let cmsg_len = usize::try_from(unsafe { libc::CMSG_LEN(fd_size) }).map_err(|_| {
        CudaError::cuda_driver(step, "CMSG_LEN in usize", "overflow", "cmsg len error")
    })?;
    let mut ctrl = CmsgStorage([0u8; 64]);
    if cmsg_space > ctrl.0.len() {
        return Err(CudaError::cuda_driver(
            step,
            "cmsg_space <= 64 bytes",
            cmsg_space.to_string(),
            "control message buffer too small for SCM_RIGHTS",
        ));
    }
    // SAFETY: Zero-initializing POSIX `msghdr` before populating all fields.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = ctrl.0.as_mut_ptr().cast::<libc::c_void>();
    msg.msg_controllen = cmsg_space;

    // SAFETY: `msg.msg_control` is an aligned 64-byte buffer with `msg_controllen == cmsg_space`.
    let cmsg_ptr = unsafe { libc::CMSG_FIRSTHDR(&msg) };
    if cmsg_ptr.is_null() {
        return Err(CudaError::cuda_driver(
            format!("UnixGroupBootstrap({group}).{step}"),
            "non-null cmsghdr",
            "null",
            "CMSG_FIRSTHDR returned null while constructing SCM_RIGHTS message",
        ));
    }
    // SAFETY: `cmsg_ptr` is aligned and points inside `ctrl.0`.
    let cmsg = unsafe { &mut *cmsg_ptr };
    cmsg.cmsg_level = libc::SOL_SOCKET;
    cmsg.cmsg_type = libc::SCM_RIGHTS;
    cmsg.cmsg_len = cmsg_len;
    // SAFETY: `cmsg_ptr` has space for `RawFd` payload as computed by `CMSG_SPACE`.
    let data_ptr = unsafe { libc::CMSG_DATA(cmsg_ptr) };
    // SAFETY: Writing `RawFd` bytes into aligned `SCM_RIGHTS` control payload inside `ctrl.0`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&raw_fd as *const RawFd).cast::<u8>(),
            data_ptr,
            std::mem::size_of::<RawFd>(),
        );
    }

    loop {
        // SAFETY: `stream` is a live connected Unix socket and `msg` points to live stack buffers.
        let n = unsafe { libc::sendmsg(stream.as_raw_fd(), &msg, libc::MSG_NOSIGNAL) };
        if n > 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(CudaError::cuda_driver(
            format!("UnixGroupBootstrap({group}).{step}"),
            "sendmsg(SCM_RIGHTS) > 0",
            err.to_string(),
            "failed to send POSIX file descriptor over UnixStream",
        ));
    }
}

fn recv_fd(stream: &UnixStream, group: &str, step: &str) -> Result<OwnedFd, CudaError> {
    let mut dummy = [0u8; 1];
    let mut iov = libc::iovec {
        iov_base: dummy.as_mut_ptr().cast::<libc::c_void>(),
        iov_len: dummy.len(),
    };
    let fd_size = u32::try_from(std::mem::size_of::<RawFd>()).map_err(|_| {
        CudaError::cuda_driver(step, "RawFd size in u32", "overflow", "RawFd size overflow")
    })?;
    // SAFETY: `CMSG_SPACE` is a pure size calculation for one `RawFd`.
    let cmsg_space = usize::try_from(unsafe { libc::CMSG_SPACE(fd_size) }).map_err(|_| {
        CudaError::cuda_driver(step, "CMSG_SPACE in usize", "overflow", "cmsg size error")
    })?;
    let mut ctrl = CmsgStorage([0u8; 64]);
    if cmsg_space > ctrl.0.len() {
        return Err(CudaError::cuda_driver(
            step,
            "cmsg_space <= 64 bytes",
            cmsg_space.to_string(),
            "control message buffer too small for SCM_RIGHTS",
        ));
    }
    // SAFETY: Zero-initializing POSIX `msghdr` before populating all fields.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = ctrl.0.as_mut_ptr().cast::<libc::c_void>();
    msg.msg_controllen = cmsg_space;

    loop {
        // SAFETY: `stream` is a live connected Unix socket and `msg` points to live stack buffers.
        let n = unsafe { libc::recvmsg(stream.as_raw_fd(), &mut msg, libc::MSG_CMSG_CLOEXEC) };
        if n > 0 {
            break;
        }
        if n == 0 {
            return Err(CudaError::cuda_driver(
                format!("UnixGroupBootstrap({group}).{step}"),
                "SCM_RIGHTS message from peer",
                "EOF",
                "peer closed bootstrap socket before sending file descriptor",
            ));
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(CudaError::cuda_driver(
            format!("UnixGroupBootstrap({group}).{step}"),
            "recvmsg(SCM_RIGHTS) > 0",
            err.to_string(),
            "failed to receive POSIX file descriptor over UnixStream",
        ));
    }

    if (msg.msg_flags & libc::MSG_CTRUNC) != 0 {
        return Err(CudaError::cuda_driver(
            format!("UnixGroupBootstrap({group}).{step}"),
            "untruncated SCM_RIGHTS control payload",
            "MSG_CTRUNC",
            "kernel truncated SCM_RIGHTS ancillary data",
        ));
    }
    // SAFETY: `msg` was populated by `recvmsg` using `ctrl.0`.
    let cmsg_ptr = unsafe { libc::CMSG_FIRSTHDR(&msg) };
    if cmsg_ptr.is_null() {
        return Err(CudaError::cuda_driver(
            format!("UnixGroupBootstrap({group}).{step}"),
            "SCM_RIGHTS control header",
            "none",
            "bootstrap message arrived without SCM_RIGHTS file descriptor",
        ));
    }
    // SAFETY: `cmsg_ptr` is aligned and points inside `ctrl.0`.
    let cmsg = unsafe { &*cmsg_ptr };
    if cmsg.cmsg_level != libc::SOL_SOCKET || cmsg.cmsg_type != libc::SCM_RIGHTS {
        return Err(CudaError::cuda_driver(
            format!("UnixGroupBootstrap({group}).{step}"),
            "SOL_SOCKET / SCM_RIGHTS",
            format!("level={}, type={}", cmsg.cmsg_level, cmsg.cmsg_type),
            "unexpected ancillary control message type on bootstrap socket",
        ));
    }
    // SAFETY: `cmsg_ptr` points to a validated `SCM_RIGHTS` header containing one `RawFd`.
    let data_ptr = unsafe { libc::CMSG_DATA(cmsg_ptr) };
    let mut raw_fd: RawFd = -1;
    // SAFETY: Reading `RawFd` bytes from the `SCM_RIGHTS` control payload.
    unsafe {
        std::ptr::copy_nonoverlapping(
            data_ptr,
            (&mut raw_fd as *mut RawFd).cast::<u8>(),
            std::mem::size_of::<RawFd>(),
        );
    }
    if raw_fd < 0 {
        return Err(CudaError::cuda_driver(
            format!("UnixGroupBootstrap({group}).{step}"),
            "valid non-negative RawFd",
            raw_fd.to_string(),
            "received invalid file descriptor via SCM_RIGHTS",
        ));
    }
    // SAFETY: `raw_fd` was newly created in this process by kernel `SCM_RIGHTS` (`MSG_CMSG_CLOEXEC`).
    Ok(unsafe { OwnedFd::from_raw_fd(raw_fd) })
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Write;
    use std::os::fd::AsFd;
    use std::os::unix::fs::FileExt;

    use super::*;

    #[test]
    fn unix_group_bootstrap_all_gather_barrier_exchange_and_broadcast_fd() {
        let dir = std::env::temp_dir().join(format!("veriengine-ipc-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let world = 3u32;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..world {
                let d = dir.clone();
                handles.push(scope.spawn(move || {
                    let mut boot = UnixGroupBootstrap::bind_or_connect(
                        &d,
                        "tp",
                        rank,
                        world,
                        Duration::from_secs(5),
                    )
                    .expect("bootstrap connect");

                    let payload = format!("rank-{rank}");
                    let gathered = boot
                        .all_gather_bytes(payload.as_bytes())
                        .expect("all_gather");
                    assert_eq!(
                        gathered,
                        vec![b"rank-0".to_vec(), b"rank-1".to_vec(), b"rank-2".to_vec()]
                    );
                    boot.barrier().expect("barrier");

                    let fpath = d.join(format!("peer-{rank}.txt"));
                    std::fs::write(&fpath, format!("fd-data-{rank}")).unwrap();
                    let local_file = File::open(&fpath).unwrap();
                    let exchanged = boot.exchange_fds(local_file.as_fd()).expect("exchange_fds");
                    assert_eq!(exchanged.len(), world as usize);
                    for (src_rank, opt_fd) in exchanged.into_iter().enumerate() {
                        if src_rank == rank as usize {
                            assert!(opt_fd.is_none());
                        } else {
                            let f = File::from(opt_fd.expect("peer fd"));
                            let expected = format!("fd-data-{src_rank}");
                            let mut buf = vec![0u8; expected.len()];
                            f.read_exact_at(&mut buf, 0).unwrap();
                            assert_eq!(buf, expected.as_bytes());
                        }
                    }

                    let root_file = if rank == 0 {
                        let rp = d.join("root-bcast.txt");
                        let mut f = File::create(&rp).unwrap();
                        f.write_all(b"multicast-root-handle").unwrap();
                        Some(File::open(&rp).unwrap())
                    } else {
                        None
                    };
                    let bcast_fd = boot
                        .broadcast_fd_from_root(root_file.as_ref().map(AsFd::as_fd))
                        .expect("broadcast_fd");
                    if rank == 0 {
                        assert!(bcast_fd.is_none());
                    } else {
                        let f = File::from(bcast_fd.expect("received root fd"));
                        let expected = b"multicast-root-handle";
                        let mut buf = vec![0u8; expected.len()];
                        f.read_exact_at(&mut buf, 0).unwrap();
                        assert_eq!(&buf, expected);
                    }
                }));
            }
            for h in handles {
                h.join().expect("worker thread succeeded");
            }
        });

        let _ = std::fs::remove_dir_all(&dir);
    }
}
