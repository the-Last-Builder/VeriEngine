//! Physical footprint of one fetched linear tensor tile, not an issue,
//! completion, or permission to access bytes. PTX operands and box dimensions
//! list the fastest axis first; the backing VeriMath shape is row-major.
use super::*;
use binding::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{OpSpec, Storage};

pub mod binding;
mod controls;
pub mod footprint;
pub mod parameter;
pub mod payload;

verus! {

/// `barrier` distinguishes G2S (the actual resolved object) from S2G (None).
pub ghost struct Request {
    pub desc: Descriptor,
    pub allocation: Allocation,
    pub shape: Shape,
    pub dtype: Storage,
    pub shared: int,
    pub x: int,
    pub y: int,
    pub barrier: Option<int>,
}

impl Request {
    pub open spec fn width(self) -> int {
        match self.dtype {
            Storage::Bf16 => 2,
            Storage::F32 => 4,
            _ => 0,
        }
    }

    pub open spec fn cols(self) -> int {
        self.desc.map.box_dims@[0] as int
    }

    pub open spec fn rows(self) -> int {
        if self.desc.map.box_dims@.len() == 1 {
            1
        } else {
            self.desc.map.box_dims@[1] as int
        }
    }

    pub open spec fn count(self) -> int {
        self.rows() * self.cols()
    }

    /// The full box, including zero-filled lanes, contributes transaction bytes.
    pub open spec fn bytes(self) -> int {
        self.count() * self.width()
    }

    pub open spec fn pitch(self) -> int {
        self.shape[self.shape.len() - 1]
    }

    pub open spec fn height(self) -> int {
        if self.shape.len() == 1 {
            1
        } else {
            self.shape[0]
        }
    }

    /// Conservative profile: 128-byte aligned shared tile, dense global
    /// rows, no interleave or swizzle, signed coordinates throughout the box.
    /// A crossing store is unsupported here, not a claim of a hardware fault.
    pub open spec fn supported(self) -> bool {
        let m = self.desc.map;
        let rank = self.shape.len();
        let stride = self.pitch() * self.width();
        &&& self.dtype == Storage::Bf16 || self.dtype == Storage::F32
        &&& 1 <= rank <= 2 && m.box_dims@.len() == rank && m.elem_strides@.len() == rank
        &&& m.swizzle == SwizzleKind::Linear && m.elem_strides@[0] == 1
        &&& rank == 1 ==> self.y == 0
        &&& rank == 2 ==> m.elem_strides@[1] == 1 && stride % 16 == 0 && stride < 1099511627776
        &&& 1 <= self.pitch() <= 4294967296 && 1 <= self.height() <= 4294967296
        &&& 1 <= self.cols() <= 256 && 1 <= self.rows() <= 256
        &&& (self.cols() * self.width()) % 16 == 0
        &&& -2147483648 <= self.x && self.x + self.cols() <= 2147483648
        &&& -2147483648 <= self.y && self.y + self.rows() <= 2147483648
        &&& self.allocation.base > 0 && self.allocation.base % 16 == 0
        &&& self.height() * self.pitch() * self.width() <= self.allocation.bytes
        &&& self.allocation.base + self.allocation.bytes <= 18446744073709551616
        &&& self.shared % 128 == 0
        &&& (self.barrier is Some && m.oob_zero) || (0 <= self.x && self.x + self.cols()
            <= self.pitch() && 0 <= self.y && self.y + self.rows() <= self.height())
    }
}

/// Index by backing buffer, never by parameter or descriptor number. This
/// profile requires unique physical ownership, not just distinct base values.
pub open spec fn owns(b: Binding, id: u32, a: Allocation) -> bool {
    &&& b.buffers.dom().contains(id) && b.buffers[id] == a
    &&& forall|k: u32|
        k != id && b.buffers.dom().contains(k) ==> {
            let other = #[trigger] b.buffers[k];
            a.base + a.bytes <= other.base || other.base + other.bytes <= a.base
        }
}

pub open spec fn signed(word: int) -> int {
    if word < 2147483648 {
        word
    } else {
        word - 4294967296
    }
}

pub proof fn lemma_signed(s: ThreadState, r: Reg32, word: int)
    requires
        spec_state_well_formed(s),
        spec_current_r(s, r) == Ok(word),
    ensures
        -2147483648 <= signed(word) < 2147483648,
        signed(word) % 4294967296 == word,
{
    assert(s.r[r.id as int] == Some(word));
}

pub open spec fn contains(l: &CoreLaunch, p: Placement, id: u32, start: int, n: int) -> bool {
    match placement::binding(l, p, id) {
        Some(r) => r.base <= start && start + n <= r.base + r.bytes,
        None => false,
    }
}

pub open spec fn in_region(l: &CoreLaunch, p: Placement, start: int, n: int) -> bool {
    exists|k: u32| contains(l, p, k, start, n)
}

/// Use actual live operands, not a caller-supplied tile or the unprinted
/// map ID as a substitute for the descriptor address. Only the declaration
/// referenced by that ID is allowed to match the live `%rd` value.
pub open spec fn request(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
) -> Option<Request> {
    let operands = if s.pc < lines.len() && ctx.target_arch == l.target_arch
        && spec_state_well_formed(s) {
        match lines[s.pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
            } => match resolve_target(l, p, s, mbar) {
                Some(a) => Some((map_id, desc_rd, dst_smem, coords@, Some(a))),
                None => None,
            },
            FlatPtxLine::Inst {
                inst: KernelInst::TmaStoreS2G { map_id, desc_rd, src_smem, coords },
            } => Some((map_id, desc_rd, src_smem, coords@, None)),
            _ => None,
        }
    } else {
        None
    };
    if let Some((id, rd, r, regs, barrier)) = operands {
        if let (Some(desc), Ok(shared)) = (descriptor(l, b, id), spec_current_r(s, r)) {
            let bid = desc.map.buf_id;
            if spec_current_rd(s, rd) == Ok(desc.address) && bid < op.domain.buffers@.len()
                && b.buffers.dom().contains(bid) && 1 <= regs.len() <= 2 && regs.len()
                == desc.map.box_dims@.len() && spec_current_r(s, regs[0]) is Ok && (regs.len() == 1
                || spec_current_r(s, regs[1]) is Ok) {
                let q = Request {
                    desc,
                    allocation: b.buffers[bid],
                    shape: buffer_shape(op, inp, bid as int),
                    dtype: op.domain.buffers@[bid as int].dtype,
                    shared,
                    x: signed(spec_current_r(s, regs[0])->Ok_0),
                    y: if regs.len() == 1 {
                        0
                    } else {
                        signed(spec_current_r(s, regs[1])->Ok_0)
                    },
                    barrier,
                };
                if q.supported() && owns(b, bid, q.allocation) && in_region(l, p, shared, q.bytes())
                    && (barrier is None || barrier->Some_0 + 8 <= shared || shared + q.bytes()
                    <= barrier->Some_0) {
                    Some(q)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    }
}

pub open spec fn operands(
    q: Request,
    s: ThreadState,
    id: u32,
    rd: Reg64,
    r: Reg32,
    regs: Seq<Reg32>,
) -> bool {
    &&& q.desc.map.map_id == id && spec_current_rd(s, rd) == Ok(q.desc.address)
    &&& spec_current_r(s, r) == Ok(q.shared)
    &&& regs.len() == q.shape.len() && 1 <= regs.len() <= 2
    &&& spec_current_r(s, regs[0]) is Ok && q.x == signed(spec_current_r(s, regs[0])->Ok_0)
    &&& regs.len() == 2 ==> spec_current_r(s, regs[1]) is Ok && q.y == signed(
        spec_current_r(s, regs[1])->Ok_0,
    )
}

pub proof fn lemma_request(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    q: Request,
) -> (region_id: u32)
    requires
        request(op, inp, l, b, p, lines, ctx, s) == Some(q),
    ensures
        ctx.target_arch == l.target_arch && spec_state_well_formed(s) && s.pc < lines.len(),
        descriptor(l, b, q.desc.map.map_id) == Some(q.desc),
        q.supported() && placement::admissible(l, p),
        0 < q.bytes() <= 1048575 && q.bytes() % 16 == 0,
        contains(l, p, region_id, q.shared, q.bytes()),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        ({
            let bid = q.desc.map.buf_id;
            &&& bid < op.domain.buffers@.len() && owns(b, bid, q.allocation)
            &&& q.shape == buffer_shape(op, inp, bid as int)
            &&& q.dtype == op.domain.buffers@[bid as int].dtype
        }),
        match lines[s.pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
            } => {
                &&& operands(q, s, map_id, desc_rd, dst_smem, coords@)
                &&& q.barrier is Some && resolve_target(l, p, s, mbar) == q.barrier
                &&& q.barrier->Some_0 + 8 <= q.shared || q.shared + q.bytes() <= q.barrier->Some_0
            },
            FlatPtxLine::Inst {
                inst: KernelInst::TmaStoreS2G { map_id, desc_rd, src_smem, coords },
            } => {
                &&& operands(q, s, map_id, desc_rd, src_smem, coords@)
                &&& q.barrier is None
            },
            _ => false,
        },
{
    hide(placement::binding);
    hide(resolve_target);
    hide(owns);
    hide(buffer_shape);
    hide(descriptor);
    hide(spec_state_well_formed);
    match lines[s.pc as int]->Inst_inst {
        KernelInst::TmaLoadG2S { map_id, .. } | KernelInst::TmaStoreS2G { map_id, .. } => {
            binding::lemma_descriptor(l, b, map_id, q.desc);
        },
        _ => {},
    }
    let id = choose|k: u32| contains(l, p, k, q.shared, q.bytes());
    assert(contains(l, p, id, q.shared, q.bytes()));
    placement::lemma_bound_region(l, p, id, placement::binding(l, p, id)->Some_0);
    footprint::lemma_bytes(q);
    id
}

} // verus!
