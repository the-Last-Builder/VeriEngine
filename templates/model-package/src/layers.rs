//! The page/slot address is a separate bounded dimension for each row.
//! Only active tokens write pages. Null recurrent slots have no state access.
use crate::ToyModelConfig;
use crate::artifacts::Kernels;
use crate::vector::{Scratch, Vector, local};
use veriengine::step::{Access, DType, DimExpr, OpBuilder, ParamIdx, ResourceSlice as Slice};

const ROW: u64 = 32 * 4;

fn row(buffer: ParamIdx, index: impl Into<DimExpr>) -> Slice {
    Slice::param(buffer).at_byte_offset(index.into() * ROW)
}

pub(crate) fn embedding(o: &mut OpBuilder, k: &Kernels) {
    o.buf("tok", DType::U32, Access::In);
    o.buf("pos", DType::U32, Access::In);
    let embed = o.buf("embed", DType::F32, Access::In);
    let positions = o.buf("pos_scale", DType::F32, Access::In);
    let out = o.buf("out", DType::F32, Access::Out);
    let active = o.dim("active");
    let i = o.dim("row");
    let t = o.dim("token");
    let p = o.dim("position");
    let pair = local(o, "pair", 64);
    k.copy
        .launch(o, 1u64, 32, [row(embed, t), pair.clone()])
        .when(active, 1, 1);
    k.copy
        .launch(
            o,
            1u64,
            32,
            [row(positions, p), pair.clone().at_byte_offset(ROW)],
        )
        .when(active, 1, 1);
    k.add
        .launch(o, 1u64, 32, [pair, row(out, i)])
        .when(active, 1, 1);
}

pub(crate) fn residual(o: &mut OpBuilder, k: &Kernels) {
    let pair = o.buf("pair", DType::F32, Access::In);
    let out = o.buf("out", DType::F32, Access::Out);
    let n = o.dim("tokens");
    k.add
        .launch(o, n, 32, [Slice::param(pair), Slice::param(out)]);
}

pub(crate) fn write_kv(o: &mut OpBuilder, k: &Kernels, stride: u64) {
    let qkv = o.buf("qkv", DType::F32, Access::In);
    let kv = o.state("kv_state", Access::InOut);
    let active = o.dim("active");
    let i = DimExpr::param(o.dim("row"));
    let page = o.dim("page");
    let offset = o.dim("offset");
    let addr = DimExpr::param(page) * stride + DimExpr::param(offset) * (2 * ROW);
    for j in 0..2u64 {
        k.persist
            .launch(
                o,
                1u64,
                1,
                [
                    row(qkv, i.clone() * 3u64 + j + 1u64),
                    Slice::param(kv).at_byte_offset(addr.clone() + j * ROW),
                ],
            )
            .when(active, 1, 1);
    }
}

pub(crate) fn attention(
    o: &mut OpBuilder,
    k: &Kernels,
    cfg: &ToyModelConfig,
    context: u64,
    stride: u64,
) {
    let qkv = o.buf("qkv", DType::F32, Access::In);
    for name in ["pos", "seq_idx", "page_table", "seq_lens"] {
        o.buf(name, DType::U32, Access::In);
    }
    let kv = o.state("kv_state", Access::In);
    let out = o.buf("out", DType::F32, Access::Out);
    let active = o.dim("active");
    let i = DimExpr::param(o.dim("row"));
    let n = context.next_multiple_of(32);
    let tpp = u64::from(cfg.tokens_per_page);
    let scratch = Scratch::new(o, n, 1);
    let keys = local(o, "keys", n * 32);
    let values = local(o, "values", n * 32);
    let scores = local(o, "scores", n);
    let ones = local(o, "ones", n);
    let denom = local(o, "sum", 1);
    let weighted = local(o, "weighted", 32);

    let last = o.dim("last");
    let count = DimExpr::param(last) + 1u64;
    let history: Vec<_> = (0..cfg.max_pages_per_seq())
        .map(|p| o.dim(format!("history_{p}")))
        .collect();
    let q = row(qkv, i.clone() * 3u64);
    let dst = row(out, i);
    let mut v = Vector {
        op: o,
        kernels: k,
        active,
        min: 1,
        max: 1,
    };
    for (base, page) in (0u64..).zip(history) {
        let start = base * tpp;
        let stop = if start + tpp >= context {
            n
        } else {
            start + tpp
        };
        for j in start..stop {
            // Clamp the last partial page to its last initialized record.
            // Every additional page reads record zero of the first page.
            let ordinal = j.min(context - 1);
            let offset = DimExpr::param(last).clamp(start, ordinal - start);
            let addr = DimExpr::param(page) * stride + offset * (2 * ROW);
            v.run(
                k.unpack,
                32,
                [
                    Slice::param(kv).at_byte_offset(addr),
                    keys.clone().at_byte_offset(j * ROW),
                    values.clone().at_byte_offset(j * ROW),
                ],
            );
        }
    }
    v.op.gemm(q, keys.clone(), scores.clone(), 1u64, n, 32u64)
        .trans_b(true)
        .when(active, 1, 1);
    let weights = v.exponential(&scratch, scores.clone(), n, false);
    v.run(k.one, n, [weights.clone(), ones.clone()]);
    // The two reductions have the exact causal length, excluding all padding.
    v.op.gemm(
        weights.clone(),
        ones.clone(),
        denom.clone(),
        1u64,
        1u64,
        count.clone(),
    )
    .when(active, 1, 1);
    v.op.gemm(
        weights,
        values.clone(),
        weighted.clone(),
        1u64,
        32u64,
        count,
    )
    .when(active, 1, 1);
    let inv = v.reciprocal(&scratch, denom.clone(), false);
    v.run(k.normalize, 32, [weighted.clone(), inv, dst]);
}

pub(crate) fn recurrent(o: &mut OpBuilder, k: &Kernels, stride: u64) {
    let ug = o.buf("ug", DType::F32, Access::In);
    o.buf("seq_idx", DType::U32, Access::In);
    o.buf("slot_ids", DType::U32, Access::In);
    let state = o.state("rec_state", Access::InOut);
    let out = o.buf("out", DType::F32, Access::Out);
    let i = DimExpr::param(o.dim("row"));
    let slot = o.dim("slot");
    let mode = o.dim("mode");
    let scratch = Scratch::new(o, 32, 32);
    let pair = local(o, "pair", 64);
    let hidden = local(o, "hidden", 32);
    let dst = row(out, i.clone());
    let prev = Slice::param(state).at_byte_offset(DimExpr::param(slot) * stride);
    // ws_rec has a fixed row for every padded call. A null slot leaves it zero.
    k.zero
        .launch(o, 1u64, 32, [Slice::param(ug), dst.clone()])
        .when(mode, 1, 1);
    let mut v = Vector {
        op: o,
        kernels: k,
        active: mode,
        min: 2,
        max: 2,
    };
    v.run(k.copy, 32, [prev.clone(), pair.clone()]);
    v.run(
        k.copy,
        32,
        [row(ug, i.clone() * 2u64), pair.clone().at_byte_offset(ROW)],
    );
    v.run(k.average, 32, [pair, hidden.clone()]);
    v.run(k.persist, 1, [hidden.clone(), prev]);
    let denom = v.exponential(&scratch, row(ug, i * 2u64 + 1u64), 32, true);
    let gate = v.reciprocal(&scratch, denom, true);
    v.run(k.multiply, 32, [hidden, gate, dst]);
}
