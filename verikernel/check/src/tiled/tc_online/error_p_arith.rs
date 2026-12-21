//! Pure real-arithmetic magnitude and residual inequalities for one rescale step
//! (`t < 128`, `k <= 4096`) and one `bc in {32, 64}` Stage-2 tile step.
use super::types::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

/// Bundled pure-real inputs for one online rescale arithmetic step (`t -> t + 1`).
pub ghost struct TcRescaleArithCtx {
    pub t: int,
    pub k: int,
    pub mv: real,
    pub mv2: real,
    pub nv: real,
    pub nv2: real,
    pub av: real,
    pub a_err: real,
    pub dn: real,
    pub dm: real,
}

/// Bundled pure-real inputs for one `bc in {32, 64}` tile accumulation step.
pub ghost struct TcTileArithCtx {
    pub t: int,
    pub lo: int,
    pub bc: int,
    pub mv0: real,
    pub mv_next: real,
    pub nv0: real,
    pub nv_next: real,
    pub sum_pb: real,
    pub sum_mw: real,
    pub dn_tile: real,
    pub dm_tile: real,
}

/// Pure real arithmetic bounds for one rescale step (`t -> t + 1`, `t < 128`, `k <= 4096`).
pub proof fn lemma_tc_rescale_arith(ctx: TcRescaleArithCtx)
    requires
        0 <= ctx.t < 128,
        0 <= ctx.k <= 4096,
        0real <= ctx.mv <= tc_cm_at(ctx.t, ctx.k) * (ctx.k as real),
        0real <= ctx.mv2,
        ctx.k == 0 ==> ctx.mv2 == 0real,
        0real <= ctx.av <= 1real + 1real / 1048576real,
        ctx.a_err == ctx.av / 16384real + two(-123),
        abs(ctx.nv) <= tc_cn_at(ctx.t, ctx.k) * ctx.mv + ((ctx.t + ctx.k) as real) / 4194304real,
        ctx.nv2 == ctx.nv * ctx.av + ctx.dn,
        ctx.mv2 == ctx.mv * ctx.av + ctx.dm,
        abs(ctx.dn) <= (abs(ctx.nv) * ctx.av) / 16777216real + two(-149),
        abs(ctx.dm) <= (ctx.mv * ctx.av) / 16777216real + two(-149),
        two(-123) == 4real * two(-125),
        0real < two(-125) < 1real / 1000000000000000real,
        0real < two(-149) < 1real / 1000000000000000real,
    ensures
        ctx.mv2 <= tc_cm_at(ctx.t + 1, ctx.k) * (ctx.k as real),
        abs(ctx.nv2) <= tc_cn_at(ctx.t + 1, ctx.k) * ctx.mv2 + ((ctx.t + 1 + ctx.k) as real)
            / 4194304real,
        ({
            let eps = 15real / 1024real + (3 * ctx.t) as real / 16384real + (ctx.k as real)
                / 2097152real;
            let del = ((ctx.t + ctx.k) as real) / 1048576real;
            eps * ctx.mv * (ctx.av + ctx.a_err) + del + ctx.a_err * (abs(ctx.nv) + ctx.mv) + abs(
                ctx.dn,
            ) + abs(ctx.dm) <= tc_err_at(ctx.t + 1, ctx.k, ctx.mv2)
        }),
{
    let t = ctx.t;
    let k = ctx.k;
    let mv = ctx.mv;
    let mv2 = ctx.mv2;
    let nv = ctx.nv;
    let av = ctx.av;
    let a_err = ctx.a_err;
    let cm = tc_cm_at(t, k);
    let cn = tc_cn_at(t, k);
    let cm2 = tc_cm_at(t + 1, k);
    let cn2 = tc_cn_at(t + 1, k);
    let mva = mv * av;
    let y_add = ((t + k) as real) / 4194304real;
    let eps = 15real / 1024real + (3 * t) as real / 16384real + (k as real) / 2097152real;
    let del = ((t + k) as real) / 1048576real;
    let tiny = 1real / 1000000000000000real;
    assert(0real <= cm <= 2real && 1real <= cn <= 17real / 16real && 0real <= y_add <= 1real
        / 512real && 0real <= eps <= 1real / 20real);
    assert(0real <= mva && mv <= 2real * (k as real) && mv <= 8192real) by (nonlinear_arith)
        requires
            0 <= k <= 4096 && 0real <= mv <= cm * (k as real) && 0real <= cm <= 2real,
            0real <= av && mva == mv * av,
    ;
    assert(mv2 <= cm2 * (k as real)) by (nonlinear_arith)
        requires
            k == 0 ==> mv2 == 0real,
            0 <= k <= 4096 && 0real <= mv <= cm * (k as real) && mv <= 2real * (k as real),
            cm2 == cm + 1real / 1024real && 0real <= av <= 1real + 1real / 1048576real,
            mva == mv * av && mv2 == mva + ctx.dm,
            abs(ctx.dm) <= mva / 16777216real + tiny && tiny == 1real / 1000000000000000real,
    ;
    let r = 16777216real / 16777215real;
    assert(mva <= r * (mv2 + tiny)) by (nonlinear_arith)
        requires
            0real <= mva && mv2 == mva + ctx.dm && r == 16777216real / 16777215real,
            abs(ctx.dm) <= mva / 16777216real + tiny && tiny == 1real / 1000000000000000real,
    ;
    let nva = abs(nv) * av;
    assert(0real <= nva && nva <= cn * mva + av * y_add && nva <= (17real / 16real) * mva + av
        * y_add && abs(nv) <= (17real / 16real) * mv + y_add && abs(nv) + mv <= 17000real)
        by (nonlinear_arith)
        requires
            0real <= mv <= 8192real && 0real <= av && mva == mv * av && nva == abs(nv) * av,
            1real <= cn <= 17real / 16real && 0real <= y_add <= 1real / 512real,
            abs(nv) <= cn * mv + y_add,
    ;
    assert(abs(ctx.nv2) <= (1real + 1real / 16777216real) * nva + tiny) by (nonlinear_arith)
        requires
            ctx.nv2 == nv * av + ctx.dn && nva == abs(nv) * av && 0real <= av,
            abs(ctx.dn) <= nva / 16777216real + tiny && tiny == 1real / 1000000000000000real,
    ;
    assert(abs(ctx.nv2) <= cn2 * mv2 + y_add + 1real / 4194304real) by (nonlinear_arith)
        requires
            0real <= mva <= r * (mv2 + tiny) && 0real <= mv2 && r == 16777216real / 16777215real,
            1real <= cn <= 17real / 16real && cn2 == cn + 1real / 1048576real,
            0real <= av <= 1real + 1real / 1048576real && 0real <= y_add <= 1real / 512real,
            0real <= nva <= cn * mva + av * y_add,
            abs(ctx.nv2) <= (1real + 1real / 16777216real) * nva + tiny,
            tiny == 1real / 1000000000000000real,
    ;
    let t1 = eps * mv * (av + a_err);
    let t2 = a_err * (abs(nv) + mv);
    let t3 = abs(ctx.dn) + abs(ctx.dm);
    assert(t1 <= (eps + 1real / 262144real) * mva + 1real / 1000000000real) by (nonlinear_arith)
        requires
            0real <= eps <= 1real / 20real && 0real <= mv <= 8192real && 0real <= av,
            mva == mv * av && t1 == eps * mv * (av + a_err),
            a_err == av / 16384real + 4real * two(-125),
            0real < two(-125) < 1real / 1000000000000000real,
    ;
    assert(t2 <= (33real / 16real / 16384real) * mva + 1real / 4194304real) by (nonlinear_arith)
        requires
            0real <= mv <= 8192real && 0real <= av <= 1real + 1real / 1048576real,
            mva == mv * av && nva == abs(nv) * av && t2 == a_err * (abs(nv) + mv),
            abs(nv) + mv <= 17000real && nva <= (17real / 16real) * mva + av * y_add,
            0real <= y_add <= 1real / 512real,
            a_err == av / 16384real + 4real * two(-125),
            0real < two(-125) < 1real / 1000000000000000real,
    ;
    assert(t3 <= (33real / 16real / 16777216real) * mva + 1real / 4194304real) by (nonlinear_arith)
        requires
            0real <= mva && 0real <= av <= 1real + 1real / 1048576real,
            0real <= nva <= (17real / 16real) * mva + av * y_add && 0real <= y_add <= 1real
                / 512real,
            t3 == abs(ctx.dn) + abs(ctx.dm),
            abs(ctx.dn) <= nva / 16777216real + tiny && abs(ctx.dm) <= mva / 16777216real + tiny,
            tiny == 1real / 1000000000000000real,
    ;
    assert(t1 + del + t2 + t3 <= (eps + 3real / 16384real) * mv2 + del + 1real / 1048576real)
        by (nonlinear_arith)
        requires
            0real <= eps <= 1real / 20real && 0real <= mv2,
            0real <= mva <= r * (mv2 + tiny) && r == 16777216real / 16777215real,
            tiny == 1real / 1000000000000000real,
            t1 <= (eps + 1real / 262144real) * mva + 1real / 1000000000real,
            t2 <= (33real / 16real / 16384real) * mva + 1real / 4194304real,
            t3 <= (33real / 16real / 16777216real) * mva + 1real / 4194304real,
    ;
}

/// Pure real arithmetic bounds for one `bc in {32, 64}` Stage-2 tile accumulation step.
pub proof fn lemma_tc_tile_arith(ctx: TcTileArithCtx)
    requires
        0 <= ctx.t <= 128,
        ctx.bc == 32 || ctx.bc == 64,
        0 <= ctx.lo && ctx.lo + ctx.bc <= 4096,
        0real <= ctx.mv0 <= tc_cm_at(ctx.t, ctx.lo) * (ctx.lo as real),
        ctx.mv0 <= ctx.mv_next,
        abs(ctx.nv0) <= tc_cn_at(ctx.t, ctx.lo) * ctx.mv0 + ((ctx.t + ctx.lo) as real)
            / 4194304real,
        0real <= ctx.sum_mw <= (ctx.bc as real) * (129real / 128real),
        0real <= ctx.sum_pb <= (257real / 256real) * ctx.sum_mw + (ctx.bc as real) * two(-134),
        ctx.mv_next == ctx.mv0 + ctx.sum_mw + ctx.dm_tile,
        abs(ctx.dm_tile) <= ((ctx.bc as real) / 8388608real) * (ctx.mv0 + ctx.sum_mw) + (2
            * ctx.bc) as real * two(-149),
        abs(ctx.dn_tile) <= ((ctx.bc as real) / 16777216real) * ctx.mv_next + (ctx.bc as real)
            / 67108864real,
        abs(ctx.nv_next) <= (1real + 48real / 16777216real) * (abs(ctx.nv0) + ctx.sum_pb) + 16real
            / 16777216real,
        0real < two(-134) < 1real / 1000000000000000real,
        0real < two(-149) < 1real / 1000000000000000real,
    ensures
        ctx.mv_next <= tc_cm_at(ctx.t, ctx.lo + ctx.bc) * ((ctx.lo + ctx.bc) as real),
        abs(ctx.nv_next) <= tc_cn_at(ctx.t, ctx.lo + ctx.bc) * ctx.mv_next + ((ctx.t + ctx.lo
            + ctx.bc) as real) / 4194304real,
        tc_err_at(ctx.t, ctx.lo, ctx.mv0) + (15real / 1024real) * ctx.sum_mw + (12 * ctx.bc) as real
            / 16777216real + abs(ctx.dn_tile) + abs(ctx.dm_tile) <= tc_err_at(
            ctx.t,
            ctx.lo + ctx.bc,
            ctx.mv_next,
        ),
{
    let t = ctx.t;
    let lo = ctx.lo;
    let bc = ctx.bc;
    let hi = lo + bc;
    let s = ctx.mv0 + ctx.sum_mw;
    let cm0 = tc_cm_at(t, lo);
    let cm1 = tc_cm_at(t, hi);
    let cn0 = tc_cn_at(t, lo);
    let cn1 = tc_cn_at(t, hi);
    let tiny = 1real / 1000000000000000real;
    assert(abs(ctx.dm_tile) <= ((bc as real) / 8388608real) * s + (2 * bc) as real * tiny
        && ctx.sum_pb <= (257real / 256real) * ctx.sum_mw + (bc as real) * tiny)
        by (nonlinear_arith)
        requires
            bc == 32 || bc == 64,
            s == ctx.mv0 + ctx.sum_mw,
            abs(ctx.dm_tile) <= ((bc as real) / 8388608real) * s + (2 * bc) as real * two(-149),
            ctx.sum_pb <= (257real / 256real) * ctx.sum_mw + (bc as real) * two(-134),
            0real < two(-134) < tiny && 0real < two(-149) < tiny,
    ;
    assert(3real / 2real <= cm0 <= cm1 && cm0 <= 2real && 33real / 32real <= cn0 <= 17real / 16real
        && cn1 == cn0 + (bc as real) / 524288real);
    assert(ctx.mv0 <= 8192real && ctx.mv_next <= cm1 * (hi as real)) by (nonlinear_arith)
        requires
            bc == 32 || bc == 64,
            0 <= lo && hi == lo + bc <= 4096,
            0real <= ctx.mv0 <= cm0 * (lo as real) && 3real / 2real <= cm0 <= cm1 && cm0 <= 2real,
            0real <= ctx.sum_mw <= (bc as real) * (129real / 128real),
            s == ctx.mv0 + ctx.sum_mw && ctx.mv_next == s + ctx.dm_tile,
            abs(ctx.dm_tile) <= ((bc as real) / 8388608real) * s + (2 * bc) as real * tiny,
            tiny == 1real / 1000000000000000real,
    ;
    let r_m = 1real + 129real / 16777216real;
    assert(s <= r_m * (ctx.mv_next + 128real * tiny)) by (nonlinear_arith)
        requires
            bc == 32 || bc == 64,
            0real <= s && 0real <= ctx.mv_next && ctx.mv_next == s + ctx.dm_tile,
            abs(ctx.dm_tile) <= ((bc as real) / 8388608real) * s + (2 * bc) as real * tiny,
            r_m == 1real + 129real / 16777216real && tiny == 1real / 1000000000000000real,
    ;
    let y0 = ((t + lo) as real) / 4194304real;
    assert(0real <= y0 <= 1real / 512real);
    assert(abs(ctx.nv0) + ctx.sum_pb <= cn0 * s + y0 + 64real * tiny) by (nonlinear_arith)
        requires
            bc == 32 || bc == 64,
            0real <= ctx.mv0 && 0real <= ctx.sum_mw && s == ctx.mv0 + ctx.sum_mw,
            33real / 32real <= cn0,
            abs(ctx.nv0) <= cn0 * ctx.mv0 + y0,
            0real <= ctx.sum_pb <= (257real / 256real) * ctx.sum_mw + (bc as real) * tiny,
            tiny == 1real / 1000000000000000real,
    ;
    assert(abs(ctx.nv_next) <= cn1 * ctx.mv_next + y0 + (bc as real) / 4194304real)
        by (nonlinear_arith)
        requires
            bc == 32 || bc == 64,
            0real <= s <= r_m * (ctx.mv_next + 128real * tiny) && 0real <= ctx.mv_next,
            r_m == 1real + 129real / 16777216real && tiny == 1real / 1000000000000000real,
            33real / 32real <= cn0 <= 17real / 16real && cn1 == cn0 + (bc as real) / 524288real,
            0real <= y0 <= 1real / 512real,
            abs(ctx.nv0) + ctx.sum_pb <= cn0 * s + y0 + 64real * tiny,
            abs(ctx.nv_next) <= (1real + 48real / 16777216real) * (abs(ctx.nv0) + ctx.sum_pb)
                + 16real / 16777216real,
    ;
    let eps0 = 15real / 1024real + (3 * t) as real / 16384real + (lo as real) / 2097152real;
    let eps1 = eps0 + (bc as real) / 2097152real;
    assert(15real / 1024real <= eps0 <= 1real / 20real && eps1 == 15real / 1024real + (3
        * t) as real / 16384real + (hi as real) / 2097152real);
    assert(eps0 * ctx.mv0 + (15real / 1024real) * ctx.sum_mw + (12 * bc) as real / 16777216real
        + abs(ctx.dn_tile) + abs(ctx.dm_tile) <= eps1 * ctx.mv_next + (bc as real) / 1048576real)
        by (nonlinear_arith)
        requires
            bc == 32 || bc == 64,
            15real / 1024real <= eps0 <= 1real / 20real && eps1 == eps0 + (bc as real)
                / 2097152real,
            0real <= ctx.mv0 && 0real <= ctx.sum_mw && 0real <= ctx.mv_next,
            s == ctx.mv0 + ctx.sum_mw && s <= r_m * (ctx.mv_next + 128real * tiny),
            r_m == 1real + 129real / 16777216real && tiny == 1real / 1000000000000000real,
            abs(ctx.dm_tile) <= ((bc as real) / 8388608real) * s + (2 * bc) as real * tiny,
            abs(ctx.dn_tile) <= ((bc as real) / 16777216real) * ctx.mv_next + (bc as real)
                / 67108864real,
    ;
}

} // verus!
