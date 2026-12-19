//! Rescaling residual budget arithmetic and magnitude bounds for tiled
//! online rescaled-monoid reductions.
use super::err::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

/// Pure real arithmetic inequality bounding the rescale-step residual error by
/// `err_at_online(t + 1, k, mv2)`.
pub(super) proof fn lemma_rescale_budget_arith(
    t: int,
    k: int,
    mv: real,
    mv2: real,
    nv: real,
    av: real,
    a_err: real,
    dn: real,
    dm: real,
    cn: real,
)
    requires
        0 <= t < 64,
        0 <= k <= 65536,
        0real <= mv <= 131_072real,
        0real <= mv2,
        0real <= av <= 1real + 1real / 1048576real,
        a_err == av / 16384real + two(-123),
        1real <= cn <= 17real / 16real,
        abs(nv) <= cn * mv + ((t + k) as real) * two(-146),
        abs(dn) <= (abs(nv) * av) / 16777216real + two(-149),
        abs(dm) <= (mv * av) / 16777216real + two(-149),
        mv * av <= (16777216real / 16777215real) * (mv2 + two(-149)),
        two(-123) == 4real * two(-125),
        0real < two(-125) < 1real / 1000000000000000real,
        two(-146) == 8real * two(-149),
        0real < two(-149) < 1real / 1000000000000000real,
    ensures
        ({
            let eps = 6real / 1024real + (t as real) / 4096real + (k as real) / 2097152real;
            let del = ((t + k) as real) / 1048576real;
            eps * mv * (av + a_err) + del + a_err * (abs(nv) + mv) + abs(dn) + abs(dm)
                <= err_at_online(t + 1, k, mv2)
        }),
{
    let eps = 6real / 1024real + (t as real) / 4096real + (k as real) / 2097152real;
    let del = ((t + k) as real) / 1048576real;
    let mva = mv * av;
    let s146 = two(-146);
    let s149 = two(-149);
    let b1 = mv * a_err;
    let b2 = abs(nv) * a_err;
    assert(0real <= eps <= 1real / 16real && 0real <= a_err <= 1real / 8192real);
    assert(0real <= mva) by (nonlinear_arith)
        requires
            mva == mv * av,
            0real <= mv,
            0real <= av,
    ;
    let inv16k = 1real / 16384real;
    assert(b1 == mva * inv16k + mv * two(-123)) by (nonlinear_arith)
        requires
            b1 == mv * a_err,
            a_err == av * inv16k + two(-123),
            mva == mv * av,
    ;
    let t123 = two(-123);
    let lim_m = 131_072real;
    assert(mv * t123 <= lim_m * t123) by (nonlinear_arith)
        requires
            0real <= mv <= lim_m,
            t123 > 0real,
    ;
    assert(b1 <= mva / 16384real + 1real / 1000000000real);
    assert(eps * mv * (av + a_err) == eps * mva + eps * b1) by (nonlinear_arith)
        requires
            mva == mv * av,
            b1 == mv * a_err,
    ;
    let b1_hi = mva / 16384real + 1real / 1000000000real;
    let inv16 = 1real / 16real;
    assert(eps * b1 <= inv16 * b1_hi) by (nonlinear_arith)
        requires
            0real <= eps <= inv16,
            0real <= b1_hi,
            b1 <= b1_hi,
    ;
    assert(eps * mv * (av + a_err) <= eps * mva + mva / 262144real + 1real / 1000000000real);
    let c17 = 17real / 16real;
    let tk = (t + k) as real;
    assert(cn * mv <= c17 * mv) by (nonlinear_arith)
        requires
            0real <= mv,
            cn <= c17,
    ;
    assert(tk * s146 <= 70000real * s146) by (nonlinear_arith)
        requires
            0real <= tk <= 70000real,
            s146 > 0real,
    ;
    assert(abs(nv) <= c17 * mv + 70000real * s146);
    let y70 = 70000real * s146;
    assert(b2 <= c17 * b1 + y70 * a_err) by (nonlinear_arith)
        requires
            b2 == abs(nv) * a_err,
            b1 == mv * a_err,
            a_err >= 0real,
            abs(nv) <= c17 * mv + y70,
    ;
    assert(y70 * a_err <= y70) by (nonlinear_arith)
        requires
            0real <= a_err <= 1real,
            y70 >= 0real,
    ;
    assert(a_err * (abs(nv) + mv) == b2 + b1) by (nonlinear_arith)
        requires
            b1 == mv * a_err,
            b2 == abs(nv) * a_err,
    ;
    assert(y70 <= 1real / 1000000000real);
    assert(b2 + b1 <= (33real / 16real) * b1 + y70);
    assert((33real / 16real) * (mva / 16384real) == (66real / 524288real) * mva);
    assert(a_err * (abs(nv) + mv) <= (66real / 524288real) * mva + 1real / 100000000real);
    let x = abs(nv) * av;
    assert(x <= c17 * mva + y70 * av) by (nonlinear_arith)
        requires
            x == abs(nv) * av,
            mva == mv * av,
            0real <= av,
            abs(nv) <= c17 * mv + y70,
    ;
    assert(y70 * av <= 2real * y70) by (nonlinear_arith)
        requires
            0real <= av <= 2real,
            y70 >= 0real,
    ;
    assert(abs(dn) + abs(dm) <= (1real / 4194304real) * mva + 1real / 4194304real);
    let eps_m = eps + 1real / 262144real + 66real / 524288real + 1real / 4194304real;
    let c_add = 1real / 262144real + 66real / 524288real + 1real / 4194304real;
    assert(mva / 262144real == (1real / 262144real) * mva);
    assert(mva / 262144real + (66real / 524288real) * mva + (1real / 4194304real) * mva == c_add
        * mva) by (nonlinear_arith)
        requires
            c_add == 1real / 262144real + 66real / 524288real + 1real / 4194304real,
            mva / 262144real == (1real / 262144real) * mva,
    ;
    assert(eps * mva + c_add * mva == eps_m * mva) by (nonlinear_arith)
        requires
            eps_m == eps + c_add,
    ;
    assert(0real <= eps_m <= 1real / 8real);
    let r = 16777216real / 16777215real;
    let e_hi = eps + 1real / 4096real;
    assert(eps_m * r <= e_hi);
    let rhs_m = mv2 + s149;
    assert(eps_m * mva <= e_hi * rhs_m) by (nonlinear_arith)
        requires
            0real <= rhs_m,
            0real <= mva <= r * rhs_m,
            0real <= eps_m,
            eps_m * r <= e_hi,
    ;
    assert(e_hi * rhs_m == e_hi * mv2 + e_hi * s149) by (nonlinear_arith)
        requires
            rhs_m == mv2 + s149,
    ;
    assert(e_hi * s149 <= s149) by (nonlinear_arith)
        requires
            0real <= e_hi <= 1real,
            s149 > 0real,
    ;
    assert(((t + 1) as real) == (t as real) + 1real);
    assert(((t + 1 + k) as real) == ((t + k) as real) + 1real);
    assert(e_hi == 6real / 1024real + ((t + 1) as real) / 4096real + (k as real) / 2097152real);
    assert(err_at_online(t + 1, k, mv2) == e_hi * mv2 + del + 1real / 1048576real);
    assert(1real / 1000000000real + 1real / 100000000real + 1real / 4194304real + s149 <= 1real
        / 1048576real);
}

/// Pure real arithmetic magnitude-growth bounds across one rescale step.
pub(super) proof fn lemma_rescale_mag_bounds(
    t: int,
    k: int,
    mv: real,
    mv2: real,
    nv: real,
    nv2: real,
    av: real,
    dn: real,
    dm: real,
    cm: real,
    cn: real,
)
    requires
        0 <= t < 64,
        0 <= k <= 65536,
        0real <= mv <= cm * (k as real),
        mv <= 2real * (k as real),
        0real <= mv2,
        k == 0 ==> mv2 == 0real,
        0real <= av <= 1real + 1real / 1048576real,
        cm == 3real / 2real + (t as real) / 1024real + (k as real) / 1048576real,
        cn == 1real + (t as real) / 1048576real + (k as real) / 2097152real,
        abs(nv) <= cn * mv + ((t + k) as real) * two(-146),
        nv2 == nv * av + dn,
        mv2 == mv * av + dm,
        abs(dn) <= (abs(nv) * av) / 16777216real + two(-149),
        abs(dm) <= (mv * av) / 16777216real + two(-149),
        two(-146) == 8real * two(-149),
        0real < two(-149) < 1real / 1000000000000000real,
    ensures
        1real <= cn <= 17real / 16real,
        mv * av <= (16777216real / 16777215real) * (mv2 + two(-149)),
        mv2 <= (3real / 2real + ((t + 1) as real) / 1024real + (k as real) / 1048576real) * (
        k as real),
        abs(nv2) <= (1real + ((t + 1) as real) / 1048576real + (k as real) / 2097152real) * mv2 + ((
        t + 1 + k) as real) * two(-146),
{
    let cm2 = 3real / 2real + ((t + 1) as real) / 1024real + (k as real) / 1048576real;
    let cn2 = 1real + ((t + 1) as real) / 1048576real + (k as real) / 2097152real;
    let mva = mv * av;
    let s146 = two(-146);
    let s149 = two(-149);
    assert(0real <= mva) by (nonlinear_arith)
        requires
            mva == mv * av,
            0real <= mv,
            0real <= av,
    ;
    assert(1real <= cn <= 17real / 16real && cn2 <= 2real);
    if k > 0 {
        let kr = k as real;
        let d_a = 1real / 1048576real;
        let a_hi = 1real + d_a;
        assert(mva <= mv * a_hi) by (nonlinear_arith)
            requires
                mva == mv * av,
                0real <= mv,
                av <= a_hi,
        ;
        assert(mv * a_hi == mv + mv * d_a) by (nonlinear_arith)
            requires
                a_hi == 1real + d_a,
        ;
        assert(mv * d_a == mv / 1048576real);
        assert(mv2 <= mva + mva / 16777216real + s149);
        assert(mv2 <= mv + (1real / 524288real) * mv + s149);
        let d_cm = 1real / 1024real;
        assert(cm2 * kr == cm * kr + d_cm * kr) by (nonlinear_arith)
            requires
                cm2 == cm + d_cm,
        ;
        assert(mv <= cm * kr && mv <= 2real * kr && kr >= 1real);
        assert(mv2 <= cm2 * kr);
    } else {
        assert(cm2 * (k as real) == 0real) by (nonlinear_arith)
            requires
                k == 0,
        ;
    }
    assert(mva <= mv2 + abs(dm));
    let r = 16777216real / 16777215real;
    let rhs_m = mv2 + s149;
    assert(mva <= r * rhs_m);
    assert(abs(nv * av) == abs(nv) * av) by (nonlinear_arith)
        requires
            av >= 0real,
    ;
    let x = abs(nv) * av;
    let tk = (t + k) as real;
    let y = tk * s146;
    assert(0real <= y) by (nonlinear_arith)
        requires
            y == tk * s146,
            0real <= tk,
            s146 > 0real,
    ;
    assert(x <= cn * mva + y * av) by (nonlinear_arith)
        requires
            x == abs(nv) * av,
            mva == mv * av,
            0real <= av,
            abs(nv) <= cn * mv + y,
    ;
    let c = 16777217real / 16777216real;
    let p_cn = cn * c;
    assert(abs(dn) <= x / 16777216real + s149);
    assert(abs(nv2) <= abs(nv * av) + abs(dn));
    assert(abs(nv2) <= c * x + s149);
    assert(c * x <= p_cn * mva + (c * av) * y) by (nonlinear_arith)
        requires
            p_cn == cn * c,
            x <= cn * mva + y * av,
            c > 0real,
    ;
    let cav_hi = 1real + 2real / 1048576real;
    assert(c * av <= cav_hi);
    assert((c * av) * y <= cav_hi * y) by (nonlinear_arith)
        requires
            0real <= y,
            c * av <= cav_hi,
    ;
    let d_y = 2real / 1048576real;
    assert(cav_hi * y == y + d_y * y) by (nonlinear_arith)
        requires
            cav_hi == 1real + d_y,
    ;
    assert(y <= 70000real * s146) by (nonlinear_arith)
        requires
            y == tk * s146,
            tk <= 70000real,
            s146 > 0real,
    ;
    assert(cav_hi * y <= y + (1real / 4real) * s146);
    assert(p_cn * r <= cn2);
    assert(p_cn * mva <= cn2 * rhs_m) by (nonlinear_arith)
        requires
            0real <= rhs_m,
            0real <= mva <= r * rhs_m,
            0real <= p_cn,
            p_cn * r <= cn2,
    ;
    assert(cn2 * rhs_m == cn2 * mv2 + cn2 * s149) by (nonlinear_arith)
        requires
            rhs_m == mv2 + s149,
    ;
    assert(cn2 * s149 <= 2real * s149) by (nonlinear_arith)
        requires
            cn2 <= 2real,
            s149 > 0real,
    ;
    assert(y + s146 == ((t + 1 + k) as real) * s146) by (nonlinear_arith)
        requires
            y == tk * s146,
            tk == (t + k) as real,
    ;
}

} // verus!
