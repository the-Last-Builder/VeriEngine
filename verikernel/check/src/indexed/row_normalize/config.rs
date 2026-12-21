//! The two supported widths have exact binary reciprocal constants.
//! The residual variant has an additional input in each loop.
use super::*;

verus! {

pub const EPS: CoreDy = CoreDy { m: 1, e: -16 };

pub const REL: CoreDy = CoreDy { m: 65, e: -14 };

#[derive(Copy,Clone)]
pub struct Config {
    pub width: u32,
    pub add: bool,
}

impl Config {
    pub open spec fn valid(self) -> bool {
        self.width == 4096 || self.width == 128
    }

    pub open spec fn scale(self) -> real {
        if self.width == 128 {
            1real / 128real
        } else {
            1real / 4096real
        }
    }

    pub open spec fn bits(self) -> u32 {
        if self.width == 128 {
            0x3c000000u32
        } else {
            0x39800000u32
        }
    }

    pub open spec fn exponent(self) -> i64 {
        if self.width == 128 {
            (-7) as i64
        } else {
            (-12) as i64
        }
    }

    pub open spec fn out(self) -> u32 {
        if self.add {
            3u32
        } else {
            2u32
        }
    }

    pub open spec fn count(self) -> u32 {
        if self.add {
            4u32
        } else {
            3u32
        }
    }

    pub open spec fn trips(self) -> nat {
        self.width as nat / 32
    }

    pub open spec fn shuffle(self) -> nat {
        if self.add {
            23nat
        } else {
            18nat
        }
    }

    pub open spec fn last(self) -> nat {
        if self.add {
            64nat
        } else {
            55nat
        }
    }

    pub open spec fn first_loop(self) -> nat {
        self.count() as nat + 4
    }

    pub open spec fn second_loop(self) -> nat {
        self.shuffle() + 20
    }

    pub open spec fn first_steps(self) -> nat {
        if self.add {
            14nat
        } else {
            10nat
        }
    }

    pub open spec fn second_steps(self) -> nat {
        if self.add {
            21nat
        } else {
            17nat
        }
    }

    pub open spec fn data_reg(self) -> u32 {
        if self.add {
            6u32
        } else {
            5u32
        }
    }

    pub open spec fn weight_reg(self) -> u32 {
        if self.add {
            8u32
        } else {
            6u32
        }
    }
}

pub open spec fn input_matrix(b: &BufferDecl, c: Config) -> bool {
    b.dtype is Bf16 && matrix(b, 0, c.width as u64) && domain::bounded(b, -1, 1)
}

fn check_input(b: &BufferDecl, c: Config) -> (ok: bool)
    ensures
        ok ==> input_matrix(b, c),
{
    matches!(b.dtype,Storage::Bf16) && check_matrix(b, 0, c.width as u64) && domain::range(b, -1, 1)
}

pub open spec fn tensors(s: &OpSpec, c: Config) -> bool {
    let b = s.domain.buffers@;
    let out = c.out() as int;
    &&& c.valid() && b.len() == c.count()
    &&& input_matrix(&b[0], c)
    &&& b[1].dtype is Bf16 && b[1].shape@ == seq![axis(c.width as u64)]
    &&& domain::bounded(&b[1], -1, 1)
    &&& c.add ==> input_matrix(&b[2], c)
    &&& b[out].dtype is Bf16 && matrix(&b[out], 0, c.width as u64)
    &&& s.math.outputs@[0].target == c.out()
    &&& access_at(s, out) == Some(Access::Out)
    &&& budget::policy(s, c.out(), EPS, REL)
}

pub fn recognize(s: &OpSpec) -> (cfg: Option<Config>)
    ensures
        cfg is Some ==> tensors(s, cfg->Some_0),
{
    let b = &s.domain.buffers;
    if (b.len() != 3 && b.len() != 4) || s.effects.access.len() != b.len() || s.math.outputs.len()
        != 1 || b[0].shape.len() != 2 {
        return None;
    }
    let Extent::Const { val } = b[0].shape[1] else {
        return None;
    };
    if val != 128 && val != 4096 {
        return None;
    }
    let c = Config { width: val as u32, add: b.len() == 4 };
    let out = b.len() - 1;
    if !check_input(&b[0], c) || !matches!(b[1].dtype,Storage::Bf16) || !check_vector(&b[1], val)
        || !domain::range(&b[1], -1, 1) || (c.add && !check_input(&b[2], c))
        || !matches!(b[out].dtype,Storage::Bf16) || !check_matrix(&b[out], 0, val)
        || s.math.outputs[0].target as usize != out || !matches!(s.effects.access[out],Access::Out)
        || !budget::check(s, out as u32, EPS, REL) {
        return None;
    }
    Some(c)
}

} // verus!
