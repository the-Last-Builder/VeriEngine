//! Pointwise functions, reductions and contractions, including indexed operands.
use super::*;
#[cfg(verus_only)]
use super::{tensor::*, value::*};

verus! {

pub open spec fn point(f: Pointwise, a: Number, b: Number, c: Number, k: Option<CoreDy>) -> Number {
    let x = a.x;
    let y = b.x;
    if !a.valid || !b.valid || !c.valid { invalid() }
    else {
        match f {
            Pointwise::Add => a.plus(b),
            Pointwise::Sub => a.plus(b.neg()),
            Pointwise::Mul => a.times(b),
            Pointwise::Div => a.over(b),
            Pointwise::Rsqrt => if x > 0real { exact(1real / sqrt(x)) } else { invalid() },
            Pointwise::Exp => exact(exp(x)),
            Pointwise::Tanh => exact(tanh(x)),
            Pointwise::Silu => exact(x / (1real + exp(-x))),
            Pointwise::Max | Pointwise::Min => Number {
                x:if (x > y) == (f is Max) { x } else { y }, mag:max(a.mag,b.mag), valid:true },
            Pointwise::CastBf16 => a.cast(Storage::Bf16),
            Pointwise::CastF16 => a.cast(Storage::F16),
            Pointwise::CastF32 => a.cast(Storage::F32),
            Pointwise::Softcap => {
                let cap = if k is Some { real_dy(k->Some_0) } else { 30real };
                if cap > 0real { exact(cap*tanh(x/cap)) } else { invalid() }
            },
            Pointwise::Scale => if k is Some { a.times(exact(real_dy(k->Some_0))) } else { a },
            Pointwise::Neg => a.neg(),
            Pointwise::Abs => Number { x:abs(x), ..a },
            Pointwise::Sqrt => if x >= 0real {
                Number { x:sqrt(x), mag:sqrt(a.mag), valid:true }
            } else { invalid() },
            Pointwise::Log => if x > 0real { exact(log(x)) } else { invalid() },
            Pointwise::Sin => exact(trig(x,1)),
            Pointwise::Cos => exact(trig(x,0)),
            Pointwise::Sigmoid => exact(1real / (1real + exp(-x))),
            Pointwise::Gelu => exact(gelu(x)),
            Pointwise::FloorDiv => if y == 0real { invalid() } else { exact(floor(x/y) as real) },
            Pointwise::Mod => if y == 0real { invalid() } else { exact(x - y * floor(x/y) as real) },
            Pointwise::Where => if x != 0real { b } else { c },
            Pointwise::CmpEq => exact(if x == y { 1real } else { 0real }),
            Pointwise::CmpLt => exact(if x < y { 1real } else { 0real }),
            Pointwise::CmpLe => exact(if x <= y { 1real } else { 0real }),
        }
    }
}

pub open spec fn pointwise(e: Env, f: Pointwise, ids: Seq<u32>, k: Option<CoreDy>) -> Tensor {
    let n = match f {
        Pointwise::Where => 3int,
        Pointwise::Add | Pointwise::Sub | Pointwise::Mul | Pointwise::Div | Pointwise::Max
            | Pointwise::Min | Pointwise::FloorDiv | Pointwise::Mod | Pointwise::CmpEq
            | Pointwise::CmpLt | Pointwise::CmpLe => 2int,
        _ => 1int,
    };
    let ok = if n == 1 { ids.len() == 1 && (k is None || f is Softcap || f is Scale) }
        else { ids.len() + (if k is Some { 1int } else { 0int }) == n };
    let row = |i:int| i < ids.len() && e.read(ids[i]).row;
    let dims = |i:int| if i < ids.len() { e.read(ids[i]).dims } else { Seq::empty() };
    let matrix = dims(0).len() == 2 || dims(1).len() == 2 || dims(2).len() == 2;
    let padded = |i:int| if matrix && row(i) { dims(i).push(1) } else { dims(i) };
    let s = join(padded(0),join(padded(1),padded(2)));
    let t = tensor(s,ok,|p: Shape| {
        let input = |i:int| if i < ids.len() { e.read(ids[i]).broadcast(s,p) }
            else if k is Some { exact(real_dy(k->Some_0)) } else { exact(0real) };
        point(f,input(0),input(1),input(2),k)
    });
    Tensor { row:s.len() == 1 && (row(0) || row(1) || row(2)), ..t }
}

pub open spec fn extremum(n:nat, f:spec_fn(int)->Number, kind:Reduction) -> Number
    decreases n,
{
    let a = f(n-1);
    let v = if kind is AbsMax { Number { x:abs(a.x), ..a } } else { a };
    if n == 0 { invalid() } else if n == 1 { v } else {
        point(if kind is Min { Pointwise::Min } else { Pointwise::Max },
            v,extremum((n-1) as nat,f,kind),exact(0real),None)
    }
}

pub open spec fn reduce(t:Tensor, kind:Reduction, eps:Option<CoreDy>, dim:Option<isize>, keep:bool) -> Tensor {
    let a = axis(t.dims.len(),if dim is Some { dim->Some_0 } else { -1isize });
    let s = if keep { t.dims.update(a,1) } else if t.dims.len()==1 { seq![1int] }
        else { t.dims.remove(a) };
    let r = tensor(s,0 <= a < t.dims.len() && (kind is MeanSq || eps is None),|p: Shape| {
        let f = |i:int| t.get(if keep || t.dims.len()==1 { p.update(a,i) } else { p.insert(a,i) });
        let n = t.dims[a] as nat;
        match kind {
            Reduction::Sum => sum(n,f),
            Reduction::MeanSq => sum(n,|i:int| f(i).times(f(i))).over(exact(n as real)).plus(
                exact(if eps is Some { real_dy(eps->Some_0) } else { 0real })),
            _ => extremum(n,f,kind),
        }
    });
    Tensor { row:dim is None && !keep && t.dims.len()==2, ..r }
}

/// A negative sentinel below every legal coordinate propagates an undefined index.
pub open spec fn index(x:Number) -> int { if x.integral() { floor(x.x) } else { -1 } }

pub open spec fn contract(e:Env, l:Tensor, r:Tensor, tr:bool, li:Option<u32>, ri:Option<u32>) -> Tensor {
    let a = l.dims;
    let b = r.dims;
    let grouped = li is Some || ri is Some;
    let batch = if grouped { Seq::empty() } else {
        join(if a.len()==1 { Seq::empty() } else { prefix(prefix(a)) },prefix(prefix(b)))
    };
    let rows = if li is Some { e.read(li->Some_0).dims }
        else if grouped { prefix(a) } else { batch.push(if a.len()==1 { 1 } else { a[a.len()-2] }) };
    let s = rows.push(if tr { b[b.len()-2] } else { b.last() });
    let ok = a.len() > 0 && b.len() >= 2 && a.last() == (if tr { b.last() } else { b[b.len()-2] })
        && (if grouped {
            (if li is Some { a.len()==2 } else { a.len()>=2 }) &&
            (if ri is Some { b.len()==3 && e.read(ri->Some_0).dims == rows } else { b.len()==2 })
        } else { a.len()>1 || b.len()==2 });
    tensor(s,ok,|p:Shape| {
        let row = prefix(p);
        let x = if li is Some { seq![index(e.read(li->Some_0).get(row))] }
            else if grouped { row } else { project(prefix(a),row) };
        let y = if ri is Some { seq![index(e.read(ri->Some_0).get(row))] }
            else { project(prefix(prefix(b)),prefix(row)) };
        sum(a.last() as nat,|k:int| l.get(x.push(k)).times(
            r.get(y + if tr { seq![p.last(),k] } else { seq![k,p.last()] })))
    })
}

} // verus!
