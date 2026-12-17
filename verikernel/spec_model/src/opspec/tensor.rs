//! Dense row-major tensors and exact shape/index operations. Undefined reads poison a result.
use super::*;
use super::value::Number;
#[cfg(verus_only)]
use super::value::{abs, invalid};

verus! {

pub type Shape = Seq<int>;
pub type Dims = Seq<int>;

pub open spec fn extent(e: Extent, d: Dims) -> int
    decreases e,
{
    match e {
        Extent::Axis(a) => match a {
            DimExpr::Const { val } => val as int,
            DimExpr::Dim { dim_id } => if dim_id < d.len() { d[dim_id as int] } else { -1 },
            DimExpr::DivConst { dim_id, divisor } => if dim_id < d.len() && divisor > 0
                && d[dim_id as int] % divisor as int == 0 { d[dim_id as int] / divisor as int } else { -1 },
            DimExpr::CdivConst { dim_id, divisor } => if dim_id < d.len() && divisor > 0 {
                (d[dim_id as int] + divisor - 1) / divisor as int
            } else { -1 },
        },
        Extent::CeilDiv(a,b) => {
            let n = extent(*a,d);
            if n < 0 || b == 0 { -1 } else { (n+b-1) / b as int }
        },
        Extent::Product(a,b) => {
            let x = extent(*a,d);
            let y = extent(*b,d);
            if x < 0 || y < 0 { -1 } else { x*y }
        },
        Extent::Sum(a,b) => {
            let x = extent(*a,d);
            let y = extent(*b,d);
            if x < 0 || y < 0 { -1 } else { x+y }
        },
    }
}

pub open spec fn shape(es: Seq<Extent>, d: Dims) -> Shape {
    Seq::new(es.len(), |i: int| extent(es[i],d))
}

pub open spec fn positive(s: Shape) -> bool {
    forall|i: int| 0 <= i < s.len() ==> #[trigger] s[i] > 0
}

pub open spec fn inside(s: Shape, p: Shape) -> bool {
    s.len() == p.len() && forall|i: int| 0 <= i < s.len() ==> 0 <= #[trigger] p[i] < s[i]
}

pub open spec fn size(s: Shape) -> nat
    decreases s.len(),
{
    if s.len() == 0 { 1 } else { (s[0] as nat) * size(s.skip(1)) }
}

pub open spec fn offset(s: Shape, p: Shape) -> int
    decreases s.len(),
{
    if s.len() == 0 { 0 } else { p[0] * size(s.skip(1)) + offset(s.skip(1),p.skip(1)) }
}

pub open spec fn coord(s: Shape, i: int) -> Shape {
    Seq::new(s.len(), |j: int| (i / size(s.skip(j + 1)) as int) % s[j])
}

pub open spec fn axis(n: nat, a: isize) -> int {
    if a < 0 { n + a } else { a as int }
}

pub open spec fn prefix(s: Shape) -> Shape { s.take(s.len() - 1) }

pub open spec fn project(s: Shape, p: Shape) -> Shape {
    Seq::new(s.len(), |i: int| if s[i] == 1 { 0 } else { p[p.len() - s.len() + i] })
}

pub open spec fn broadcastable(s: Shape, t: Shape) -> bool {
    s.len() <= t.len() && forall|i: int| 0 <= i < s.len() ==>
        #[trigger] s[i] == 1 || s[i] == t[t.len() - s.len() + i]
}

pub open spec fn join(a: Shape,b: Shape) -> Shape {
    let n = if a.len() > b.len() { a.len() } else { b.len() };
    Seq::new(n, |i: int| {
        let x = if i + a.len() < n { 1 } else { a[i+a.len()-n] };
        let y = if i + b.len() < n { 1 } else { b[i+b.len()-n] };
        if x == 1 { y } else if y == 1 || x == y { x } else { -1 }
    })
}

pub ghost struct Tensor {
    pub dims: Shape,
    pub row: bool,
    pub at: spec_fn(Shape) -> Number,
    pub defined: bool,
}

pub open spec fn tensor(s: Shape, ok: bool, f: spec_fn(Shape) -> Number) -> Tensor {
    Tensor { dims:s, row:false, at:f, defined:ok && positive(s) }
}

impl Tensor {
    pub open spec fn get(self, p: Shape) -> Number {
        if self.defined && inside(self.dims,p) { (self.at)(p) } else { invalid() }
    }

    pub open spec fn flat(self, i: int) -> Number {
        if 0 <= i < size(self.dims) { self.get(coord(self.dims,i)) } else { invalid() }
    }

    pub open spec fn valid(self) -> bool {
        self.defined && forall|p: Shape| inside(self.dims,p) ==> {
            let v = #[trigger] self.get(p);
            v.valid && abs(v.x) <= v.mag
        }
    }

    pub open spec fn broadcast(self, target: Shape, p: Shape) -> Number {
        if self.row && target.len() == 2 && self.dims == seq![target[0]] { self.get(seq![p[0]]) }
        else if broadcastable(self.dims,target) { self.get(project(self.dims,p)) }
        else { invalid() }
    }
}

/// Each output ID is defined at most once, even across secondary and state ports.
pub ghost struct Env {
    pub values: Map<u32,Tensor>,
    pub written: Set<u32>,
    pub buffers: Seq<Buffer>,
    pub ok: bool,
}

impl Env {
    pub open spec fn read(self, id:u32) -> Tensor {
        if self.values.dom().contains(id) { self.values[id] }
        else { tensor(Seq::empty(),false,|p: Shape| invalid()) }
    }

    pub open spec fn put(self, id:u32, t:Tensor) -> Self {
        Self {
            values:self.values.insert(id,t),
            written:self.written.insert(id),
            ok:self.ok && !self.written.contains(id) && t.valid()
                && (id >= self.buffers.len() || !(self.buffers[id as int].access is In)),
            ..self
        }
    }

    pub open spec fn optional(self, id:Option<u32>, t:Tensor) -> Self {
        match id { Some(i) => self.put(i,t), None => self }
    }

    pub open spec fn state(self, id:u32, t:Tensor) -> Self {
        let next = self.put(id,t);
        Self { ok:next.ok && id < self.buffers.len() && self.buffers[id as int].access is InOut, ..next }
    }
}

} // verus!
