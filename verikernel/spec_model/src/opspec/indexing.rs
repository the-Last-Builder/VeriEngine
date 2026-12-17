//! Tensor views, indexed updates and stable selection.
use super::*;
#[cfg(verus_only)]
use super::{tensor::*, value::*};

verus! {

pub open spec fn reshape(x:Tensor, s:Shape) -> Tensor {
    tensor(s,size(s)==size(x.dims),|p:Shape| x.flat(offset(s,p)))
}

pub open spec fn transpose(x:Tensor, perm:Seq<usize>) -> Tensor {
    let n = x.dims.len();
    let s = Seq::new(n,|i:int| x.dims[perm[i] as int]);
    tensor(s,perm.len()==n && perm.no_duplicates() &&
        (forall|i:int| 0 <= i < n ==> #[trigger] perm[i] < n), |p:Shape|
            x.get(Seq::new(n,|j:int| p[perm.index_of(j as usize)])))
}

pub open spec fn slice(x:Tensor, a:int, start:int, end:int) -> Tensor {
    tensor(x.dims.update(a,end-start), 0 <= a < x.dims.len() && 0 <= start < end <= x.dims[a],
        |p:Shape| x.get(p.update(a,p[a]+start)))
}

pub open spec fn concat(e:Env, ids:Seq<u32>, a:int) -> Tensor
    decreases ids.len(),
{
    if ids.len()==0 { tensor(Seq::empty(),false,|p:Shape| invalid()) }
    else {
        let x = e.read(ids[0]);
        if ids.len()==1 { tensor(x.dims,0 <= a < x.dims.len(), |p:Shape| x.get(p)) }
        else {
            let y = concat(e,ids.skip(1),a);
            let m = x.dims[a];
            tensor(x.dims.update(a,m+y.dims[a]),x.defined && y.defined
                && 0 <= a < x.dims.len() && 0 <= a < y.dims.len() && x.dims.remove(a)==y.dims.remove(a),
                |p:Shape| if p[a]<m { x.get(p) } else { y.get(p.update(a,p[a]-m)) })
        }
    }
}

pub open spec fn indexed_shape(s:Shape, ids:Shape, a:int, batch:int) -> Shape {
    s.take(a) + ids.skip(batch) + s.skip(a+1)
}

pub open spec fn compatible(s:Shape, ids:Shape, a:int, batch:int) -> bool {
    0 <= batch <= a < s.len() && batch <= ids.len() && s.take(batch)==ids.take(batch)
}

pub open spec fn gather(x:Tensor, ids:Tensor, a:int, batch:int) -> Tensor {
    let n = ids.dims.len() - batch;
    tensor(indexed_shape(x.dims,ids.dims,a,batch), compatible(x.dims,ids.dims,a,batch),|p:Shape| {
        let j = ids.get(p.take(batch)+p.subrange(a,a+n));
        x.get(p.take(a).push(algebra::index(j)) + p.skip(a+n))
    })
}

/// Row-major last writer for Write; Add includes the initial base and every matching update.
pub open spec fn update_at(
    x:Tensor, ids:Tensor, v:Tensor, a:int, b:int, mode:ScatterMode, null:Option<i64>,
    p:Shape, n:nat,
) -> Number
    decreases n,
{
    if n==0 { x.get(p) } else {
        let prev = update_at(x,ids,v,a,b,mode,null,p,(n-1) as nat);
        let j = coord(ids.dims.skip(b),n-1);
        let raw = ids.get(p.take(b)+j);
        let i = algebra::index(raw);
        if !prev.valid || !raw.integral() { invalid() }
        else if null is Some && (i==null->Some_0 || i < 0 || i >= x.dims[a]) { prev }
        else if !(0 <= i < x.dims[a]) { invalid() }
        else if i != p[a] { prev }
        else {
            let y = v.get(project(v.dims,p.take(a)+j+p.skip(a+1)));
            if mode is Add { prev.plus(y) } else { y }
        }
    }
}

pub open spec fn scatter(
    x:Tensor, ids:Tensor, v:Tensor, a:int, b:int, mode:ScatterMode, null:Option<i64>,
) -> Tensor {
    let s = indexed_shape(x.dims,ids.dims,a,b);
    tensor(x.dims,compatible(x.dims,ids.dims,a,b) && v.defined
        && v.dims.len()==s.len() && broadcastable(v.dims,s),
        |p:Shape| update_at(x,ids,v,a,b,mode,null,p,size(ids.dims.skip(b))))
}

/// Count strictly better elements and equal elements with lower original indices.
pub open spec fn rank(f:spec_fn(int)->Number, i:int, largest:bool, n:nat) -> nat
    decreases n,
{
    if n==0 { 0 } else {
        let x = f(n-1).x;
        let y = f(i).x;
        rank(f,i,largest,(n-1) as nat) + if (x==y && n-1 < i) ||
            (if largest { x > y } else { x < y }) { 1nat } else { 0nat }
    }
}

pub open spec fn topk(t:Tensor, a:int, k:int, largest:bool, indices:bool) -> Tensor {
    let n = t.dims[a] as nat;
    tensor(t.dims.update(a,k),t.defined && 0 <= a < t.dims.len() && 0 < k <= n,|p:Shape| {
        let f = |j:int| t.get(p.update(a,j));
        let i = choose|i:int| 0 <= i < n && rank(f,i,largest,n) == p[a];
        if !(0 <= i < n && rank(f,i,largest,n)==p[a]) { invalid() }
        else if indices { exact(i as real) } else { f(i) }
    })
}

} // verus!
