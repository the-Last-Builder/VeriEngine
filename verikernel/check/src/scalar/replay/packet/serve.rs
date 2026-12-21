//! A packet consumes one selection, including when four warps advance.
use super::*;
use crate::model_proofs::satisfaction_realization::realization::*;
use crate::scalar::replay::issue;
use verikernel_model::satisfaction::grouped::realization::*;
use verikernel_model::warp::descriptor::issue as descriptor;

verus! {

pub(in crate::scalar::replay) open spec fn recorded(
    k: &Prepared,
    c: int,
    done: Seq<int>,
    g: int,
    n: int,
    pc: usize,
    rows: Option<Rows>,
    x: Invocation,
) -> bool {
    let l = &k.launch;
    let b = x.block(k, c);
    let p = x.place;
    let q = x.requests;
    let pre = execute(l, p, b, q, done);
    let post = execute(l, p, b, q, done.push(g));
    let z = pre->Some_0;
    let y = post->Some_0;
    let log = trace(l, p, b, q, done);
    let next = trace(l, p, b, q, done.push(g));
    let op = physical::fetched(b, z.xs[g]);
    let id = (g, z.xs[g].group.round);
    &&& pre is Some && post is Some
    &&& log is Some && next is Some
    &&& log->Some_0.live == z && next->Some_0.live == y
    &&& next->Some_0 == dispatch::run::record(b, log->Some_0, g, y)
    &&& dispatch::apply(l, p, b, q, z, g) == Some(y)
    &&& warpgroup::width(b, z.xs, g) == n
    &&& pc < k.module.lines@.len()
    &&& k.module.lines@[pc as int] == (FlatPtxLine::Inst { inst: op })
    &&& !z.seen.dom().contains(id)
    &&& rows is Some <==> ordering::issue(op)
    &&& match rows {
        Some(r) => {
            &&& r.exact(l, p, descriptor::snapshot(physical::image(z, g)), op)
            &&& y.seen.get(id) == Some(physical::access(l, p, z, g, op))
        },
        None => y.seen == z.seen,
    }
}

// Only the fetch part of the transfer is needed to bound the leader's PC.
proof fn lemma_leader_pc(
    k: &Prepared,
    ws: Seq<Warp>,
    g: int,
    src: &[Warp],
    dst: Seq<Warp>,
    before: Map<Key, Line>,
    after: Map<Key, Line>,
    epoch: usize,
    rows: Option<Rows>,
)
    requires
        0 <= g && g + src.len() <= ws.len(),
        src@ == window(ws, g, src.len() as int),
        transfer(&k.program, &k.launch, &k.module, g, src, dst, before, after, epoch, rows),
    ensures
        ws[g].pc < k.module.lines@.len(),
{
    hide(decode::valid);
    hide(packet_controls::transfer);
    assert(src[0] == ws[g]);
}

// Log the very same successor that the transfer produced. An issue inserts
// its access at the old round; a control packet leaves the map unchanged.
proof fn lemma_record(
    k: &Prepared,
    c: int,
    done: Seq<int>,
    g: int,
    n: int,
    pc: usize,
    rows: Option<Rows>,
    x: Invocation,
    z: Live,
    y: Live,
)
    requires
        execute(&k.launch, x.place, x.block(k, c), x.requests, done) == Some(z),
        dispatch::apply(&k.launch, x.place, x.block(k, c), x.requests, z, g) == Some(y),
        warpgroup::width(x.block(k, c), z.xs, g) == n,
        pc < k.module.lines@.len(),
        ({
            let op = physical::fetched(x.block(k, c), z.xs[g]);
            let id = (g, z.xs[g].group.round);
            &&& k.module.lines@[pc as int] == (FlatPtxLine::Inst { inst: op })
            &&& !z.seen.dom().contains(id)
            &&& rows is Some <==> ordering::issue(op)
            &&& match rows {
                Some(r) => {
                    &&& r.exact(&k.launch, x.place, descriptor::snapshot(physical::image(z, g)), op)
                    &&& y.seen == z.seen.insert(id, physical::access(&k.launch, x.place, z, g, op))
                },
                None => y.seen == z.seen,
            }
        }),
    ensures
        execute(&k.launch, x.place, x.block(k, c), x.requests, done.push(g)) == Some(y),
        recorded(k, c, done, g, n, pc, rows, x),
{
    hide(Invocation::block);
    hide(trace);
    hide(dispatch::apply);
    hide(dispatch::run::record);
    hide(physical::access);
    hide(physical::image);
    hide(physical::fetched);
    hide(warpgroup::width);
    hide(Rows::exact);
    hide(descriptor::snapshot);
    let b = x.block(k, c);
    lemma_select(&k.launch, x.place, b, x.requests, done, g);
    if rows is Some {
        let id = (g, z.xs[g].group.round);
        let op = physical::fetched(b, z.xs[g]);
        assert(y.seen.get(id) == Some(physical::access(&k.launch, x.place, z, g, op)));
    }
}

proof fn lemma_serve(
    k: &Prepared,
    c: int,
    done: Seq<int>,
    ws: Seq<Warp>,
    before: &Shared,
    after: &Shared,
    epoch: usize,
    cur: issue::Cursor,
    g: int,
    src: &[Warp],
    dst: Seq<Warp>,
    rows: Option<Rows>,
    x: Invocation,
)
    requires
        running(k, c, ws, before, epoch, cur.g as int, cur.boundary(), done),
        cur.g <= g && g + src.len() <= ws.len(),
        src@ == ws.subrange(g, g + src.len()),
        transfer(
            &k.program,
            &k.launch,
            &k.module,
            g,
            src,
            dst,
            before.view(),
            after.view(),
            epoch,
            rows,
        ),
        x.valid(k),
    ensures
        recorded(k, c, done, g, src.len() as int, ws[g].pc, rows, x),
        reached(
            k,
            c,
            ws.take(g) + dst + ws.skip(g + dst.len()),
            after,
            epoch,
            cur.g as int,
            cur.boundary(),
            done.push(g),
            x,
        ),
{
    let b = x.block(k, c);
    let head = cur.g as int;
    let end = cur.boundary();
    assert(reached(k, c, ws, before, epoch, head, end, done, x));
    let z = execute(&k.launch, x.place, b, x.requests, done)->Some_0;
    let y = lemma_step(
        k,
        c,
        x,
        ws,
        src,
        dst,
        before.view(),
        after.view(),
        z,
        g,
        head,
        epoch,
        end,
        rows,
    );
    lemma_leader_pc(k, ws, g, src, dst, before.view(), after.view(), epoch, rows);
    lemma_record(k, c, done, g, src.len() as int, ws[g].pc, rows, x, z, y);
}

/// On error discard the replay: advance can fail after mutating the window.
pub(in crate::scalar::replay) fn serve(
    k: &Prepared,
    ws: &mut Vec<Warp>,
    shared: &mut Shared,
    epoch: usize,
    cur: issue::Cursor,
    active: usize,
    n: usize,
    Ghost(c): Ghost<int>,
    Ghost(done): Ghost<Seq<int>>,
) -> (out: Result<Option<Rows>, Stop>)
    requires
        running(k, c, old(ws)@, old(shared), epoch, cur.g as int, cur.boundary(), done),
        cur.g <= active,
        n == 1 || n == 4,
        active + n <= old(ws)@.len(),
    ensures
        out is Ok ==> old(ws)@[active as int].pc < k.module.lines@.len(),
        out is Ok ==> final(ws)@.len() == old(ws)@.len(),
        out is Ok ==> forall|h: int|
            active <= h < active + n ==> (#[trigger] old(ws)@[h]).pc == old(ws)@[active as int].pc,
        out is Ok ==> forall|h: int|
            0 <= h < old(ws)@.len() ==> {
                let d = #[trigger] final(ws)@[h];
                if active <= h < active + n {
                    d.pc == old(ws)@[h].pc + 1 && d.steps == old(ws)@[h].steps + 1
                } else {
                    d == old(ws)@[h]
                }
            },
        out is Ok ==> forall|x: Invocation|
            x.valid(k) ==> #[trigger] recorded(
                k,
                c,
                done,
                active as int,
                n as int,
                old(ws)@[active as int].pc,
                out->Ok_0,
                x,
            ),
        out is Ok ==> running(
            k,
            c,
            final(ws)@,
            final(shared),
            epoch,
            cur.g as int,
            cur.boundary(),
            done.push(active as int),
        ),
{
    hide(Invocation::valid);
    hide(reached);
    hide(recorded);
    hide(kernel_lines);
    hide(static_vectors);
    hide(positioned);
    hide(decode::valid);
    hide(packet_controls::transfer);
    let (_, tail) = ws.as_mut_slice().split_at_mut(active);
    let (window, _) = tail.split_at_mut(n);
    let ghost src = &*window;
    let rows = advance(k, active, window, shared, epoch)?;
    let ghost dst = window@;
    proof {
        let g = active as int;
        let a = old(ws)@;
        assert(src@ =~= a.subrange(g, g + n));
        assert(src[0] == a[g]);
        assert(ws@ =~= a.take(g) + dst + a.skip(g + n));
        assert(a[g].pc < k.module.lines@.len());
        assert forall|h: int| g <= h < g + n implies (#[trigger] a[h]).pc == a[g].pc by {
            assert(a[h] == src[h - g]);
        }
        assert forall|h: int| 0 <= h < a.len() implies {
            let d = #[trigger] ws@[h];
            &&& positioned(&k.launch, c, h, &d)
            &&& if g <= h < g + n {
                d.pc == a[h].pc + 1 && d.steps == a[h].steps + 1
            } else {
                d == a[h]
            }
        } by {
            reveal(positioned);
            assert(positioned(&k.launch, c, h, &a[h]));
            if g <= h < g + n {
                assert(a[h] == src[h - g]);
                assert(ws@[h] == dst[h - g]);
            } else {
                assert(ws@[h] == a[h]);
            }
        }
        assert forall|x: Invocation| #[trigger] x.valid(k) implies {
            &&& reached(k, c, ws@, shared, epoch, cur.g as int, cur.boundary(), done.push(g), x)
            &&& recorded(k, c, done, g, n as int, a[g].pc, rows, x)
        } by {
            lemma_serve(k, c, done, a, old(shared), shared, epoch, cur, g, src, dst, rows, x);
        }
        assert(running(k, c, ws@, shared, epoch, cur.g as int, cur.boundary(), done.push(g)));
    }
    Ok(rows)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        prepare,
        tests::{inputs, program},
    };
    use verikernel_format::{freeze_launch, freeze_program, freeze_spec};

    #[test]
    fn packet_stop_reports_the_selected_warps_fetch() {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 256;
        let p = program(vec![KernelInst::ReadSpecial {
            dst_r: Reg32 { id: 0 },
            reg: SpecialReg::TidX,
        }]);
        let k = prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        let cur = issue::Cursor {
            g: 0,
            barrier: None,
        };
        for (active, n) in [(6, 1), (4, 4)] {
            let (mut ws, mut shared) = begin(&k, 0).unwrap();
            issue::serve(
                &mut Guide::empty(),
                &k,
                &mut ws,
                &mut shared,
                0,
                cur,
                active,
                Ghost::assume_new(),
                Ghost::assume_new(),
            )
            .unwrap();
            assert!(matches!(
                serve(
                    &k,
                    &mut ws,
                    &mut shared,
                    0,
                    cur,
                    active,
                    n,
                    Ghost::assume_new(),
                    Ghost::assume_new(),
                ),
                Err(Stop::Unsupported { pc: 1 })
            ));
        }
    }
}
