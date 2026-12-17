//! Supplement full store equations with a fragment-coverage witness for grouped
//! MMA. Rebase the two actual input slices and scale streams at their first loads.
//! The general store proofs still bind the absolute buffers, offsets and masks.
use super::*;
use verikernel_certified::func_dag::{
    Equation, GroupedMmaTileCert, MmaFormat, MmaFragment, SpecializedCert,
};

struct Group<'a> {
    size: i64,
    inputs: [(u32, &'a Index); 4],
}
fn read(x: &X) -> Option<(u32, &Index)> {
    let Term::Load(id, pos) = x.index().ok()?.single()? else {
        return None;
    };
    Some((*id, pos))
}
fn groups<'a>(expr: &'a X, rows: &mut Vec<Group<'a>>) -> Option<()> {
    match &**expr {
        Node::Select(_, x, z) if z.number() == Some(0.0) => groups(x, rows),
        Node::Unary(U::Cast(_), x) => groups(x, rows),
        Node::Binary(B::Add, x, y) => {
            groups(x, rows)?;
            groups(y, rows)
        }
        Node::Binary(B::Mul, dot, scales) => {
            let Node::Reduce(B::Add, DOT, size, term) = &**dot else {
                return None;
            };
            let Node::Binary(B::Mul, a, b) = &**term else {
                return None;
            };
            let Node::Binary(B::Mul, sx, sy) = &**scales else {
                return None;
            };
            rows.push(Group {
                size: *size,
                inputs: [read(a)?, read(b)?, read(sx)?, read(sy)?],
            });
            Some(())
        }
        _ => None,
    }
}

pub(super) fn project(spec: &OpSpec, expr: &X) -> Result<Option<SpecializedCert>, String> {
    let mut rows = vec![];
    if groups(expr, &mut rows).is_none() || rows.is_empty() {
        return Ok(None);
    }
    let first = &rows[0];
    let (format, width, tag) = match spec.params[first.inputs[0].0 as usize] {
        ParamSpec::Buffer {
            dtype: SpecDType::Bf16,
            ..
        } => (MmaFormat::Bf16, 16, 16),
        ParamSpec::Buffer {
            dtype: SpecDType::E4m3,
            ..
        } => (MmaFormat::E4m3, 32, 8),
        _ => return Err("unsupported grouped operand type".into()),
    };
    let size = u32::try_from(first.size).map_err(|_| "invalid MMA group size")?;
    let k = size
        .checked_mul(rows.len() as u32)
        .ok_or("MMA reduction extent overflow")?;
    let mut fragments = vec![];
    let mut actual = int(0);
    let mut witness = FuncProof::CanonEq;
    for row in &rows {
        if row.size != first.size || size == 0 || !size.is_multiple_of(width) {
            return Err("incomplete MMA group".into());
        }
        let relative = |i: usize| -> Result<u32, String> {
            let (buffer, pos) = row.inputs[i];
            let (base, start) = first.inputs[i];
            if base != buffer {
                return Err("group changes source buffer".into());
            }
            let delta = pos.add(&start.scale(-1)?)?.fixed()?;
            u32::try_from(delta).map_err(|_| "negative fragment offset".into())
        };
        for (_, position) in &row.inputs[..2] {
            let next = position.bind(DOT, &Index::var(DOT, 0).plus(1)?)?;
            if next != position.plus(1)? {
                return Err("grouped MMA requires contiguous K slices".into());
            }
        }
        let start = relative(0)?;
        if relative(1)? != start {
            return Err("mismatched MMA operand slices".into());
        }
        let (lhs_scale_group, rhs_scale_group) = (relative(2)?, relative(3)?);
        for step in (0..size).step_by(width as usize) {
            let k_start = start.checked_add(step).ok_or("fragment offset overflow")?;
            fragments.push(MmaFragment {
                k_start,
                format,
                lhs_scale_group,
                rhs_scale_group,
            });
            let operand = |id| unary(U::Cast(tag), unary(U::Load(id), E::Atom(0)));
            let scales = binary(
                B::Mul,
                unary(U::Load(2), int(lhs_scale_group.into())),
                unary(U::Load(3), int(rhs_scale_group.into())),
            );
            let body = binary(B::Mul, binary(B::Mul, operand(0), operand(1)), scales);
            let tile = E::ReduceSum {
                var_id: 0,
                lo: i64::from(k_start),
                hi: i64::from(k_start) + i64::from(width),
                body: Box::new(body),
            };
            actual = binary(B::Add, actual, tile);
            witness = FuncProof::Congruence {
                op: FuncOp::Binary(B::Add),
                child_proofs: vec![
                    witness,
                    FuncProof::Congruence {
                        op: FuncOp::Reduce(B::Add),
                        child_proofs: vec![FuncProof::RatPolyEq],
                    },
                ],
            };
        }
    }
    Ok(Some(SpecializedCert::GroupedMma(GroupedMmaTileCert {
        k,
        group_size: size,
        format,
        fragments,
        result: Equation { actual, witness },
    })))
}
