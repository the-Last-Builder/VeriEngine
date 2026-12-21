//! Frozen `OpSpec` v1. This is a structural codec, not proof of validity,
//! satisfiability or authorization. Preserve declarations and graph order even
//! when IDs, effects, numeric policies or expression scopes are inconsistent.
mod domain;
mod extent;
mod graph;
mod numbers;
mod policy;
mod tables;
mod tags;

use crate::wire::*;
use domain::*;
use policy::*;
use tables::*;
use tags::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Number of nested Add, Mul and CeilDiv constructors on any extent path.
/// Leaf dimensions and constants do not use a nesting level.
pub const MAX_EXTENT_DEPTH: u32 = 64;

/// Kind 'S', version 1. Tables in declaration order with independent u32
/// counts. Options carry a presence byte, enums an explicit variant byte.
pub open spec fn spec_bytes(v: OpSpec) -> Seq<u8> {
    let effects = accesses(v.effects.access@, protections(v.effects.null_slot_protected@, seq![]));
    let overrides = tolerances(v.numerics.output_tolerance@, effects);
    let default_policy = tolerance(v.numerics.default_tolerance, overrides);
    let finite = flag(v.numerics.require_finite, default_policy);
    let numerics = mode(v.numerics.mode, storage(v.numerics.min_acc_dtype, finite));
    let math = nodes(v.math.nodes@, outputs(v.math.outputs@, numerics));
    let predicates = constraints(v.domain.constraints@, math);
    let objects = buffers(v.domain.buffers@, predicates);
    let domain = dimensions(v.domain.dims@, scalars(v.domain.scalars@, objects));
    tag(b'S', tag(1, domain))
}

/// Total framing limit, including every tag and count. The nested buffer
/// check bounds each shape's count and the recursion depth of every axis.
pub open spec fn spec_capacity(v: OpSpec) -> bool {
    &&& v.domain.dims@.len() <= MAX_BYTES
    &&& v.domain.scalars@.len() <= MAX_BYTES
    &&& valid_buffers(v.domain.buffers@)
    &&& v.domain.constraints@.len() <= MAX_BYTES
    &&& v.math.nodes@.len() <= MAX_BYTES
    &&& v.math.outputs@.len() <= MAX_BYTES
    &&& v.numerics.output_tolerance@.len() <= MAX_BYTES
    &&& v.effects.access@.len() <= MAX_BYTES
    &&& v.effects.null_slot_protected@.len() <= MAX_BYTES
    &&& spec_bytes(v).len() <= MAX_BYTES
}

pub open spec fn canonical_spec(v: OpSpec, bytes: Seq<u8>) -> bool {
    spec_capacity(v) && bytes == spec_bytes(v)
}

/// Ignore only allocation details. All tables are compared positionally,
/// including the extent trees within each buffer's shape.
pub open spec fn same_spec(v: OpSpec, w: OpSpec) -> bool {
    &&& v.domain.dims@ == w.domain.dims@
    &&& v.domain.scalars@ == w.domain.scalars@
    &&& same_buffers(v.domain.buffers@, w.domain.buffers@)
    &&& v.domain.constraints@ == w.domain.constraints@
    &&& v.math.nodes@ == w.math.nodes@
    &&& v.math.outputs@ == w.math.outputs@
    &&& v.numerics.mode == w.numerics.mode
    &&& v.numerics.min_acc_dtype == w.numerics.min_acc_dtype
    &&& v.numerics.require_finite == w.numerics.require_finite
    &&& v.numerics.default_tolerance == w.numerics.default_tolerance
    &&& v.numerics.output_tolerance@ == w.numerics.output_tolerance@
    &&& v.effects.access@ == w.effects.access@
    &&& v.effects.null_slot_protected@ == w.effects.null_slot_protected@
}

/// Freeze all fields exactly, or reject an object beyond the depth or byte limit.
pub fn freeze_spec(v: &OpSpec) -> (r: Result<Vec<u8>, WireError>)
    ensures
        r.is_ok() == spec_capacity(*v),
        r is Ok ==> canonical_spec(*v, r->Ok_0@),
{
    let mut out = Vec::new();
    let ghost t = Seq::<u8>::empty();
    let ghost protected = protections(v.effects.null_slot_protected@, t);
    let ghost effects = accesses(v.effects.access@, protected);
    let ghost overrides = tolerances(v.numerics.output_tolerance@, effects);
    let ghost default_policy = tolerance(v.numerics.default_tolerance, overrides);
    let ghost finite = flag(v.numerics.require_finite, default_policy);
    let ghost accumulator = storage(v.numerics.min_acc_dtype, finite);
    let ghost numerics = mode(v.numerics.mode, accumulator);
    let ghost results = outputs(v.math.outputs@, numerics);
    let ghost math = nodes(v.math.nodes@, results);
    let ghost predicates = constraints(v.domain.constraints@, math);
    let ghost objects = buffers(v.domain.buffers@, predicates);
    let ghost arguments = scalars(v.domain.scalars@, objects);
    let ghost domain = dimensions(v.domain.dims@, arguments);
    put_tag(&mut out, b'S', Ghost(tag(1, domain)))?;
    put_tag(&mut out, 1, Ghost(domain))?;
    put_dimensions(&mut out, &v.domain.dims, Ghost(arguments))?;
    put_scalars(&mut out, &v.domain.scalars, Ghost(objects))?;
    put_buffers(&mut out, &v.domain.buffers, Ghost(predicates))?;
    put_constraints(&mut out, &v.domain.constraints, Ghost(math))?;
    put_nodes(&mut out, &v.math.nodes, Ghost(results))?;
    put_outputs(&mut out, &v.math.outputs, Ghost(numerics))?;
    put_mode(&mut out, v.numerics.mode, Ghost(accumulator))?;
    put_storage(&mut out, v.numerics.min_acc_dtype, Ghost(finite))?;
    put_flag(&mut out, v.numerics.require_finite, Ghost(default_policy))?;
    put_tolerance(&mut out, &v.numerics.default_tolerance, Ghost(overrides))?;
    put_tolerances(&mut out, &v.numerics.output_tolerance, Ghost(effects))?;
    put_accesses(&mut out, &v.effects.access, Ghost(protected))?;
    put_protections(&mut out, &v.effects.null_slot_protected, Ghost(t))?;
    assert(spec_bytes(*v) =~= out@);
    Ok(out)
}

/// Read exactly one specification. Every accepted input re-encodes to the
/// same bytes; every admissible encoding recovers all fields uniquely.
pub fn read_spec(bytes: &[u8]) -> (r: Result<OpSpec, WireError>)
    ensures
        r is Ok ==> canonical_spec(r->Ok_0, bytes@),
        forall|v: OpSpec| #[trigger] canonical_spec(v, bytes@) ==> r is Ok && same_spec(v, r->Ok_0),
        forall|a: OpSpec, b: OpSpec|
            #![trigger canonical_spec(a, bytes@), canonical_spec(b, bytes@)]
            canonical_spec(a, bytes@) && canonical_spec(b, bytes@) ==> same_spec(a, b),
{
    if bytes.len() > MAX_BYTES {
        return Err(WireError::Capacity);
    }
    let (object, s) = get_tag(bytes)?;
    let (version, s) = get_tag(s)?;
    if object != b'S' || version != 1 {
        return Err(WireError::InvalidTag);
    }
    let (dims, s) = get_dimensions(s)?;
    let (scalars, s) = get_scalars(s)?;
    let (buffers, s) = get_buffers(s)?;
    let (constraints, s) = get_constraints(s)?;
    let (nodes, s) = get_nodes(s)?;
    let (outputs, s) = get_outputs(s)?;
    let (mode, s) = get_mode(s)?;
    let (min_acc_dtype, s) = get_storage(s)?;
    let (require_finite, s) = get_flag(s)?;
    let (default_tolerance, s) = get_tolerance(s)?;
    let (output_tolerance, s) = get_tolerances(s)?;
    let (access, s) = get_accesses(s)?;
    let (null_slot_protected, s) = get_protections(s)?;
    if !s.is_empty() {
        return Err(WireError::TrailingBytes);
    }
    assert(s@ =~= seq![]);
    let value = OpSpec {
        domain: Domain { dims, scalars, buffers, constraints },
        math: Math { nodes, outputs },
        numerics: Numerics {
            mode,
            min_acc_dtype,
            require_finite,
            default_tolerance,
            output_tolerance,
        },
        effects: Effects { access, null_slot_protected },
    };
    assert forall|a: OpSpec| #[trigger] canonical_spec(a, bytes@) implies same_spec(a, value) by {}
    assert forall|a: OpSpec, b: OpSpec|
        #![trigger canonical_spec(a, bytes@), canonical_spec(b, bytes@)]
        canonical_spec(a, bytes@) && canonical_spec(b, bytes@) implies same_spec(a, b) by {
        assert forall|i: int| 0 <= i < a.domain.buffers@.len() implies same_buffer(
            a.domain.buffers@[i],
            b.domain.buffers@[i],
        ) by {
            assert(same_buffer(a.domain.buffers@[i], value.domain.buffers@[i]));
            assert(same_buffer(b.domain.buffers@[i], value.domain.buffers@[i]));
        }
    }
    Ok(value)
}

/// Allocation details cannot change the framing, including capacity failures.
pub proof fn same_spec_encoding(v: OpSpec, w: OpSpec)
    requires
        same_spec(v, w),
    ensures
        spec_capacity(v) == spec_capacity(w),
        spec_bytes(v) == spec_bytes(w),
{
    let effects = accesses(v.effects.access@, protections(v.effects.null_slot_protected@, seq![]));
    let overrides = tolerances(v.numerics.output_tolerance@, effects);
    let default_policy = tolerance(v.numerics.default_tolerance, overrides);
    let finite = flag(v.numerics.require_finite, default_policy);
    let numerics = mode(v.numerics.mode, storage(v.numerics.min_acc_dtype, finite));
    let math = nodes(v.math.nodes@, outputs(v.math.outputs@, numerics));
    buffers_encoding(
        v.domain.buffers@,
        w.domain.buffers@,
        constraints(v.domain.constraints@, math),
    );
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verimath_model::{CoreDy, CoreValueRange};

    const A: ValueId = ValueId { node: 7, output: 2 };
    const B: ValueId = ValueId { node: 2, output: 7 };
    const C: ValueId = ValueId {
        node: 0,
        output: u32::MAX,
    };
    const D: ValueId = ValueId {
        node: u32::MAX,
        output: 0,
    };
    const LO: CoreDy = CoreDy {
        m: i128::MIN,
        e: i64::MAX,
    };
    const HI: CoreDy = CoreDy {
        m: i128::MAX,
        e: i64::MIN,
    };

    fn empty() -> OpSpec {
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                buffers: vec![],
                constraints: vec![],
            },
            math: Math {
                nodes: vec![],
                outputs: vec![],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::U8,
                require_finite: false,
                default_tolerance: None,
                output_tolerance: vec![],
            },
            effects: Effects {
                access: vec![],
                null_slot_protected: vec![],
            },
        }
    }

    fn buffer(shape: Vec<Extent>, elem_invariant: Option<Uniqueness>) -> BufferDecl {
        BufferDecl {
            dtype: Storage::I32,
            shape,
            value_range: None,
            elem_invariant,
        }
    }

    fn populated() -> OpSpec {
        let mut v = empty();
        v.domain.dims.push(DimBound {
            min: u64::MAX,
            max: 1,
            multiple_of: 0,
        });
        let range = CoreValueRange { lo: LO, hi: HI };
        for dtype in [
            Storage::U8,
            Storage::U16,
            Storage::U32,
            Storage::I32,
            Storage::U64,
            Storage::F16,
            Storage::Bf16,
            Storage::F32,
            Storage::E4m3,
            Storage::E5m2,
            Storage::E2m1x2,
            Storage::Ue4m3,
            Storage::Ue8m0,
        ] {
            v.domain.scalars.push(ScalarDecl {
                dtype,
                binds_dim: Some(u32::MAX),
                positive: true,
                value_range: Some(range),
            });
        }
        v.domain.scalars.push(ScalarDecl {
            dtype: Storage::I32,
            binds_dim: None,
            positive: false,
            value_range: None,
        });
        let shape = vec![
            Extent::Add(
                Box::new(Extent::Div {
                    dim_id: 8,
                    divisor: 0,
                }),
                Box::new(Extent::Mul(
                    Box::new(Extent::Const { val: u64::MAX }),
                    Box::new(Extent::CeilDiv(Box::new(Extent::Dim { dim_id: 3 }), 13)),
                )),
            ),
            Extent::Cdiv {
                dim_id: u32::MAX,
                divisor: u64::MAX,
            },
        ];
        v.domain.buffers = vec![
            buffer(shape, Some(Uniqueness::UniqueExcept(i64::MIN))),
            buffer(vec![], Some(Uniqueness::Unique)),
            buffer(vec![], None),
        ];
        v.domain.buffers[1].value_range = Some(range);
        v.domain.constraints = vec![B, A, B, C];
        v.math.nodes = vec![
            Expr::BoolLit { bool_val: true },
            Expr::IntLit { int_val: i64::MIN },
            Expr::IntLit { int_val: i64::MAX },
            Expr::RealLit { real_val: LO },
            Expr::RealLit { real_val: HI },
            Expr::Dim { id: u32::MAX },
            Expr::Scalar { id: 60 },
            Expr::Coord { axis: 3 },
            Expr::Local { depth: 99 },
            Expr::Read { buf: 17, index: A },
            Expr::Length { buf: 2, axis: 1 },
            Expr::If {
                cond: C,
                then_expr: A,
                else_expr: B,
            },
            Expr::Cast {
                to: Storage::F32,
                arg: D,
            },
            Expr::Quantize {
                to: Storage::E5m2,
                arg: C,
            },
            Expr::Decode {
                from: Storage::Ue8m0,
                bits: B,
            },
            Expr::Fold {
                init: B,
                lo: D,
                hi: A,
                step: C,
            },
            Expr::Let { value: A, body: D },
            Expr::At {
                value: B,
                extent: u64::MAX,
                index: C,
            },
        ];
        for unary_op in [
            UnaryOp::Neg,
            UnaryOp::Abs,
            UnaryOp::Not,
            UnaryOp::ToReal,
            UnaryOp::ToInt,
            UnaryOp::Floor,
            UnaryOp::Sqrt,
            UnaryOp::Exp,
            UnaryOp::Tanh,
            UnaryOp::Silu,
            UnaryOp::Sigmoid,
            UnaryOp::Gelu,
            UnaryOp::Sin,
            UnaryOp::Cos,
            UnaryOp::Log,
            UnaryOp::Rsqrt,
        ] {
            v.math.nodes.push(Expr::Unary { unary_op, arg: A });
        }
        for binary_op in [
            BinaryOp::Add,
            BinaryOp::Sub,
            BinaryOp::Mul,
            BinaryOp::Div,
            BinaryOp::FloorDiv,
            BinaryOp::Mod,
            BinaryOp::Min,
            BinaryOp::Max,
            BinaryOp::Eq,
            BinaryOp::Ne,
            BinaryOp::Lt,
            BinaryOp::Le,
            BinaryOp::Gt,
            BinaryOp::Ge,
            BinaryOp::And,
            BinaryOp::Or,
        ] {
            v.math.nodes.push(Expr::Binary {
                binary_op,
                lhs: B,
                rhs: A,
            });
        }
        for kind in [
            ReduceKind::Sum,
            ReduceKind::Product,
            ReduceKind::Min,
            ReduceKind::Max,
            ReduceKind::All,
            ReduceKind::Any,
        ] {
            v.math.nodes.push(Expr::Reduce {
                kind,
                lo: C,
                hi: B,
                body: D,
            });
        }
        v.math.outputs = vec![
            OutputDef { target: 2, body: D },
            OutputDef { target: 0, body: A },
            OutputDef { target: 2, body: B },
        ];
        v.numerics = Numerics {
            mode: Mode::ExactBitwise,
            min_acc_dtype: Storage::Bf16,
            require_finite: true,
            default_tolerance: Some(TolerancePolicy::Bounded {
                abs_tol: HI,
                rel_tol: LO,
                scale: ToleranceScale::Magnitude,
            }),
            output_tolerance: vec![
                None,
                Some(TolerancePolicy::ExactBits),
                Some(TolerancePolicy::Bounded {
                    abs_tol: CoreDy { m: 6, e: -3 },
                    rel_tol: CoreDy { m: 3, e: -2 },
                    scale: ToleranceScale::Exact,
                }),
                None,
            ],
        };
        v.effects.access = vec![Access::Out, Access::InOut, Access::In];
        v.effects.null_slot_protected = vec![false, true, true, false, true];
        v
    }

    #[test]
    fn all_variants_recover_tables_without_semantic_filtering() {
        let v = populated();
        let bytes = freeze_spec(&v).unwrap();
        let w = read_spec(&bytes).unwrap();
        assert_eq!(w.domain.dims, v.domain.dims);
        assert_eq!(w.domain.scalars, v.domain.scalars);
        assert_eq!(w.domain.buffers.len(), 3);
        for (lhs, rhs) in w.domain.buffers.iter().zip(&v.domain.buffers) {
            assert_eq!(lhs.dtype, rhs.dtype);
            assert_eq!(lhs.value_range, rhs.value_range);
            assert_eq!(lhs.elem_invariant, rhs.elem_invariant);
            assert_eq!(lhs.shape.len(), rhs.shape.len());
        }
        let axes = &w.domain.buffers[0].shape;
        assert!(matches!(
            axes[1],
            Extent::Cdiv {
                dim_id: u32::MAX,
                divisor: u64::MAX
            }
        ));
        let Extent::Add(lhs, rhs) = &axes[0] else {
            panic!("expected sum")
        };
        assert!(matches!(
            **lhs,
            Extent::Div {
                dim_id: 8,
                divisor: 0
            }
        ));
        let Extent::Mul(lhs, rhs) = &**rhs else {
            panic!("expected product")
        };
        assert!(matches!(**lhs, Extent::Const { val: u64::MAX }));
        assert!(
            matches!(&**rhs, Extent::CeilDiv(x, 13) if matches!(**x, Extent::Dim { dim_id: 3 }))
        );
        assert_eq!(w.domain.constraints, v.domain.constraints);
        assert_eq!(w.math.nodes, v.math.nodes);
        let outputs: Vec<_> = w.math.outputs.iter().map(|o| (o.target, o.body)).collect();
        assert_eq!(outputs, [(2, D), (0, A), (2, B)]);
        assert_eq!(w.numerics.mode, v.numerics.mode);
        assert_eq!(w.numerics.min_acc_dtype, v.numerics.min_acc_dtype);
        assert_eq!(w.numerics.require_finite, v.numerics.require_finite);
        assert_eq!(w.numerics.default_tolerance, v.numerics.default_tolerance);
        assert_eq!(w.numerics.output_tolerance, v.numerics.output_tolerance);
        assert_eq!(w.effects.access, v.effects.access);
        assert_eq!(w.effects.null_slot_protected, v.effects.null_slot_protected);
        assert_eq!(freeze_spec(&w).unwrap(), bytes);
    }

    #[test]
    fn v1_framing_is_little_endian_and_preserves_raw_signed_fields() {
        let mut v = empty();
        let mut bytes = vec![0; 42];
        bytes[..2].copy_from_slice(b"S\x01");
        assert_eq!(freeze_spec(&v).unwrap(), bytes);
        for m in [
            i128::MIN,
            -0x1234_5678_90ab_cdef_1234_5678_90ab_cdef,
            -1,
            0,
            1,
            i128::MAX,
        ] {
            for e in [i64::MIN, -1, 0, i64::MAX] {
                v.math.nodes = vec![
                    Expr::RealLit {
                        real_val: CoreDy { m, e },
                    },
                    Expr::IntLit { int_val: e },
                ];
                let mut expected = bytes[..18].to_vec();
                expected.extend_from_slice(&[2, 0, 0, 0, 2]);
                expected.extend_from_slice(&m.to_le_bytes());
                expected.extend_from_slice(&e.to_le_bytes());
                expected.push(1);
                expected.extend_from_slice(&e.to_le_bytes());
                expected.extend_from_slice(&bytes[22..]);
                assert_eq!(freeze_spec(&v).unwrap(), expected);
                assert_eq!(read_spec(&expected).unwrap().math.nodes, v.math.nodes);
            }
        }
    }

    #[test]
    fn incomplete_or_concatenated_objects_are_not_accepted() {
        let mut bytes = freeze_spec(&populated()).unwrap();
        for end in 0..bytes.len() {
            assert_eq!(read_spec(&bytes[..end]).unwrap_err(), WireError::Truncated);
        }
        bytes.push(0);
        assert_eq!(read_spec(&bytes).unwrap_err(), WireError::TrailingBytes);
    }

    fn bad_tags(v: &OpSpec, offsets: &[usize]) {
        let mut bytes = freeze_spec(v).unwrap();
        for &offset in offsets {
            let old = std::mem::replace(&mut bytes[offset], 255);
            assert_eq!(
                read_spec(&bytes).unwrap_err(),
                WireError::InvalidTag,
                "byte {offset}"
            );
            bytes[offset] = old;
        }
    }

    #[test]
    fn rejects_unknown_versions_and_discriminants_at_nested_boundaries() {
        let mut v = empty();
        bad_tags(&v, &[0, 1, 26, 27, 28, 29]);
        v.numerics.default_tolerance = Some(TolerancePolicy::Bounded {
            abs_tol: LO,
            rel_tol: HI,
            scale: ToleranceScale::Exact,
        });
        v.numerics.output_tolerance = vec![Some(TolerancePolicy::ExactBits)];
        v.effects.access = vec![Access::In];
        v.effects.null_slot_protected = vec![true];
        bad_tags(&v, &[30, 79, 84, 85, 90, 95]);
        v.domain.buffers.push(buffer(
            vec![Extent::Dim { dim_id: 9 }],
            Some(Uniqueness::Unique),
        ));
        bad_tags(&v, &[14, 19, 24, 25, 26]);
        let mut v = empty();
        for expr in [
            Expr::BoolLit { bool_val: false },
            Expr::Unary {
                unary_op: UnaryOp::Abs,
                arg: A,
            },
            Expr::Binary {
                binary_op: BinaryOp::Eq,
                lhs: A,
                rhs: B,
            },
            Expr::Reduce {
                kind: ReduceKind::Min,
                lo: A,
                hi: B,
                body: C,
            },
            Expr::Quantize {
                to: Storage::E4m3,
                arg: D,
            },
        ] {
            v.math.nodes = vec![expr];
            bad_tags(&v, &[22, 23]);
        }
    }

    #[test]
    fn impossible_counts_are_truncated_but_oversized_frames_hit_capacity() {
        let mut bytes = freeze_spec(&empty()).unwrap();
        for offset in [2, 6, 10, 14, 18, 22, 30, 34, 38] {
            bytes[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert_eq!(read_spec(&bytes).unwrap_err(), WireError::Truncated);
            bytes[offset..offset + 4].fill(0);
        }
        bytes[38..].copy_from_slice(&(MAX_BYTES as u32).to_le_bytes());
        assert_eq!(read_spec(&bytes).unwrap_err(), WireError::Truncated);
        let mut v = empty();
        v.domain.buffers.push(buffer(vec![], None));
        let mut bytes = freeze_spec(&v).unwrap();
        bytes[15..19].copy_from_slice(&(MAX_BYTES as u32 + 1).to_le_bytes());
        assert_eq!(read_spec(&bytes).unwrap_err(), WireError::Truncated);
        assert_eq!(
            read_spec(&vec![0; MAX_BYTES + 1]).unwrap_err(),
            WireError::Capacity
        );
    }

    #[test]
    fn nesting_limit_is_per_extent_path_and_checked_both_ways() {
        let mut v = empty();
        let mut tree = Extent::Dim { dim_id: 11 };
        for i in 0..MAX_EXTENT_DEPTH {
            tree = match i % 3 {
                0 => Extent::CeilDiv(Box::new(tree), 7),
                1 => Extent::Add(Box::new(tree), Box::new(Extent::Const { val: 2 })),
                _ => Extent::Mul(Box::new(Extent::Dim { dim_id: 99 }), Box::new(tree)),
            };
        }
        v.domain.buffers.push(buffer(vec![tree], None));
        let mut bytes = freeze_spec(&v).unwrap();
        assert_eq!(freeze_spec(&read_spec(&bytes).unwrap()).unwrap(), bytes);
        let shape = &mut v.domain.buffers[0].shape;
        let tree = shape.pop().unwrap();
        shape.push(Extent::CeilDiv(Box::new(tree), 1));
        assert_eq!(freeze_spec(&v).unwrap_err(), WireError::Capacity);
        // Wrap the valid shape in one more CeilDiv, before its two option tags.
        bytes.insert(19, 6);
        let divisor = bytes.len() - (42 - 14) - 2;
        bytes.splice(divisor..divisor, 1u64.to_le_bytes());
        assert_eq!(read_spec(&bytes).unwrap_err(), WireError::Capacity);
    }
}
