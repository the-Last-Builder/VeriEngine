//! Bind both cuts to the checked graph and package in execution order.
use super::package::{Output, TARGETS, checked, validate};
use super::paged::{combine, decomposition, split};
use super::pages::Fault;
use verikernel::TargetArch;
use verikernel_check::{GraphBindError, verify_certified_graph};
use verikernel_cli::package_checked_graph;

#[test]
fn attention_graph() {
    for arch in TARGETS {
        let a = split(arch, Fault::None);
        let b = combine(arch, Fault::None);
        let (frame, g) = decomposition(&a, &b);
        let graph = verify_certified_graph(&frame, &g, vec![checked(&a), checked(&b)])
            .expect("canonical split attention graph");
        assert!(graph.general_binding().is_none());
        assert_eq!(graph.ref_spec_bytes(), frame);
        assert_eq!(graph.len(), 2);
        assert!(!graph.is_empty());
        for (i, submission) in [&a, &b].into_iter().enumerate() {
            assert_eq!(graph.call_spec_frame(i), Some(submission.frames().0));
            assert_eq!(graph.emit_call(i).unwrap(), submission.ptx_bytes().unwrap());
            assert_eq!(graph.kernel(i).unwrap().emit(), graph.emit_call(i).unwrap());
        }
        assert!(graph.emit_call(2).is_none());
        assert!(graph.kernel(2).is_none());
        assert!(graph.call_spec_frame(2).is_none());
        let certificate = graph.certificate();
        let [(5, envelope)] = certificate.output_envelopes.as_slice() else {
            panic!("expected one verified attention output")
        };
        assert_eq!((envelope.ideal_lo.m, envelope.ideal_hi.m), (-1, 1));
        assert_eq!((envelope.max_abs_err.m, envelope.max_abs_err.e), (1, -4));
        let out = Output::new(arch, "split_attention", &frame);
        let names = ["split_attention", "combine_attention"];
        let package = package_checked_graph(&graph, &names.map(|name| out.spec(name)))
            .expect("package certified split attention");
        assert_eq!((package.call_count, package.slot_count), (2, 9));
        assert_eq!(package.verified_outputs, [5]);
        assert!(package.verified_states.is_empty());
        out.replay(&frame, &g, [&a, &b], &package);
        for ((artifact, name), planes) in package.artifacts.into_iter().zip(names).zip([4, 2]) {
            assert_eq!(artifact.graph_calls, Some(2));
            let candidate = validate(artifact, name, arch);
            super::package::query_tiles(&candidate, planes);
        }
    }
}

#[test]
fn split_graph_rejections() {
    for arch in TARGETS {
        let a = split(arch, Fault::None);
        let b = combine(arch, Fault::None);
        let (frame, mut g) = decomposition(&a, &b);
        let kernels = || vec![checked(&a), checked(&b)];
        assert!(matches!(
            verify_certified_graph(&frame, &g, vec![checked(&b), checked(&a)]),
            Err(GraphBindError::CutSpecMismatch { call: 0 })
        ));
        assert!(matches!(
            verify_certified_graph(&frame, &g, vec![checked(&a), checked(&a)]),
            Err(GraphBindError::CutSpecMismatch { call: 1 })
        ));
        for actual in [0, 1, 3] {
            let calls = (0..actual).map(|_| checked(&a)).collect();
            assert!(matches!(
                verify_certified_graph(&frame, &g, calls),
                Err(GraphBindError::KernelCountMismatch {expected: 2, actual: n}) if n == actual
            ));
        }
        let other = combine(
            if matches!(arch, TargetArch::Sm90a) {
                TargetArch::Sm120a
            } else {
                TargetArch::Sm90a
            },
            Fault::None,
        );
        assert!(verify_certified_graph(&frame, &g, vec![checked(&a), checked(&other)]).is_err());
        assert!(verify_certified_graph(&frame[1..], &g, kernels()).is_err());
        g.calls[1].binding.buffers.swap(1, 2);
        // Both statistics have the same dtype and shape. Structural checks
        // alone cannot tell the maximum from the sum of shifted weights.
        let reference = verikernel_format::read_spec(&frame).unwrap();
        verimath_check::verigraph::check_graph_well_formed(&reference, &g).unwrap();
        assert!(verify_certified_graph(&frame, &g, kernels()).is_err());
        g.calls[1].binding.buffers.swap(1, 2);
        // A bound for the final normalization alone does not cover rounding
        // in the materialized partials. Keep both checked kernels unchanged.
        let mut tighter = verikernel_format::read_spec(&frame).unwrap();
        tighter.numerics.output_tolerance[5] = Some(super::contract(1, -5).default_tolerance);
        verimath_check::verigraph::check_graph_well_formed(&tighter, &g).unwrap();
        let altered = verikernel_format::freeze_spec(&tighter).unwrap();
        assert!(verify_certified_graph(&altered, &g, kernels()).is_err());
        let mut future = reference;
        let nodes = &mut future.math.nodes;
        use verimath_model::opspec::{BinaryOp, Expr};
        let one = nodes
            .iter()
            .find_map(|node| {
                let Expr::Binary {
                    binary_op: BinaryOp::Add,
                    rhs,
                    ..
                } = node
                else {
                    return None;
                };
                let i = rhs.node as usize;
                matches!(nodes[i], Expr::IntLit { int_val: 1 }).then_some(i)
            })
            .expect("inclusive causal endpoint");
        nodes[one] = Expr::IntLit { int_val: 2 };
        verimath_check::verigraph::check_graph_well_formed(&future, &g).unwrap();
        let altered = verikernel_format::freeze_spec(&future).unwrap();
        assert!(verify_certified_graph(&altered, &g, kernels()).is_err());
        g.calls[0].spec.domain.buffers[3]
            .value_range
            .as_mut()
            .unwrap()
            .hi
            .m = 512;
        assert!(verify_certified_graph(&frame, &g, kernels()).is_err());
    }
}
