#[cfg(test)]
mod tests {
    use super::super::tests::*;

    fn residual(depth: usize, first: Option<CoreValueRange>, tol: TolerancePolicy) -> OpSpec {
        let mut d = Dag::new();
        let p = d.coord();
        let mut x = d.read(0, p);
        let skip = d.read(1, p);
        for _ in 0..depth {
            x = d.binary(BinaryOp::Add, x, skip);
        }
        d.finish(
            vec![
                (buf(Storage::Bf16, 8, first), Access::In),
                (buf(Storage::Bf16, 8, range(-1, 1)), Access::In),
                (buf(Storage::Bf16, 8, None), Access::Out),
            ],
            &[(2, x)],
            tol,
        )
    }

    fn stack(depth: usize) -> (OpSpec, GraphSpec) {
        let s = residual(depth, range(-1, 1), budget(0));
        let mut slots = slots(&s);
        let mut calls = Vec::new();
        let mut previous = 0;
        for layer in 0..depth {
            let next = if layer + 1 == depth {
                2
            } else {
                slots.push(scratch(Storage::Bf16, 8));
                (slots.len() - 1) as u32
            };
            let limit = layer as i128 + 2;
            let kernel = residual(1, range(-limit, limit), TolerancePolicy::ExactBits);
            calls.push(bind(kernel, &[previous, 1, next]));
            previous = next;
        }
        (
            s,
            GraphSpec {
                slots,
                calls,
                states: vec![],
            },
        )
    }

    #[test]
    fn residual_stack_accumulates_roundoff_at_each_materialization() {
        let (s, g) = stack(6);
        let chain = propagate_chain_envelopes(&s, &g).unwrap();
        assert_eq!(chain.len(), g.slots.len());
        let mut previous = dy(0, 0);
        for (layer, slot) in [3, 4, 5, 6, 7, 2].into_iter().enumerate() {
            let r = chain[slot].unwrap();
            let ideal = dy(layer as i128 + 2, 0);
            assert!(dy_le(ideal, r.envelope.ideal_hi) && dy_le(r.envelope.ideal_hi, ideal));
            assert!(dy_lt(r.concrete.lo, r.envelope.ideal_lo));
            assert!(dy_lt(r.envelope.ideal_hi, r.concrete.hi));
            assert!(dy_lt(previous, r.envelope.max_abs_err));
            previous = r.envelope.max_abs_err;
        }
        let cert = pass(&s, &g);
        assert_eq!(cert.output_envelopes, vec![(2, chain[2].unwrap().envelope)]);
    }

    #[test]
    fn an_ideal_range_alone_does_not_establish_a_downstream_contract() {
        let (s, mut g) = stack(3);
        g.calls[1].spec.domain.buffers[0].value_range = range(-2, 2);
        assert!(matches!(
            propagate_chain_envelopes(&s, &g),
            Err(ChainError::Inconclusive(
                GraphInconclusive::IntermediateRangeExceeded {
                    call: 1,
                    local_buf: 0,
                    slot: 3,
                    ..
                }
            ))
        ));
        g.calls[1].spec.domain.buffers[0].value_range = None;
        g.slots[3].value_range = range(-2, 2);
        assert!(matches!(
            propagate_chain_envelopes(&s, &g),
            Err(ChainError::Inconclusive(
                GraphInconclusive::IntermediateRangeExceeded {
                    call: 0,
                    local_buf: 2,
                    slot: 3,
                    ..
                }
            ))
        ));
        g.slots[3].value_range = None;
        g.calls[0].binding.buffers[0] = 100;
        assert!(matches!(
            propagate_chain_envelopes(&s, &g),
            Err(ChainError::InvalidGraph(_))
        ));
    }

    fn increment(r: Option<CoreValueRange>) -> OpSpec {
        let mut d = Dag::new();
        let p = d.coord();
        let count = d.read(0, p);
        let one = d.int(1);
        let next = d.binary(BinaryOp::Add, count, one);
        d.finish(
            vec![(buf(Storage::I32, 4, r), Access::InOut)],
            &[(0, next)],
            TolerancePolicy::ExactBits,
        )
    }

    #[test]
    fn exact_integer_state_advances_over_repeated_steps() {
        let s = increment(range(-2, 1));
        let mut g = single(&s, increment(range(-2, 1)));
        let cert = pass(&s, &g);
        assert_eq!(cert.verified_states, vec![0]);
        assert_eq!(cert.output_envelopes[0].1.max_abs_err.m, 0);
        for _ in 1..5 {
            g.calls.push(bind(increment(range(-2, 5)), &[0]));
        }
        let r = propagate_chain_envelopes(&s, &g).unwrap()[0].unwrap();
        assert_eq!(Some(r.concrete), range(3, 6));
        assert_eq!(r.envelope.max_abs_err.m, 0);
        g.calls.push(bind(increment(range(-2, 5)), &[0]));
        assert!(matches!(
            propagate_chain_envelopes(&s, &g),
            Err(ChainError::Inconclusive(
                GraphInconclusive::IntermediateRangeExceeded { call: 5, .. }
            ))
        ));
    }

    #[test]
    fn fractional_interval_without_an_integer_has_no_input_witness() {
        let s = increment(Some(CoreValueRange {
            lo: dy(1, -2),
            hi: dy(3, -2),
        }));
        let g = single(&s, increment(None));
        assert!(matches!(
            propagate_chain_envelopes(&s, &g),
            Err(ChainError::Inconclusive(GraphInconclusive::Unsupported {
                reason: UnsupportedReason::DomainNonEmptinessUnproved
            }))
        ));
    }

    #[test]
    fn exact_integer_overflow_is_inconclusive() {
        let s = increment(range(i32::MAX as i128 - 1, i32::MAX as i128));
        let g = single(&s, increment(None));
        assert!(matches!(
            propagate_chain_envelopes(&s, &g),
            Err(ChainError::Inconclusive(GraphInconclusive::Unsupported {
                reason: UnsupportedReason::ArithmeticOverflow
            }))
        ));
    }
}
