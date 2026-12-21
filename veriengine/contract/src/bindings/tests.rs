use veriengine_step::{Access, DType, DimExpr, KernelArg, ModuleKind, StateKind, StepBuilder};

use super::*;

fn sha(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

#[test]
fn projects_serving_bindings_and_capabilities_from_verified_graph() {
    let mut g = StepBuilder::new();
    let tokens = g.var("tokens", 32);
    let seqs = g.var("seqs", 4);
    let tok_in = g.input("tok_in", DType::U32, [DimExpr::var(tokens)]);
    let pt_in = g.input("pt_in", DType::U32, [DimExpr::var(seqs), DimExpr::Const(4)]);
    let slot_in = g.input("slot_in", DType::U32, [DimExpr::var(seqs)]);
    let seeds_in = g.input("seeds_in", DType::U64, [DimExpr::var(seqs)]);
    let temps_in = g.input("temps_in", DType::F32, [DimExpr::var(seqs)]);
    let logits_out = g.output(
        "logits_out",
        DType::F32,
        [DimExpr::var(tokens), DimExpr::Const(8)],
    );
    let kv = g.state(
        "kv",
        StateKind::Paged {
            bytes_per_token: 64,
            tokens_per_page: 2,
        },
        false,
        None,
    );
    let rec = g.state("rec", StateKind::PerSeq { bytes_per_seq: 64 }, false, None);
    let m0 = g.module("m0", sha('a'), "m0.cubin", ModuleKind::Cubin, "sm_120");
    let step_op = g.op("step_op", |op| {
        let t = op.buf("t", DType::U32, Access::In);
        let pt = op.buf("pt", DType::U32, Access::In);
        let sl = op.buf("sl", DType::U32, Access::In);
        let sd = op.buf("sd", DType::U64, Access::In);
        let tm = op.buf("tm", DType::F32, Access::In);
        let kv_p = op.state("kv", Access::InOut);
        let rec_p = op.state("rec", Access::InOut);
        let out = op.buf("out", DType::F32, Access::Out);
        let cnt = op.dim("cnt");
        op.kernel_1d(
            m0,
            "k_step",
            cnt,
            32,
            vec![
                KernelArg::param(t),
                KernelArg::param(pt),
                KernelArg::param(sl),
                KernelArg::param(sd),
                KernelArg::param(tm),
                KernelArg::param(kv_p),
                KernelArg::param(rec_p),
                KernelArg::param(out),
            ],
        );
    });
    g.step_program("forward", true, |p| {
        p.call(step_op, |c| {
            c.buf(tok_in)
                .buf(pt_in)
                .buf(slot_in)
                .buf(seeds_in)
                .buf(temps_in)
                .state(kv)
                .state(rec)
                .buf(logits_out)
                .dim(tokens);
        });
    });

    let verified = g.verify().unwrap();
    let serving = ServingBindings::new()
        .input(InputRole::TokenIds, "tok_in")
        .input(
            InputRole::PageTable {
                state: "kv".to_owned(),
            },
            "pt_in",
        )
        .input(
            InputRole::SlotIds {
                state: "rec".to_owned(),
            },
            "slot_in",
        )
        .input(InputRole::SamplingSeeds, "seeds_in")
        .input(InputRole::SamplingTemps, "temps_in")
        .output(OutputRole::Logits, "logits_out")
        .program_batch("forward", BatchRole::tokens_and_seqs("tokens", "seqs"));

    let projected = GraphRoleBindings::project(&verified, &serving, 2048, None).unwrap();
    assert!(projected.capabilities.supports_sampling);
    assert!(projected.capabilities.requires_turn_boundaries);
    assert_eq!(projected.step_programs.len(), 1);
    assert_eq!(projected.outputs[&OutputRole::Logits], "logits_out");

    // Rejects missing PageTable binding in a single pass.
    let mut bad_serving = serving.clone();
    bad_serving.inputs.remove(&InputRole::PageTable {
        state: "kv".to_owned(),
    });
    let errs = GraphRoleBindings::project(&verified, &bad_serving, 2048, None).unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.message.contains("PageTable"))
    );
}

#[test]
fn projects_static_draft_layout_per_token_and_per_seq_and_rejects_mismatched_draft_logits() {
    let mut g = StepBuilder::new();
    let tokens = g.var("tokens", 32);
    let seqs = g.var("seqs", 4);
    let tok_in = g.input("tok_in", DType::U32, [DimExpr::var(tokens)]);
    let seq_lens = g.input("seq_lens", DType::U32, [DimExpr::var(seqs)]);
    let logits_out = g.output(
        "logits_out",
        DType::F32,
        [DimExpr::var(tokens), DimExpr::Const(8)],
    );
    let drafts_out = g.output(
        "drafts_out",
        DType::U32,
        [DimExpr::var(tokens), DimExpr::Const(3)],
    );
    let draft_logits_out = g.output(
        "draft_logits_out",
        DType::F32,
        [DimExpr::var(tokens), DimExpr::Const(3), DimExpr::Const(8)],
    );
    let m0 = g.module("m0", sha('b'), "m0.cubin", ModuleKind::Cubin, "sm_120");
    let step_op = g.op("step_op", |op| {
        let t = op.buf("t", DType::U32, Access::In);
        let sl = op.buf("sl", DType::U32, Access::In);
        let l = op.buf("l", DType::F32, Access::Out);
        let d = op.buf("d", DType::U32, Access::Out);
        let dl = op.buf("dl", DType::F32, Access::Out);
        let cnt = op.dim("cnt");
        op.kernel_1d(
            m0,
            "k_mtp",
            cnt,
            32,
            vec![
                KernelArg::param(t),
                KernelArg::param(sl),
                KernelArg::param(l),
                KernelArg::param(d),
                KernelArg::param(dl),
            ],
        );
    });
    g.step_program("forward", true, |p| {
        p.call(step_op, |c| {
            c.buf(tok_in)
                .buf(seq_lens)
                .buf(logits_out)
                .buf(drafts_out)
                .buf(draft_logits_out)
                .dim(tokens);
        });
    });
    let verified = g.verify().unwrap();
    let serving = ServingBindings::new()
        .input(InputRole::TokenIds, "tok_in")
        .input(InputRole::SeqLens, "seq_lens")
        .output(OutputRole::Logits, "logits_out")
        .output(OutputRole::DraftTokens, "drafts_out")
        .output(OutputRole::DraftLogits, "draft_logits_out")
        .program_batch("forward", BatchRole::tokens_and_seqs("tokens", "seqs"));

    let projected = GraphRoleBindings::project(&verified, &serving, 512, None).unwrap();
    assert_eq!(projected.capabilities.max_speculative_tokens, 3);
    assert_eq!(projected.step_programs[0].draft_tokens_k, 3);
    assert!(projected.step_programs[0].draft_per_token);

    // DraftLogits without DraftTokens must fail projection cleanly.
    let mut missing_draft_toks = serving.clone();
    missing_draft_toks.outputs.remove(&OutputRole::DraftTokens);
    let errs = GraphRoleBindings::project(&verified, &missing_draft_toks, 512, None).unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.message.contains("DraftTokens"))
    );
}

#[test]
fn batch_role_rejects_var_from_zero_and_sampled_tokens_layout_resolves() {
    let mut g = StepBuilder::new();
    let v_zero = g.var_from_zero("zero_toks", 16);
    let v_tok = g.var("tokens", 16);
    let v_seq = g.var("seqs", 4);
    let tok_in = g.input("tok_in", DType::U32, [v_tok]);
    let seq_lens = g.input("seq_lens", DType::U32, [v_seq]);
    let logits = g.output("logits", DType::F32, [DimExpr::var(v_tok), 8.into()]);
    let sampled_tok = g.output("sampled_tok", DType::U32, [v_tok]);
    let sampled_seq = g.output("sampled_seq", DType::U32, [v_seq]);
    let m0 = g.module("m", "0".repeat(64), "m.cubin", ModuleKind::Cubin, "sm_120");
    let op_vis = g.op("vis", |op| {
        let nv = op.dim("nv");
        let p = op.buf("p", DType::U32, Access::In);
        op.kernel_1d(m0, "kv", nv, 32, vec![KernelArg::param(p)])
            .when(nv, 1, 16);
    });
    let op_fwd = g.op("fwd", |op| {
        let p_in = op.buf("in", DType::U32, Access::In);
        let p_sl = op.buf("sl", DType::U32, Access::In);
        let p_l = op.buf("l", DType::F32, Access::Out);
        let p_st = op.buf("st", DType::U32, Access::Out);
        let p_ss = op.buf("ss", DType::U32, Access::Out);
        let nt = op.dim("nt");
        op.kernel_1d(
            m0,
            "kf",
            nt,
            32,
            vec![
                KernelArg::param(p_in),
                KernelArg::param(p_sl),
                KernelArg::param(p_l),
                KernelArg::param(p_st),
                KernelArg::param(p_ss),
            ],
        );
    });
    g.step_program("step", true, |p| {
        p.call(op_vis, |c| {
            c.dim(v_zero).buf(tok_in);
        });
        p.call(op_fwd, |c| {
            c.buf(tok_in)
                .buf(seq_lens)
                .buf(logits)
                .buf(sampled_tok)
                .buf(sampled_seq)
                .dim(v_tok);
        });
    });
    let verified = g.verify().unwrap();
    let ir = graph_ir(verified.graph());

    // BatchRole referencing `var_from_zero` must be rejected.
    let bad_serving = ServingBindings::new()
        .input(InputRole::TokenIds, "tok_in")
        .output(OutputRole::Logits, "logits")
        .program_batch("step", BatchRole::tokens_and_seqs("zero_toks", "seqs"));
    let errs = GraphRoleBindings::project(&verified, &bad_serving, 64, None).unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.message.contains("must not allow zero-valued steps"))
    );

    let role = BatchRole::tokens_and_seqs("tokens", "seqs");
    let tok_decl = ir.buf(ir.buf_id("sampled_tok").unwrap()).unwrap();
    let seq_decl = ir.buf(ir.buf_id("sampled_seq").unwrap()).unwrap();
    let bad_decl = ir.buf(ir.buf_id("logits").unwrap()).unwrap();
    assert_eq!(
        resolve_sampled_tokens_layout(ir, tok_decl, &role).unwrap(),
        SampledTokensLayout::PerToken
    );
    assert_eq!(
        resolve_sampled_tokens_layout(ir, seq_decl, &role).unwrap(),
        SampledTokensLayout::PerSeq
    );
    assert!(resolve_sampled_tokens_layout(ir, bad_decl, &role).is_err());
}
