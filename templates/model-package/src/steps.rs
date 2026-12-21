//! Pure-Rust typed-ID `StepBuilder` construction of the 2-layer Toy `StepGraph` (`Init` + `Step`),
//! external [`ServingBindings`], and dynamic `plan_step` input staging.

use veriengine::Diagnostic;
use veriengine::model::{
    BatchRole, InputRole, OutputRole, ServingBindings, StepBatch, StepDispatch, StepInputs,
};
use veriengine::step::{Access, DType, DimExpr, KernelArg, ResourceSlice, StepBuilder, StepGraph};

pub use crate::artifacts::{ToyKernelArtifact, ToyKernelBundle};
use crate::config::ToyModelConfig;
use crate::state::{KV_STATE_NAME, REC_STATE_NAME, kv_bytes_per_token, rec_bytes_per_seq};
use crate::{artifacts::Kernels, layers, metadata};

/// Canonical `ProgramKind::Step` name inside the Toy `StepGraph`.
pub const TOY_STEP_PROGRAM: &str = "forward_step";

/// Input / output buffer names bound via [`ServingBindings`].
pub const BUF_TOK_IN: &str = "in_tok";
pub const BUF_POS_IN: &str = "in_pos";
pub const BUF_SEQ_IDX_IN: &str = "in_seq_idx";
pub const BUF_KV_PT_IN: &str = "in_kv_pt";
pub const BUF_REC_SLOT_IN: &str = "in_rec_slot";
pub const BUF_SEQ_LENS_IN: &str = "in_seq_lens";
pub const BUF_LOGITS_OUT: &str = "out_logits";

/// External northbound serving-role bindings for the Toy `StepGraph`.
pub fn toy_serving_bindings() -> ServingBindings {
    ServingBindings::new()
        .input(InputRole::TokenIds, BUF_TOK_IN)
        .input(InputRole::Positions, BUF_POS_IN)
        .input(InputRole::TokenSeqIndices, BUF_SEQ_IDX_IN)
        .input(
            InputRole::PageTable {
                state: KV_STATE_NAME.to_owned(),
            },
            BUF_KV_PT_IN,
        )
        .input(
            InputRole::SlotIds {
                state: REC_STATE_NAME.to_owned(),
            },
            BUF_REC_SLOT_IN,
        )
        .input(InputRole::SeqLens, BUF_SEQ_LENS_IN)
        .output(OutputRole::Logits, BUF_LOGITS_OUT)
        .program_batch(
            TOY_STEP_PROGRAM,
            BatchRole::tokens_and_seqs("tokens", "seqs"),
        )
}

/// Builds the complete 2-layer Toy `StepGraph` (`Init` + `Step` programs) with typed IDs.
pub fn build_toy_step_graph(
    cfg: &ToyModelConfig,
    kernels: &ToyKernelBundle,
) -> Result<StepGraph, Diagnostic> {
    cfg.validate()?;
    let d = u64::from(cfg.hidden_size);
    let v = u64::from(cfg.vocab_size);
    let max_pages = u64::from(cfg.max_pages_per_seq());
    let context = u64::try_from(cfg.max_context_tokens).map_err(|_| {
        Diagnostic::verify(
            "max_context_tokens",
            "u64",
            cfg.max_context_tokens.to_string(),
            "context length overflow",
        )
    })?;
    let mut b = StepBuilder::new();
    let v_tok = b.var("tokens", cfg.max_batch_tokens);
    let v_seq = b.var("seqs", cfg.max_batch_seqs);
    let rows: Vec<_> = (0..cfg.max_batch_tokens)
        .map(|i| metadata::Row::declare(&mut b, cfg, context, i))
        .collect();
    let _tp = b.group("tp", 1);

    // Step inputs & output logits.
    let in_tok = b.input(BUF_TOK_IN, DType::U32, [v_tok]);
    let in_pos = b.input(BUF_POS_IN, DType::U32, [v_tok]);
    let in_seq_idx = b.input(BUF_SEQ_IDX_IN, DType::U32, [v_tok]);
    let in_kv_pt = b.input(
        BUF_KV_PT_IN,
        DType::U32,
        [DimExpr::from(v_seq), max_pages.into()],
    );
    let in_rec_slot = b.input(BUF_REC_SLOT_IN, DType::U32, [v_seq]);
    let in_seq_lens = b.input(BUF_SEQ_LENS_IN, DType::U32, [v_seq]);
    let out_logits = b.output(BUF_LOGITS_OUT, DType::F32, [DimExpr::from(v_tok), v.into()]);

    // Load-time staging buffer (read only in `Init`, freed immediately after).
    let lm_head_src = b.staging("lm_head_src", DType::F32, [v, d]);

    // Resident weights (bound externally via WeightBindings or derived during Init).
    let embed_w = b.weight("embed_w", DType::F32, [v, d]);
    let pos_scale_w = b.weight_derived("pos_scale_w", DType::F32, [17u64, d]);
    let l0_qkv_w = b.weight("l0_qkv_w", DType::F32, [3 * d, d]);
    let l0_o_w = b.weight("l0_o_w", DType::F32, [d, d]);
    let l1_in_w = b.weight("l1_in_w", DType::F32, [2 * d, d]);
    let l1_out_w = b.weight("l1_out_w", DType::F32, [d, d]);
    let lm_head_w = b.weight_derived("lm_head_w", DType::F32, [v, d]);

    // Step-local workspaces (automatically packed into shared 256B-aligned arena).
    // Each residual reads the hidden matrix followed by its projection.
    // Write the projection directly into the second half of the same buffer.
    let pair = [DimExpr::from(v_tok), (2 * d).into()];
    let projection = DimExpr::from(v_tok) * (d * 4);
    let ws_h0 = b.workspace("ws_h0", DType::F32, pair.clone());
    let ws_qkv = b.workspace("ws_qkv", DType::F32, [DimExpr::from(v_tok), (3 * d).into()]);
    let ws_attn = b.workspace("ws_attn", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_h1 = b.workspace("ws_h1", DType::F32, pair);
    let ws_ug = b.workspace("ws_ug", DType::F32, [DimExpr::from(v_tok), (2 * d).into()]);
    let ws_rec = b.workspace("ws_rec", DType::F32, [cfg.max_batch_tokens, d]);
    let ws_h2 = b.workspace("ws_h2", DType::F32, [DimExpr::from(v_tok), d.into()]);

    // Persistent opaque dynamic state pools (single source of truth for VMM & VeriCache framing).
    let kv_state = b.paged_state(KV_STATE_NAME, kv_bytes_per_token(cfg), cfg.tokens_per_page);
    let rec_state = b.per_seq_state(REC_STATE_NAME, rec_bytes_per_seq(cfg));
    let page_stride = b.paged_frame_bytes()?.ok_or_else(|| {
        Diagnostic::verify(
            KV_STATE_NAME,
            "paged frame stride",
            "absent",
            "missing page layout",
        )
    })?;
    // Every declared page ID is a U32. The entire frame, including its
    // final record, must be addressable even at the top of this domain.
    if page_stride.checked_mul(u64::from(u32::MAX) + 1).is_none() {
        return Err(Diagnostic::verify(
            KV_STATE_NAME,
            "U32 page IDs times the frame stride must fit in U64",
            format!("{page_stride} bytes per frame"),
            "physical page address overflow",
        ));
    }
    let slot_stride = b.per_seq_frame_bytes()?.ok_or_else(|| {
        Diagnostic::verify(
            REC_STATE_NAME,
            "slot frame stride",
            "absent",
            "missing recurrent layout",
        )
    })?;
    let k = Kernels::register(&mut b, kernels, cfg.derive_head_scale)?;
    let once_pos_scale = b.op("once_pos_scale", |o| {
        let shape = o.buf("shape", DType::F32, Access::In);
        let dst = o.buf("dst", DType::F32, Access::Out);
        let palette = o.local("palette", DType::F32, [17u64]);
        let tmp = ResourceSlice::local(o.local("value", DType::F32, [1u64]));
        let at = |i: u64| ResourceSlice::local(palette).at_byte_offset(i * 4);
        k.origin
            .launch(o, 1u64, 1, [ResourceSlice::param(shape), at(0)]);
        for i in 1..17 {
            k.advance.launch(o, 1u64, 1, [at(i - 1), tmp.clone()]);
            k.scalar_copy.launch(o, 1u64, 1, [tmp.clone(), at(i)]);
        }
        k.positions
            .scalar(o, vec![KernelArg::local(palette), KernelArg::param(dst)]);
    });
    let derive_scale_copy = b.op("derive_scale_copy", |o| {
        let src = o.buf("src", DType::F32, Access::In);
        let dst = o.buf("dst", DType::F32, Access::Out);
        k.head.launch(
            o,
            v,
            32,
            [ResourceSlice::param(src), ResourceSlice::param(dst)],
        );
    });
    let embed_pos = b.op("embed_pos", |o| layers::embedding(o, &k));
    let linear_f32 = b.op("linear_f32", |o| {
        let x = o.buf("x", DType::F32, Access::In);
        let w = o.buf("w", DType::F32, Access::In);
        let y = o.buf("y", DType::F32, Access::Out);
        let m = o.dim("tokens");
        let n = o.dim("out_dim");
        let k = o.dim("in_dim");
        o.gemm(
            ResourceSlice::param(x),
            ResourceSlice::param(w),
            ResourceSlice::param(y),
            m,
            n,
            k,
        )
        .trans_b(true);
    });
    let write_kv = b.op("write_kv", |o| layers::write_kv(o, &k, page_stride));
    let paged_attn = b.op("paged_attn", |o| {
        layers::attention(o, &k, cfg, context, page_stride)
    });
    let recurrent_mix = b.op("recurrent_mix", |o| layers::recurrent(o, &k, slot_stride));
    let residual_add = b.op("residual_add", |o| layers::residual(o, &k));

    // Load-time Init programs: derive `lm_head_w` (staging freed automatically) + initialize `pos_scale_w`.
    b.init_program("derive_head", |p| {
        p.call(derive_scale_copy, |c| {
            c.buf(lm_head_src).buf(lm_head_w);
        });
    });
    b.init_program("init_once", |p| {
        p.call(once_pos_scale, |c| {
            c.buf(embed_w).buf(pos_scale_w);
        });
    });

    // Main per-step forward program (CUDA Graph capturable).
    b.step_program(TOY_STEP_PROGRAM, true, |p| {
        // 0. Embed + position scale -> ws_h0
        // The SDK requires a positive upper bound on every variable.
        // Restrict a singleton axis to its only legal resource index.
        let index = |var: veriengine::step::VarId, size: u64| {
            let value = DimExpr::from(var);
            if size == 1 { value.clamp(0, 0) } else { value }
        };
        let active = |i: u64| DimExpr::from(v_tok).clamp(i, 1);
        for (i, row) in (0u64..).zip(&rows) {
            p.call(embed_pos, |c| {
                c.buf(in_tok)
                    .buf(in_pos)
                    .buf(embed_w)
                    .buf(pos_scale_w)
                    .buf(ws_h0)
                    .dim(active(i))
                    .dim(i)
                    .dim(index(row.token, v))
                    .dim(row.position);
            });
        }
        // 1. Layer 0 QKV linear -> ws_qkv
        p.call(linear_f32, |c| {
            c.buf(ws_h0)
                .buf(l0_qkv_w)
                .buf(ws_qkv)
                .dim(v_tok)
                .dim(3 * d)
                .dim(d);
        });
        // 2. Layer 0 paged KV update + causal attention -> ws_attn
        for (i, row) in (0u64..).zip(&rows) {
            p.call(write_kv, |c| {
                c.buf(ws_qkv)
                    .state(kv_state)
                    .dim(active(i))
                    .dim(i)
                    .dim(row.page)
                    .dim(index(row.offset, u64::from(cfg.tokens_per_page)));
            });
        }
        for (i, row) in (0u64..).zip(&rows) {
            p.call(paged_attn, |c| {
                c.buf(ws_qkv)
                    .buf(in_pos)
                    .buf(in_seq_idx)
                    .buf(in_kv_pt)
                    .buf(in_seq_lens)
                    .state(kv_state)
                    .buf(ws_attn)
                    .dim(active(i))
                    .dim(i)
                    .dim(index(row.end, context));
                for &page in &row.history {
                    c.dim(page);
                }
            });
        }
        // 3. Layer 0 output projection -> second half of ws_h0
        p.call(linear_f32, |c| {
            c.buf(ws_attn)
                .buf(l0_o_w)
                .buf_at(ws_h0, projection.clone())
                .dim(v_tok)
                .dim(d)
                .dim(d);
        });
        // 4. Layer 0 residual -> ws_h1
        p.call(residual_add, |c| {
            c.buf(ws_h0).buf(ws_h1).dim(v_tok);
        });
        // 5. Layer 1 input projection -> ws_ug
        p.call(linear_f32, |c| {
            c.buf(ws_h1)
                .buf(l1_in_w)
                .buf(ws_ug)
                .dim(v_tok)
                .dim(2 * d)
                .dim(d);
        });
        // 6. Layer 1 PerSeq recurrent mixing -> ws_rec
        for (i, row) in (0u64..).zip(&rows) {
            p.call(recurrent_mix, |c| {
                c.buf(ws_ug)
                    .buf(in_seq_idx)
                    .buf(in_rec_slot)
                    .state(rec_state)
                    .buf(ws_rec)
                    .dim(i)
                    .dim(row.slot)
                    .dim(DimExpr::from(row.slot).clamp(0, 1) + 1u64);
            });
        }
        // 7. Layer 1 output projection -> second half of ws_h1
        p.call(linear_f32, |c| {
            c.buf(ws_rec)
                .buf(l1_out_w)
                .buf_at(ws_h1, projection.clone())
                .dim(v_tok)
                .dim(d)
                .dim(d);
        });
        // 8. Layer 1 residual -> ws_h2
        p.call(residual_add, |c| {
            c.buf(ws_h1).buf(ws_h2).dim(v_tok);
        });
        // 9. LM head projection -> out_logits
        p.call(linear_f32, |c| {
            c.buf(ws_h2)
                .buf(lm_head_w)
                .buf(out_logits)
                .dim(v_tok)
                .dim(v)
                .dim(d);
        });
    });

    Ok(b.build())
}

/// Host-side dynamic step planner populating `StepInputs` from a [`StepBatch`].
pub fn plan_toy_step(
    cfg: &ToyModelConfig,
    batch: &StepBatch,
    out: &mut StepInputs,
) -> StepDispatch {
    out.clear();
    out.set_var("tokens", batch.tokens.len() as u64);
    out.set_var("seqs", batch.seq_lens.len() as u64);
    out.set_u32_slice(BUF_TOK_IN, &batch.tokens);
    out.set_u32_slice(BUF_POS_IN, &batch.positions);
    out.set_u32_slice(BUF_SEQ_IDX_IN, &batch.token_seq_indices);
    out.set_u32_slice(BUF_SEQ_LENS_IN, &batch.seq_lens);
    if let Some(pt) = batch.page_tables.get(KV_STATE_NAME) {
        out.set_u32_slice(BUF_KV_PT_IN, pt);
    }
    if let Some(slots) = batch.slot_ids.get(REC_STATE_NAME) {
        out.set_u32_slice(BUF_REC_SLOT_IN, slots);
    }
    metadata::stage(cfg, batch, out);
    StepDispatch::program(TOY_STEP_PROGRAM)
}
