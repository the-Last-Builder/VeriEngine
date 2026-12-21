//! Controlled speculative proposals for scheduler and cache tests.
//! Drafts enter as U32 request metadata. The target model runs on the GPU
//! and updates both a paged vector and a per-sequence vector on each token.
mod state_mix;

use std::collections::BTreeMap;
use veriengine::model::{
    BatchRole, Capabilities, InputRole, MediaModality, ModelPackage, OutputRole, ServingBindings,
    StepBatch, StepDispatch, StepInputs,
};
use veriengine::step::{Access, DType, DimExpr, KernelArg, StepBuilder, StepGraph};
use veriengine::weights::WeightBindings;
use veriengine_model_package_template::ToyKernelArtifact;

const MAX_TOKENS: u64 = 64;
const MAX_SEQS: u64 = 8;
const PAGES: usize = 16;
const ROW: u64 = 128;

pub struct SpeculativePackage {
    pub with_drafts: bool,
    pub target_sm: String,
}

impl ModelPackage for SpeculativePackage {
    fn package_id(&self) -> &str {
        if self.with_drafts {
            "speculative"
        } else {
            "greedy"
        }
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            supports_sampling: true,
            supports_logprobs: false,
            supports_logit_mask: false,
            max_context_tokens: 64,
            tool_parser_hint: None,
            requires_turn_boundaries: true,
            max_speculative_tokens: if self.with_drafts { 3 } else { 0 },
            supported_modalities: vec![MediaModality::Image],
            batch_invariant: false,
        }
    }

    fn serving_bindings(&self) -> ServingBindings {
        let sb = ServingBindings::new()
            .input(InputRole::TokenIds, "in_tokens")
            .input(InputRole::Positions, "in_positions")
            .input(InputRole::QueryLens, "in_query_lens")
            .input(
                InputRole::PageTable {
                    state: "kv".to_owned(),
                },
                "in_page_table",
            )
            .input(
                InputRole::SlotIds {
                    state: "rec".to_owned(),
                },
                "in_slot_ids",
            )
            .input(
                InputRole::Custom("vision_bias".to_owned()),
                "in_vision_bias",
            )
            .output(OutputRole::Logits, "out_logits")
            .program_batch("step", BatchRole::tokens_and_seqs("tokens", "seqs"));
        if self.with_drafts {
            sb.input(InputRole::Custom("proposals".to_owned()), "proposals")
                .output(OutputRole::DraftTokens, "proposals")
        } else {
            sb
        }
    }

    fn weight_bindings(&self) -> WeightBindings {
        WeightBindings::new()
    }

    fn reference_graph(&self) -> StepGraph {
        let mut b = StepBuilder::new();
        let vt = b.var("tokens", MAX_TOKENS);
        let vs = b.var("seqs", MAX_SEQS);
        let tok = b.input("in_tokens", DType::U32, [vt]);
        let pos = b.input("in_positions", DType::U32, [vt]);
        let ql = b.input("in_query_lens", DType::U32, [vs]);
        let pt = b.input(
            "in_page_table",
            DType::U32,
            [DimExpr::var(vs), 16u64.into()],
        );
        let sid = b.input("in_slot_ids", DType::U32, [vs]);
        let feature = b.input(
            "in_vision_bias",
            DType::F32,
            [DimExpr::var(vt), 32u64.into()],
        );
        let drafts = self
            .with_drafts
            .then(|| b.inout("proposals", DType::U32, [DimExpr::var(vt), 3u64.into()]));
        let kv = b.paged_state("kv", ROW, 4);
        let rec = b.per_seq_state("rec", ROW);
        let page = b.paged_frame_bytes().unwrap().unwrap();
        let slot = b.per_seq_frame_bytes().unwrap().unwrap();
        let ws = b.workspace("rows", DType::F32, [MAX_TOKENS, 32u64]);
        let out = b.output("out_logits", DType::F32, [DimExpr::var(vt), 32u64.into()]);
        let ids: BTreeMap<_, _> = ["copy_rows", "zero", "average", "persist"]
            .into_iter()
            .map(|name| {
                let m = ToyKernelArtifact::certified(&self.target_sm, &format!("{name}.cubin"))
                    .unwrap();
                (
                    name,
                    b.module(name, m.sha256, m.source, m.kind, m.target_sm),
                )
            })
            .collect();
        let vars: Vec<_> = (0..MAX_TOKENS)
            .map(|i| {
                let mode = b.var(format!("mode_{i}"), 3);
                let pool = b.var_from_zero(format!("slot_{i}"), u64::from(u32::MAX));
                let current = b.var_from_zero(format!("current_{i}"), page * u64::from(u32::MAX));
                let prior = b.var_from_zero(format!("prior_{i}"), page * u64::from(u32::MAX));
                (mode, pool, current, prior)
            })
            .collect();
        let mix = b.op("state_mix", |o| state_mix::build(o, &ids, slot));
        let emit = b.op("return_rows", |o| {
            for name in ["tokens_in", "positions", "queries", "pages", "slots"] {
                o.buf(name, DType::U32, Access::In);
            }
            let x = o.buf("rows", DType::F32, Access::In);
            let y = o.buf("logits", DType::F32, Access::Out);
            if self.with_drafts {
                o.buf("proposals", DType::U32, Access::InOut);
            }
            let n = o.dim("tokens");
            o.kernel_1d(
                ids["copy_rows"],
                "copy_rows",
                n,
                32,
                vec![KernelArg::param(x), KernelArg::param(y)],
            );
        });
        b.step_program("step", true, |p| {
            for (i, (mode, pool, current, prior)) in (0u64..).zip(vars) {
                p.call(mix, |c| {
                    c.buf(feature)
                        .buf(ws)
                        .state(kv)
                        .state(rec)
                        .dim(i)
                        .dim(mode)
                        .dim(pool)
                        .dim(current)
                        .dim(prior);
                });
            }
            p.call(emit, |c| {
                c.buf(tok)
                    .buf(pos)
                    .buf(ql)
                    .buf(pt)
                    .buf(sid)
                    .buf(ws)
                    .buf(out);
                if let Some(drafts) = drafts {
                    c.buf(drafts);
                }
                c.dim(vt);
            });
        });
        b.build()
    }

    fn plan_step(&self, batch: &StepBatch, out: &mut StepInputs) -> StepDispatch {
        out.clear();
        let pt = &batch.page_tables["kv"];
        let slots = &batch.slot_ids["rec"];
        out.set_var("tokens", batch.tokens.len().try_into().unwrap());
        out.set_var("seqs", batch.seq_lens.len().try_into().unwrap());
        out.set_u32_slice("in_tokens", &batch.tokens);
        out.set_u32_slice("in_positions", &batch.positions);
        out.set_u32_slice("in_query_lens", &batch.query_lens);
        out.set_u32_slice("in_page_table", pt);
        out.set_u32_slice("in_slot_ids", slots);
        let mut features = vec![0f32; batch.tokens.len() * 32];
        let mut drafts = Vec::new();
        for (i, _) in (0..MAX_TOKENS).enumerate() {
            let active = i < batch.tokens.len();
            let s = batch
                .token_seq_indices
                .get(i)
                .map_or(0, |&v| usize::try_from(v).unwrap());
            let pos = batch.positions.get(i).copied().unwrap_or(0);
            let slot = if active { slots[s] } else { 0 };
            let addr = |p: u32| {
                if slot == 0 {
                    return 0;
                }
                let id = pt[s * PAGES + usize::try_from(p / 4).unwrap()];
                u64::from(id) * 4096 + u64::from(p % 4) * ROW
            };
            let mode = if slot == 0 {
                1
            } else if pos == 0 {
                2
            } else {
                3
            };
            out.set_var(format!("mode_{i}"), mode);
            out.set_var(format!("slot_{i}"), u64::from(slot));
            out.set_var(format!("current_{i}"), addr(pos));
            out.set_var(format!("prior_{i}"), addr(pos.saturating_sub(1)));
            if !active {
                continue;
            }
            let token = batch.tokens[i];
            // A one-hot feature votes for the next cyclic symbol. Image features
            // contribute competing channels that persist across text positions.
            let row = &mut features[i * 32..(i + 1) * 32];
            row[usize::try_from((token + 1) % 32).unwrap()] = 1. / 1024.;
            let mut base = 0usize;
            if let (Some(spans), Some(data)) =
                (batch.seq_media_spans.get(s), batch.seq_custom_inputs.get(s))
                && let Some(bytes) = data.get("vision_bias")
            {
                let p = usize::try_from(pos).unwrap();
                for span in spans {
                    if (span.start_pos..span.end_pos()).contains(&p) {
                        let at = (base + p - span.start_pos) * 4;
                        row[0] = 0.5;
                        row[1] = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) / 16.;
                    }
                    base += span.token_len;
                }
            }
            if self.with_drafts {
                // The three prefixes respectively propose three, one or zero correct tokens.
                let mut proposal = [2, 3, 4].map(|j| (token + j) % 32);
                match pos % 3 {
                    1 => proposal[1] = (proposal[1] + 1) % 32,
                    2 => proposal[0] = (proposal[0] + 1) % 32,
                    _ => {}
                }
                drafts.extend(proposal);
            }
        }
        out.set_f32_slice("in_vision_bias", &features);
        if self.with_drafts {
            out.set_u32_slice("proposals", &drafts);
        }
        StepDispatch::program("step")
    }
}
