//! Exercise the proposal metadata and image-conditioned fixture with real PTX.
use super::{FRAME, catalog, dimensions, execution, speculative::SpeculativePackage};
use std::{collections::BTreeMap, sync::Arc};
use veriengine::model::{
    MediaModality, MediaSpan, ModelPackage, StepBatch, StepInputs, pack_page_tables,
};

const PROMPT: [u32; 9] = [10, 31, 31, 31, 31, 20, 21, 22, 23];

fn simulate(with_drafts: bool, image: Option<[f32; 4]>) -> Vec<usize> {
    let pkg = SpeculativePackage {
        target_sm: "sm_120".to_owned(),
        with_drafts,
    };
    let graph = veriengine::step::verify(pkg.reference_graph()).unwrap();
    let graph = serde_json::to_value(graph.graph()).unwrap();
    let mut batch = StepBatch {
        tokens: PROMPT.to_vec(),
        positions: (0..9).collect(),
        token_seq_indices: vec![0; 9],
        seq_lens: vec![9],
        query_lens: vec![9],
        page_tables: BTreeMap::from([("kv".to_owned(), pack_page_tables(&[&[2, 0, 3]], 16))]),
        slot_ids: BTreeMap::from([("rec".to_owned(), vec![1])]),
        seq_media_spans: vec![],
        seq_custom_inputs: vec![],
    };
    if let Some(bias) = image {
        batch.seq_media_spans.push(vec![MediaSpan {
            start_pos: 1,
            token_len: 4,
            modality: MediaModality::Image,
            content_sha256: [1; 32],
        }]);
        let bytes = bias.into_iter().flat_map(f32::to_le_bytes).collect();
        batch.seq_custom_inputs.push(Arc::new(BTreeMap::from([(
            "vision_bias".to_owned(),
            bytes,
        )])));
    }
    let mut inputs = StepInputs::default();
    let dispatch = pkg.plan_step(&batch, &mut inputs);
    assert_eq!(dispatch.program_name, "step");
    let vars = dimensions(&graph, &inputs);
    let buffers = graph["buffers"].as_array().unwrap();
    let mut memory: execution::Buffers = buffers
        .iter()
        .map(|b| {
            let n = execution::count(b, &vars);
            match inputs.buffers.get(b["name"].as_str().unwrap()) {
                Some(data) => {
                    assert_eq!(data.len(), n * 4);
                    data.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&v| f32::from_le_bytes(v))
                        .collect()
                }
                None => vec![f32::NAN; n],
            }
        })
        .collect();
    let pages = buffers.len();
    memory.push(vec![-0.0; 4 * FRAME]);
    memory.push(vec![-0.0; 2 * FRAME]);
    execution::execute(&graph, false, catalog::entries(), &vars, &mut memory);
    let buffer = |name: &str| &memory[buffers.iter().position(|b| b["name"] == name).unwrap()];
    if with_drafts {
        let proposals: Vec<_> = buffer("proposals").iter().map(|v| v.to_bits()).collect();
        for (i, row) in proposals.as_chunks::<3>().0.iter().enumerate() {
            let correct = row
                .iter()
                .zip([2, 3, 4])
                .take_while(|(v, delta)| **v == (PROMPT[i] + delta) % 32)
                .count();
            assert_eq!(correct, [3, 1, 0][i % 3]);
        }
    }
    for v in &memory[pages][FRAME..2 * FRAME] {
        assert_eq!(v.to_bits(), (-0.0f32).to_bits());
    }
    for v in &memory[pages + 1][..FRAME] {
        assert_eq!(v.to_bits(), (-0.0f32).to_bits());
    }
    let logits = buffer("out_logits");
    assert_eq!(&logits[8 * 32..], &memory[pages + 1][FRAME..FRAME + 32]);
    assert_eq!(&logits[8 * 32..], &memory[pages][3 * FRAME..3 * FRAME + 32]);
    logits
        .as_chunks::<32>()
        .0
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|(_, x), (_, y)| x.total_cmp(y))
                .unwrap()
                .0
        })
        .collect()
}

#[test]
fn proposals_leave_target_unchanged_and_images_influence_later_rows() {
    let plain = simulate(false, None);
    assert_eq!(plain, simulate(true, None));
    assert_eq!(plain, [11, 0, 0, 0, 0, 21, 22, 23, 24]);
    let first = simulate(false, Some([1., 2., 3., 4.]));
    let second = simulate(false, Some([11., 12., 13., 14.]));
    assert_eq!(first[8], 0);
    assert_eq!(second[8], 1);
}
