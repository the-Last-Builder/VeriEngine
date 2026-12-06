use super::*;
use makos_verify::f32_to_bf16;

#[test]
fn pack_page_tables_pads_and_truncates_deterministically() {
    let t0 = [10u32, 11];
    let t1 = [20u32, 21, 22, 23];
    let packed = pack_page_tables(&[&t0, &t1], 3);
    assert_eq!(packed, vec![10, 11, 0, 20, 21, 22]);
}

#[test]
fn bytes_to_f32_vec_decodes_supported_dtypes_and_rejects_bad_lengths() {
    let f32_bytes: Vec<u8> = [1.5f32, -2.25f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(
        bytes_to_f32_vec(&f32_bytes, DType::F32).unwrap(),
        vec![1.5, -2.25]
    );
    assert!(bytes_to_f32_vec(&[0u8; 3], DType::F32).is_err());

    let bf16_bytes: Vec<u8> = [f32_to_bf16(3.0), f32_to_bf16(-0.5)]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    assert_eq!(
        bytes_to_f32_vec(&bf16_bytes, DType::BF16).unwrap(),
        vec![3.0, -0.5]
    );
    assert!(bytes_to_f32_vec(&[0u8; 1], DType::BF16).is_err());

    // IEEE-754 F16 1.0 = 0x3C00, -2.0 = 0xC000.
    let f16_bytes: Vec<u8> = [0x3C00u16, 0xC000u16]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    assert_eq!(
        bytes_to_f32_vec(&f16_bytes, DType::F16).unwrap(),
        vec![1.0, -2.0]
    );
    assert!(bytes_to_f32_vec(&[0u8; 3], DType::F16).is_err());
    assert!(bytes_to_f32_vec(&[0u8; 4], DType::U32).is_err());
}

#[test]
fn validate_dispatch_graph_name_accepts_match_and_rejects_mismatch() {
    let matching = StepDispatch {
        graph_name: "main_graph".to_owned(),
        program_name: "step_loops_3".to_owned(),
    };
    assert!(validate_dispatch_graph_name("main_graph", &matching).is_ok());

    let mismatched = StepDispatch {
        graph_name: "other_graph".to_owned(),
        program_name: "step_loops_3".to_owned(),
    };
    let err = validate_dispatch_graph_name("main_graph", &mismatched).unwrap_err();
    assert_eq!(err.category, makos_step::ErrorCategory::CallerApi);
    assert_eq!(err.expected, "main_graph");
    assert_eq!(err.actual, "other_graph");
}
