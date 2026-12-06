use std::collections::BTreeMap;

use makos_step::ErrorCategory;

use makos_step::{
    DType, LaunchArg, LaunchDecl, LaunchTarget, OpParam, PackStruct, ParamKind, ScalarExpr,
    TensorMapBase, TensorMapDecl,
};

use super::abi::{ExpectedParamSpec, check_param_abi_match, expected_kernel_param_layout};
use super::compiled::AlignedPackBuf;
use super::*;
use crate::resident::ResidentResources;

#[test]
fn abi_layout_checker_reports_exact_param_count_width_and_alignment_mismatches() {
    let expected = vec![
        ExpectedParamSpec {
            size_bytes: 8,
            require_align: 8,
        },
        ExpectedParamSpec {
            size_bytes: 4,
            require_align: 4,
        },
        ExpectedParamSpec {
            size_bytes: 128,
            require_align: 64,
        },
    ];

    // Exact match succeeds on sm_120 (cbank base 0x380, 128-byte aligned).
    assert!(check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (64, 128)], 12).is_ok());
    // Hopper sm_90 (cbank base 0x210): TensorMap lives at offset 0x70 (0x210 + 0x70 = 0x280).
    assert!(check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x70, 128)], 9).is_ok());
    // Hopper sm_90 rejects unaligned 128B struct at offset 0x0 or 0x10 (cbank 0x210 / 0x220).
    let err_hopper_align =
        check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x10, 128)], 9).unwrap_err();
    assert_eq!(err_hopper_align.category, ErrorCategory::KernelArtifact);
    assert!(err_hopper_align.subject.contains("param[2]"));
    // Ampere sm_80 (cbank base 0x160): over-aligned param lives at offset 0x20 (0x180).
    assert!(check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x20, 128)], 8).is_ok());
    // Future unknown SM falls back to 16-byte cbank alignment without false positives.
    assert!(check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x70, 128)], 99).is_ok());
    assert_eq!(
        check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x18, 128)], 99)
            .unwrap_err()
            .category,
        ErrorCategory::KernelArtifact
    );

    // Wrong count fails with KernelArtifact.
    let err_cnt = check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4)], 12).unwrap_err();
    assert_eq!(err_cnt.category, ErrorCategory::KernelArtifact);
    assert!(err_cnt.to_string().contains("3 parameters"));

    // Wrong scalar width (8 bytes instead of 4 bytes) fails naming param[1].
    let err_width =
        check_param_abi_match("m::k", &expected, &[(0, 8), (8, 8), (64, 128)], 12).unwrap_err();
    assert_eq!(err_width.category, ErrorCategory::KernelArtifact);
    assert!(err_width.subject.contains("param[1]"));
    assert!(err_width.expected.contains("4 bytes"));
    assert!(err_width.actual.contains("8 bytes"));

    // Misaligned 4-byte scalar offset (offset 9) fails naming param[1].
    let err_scalar_align =
        check_param_abi_match("m::k", &expected, &[(0, 8), (9, 4), (64, 128)], 12).unwrap_err();
    assert_eq!(err_scalar_align.category, ErrorCategory::KernelArtifact);
    assert!(err_scalar_align.subject.contains("param[1]"));

    // Misaligned TensorMap offset (16 instead of 64-byte aligned on sm_120) fails naming param[2].
    let err_align =
        check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (16, 128)], 12).unwrap_err();
    assert_eq!(err_align.category, ErrorCategory::KernelArtifact);
    assert!(err_align.subject.contains("param[2]"));
}

#[test]
fn packed_struct_with_tensormap_enforces_64b_abi_align_and_128b_host_storage() {
    use makos_step::{PackField, ParamAccess, SwizzleMode};

    let p_buf = OpParam {
        name: "x".to_owned(),
        kind: ParamKind::Buffer { dtype: DType::F32 },
        access: ParamAccess::In,
    };
    let param_map = BTreeMap::from([("x", &p_buf)]);

    let pack_with_tm = PackStruct {
        total_bytes: 192,
        fields: vec![
            PackField {
                byte_offset: 0,
                width_bytes: 8,
                value: Box::new(LaunchArg::Param {
                    name: "x".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                }),
            },
            PackField {
                byte_offset: 64,
                width_bytes: 128,
                value: Box::new(LaunchArg::TensorMap(TensorMapDecl {
                    base: TensorMapBase::Param("x".to_owned()),
                    dtype: DType::F32,
                    dims: vec![16, 16],
                    strides: vec![64],
                    box_dims: vec![16, 16],
                    swizzle: SwizzleMode::None,
                })),
            },
        ],
    };
    let launch = LaunchDecl {
        target: LaunchTarget::Kernel {
            module: "m0".to_owned(),
            entry: "k_tm".to_owned(),
        },
        grid: [
            ScalarExpr::constant(1),
            ScalarExpr::constant(1),
            ScalarExpr::constant(1),
        ],
        block: [32, 1, 1],
        shared_mem: ScalarExpr::constant(0),
        cluster: None,
        pdl: false,
        when: None,
        args: vec![LaunchArg::Pack(pack_with_tm)],
    };

    let expected = expected_kernel_param_layout("op_tm", 0, &launch, &param_map).unwrap();
    assert_eq!(expected.len(), 1);
    assert_eq!(expected[0].size_bytes, 192);
    assert_eq!(expected[0].require_align, 64);

    // 16-byte offset must be rejected on sm_120 while 64-byte aligned (sm_120) and 0x70
    // (Hopper sm_90, cbank 0x210 + 0x70 = 0x280) offsets succeed.
    assert_eq!(
        check_param_abi_match("m0::k_tm", &expected, &[(16, 192)], 12)
            .unwrap_err()
            .category,
        ErrorCategory::KernelArtifact
    );
    assert!(check_param_abi_match("m0::k_tm", &expected, &[(64, 192)], 12).is_ok());
    assert!(check_param_abi_match("m0::k_tm", &expected, &[(0x70, 192)], 9).is_ok());
    assert_eq!(
        check_param_abi_match("m0::k_tm", &expected, &[(0, 192)], 9)
            .unwrap_err()
            .category,
        ErrorCategory::KernelArtifact
    );

    // Host packed storage is guaranteed 128-byte aligned and preserves bytes across slot boundaries.
    let mut pack_buf = AlignedPackBuf::new(192);
    let addr = pack_buf.as_mut_void_ptr() as usize;
    assert_eq!(addr % 128, 0);
    pack_buf
        .write_at(0, &0x1122_3344_5566_7788u64.to_le_bytes())
        .unwrap();
    let tm_bytes: Vec<u8> = (0..128u8).collect();
    pack_buf.write_at(64, &tm_bytes).unwrap();
    assert_eq!(
        pack_buf.slots[0].0[0..8],
        0x1122_3344_5566_7788u64.to_le_bytes()
    );
    assert_eq!(pack_buf.slots[0].0[64..128], tm_bytes[0..64]);
    assert_eq!(pack_buf.slots[1].0[0..64], tm_bytes[64..128]);
}

#[test]
fn engine_and_resident_resources_satisfy_thread_transfer_bounds() {
    fn assert_send<T: Send>() {}
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send::<Engine>();
    assert_send_sync::<ResidentResources>();
    assert_send_sync::<PendingStep>();
}
