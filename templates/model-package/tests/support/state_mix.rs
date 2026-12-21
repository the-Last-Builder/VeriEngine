//! Guarded updates for new, continuing and inactive sequence rows.
use std::collections::BTreeMap;

use veriengine::step::{
    Access, DType, DimExpr, KernelArg, ModuleId, OpBuilder, ResourceSlice as Slice,
};

use super::ROW;

pub(super) fn build(o: &mut OpBuilder, ids: &BTreeMap<&str, ModuleId>, slot: u64) {
    let input = o.buf("feature", DType::F32, Access::In);
    let output = o.buf("result", DType::F32, Access::Out);
    let pages = o.state("kv", Access::InOut);
    let slots = o.state("rec", Access::InOut);
    let i = DimExpr::param(o.dim("row"));
    let mode = o.dim("mode");
    let state = Slice::param(slots).at_byte_offset(DimExpr::param(o.dim("slot")) * slot);
    let dst = Slice::param(pages).at_byte_offset(o.dim("current"));
    let src = Slice::param(pages).at_byte_offset(o.dim("prior"));
    let x = Slice::param(input).at_byte_offset(i.clone() * ROW);
    let y = Slice::param(output).at_byte_offset(i * ROW);
    let pair = Slice::local(o.local("previous", DType::F32, [64u64]));
    let features = Slice::local(o.local("features", DType::F32, [64u64]));
    let next = Slice::local(o.local("next", DType::F32, [32u64]));
    let mut run = |branch: u64, entry: &str, from: Slice, to: Slice| {
        let block = if entry == "persist" { 1 } else { 32 };
        o.kernel_1d(
            ids[entry],
            entry,
            1u64,
            block,
            vec![KernelArg::Slice(from), KernelArg::Slice(to)],
        )
        .when(mode, branch, branch);
    };
    // Null slots have no page or recurrent effects.
    run(1, "zero", Slice::param(input), y.clone());
    for branch in [2, 3] {
        if branch == 2 {
            run(branch, "zero", x.clone(), features.clone());
        } else {
            run(branch, "copy_rows", state.clone(), pair.clone());
            run(
                branch,
                "copy_rows",
                src.clone(),
                pair.clone().at_byte_offset(ROW),
            );
            run(branch, "average", pair.clone(), features.clone());
        }
        run(
            branch,
            "copy_rows",
            x.clone(),
            features.clone().at_byte_offset(ROW),
        );
        run(branch, "average", features.clone(), next.clone());
        run(branch, "persist", next.clone(), dst.clone());
        run(branch, "persist", next.clone(), state.clone());
        run(branch, "copy_rows", next.clone(), y.clone());
    }
}
