//! Static shared declarations only; parameter bindings are checked separately.
use super::{hw_profile, same_bytes, valid_name, CoreLaunch};
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

pub fn valid(l: &CoreLaunch) -> (ok: bool)
    ensures
        ok ==> placement::static_shared(l),
{
    if l.dynamic_smem_bytes != 0 || l.static_smem_bytes > l.max_smem_limit || l.max_smem_limit
        > hw_profile(l.target_arch).caps.max_smem_bytes {
        return false;
    }
    let ds = &l.shared_regions;
    let mut end = 0u64;
    let mut i = 0;
    while i < ds.len()
        invariant
            i <= ds.len(),
            ds == &l.shared_regions,
            end == placement::declared_bytes(placement::sizes(l), i as nat),
            end <= l.static_smem_bytes,
            forall|j: int|
                0 <= j < i ==> {
                    let d = #[trigger] ds@[j];
                    &&& !d.is_extern && d.elem_kind == SharedElemKind::B8
                    &&& d.elem_bytes == 1 && d.count > 0 && d.align_bytes == 16
                    &&& super::kernel_symbol(d.name@) && d.name@ != l.entry_name@
                    &&& forall|k: int|
                        0 <= k < l.params@.len() ==> (#[trigger] l.params@[k]).name@ != d.name@
                },
            forall|j: int, k: int|
                #![trigger ds@[j], ds@[k]]
                0 <= j < k < i ==> ds@[j].region_id != ds@[k].region_id && ds@[j].name@
                    != ds@[k].name@,
        decreases ds.len() - i,
    {
        let d = &ds[i];
        if d.is_extern || !matches!(d.elem_kind, SharedElemKind::B8) || d.elem_bytes != 1 || d.count
            == 0 || d.align_bytes != 16 {
            return false;
        }
        // Align the start, never the trailing end. The previous end is bounded by a u32.

        end = ((end + 15) / 16) * 16 + d.count as u64;
        if end > l.static_smem_bytes as u64 {
            return false;
        }
        assert(placement::sizes(l)[i as int] == d.count);
        assert(end == placement::declared_bytes(placement::sizes(l), (i + 1) as nat));
        if !valid_name(&d.name) || same_bytes(&d.name, &l.entry_name) {
            return false;
        }
        let mut p = 0;
        while p < l.params.len()
            invariant
                p <= l.params.len(),
                forall|k: int| 0 <= k < p ==> (#[trigger] l.params@[k]).name@ != d.name@,
            decreases l.params.len() - p,
        {
            if same_bytes(&l.params[p].name, &d.name) {
                return false;
            }
            p += 1;
        }
        let mut j = 0;
        while j < i
            invariant
                j <= i < ds.len(),
                forall|k: int|
                    0 <= k < j ==> (#[trigger] ds@[k]).region_id != d.region_id && ds@[k].name@
                        != d.name@,
            decreases i - j,
        {
            if ds[j].region_id == d.region_id || same_bytes(&ds[j].name, &d.name) {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    end == l.static_smem_bytes as u64
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::tests::inputs;
    use verikernel_model::launch::{CoreParamKind, CoreSharedDecl, TargetArch::*};

    fn region(region_id: u32, name: &[u8], count: u32) -> CoreSharedDecl {
        CoreSharedDecl {
            region_id,
            name: name.to_vec(),
            align_bytes: 16,
            elem_bytes: 1,
            count,
            is_extern: false,
            elem_kind: SharedElemKind::B8,
        }
    }

    fn launch() -> CoreLaunch {
        let (_, mut l) = inputs(Sm90a);
        l.shared_regions = vec![
            region(u32::MAX, b"x", 17),
            region(7, b"xx", 16),
            region(0, b"a_900", 1),
        ];
        l.static_smem_bytes = 49;
        l
    }

    #[test]
    fn padding_only_between_declarations() {
        let mut l = launch();
        assert!(valid(&l));
        for wrong in [34, 48, 50, 64] {
            l.static_smem_bytes = wrong;
            assert!(!valid(&l));
        }
        l.shared_regions[2].count = 16;
        assert!(valid(&l));
        l.max_smem_limit = 63;
        assert!(!valid(&l));
    }

    #[test]
    fn empty_and_dynamic() {
        let (_, mut l) = inputs(Sm120);
        l.max_smem_limit = 0;
        assert!(valid(&l));
        l.max_smem_limit = 1;
        l.static_smem_bytes = 1;
        assert!(!valid(&l));
        l.static_smem_bytes = 0;
        l.dynamic_smem_bytes = 1;
        assert!(!valid(&l));
    }

    #[test]
    fn physical_limits() {
        for (arch, cap) in [
            (Sm90, 232_448),
            (Sm90a, 232_448),
            (Sm120, 101_376),
            (Sm120a, 101_376),
        ] {
            let (_, mut l) = inputs(arch);
            l.shared_regions.push(region(42, b"tile", cap));
            l.static_smem_bytes = cap;
            l.max_smem_limit = cap;
            assert!(valid(&l));
            l.max_smem_limit += 1;
            assert!(!valid(&l));
        }
    }

    #[test]
    fn names_and_ids() {
        let mut l = launch();
        l.params[1].kind = CoreParamKind::ScalarDim { dim_id: 42 };
        l.params[1].param_id = u32::MAX;
        assert!(valid(&l));
        l.shared_regions[2].region_id = u32::MAX;
        assert!(!valid(&l));
        l.shared_regions[2].region_id = 0;
        for name in [
            b"x".as_slice(),
            &l.entry_name,
            &l.params[0].name,
            &l.params[1].name,
            b"",
            b"_",
            b"L_0",
            b"9x",
            b"x$",
        ] {
            l.shared_regions[2].name = name.to_vec();
            assert!(!valid(&l), "{name:?}");
        }
    }

    #[test]
    fn declaration_shape() {
        let mut l = launch();
        l.shared_regions[0].align_bytes = 8;
        assert!(!valid(&l));
        l.shared_regions[0].align_bytes = 16;
        l.shared_regions[0].is_extern = true;
        assert!(!valid(&l));
        l.shared_regions[0].is_extern = false;
        l.shared_regions[0].elem_bytes = 2;
        assert!(!valid(&l));
        l.shared_regions[0].elem_bytes = 1;
        for kind in [
            SharedElemKind::B64,
            SharedElemKind::F32,
            SharedElemKind::U32,
        ] {
            l.shared_regions[0].elem_kind = kind;
            assert!(!valid(&l));
        }
    }

    #[test]
    fn zero_and_wrapping_counts() {
        let mut l = launch();
        l.shared_regions[2].count = 0;
        l.static_smem_bytes = 48;
        assert!(!valid(&l));
        l.shared_regions[2].count = u32::MAX;
        l.static_smem_bytes = 47;
        assert!(!valid(&l));
        l.shared_regions[0].count = u32::MAX;
        l.shared_regions[2].count = 1;
        l.static_smem_bytes = 17;
        assert!(!valid(&l));
    }
}
