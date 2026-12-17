#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Counterexamples for the fixed sm_120a reference programs. Refuse to
//! silently test a different instruction when the corpus changes.

pub fn edit(ptx: &str, from: &str, to: &str) -> String {
    assert_eq!(ptx.matches(from).count(), 1, "expected one {from:?}");
    ptx.replace(from, to)
}

// Both roles skip the same tiles, preserving arrival and wait counts.
pub fn skip_tiles(ptx: &str, producer: &str, consumer: &str) -> String {
    [producer, consumer]
        .into_iter()
        .fold(ptx.to_owned(), |src, reg| {
            edit(
                &src,
                &format!("add.u32 {reg}, {reg}, 64;"),
                &format!("add.u32 {reg}, {reg}, 128;"),
            )
        })
}
