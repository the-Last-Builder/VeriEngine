//! Synchronous x4 transfers touch whole 16-byte rows. The key is a
//! declaration and byte offset, never a launch-specific absolute address.
//! Keep the latest access generation, not a one-bit phase or the value's
//! identity. Multiple readers can share a generation; writes are exclusive.
use super::{rows, Float};
use vstd::prelude::*;

pub mod addresses;
pub mod events;
pub mod gather;

verus! {

pub type Key = (u32, u32);

pub struct Line {
    pub generation: usize,
    pub read: bool,
    pub data: [Float; 8],
}

/// Keep the compact keys together; a lookup need not touch the numerical
/// payload of any other row. A new generation overwrites its original slot.
pub struct Shared {
    keys: Vec<Key>,
    lines: Vec<Line>,
}

pub open spec fn available(m: Map<Key, Line>, key: Key, k: usize, read: bool) -> bool {
    if m.dom().contains(key) {
        let t = m[key];
        t.generation < k || (read && t.read && t.generation == k)
    } else {
        !read
    }
}

/// At most one writer, or any number of readers, can touch a row in a
/// generation. Loads always select the incoming image, not staged writes.
pub open spec fn prefix(
    m: Map<Key, Line>,
    n: Map<Key, Line>,
    keys: Seq<Key>,
    data: Seq<[Float; 8]>,
    k: usize,
    read: bool,
    done: int,
) -> bool {
    &&& rows::layout(keys, !read) && 0 <= done <= 32 && done <= data.len()
    &&& forall|i: int|
        0 <= i < done ==> {
            let key = #[trigger] keys[i];
            &&& available(m, key, k, read)
            &&& read ==> m.dom().contains(key) && data[i] == m[key].data
            &&& n.get(key) == Some(Line { generation: k, read, data: data[i] })
        }
    &&& forall|key: Key| !keys.take(done).contains(key) ==> #[trigger] n.get(key) == m.get(key)
}

pub open spec fn transfer(
    m: Map<Key, Line>,
    n: Map<Key, Line>,
    keys: Seq<Key>,
    data: Seq<[Float; 8]>,
    k: usize,
    read: bool,
) -> bool {
    &&& data.len() == 32 && prefix(m, n, keys, data, k, read, 32)
}

proof fn lemma_more(
    m: Map<Key, Line>,
    n: Map<Key, Line>,
    keys: Seq<Key>,
    data: Seq<[Float; 8]>,
    k: usize,
    read: bool,
    i: int,
)
    requires
        prefix(m, n, keys, data, k, read, i),
        i < 32,
        i < data.len(),
        available(n, keys[i], k, read),
        read ==> n.dom().contains(keys[i]) && data[i] == n[keys[i]].data,
    ensures
        prefix(
            m,
            n.insert(keys[i], Line { generation: k, read, data: data[i] }),
            keys,
            data,
            k,
            read,
            i + 1,
        ),
{
    let a = keys[i];
    let z = n.insert(a, Line { generation: k, read, data: data[i] });
    if keys.take(i).contains(a) {
        let j = choose|j: int| 0 <= j < keys.take(i).len() && #[trigger] keys.take(i)[j] == a;
        assert(keys[j] == a);
        assert(read);
        assert(n.get(a) == Some(Line { generation: k, read, data: data[j] }));
    } else {
        assert(n.get(a) == m.get(a));
    }
    assert forall|j: int| 0 <= j < i + 1 implies {
        let key = #[trigger] keys[j];
        &&& available(m, key, k, read)
        &&& read ==> m.dom().contains(key) && data[j] == m[key].data
        &&& z.get(key) == Some(Line { generation: k, read, data: data[j] })
    } by {
        if j < i && keys[j] == a {
            assert(read);
        }
    }
    assert forall|key: Key| !keys.take(i + 1).contains(key) implies #[trigger] z.get(key) == m.get(
        key,
    ) by {
        assert(keys.take(i + 1)[i] == a);
        if keys.take(i).contains(key) {
            let j = choose|j: int| 0 <= j < keys.take(i).len() && #[trigger] keys.take(i)[j] == key;
            assert(keys.take(i + 1)[j] == key);
        }
        assert(n.get(key) == m.get(key));
    }
}

impl Shared {
    pub closed spec fn valid(&self) -> bool {
        self.keys@.len() == self.lines@.len() && self.keys@.no_duplicates()
    }

    pub closed spec fn view(&self) -> Map<Key, Line> {
        Map::new(
            self.keys@.to_set(),
            |key: Key|
                {
                    let i = choose|i: int|
                        0 <= i < self.keys@.len() && #[trigger] self.keys@[i] == key;
                    self.lines@[i]
                },
        )
    }

    proof fn lemma_at(&self, i: int)
        requires
            self.valid(),
            0 <= i < self.keys@.len(),
        ensures
            self.view().get(self.keys@[i]) == Some(self.lines@[i]),
    {
        let key = self.keys@[i];
        assert(self.keys@.contains(key));
        assert(exists|j: int| 0 <= j < self.keys@.len() && #[trigger] self.keys@[j] == key);
        let j = choose|j: int| 0 <= j < self.keys@.len() && #[trigger] self.keys@[j] == key;
        assert(i == j);
    }

    proof fn lemma_update(&self, after: &Shared, i: int, key: Key)
        requires
            self.valid(),
            0 <= i <= self.keys@.len(),
            after.keys@.len() == after.lines@.len(),
            if i == self.keys@.len() {
                !self.keys@.contains(key) && after.keys@ == self.keys@.push(key)
            } else {
                after.keys@ == self.keys@ && self.keys@[i] == key
            },
            forall|j: int|
                0 <= j < self.keys@.len() && j != i ==> #[trigger] after.lines@[j]
                    == self.lines@[j],
        ensures
            after.valid(),
            after.view() == self.view().insert(key, after.lines@[i]),
    {
        assert(after.keys@.no_duplicates()) by {
            assert forall|x: int, y: int|
                0 <= x < after.keys@.len() && 0 <= y < after.keys@.len() && x
                    != y implies #[trigger] after.keys@[x] != #[trigger] after.keys@[y] by {
                if x == self.keys@.len() || y == self.keys@.len() {
                    let j = if x == self.keys@.len() {
                        y
                    } else {
                        x
                    };
                    assert(self.keys@.contains(self.keys@[j]));
                }
            }
        }
        after.lemma_at(i);
        let expected = self.view().insert(key, after.lines@[i]);
        assert(after.view() =~= expected) by {
            assert forall|a: Key| #[trigger]
                after.view().dom().contains(a) <==> expected.dom().contains(a) by {
                if after.keys@.contains(a) {
                    let j = choose|j: int|
                        0 <= j < after.keys@.len() && #[trigger] after.keys@[j] == a;
                    if j != i {
                        assert(self.keys@[j] == a);
                    }
                }
                if self.keys@.contains(a) {
                    let j = choose|j: int|
                        0 <= j < self.keys@.len() && #[trigger] self.keys@[j] == a;
                    assert(after.keys@[j] == a);
                }
            }
            assert forall|a: Key| after.view().dom().contains(a) implies #[trigger] after.view()[a]
                == expected[a] by {
                if a != key {
                    let j = choose|j: int|
                        0 <= j < self.keys@.len() && #[trigger] self.keys@[j] == a;
                    assert(j != i);
                    self.lemma_at(j);
                    after.lemma_at(j);
                }
            }
        }
    }

    pub fn empty() -> (s: Self)
        ensures
            s.valid(),
            s.view() == Map::<Key, Line>::empty(),
    {
        let s = Self { keys: Vec::new(), lines: Vec::new() };
        proof {
            assert(s.view() =~= Map::<Key, Line>::empty());
        }
        s
    }

    fn slot(&self, key: Key) -> (r: Option<usize>)
        ensures
            match r {
                Some(i) => i < self.keys@.len() && self.keys@[i as int] == key,
                None => !self.keys@.contains(key),
            },
    {
        let mut i = 0;
        while i < self.keys.len()
            invariant
                i <= self.keys.len(),
                forall|j: int| 0 <= j < i ==> #[trigger] self.keys@[j] != key,
            decreases self.keys.len() - i,
        {
            let a = self.keys[i];
            if a.0 == key.0 && a.1 == key.1 {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn write(&mut self, key: Key, k: usize, data: [Float; 8]) -> (ok: bool)
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            ok ==> {
                &&& available(old(self).view(), key, k, false)
                &&& final(self).view() == old(self).view().insert(
                    key,
                    Line { generation: k, read: false, data },
                )
            },
    {
        let line = Line { generation: k, read: false, data };
        let i = if let Some(i) = self.slot(key) {
            proof {
                self.lemma_at(i as int);
            }
            if self.lines[i].generation >= k {
                return false;
            }
            self.lines.set(i, line);
            i
        } else {
            let i = self.keys.len();
            self.keys.push(key);
            self.lines.push(line);
            i
        };
        proof {
            old(self).lemma_update(self, i as int, key);
        }
        true
    }

    fn read(&mut self, key: Key, k: usize) -> (out: Option<[Float; 8]>)
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            out is Some <==> available(old(self).view(), key, k, true),
            out is Some ==> {
                let m = old(self).view();
                &&& m.dom().contains(key) && out == Some(m[key].data)
                &&& final(self).view() == m.insert(
                    key,
                    Line { generation: k, read: true, data: m[key].data },
                )
            },
    {
        let i = self.slot(key)?;
        proof {
            self.lemma_at(i as int);
        }
        let t = &mut self.lines[i];
        if t.generation > k || (t.generation == k && !t.read) {
            return None;
        }
        t.read = true;
        t.generation = k;
        proof {
            old(self).lemma_update(self, i as int, key);
        }
        Some(self.lines[i].data)
    }

    fn layout(keys: &[Key], store: bool) -> (ok: bool)
        ensures
            ok ==> rows::layout(keys@, store),
    {
        if !rows::valid_layout(keys, store) {
            return false;
        }
        let mut i = 0usize;
        while i < 32
            invariant
                rows::layout(keys@, store),
                i <= 32,
            decreases 32 - i,
        {
            let offset = keys[i].1;
            if offset % 16 != 0 || offset as u64 + 16 > u32::MAX as u64 {
                return false;
            }
            i += 1;
        }
        true
    }

    /// On refusal the caller discards the unfinished CTA, including this ledger.
    pub(in crate::scalar::replay) fn store(
        &mut self,
        keys: &[Key],
        data: &[[Float; 8]],
        k: usize,
    ) -> (ok: bool)
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            ok ==> transfer(old(self).view(), final(self).view(), keys@, data@, k, false),
    {
        if data.len() != 32 || !Self::layout(keys, true) {
            return false;
        }
        let mut i = 0usize;
        while i < 32
            invariant
                self.valid(),
                data.len() == 32,
                prefix(old(self).view(), self.view(), keys@, data@, k, false, i as int),
            decreases 32 - i,
        {
            let ghost before = self.view();
            if !self.write(keys[i], k, data[i]) {
                return false;
            }
            proof {
                lemma_more(old(self).view(), before, keys@, data@, k, false, i as int);
            }
            i += 1;
        }
        true
    }

    /// May repeat a provider address, including adjacent and nonadjacent aliases.
    pub(in crate::scalar::replay) fn load(&mut self, keys: &[Key], k: usize) -> (res: Option<
        Vec<[Float; 8]>,
    >)
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            res is Some ==> transfer(
                old(self).view(),
                final(self).view(),
                keys@,
                res->Some_0@,
                k,
                true,
            ),
    {
        if !Self::layout(keys, false) {
            return None;
        }
        let rows = self.gather(keys, k)?;
        proof {
            assert(keys@.take(32) == keys@);
        }
        Some(rows)
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::float::input;
    use verimath_check::numerics::affine::Cell;

    fn keys(id: u32) -> [Key; 32] {
        std::array::from_fn(|lane| (id, ((7 * lane) % 32) as u32 * 16))
    }

    fn data(buffer: u32) -> [[Float; 8]; 32] {
        std::array::from_fn(|lane| {
            std::array::from_fn(|col| {
                input(
                    Cell {
                        buffer,
                        index: (lane * 8 + col) as u32,
                    },
                    None,
                )
            })
        })
    }

    #[test]
    fn malformed_rows_are_rejected_before_touching_the_image() {
        let a = keys(4);
        let data = data(0);
        let mut s = Shared::empty();
        let mut extra = a.to_vec();
        extra.push((4, 512));
        for bad in [&a[..0], &a[..31], extra.as_slice()] {
            assert!(!s.store(bad, &data, 0));
            assert!(s.load(bad, 0).is_none());
        }
        let mut too_many = data.to_vec();
        too_many.push(data[0]);
        for bad in [&data[..0], &data[..31], too_many.as_slice()] {
            assert!(!s.store(&a, bad, 0));
        }
        for tail in [(5, 512), (4, 8), (4, 513), (4, u32::MAX - 15), a[0]] {
            let mut bad = a;
            bad[31] = tail;
            assert!(!s.store(&bad, &data, 0));
        }
        // A malformed last provider must not reserve an otherwise valid prefix.
        assert!(s.store(&a, &data, 0));
        assert!(s.store(&keys(5), &data, 0));
        let mut mixed = a;
        mixed[31].0 = 5;
        assert!(s.load(&mixed, 1).is_none());
        assert!(s.load(&extra, 1).is_none());
        assert!(s.store(&a, &data, 1));
    }

    #[test]
    fn gather_preserves_order_across_regions_and_overlapping_operands() {
        let mut s = Shared::empty();
        assert!(s.gather(&[], 0).unwrap().is_empty());
        let mut a = Vec::new();
        for id in 0..4 {
            let block = keys(id);
            assert!(s.store(&block, &data(id), 0));
            a.extend(block);
        }
        a.reverse();
        a.extend([a[0], a[0], a[67]]);
        let rows = s.gather(&a, 1).unwrap();
        assert_eq!(rows.len(), a.len());
        for (source, row) in (0..128).rev().chain([127, 127, 60]).zip(&rows) {
            for (col, half) in row.iter().enumerate() {
                assert_eq!(
                    half.ideal.variable,
                    Some(Cell {
                        buffer: (source / 32) as u32,
                        index: ((source % 32) * 8 + col) as u32,
                    })
                );
            }
        }
        let b = s.gather(&[a[67], a[0]], 1).unwrap();
        assert_eq!(b[0][7].ideal.variable, rows[67][7].ideal.variable);
        assert_eq!(b[1][0].ideal.variable, rows[0][0].ideal.variable);
    }

    #[test]
    fn gather_orders_reuse_and_frames_unread_rows() {
        let mut s = Shared::empty();
        let a = keys(0);
        let b = keys(1);
        assert!(s.store(&a, &data(0), 1));
        assert!(s.store(&b, &data(1), 1));
        assert!(s.gather(&[a[0]], 1).is_none());
        assert!(s.gather(&[a[0]], 0).is_none());
        assert!(s.gather(&[a[0], a[0]], 2).is_some());
        assert!(s.gather(&[a[0]], 1).is_none());
        assert!(!s.store(&a, &data(0), 2));
        assert!(s.store(&b, &data(2), 2));
        assert!(s.gather(&[a[0], b[0]], 2).is_none());
        assert!(s.store(&a, &data(3), 3));
        assert!(s.gather(&[b[0], (2, 0)], 3).is_none());
        let next = s.gather(&[a[0], b[0]], 4).unwrap();
        assert_eq!(
            next[0][0].ideal.variable,
            Some(Cell {
                buffer: 3,
                index: 0
            })
        );
        assert_eq!(
            next[1][0].ideal.variable,
            Some(Cell {
                buffer: 2,
                index: 0
            })
        );
    }

    #[test]
    fn overlapping_reads_do_not_publish_an_in_generation_write() {
        let a = keys(8);
        let mut s = Shared::empty();
        assert!(s.load(&a, 0).is_none());
        assert!(s.store(&a, &data(0), 0));
        assert!(!s.store(&a, &data(0), 0));
        assert!(s.load(&a, 0).is_none());
        let b = [a[17]; 32];
        let first = s.load(&b, 1).unwrap();
        let again = s.load(&a, 1).unwrap();
        assert_eq!(
            first[31][7].ideal.variable,
            Some(Cell {
                buffer: 0,
                index: 143
            })
        );
        assert_eq!(
            again[17][7].ideal.variable,
            Some(Cell {
                buffer: 0,
                index: 143
            })
        );
        assert!(s.load(&b, 0).is_none());
        // The first destination is still being read. Equal numerical data
        // does not eliminate a conflict on the same row.
        assert!(!s.store(&a, &data(0), 1));
        assert!(s.load(&keys(9), 2).is_none());
    }

    #[test]
    fn two_live_slots_retain_only_the_latest_writer_across_repeated_parity() {
        let mut s = Shared::empty();
        let slots = [keys(17), keys(u32::MAX)];
        assert!(s.store(&slots[0], &data(0), 0));
        for k in 1..=7 {
            if k < 7 {
                assert!(s.store(&slots[k % 2], &data(k as u32), k));
            }
            let r = s.load(&slots[(k - 1) % 2], k).unwrap();
            for (i, row) in r.iter().enumerate() {
                for (j, x) in row.iter().enumerate() {
                    assert_eq!(
                        x.ideal.variable,
                        Some(Cell {
                            buffer: (k - 1) as u32,
                            index: (i * 8 + j) as u32
                        })
                    );
                }
            }
        }
        assert_eq!(s.keys.len(), 64);
        assert!(s.store(&slots[0], &data(99), usize::MAX));
        assert!(s.load(&slots[0], usize::MAX).is_none());
        assert!(s.load(&slots[0], 0).is_none());
    }
}
