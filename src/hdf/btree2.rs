//! Version 2 B-trees, as far as a group's name indexes need them: the
//! records of the index of a group's dense attributes (type 8) or links
//! (type 5), each of which holds the heap ID of a live object in the
//! group's fractal heap.

use std::collections::HashSet;

use winnow::ModalResult;

use super::helpers::invalid_data;

/// B-tree v2 header signature.
const BTHD_SIGNATURE: &[u8; 4] = b"BTHD";
/// B-tree v2 internal node signature.
const BTIN_SIGNATURE: &[u8; 4] = b"BTIN";
/// B-tree v2 leaf node signature.
const BTLF_SIGNATURE: &[u8; 4] = b"BTLF";

/// A node's signature, version, type and checksum.
const NODE_PREFIX: u64 = 4 + 1 + 1 + 4;

/// The record type of a group's link name index.
pub(crate) const LINK_NAMES: u8 = 5;
/// The record type of a group's attribute name index.
pub(crate) const ATTRIBUTE_NAMES: u8 = 8;

/// Where a record of `kind` holds its heap ID, the ID's length, and the
/// record's size, as libhdf5 fixes them: an attribute name record is the
/// heap ID, the message flags, the creation order and the hash of the name
/// (`H5A_DENSE_BT2_NAME_REC_SIZE`, IDs of `H5O_FHEAP_ID_LEN`); a link name
/// record is the hash of the name, then the heap ID
/// (`H5G_DENSE_FHEAP_ID_LEN`).
fn layout(kind: u8) -> (usize, usize, u64) {
    match kind {
        LINK_NAMES => (4, 7, 11),
        _ => (0, 8, 17),
    }
}

/// Little-endian reads from `bytes`, refused past its end.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], at: u64) -> ModalResult<Self> {
        let at = usize::try_from(at).map_err(|_| invalid_data("v2 B-tree address"))?;
        if at > bytes.len() {
            return Err(invalid_data("v2 B-tree address"));
        }
        Ok(Self { bytes, at })
    }

    fn take(&mut self, n: usize) -> ModalResult<&'a [u8]> {
        let end = self
            .at
            .checked_add(n)
            .filter(|end| *end <= self.bytes.len())
            .ok_or_else(|| invalid_data("v2 B-tree past the end of the file"))?;
        let taken = &self.bytes[self.at..end];
        self.at = end;
        Ok(taken)
    }

    fn uint(&mut self, n: usize) -> ModalResult<u64> {
        if n > 8 {
            return Err(invalid_data("v2 B-tree field size"));
        }
        let mut le = [0u8; 8];
        le[..n].copy_from_slice(self.take(n)?);
        Ok(u64::from_le_bytes(le))
    }
}

/// The bytes needed to encode `n`, as HDF5's `H5VM_limit_enc_size` counts
/// them.
fn limit_enc_size(n: u64) -> usize {
    (n.checked_ilog2().unwrap_or(0) / 8 + 1) as usize
}

/// The node sizes a header implies, level by level from the leaves, as
/// HDF5's `H5B2__hdr_init` derives them.
struct Levels {
    /// Most records a node of each level holds.
    max_records: Vec<u64>,
    /// Bytes of a child pointer's record count, at every level.
    records_size: usize,
    /// Bytes of the total record count under a child of each level.
    total_size: Vec<usize>,
}

impl Levels {
    fn new(node_size: u64, record_size: u64, depth: u16, offsets: usize) -> ModalResult<Self> {
        let bad = || invalid_data("v2 B-tree node size");
        let leaf = node_size.checked_sub(NODE_PREFIX).ok_or_else(bad)? / record_size;
        if leaf == 0 {
            return Err(bad());
        }
        let records_size = limit_enc_size(leaf);
        let mut max_records = vec![leaf];
        let mut total = leaf;
        let mut total_size = vec![0];
        for level in 1..=usize::from(depth) {
            let pointer =
                (offsets + records_size + if level > 1 { total_size[level - 1] } else { 0 }) as u64;
            let records = node_size
                .checked_sub(NODE_PREFIX + pointer)
                .ok_or_else(bad)?
                / (record_size + pointer);
            if records == 0 {
                return Err(bad());
            }
            total = records
                .checked_add(1)
                .and_then(|r| r.checked_mul(total))
                .and_then(|t| t.checked_add(records))
                .ok_or_else(|| invalid_data("v2 B-tree depth"))?;
            max_records.push(records);
            total_size.push(limit_enc_size(total));
        }
        Ok(Self {
            max_records,
            records_size,
            total_size,
        })
    }
}

/// Hand `each` the records of the name index at `address`, each from its
/// heap ID on: the index is of `kind` ([`ATTRIBUTE_NAMES`] or
/// [`LINK_NAMES`]) and its heap IDs `id_len` bytes long. `bytes` is the
/// whole file, `offsets` and `lengths` its sizes of offsets and lengths.
///
/// Every value comes from the file: each node is read once, holds no more
/// records than its size allows, and lies within the file, and the walk
/// reads no more nodes than the file can hold.
pub(crate) fn records(
    bytes: &[u8],
    offsets: u8,
    lengths: u8,
    address: u64,
    kind: u8,
    id_len: usize,
    mut each: impl FnMut(&[u8]) -> ModalResult<()>,
) -> ModalResult<()> {
    let offsets = usize::from(offsets);
    let mut header = Reader::new(bytes, address)?;
    if header.take(4)? != BTHD_SIGNATURE {
        return Err(invalid_data("v2 B-tree header signature"));
    }
    let version = header.uint(1)?;
    let header_kind = header.uint(1)?;
    if version != 0 || header_kind != u64::from(kind) {
        return Err(invalid_data("v2 B-tree header type"));
    }
    let node_size = header.uint(4)?;
    let record_size = header.uint(2)?;
    let depth = header.uint(2)? as u16;
    let _split_merge = header.take(2)?;
    let root = header.uint(offsets)?;
    let root_records = header.uint(2)?;
    let total_records = header.uint(usize::from(lengths))?;

    let (id_at, layout_id_len, layout_record_size) = layout(kind);
    if record_size != layout_record_size || id_len != layout_id_len {
        return Err(invalid_data("v2 B-tree record size"));
    }
    if root_records == 0 {
        return Ok(());
    }
    let levels = Levels::new(node_size, record_size, depth, offsets)?;

    let mut count = 0u64;
    let mut read = HashSet::new();
    let mut nodes_left = bytes.len() as u64 / node_size.max(1);
    let mut stack = vec![(root, root_records, usize::from(depth))];
    while let Some((node, records, level)) = stack.pop() {
        if !read.insert(node) {
            return Err(invalid_data("repeated v2 B-tree node"));
        }
        nodes_left = nodes_left
            .checked_sub(1)
            .ok_or_else(|| invalid_data("v2 B-tree nodes larger than the file"))?;
        if records > levels.max_records[level] {
            return Err(invalid_data("v2 B-tree node records"));
        }
        let mut reader = Reader::new(bytes, node)?;
        let signature = if level == 0 {
            BTLF_SIGNATURE
        } else {
            BTIN_SIGNATURE
        };
        if reader.take(4)? != signature {
            return Err(invalid_data("v2 B-tree node signature"));
        }
        if reader.uint(1)? != 0 || reader.uint(1)? != u64::from(kind) {
            return Err(invalid_data("v2 B-tree node type"));
        }
        for _ in 0..records {
            let record = reader.take(record_size as usize)?;
            count += 1;
            if count > total_records {
                return Err(invalid_data("v2 B-tree records"));
            }
            each(&record[id_at..])?;
        }
        if level > 0 {
            for _ in 0..=records {
                let child = reader.uint(offsets)?;
                let child_records = reader.uint(levels.records_size)?;
                if level > 1 {
                    let _total = reader.uint(levels.total_size[level - 1])?;
                }
                stack.push((child, child_records, level - 1));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_sizes_are_those_hdf5_derives() {
        // 512-byte nodes of 17-byte attribute name records, 8-byte offsets:
        // 29 records to a leaf, counted in one byte; internal nodes of 18
        // records above them, of 19 * 29 + 18 = 569 records under each, then
        // of 17 records with a two-byte total.
        let levels = Levels::new(512, 17, 2, 8).unwrap();
        assert_eq!(levels.max_records, [29, 18, 17]);
        assert_eq!(levels.records_size, 1);
        assert_eq!(levels.total_size, [0, 2, 2]);
    }

    #[test]
    fn deeper_node_sizes_are_those_hdf5_derives() {
        // 8 KiB nodes of 22-byte records, four levels above the leaves: the
        // record counts in two bytes, from the leaves' 371; each level's
        // pointers carry the total under a child of the level below, in 3,
        // 4, 5, then 6 bytes, as the totals grow past 2^16, 2^24, 2^32 and
        // 2^40.
        let levels = Levels::new(8192, 22, 4, 8).unwrap();
        assert_eq!(levels.max_records, [371, 255, 233, 226, 220]);
        assert_eq!(levels.records_size, 2);
        assert_eq!(levels.total_size, [0, 3, 4, 5, 6]);
    }

    #[test]
    fn a_node_too_small_for_one_record_is_refused() {
        assert!(Levels::new(26, 17, 0, 8).is_err());
        assert!(Levels::new(27, 17, 0, 8).is_ok());
        assert!(Levels::new(40, 17, 1, 8).is_err());
        assert!(Levels::new(4, 17, 0, 8).is_err());
    }

    #[test]
    fn a_depth_beyond_counting_is_refused() {
        assert!(Levels::new(512, 17, u16::MAX, 8).is_err());
    }

    /// A file of `nodes` placed after a header, with 8-byte offsets and
    /// lengths: the header's fields, then each node at its address.
    struct Tree {
        kind: u8,
        node_size: u32,
        record_size: u16,
        depth: u16,
        root_records: u16,
        total: u64,
    }

    const HEADER: u64 = 8;
    const ROOT: u64 = 64;

    impl Tree {
        /// 64-byte nodes of 17-byte attribute name records: 3 to a leaf, 1 to
        /// an internal node above leaves.
        fn attributes(depth: u16, root_records: u16, total: u64) -> Self {
            Self {
                kind: ATTRIBUTE_NAMES,
                node_size: 64,
                record_size: 17,
                depth,
                root_records,
                total,
            }
        }

        fn file(&self, nodes: &[(u64, Vec<u8>)]) -> Vec<u8> {
            let mut file = vec![0u8; HEADER as usize];
            file.extend_from_slice(BTHD_SIGNATURE);
            file.extend_from_slice(&[0, self.kind]);
            file.extend_from_slice(&self.node_size.to_le_bytes());
            file.extend_from_slice(&self.record_size.to_le_bytes());
            file.extend_from_slice(&self.depth.to_le_bytes());
            file.extend_from_slice(&[100, 40]);
            file.extend_from_slice(&ROOT.to_le_bytes());
            file.extend_from_slice(&self.root_records.to_le_bytes());
            file.extend_from_slice(&self.total.to_le_bytes());
            file.extend_from_slice(&[0; 4]);
            for (address, node) in nodes {
                let end = *address as usize + node.len().max(self.node_size as usize);
                if file.len() < end {
                    file.resize(end, 0);
                }
                file[*address as usize..*address as usize + node.len()].copy_from_slice(node);
            }
            file
        }

        fn ids(&self, nodes: &[(u64, Vec<u8>)]) -> ModalResult<Vec<Vec<u8>>> {
            heap_ids(&self.file(nodes), self.kind, 8)
        }
    }

    /// The heap IDs of the index at [`HEADER`] in `file`.
    fn heap_ids(file: &[u8], kind: u8, id_len: usize) -> ModalResult<Vec<Vec<u8>>> {
        let mut ids = Vec::new();
        records(file, 8, 8, HEADER, kind, id_len, |record| {
            ids.push(record[..id_len].to_vec());
            Ok(())
        })?;
        Ok(ids)
    }

    /// A node of `kind`: its records, each its index repeated, then its
    /// child pointers (address and record count in one byte).
    fn node(signature: &[u8; 4], kind: u8, records: &[u8], children: &[(u64, u8)]) -> Vec<u8> {
        let mut node = signature.to_vec();
        node.extend_from_slice(&[0, kind]);
        for record in records {
            node.extend_from_slice(&[*record; 17]);
        }
        for (address, records) in children {
            node.extend_from_slice(&address.to_le_bytes());
            node.push(*records);
        }
        node
    }

    fn leaf(records: &[u8]) -> Vec<u8> {
        node(BTLF_SIGNATURE, ATTRIBUTE_NAMES, records, &[])
    }

    #[test]
    fn the_records_of_every_node_are_read() {
        let tree = Tree::attributes(1, 1, 7);
        let nodes = [
            (
                ROOT,
                node(BTIN_SIGNATURE, ATTRIBUTE_NAMES, &[1], &[(128, 3), (192, 3)]),
            ),
            (128, leaf(&[2, 3, 4])),
            (192, leaf(&[5, 6, 7])),
        ];
        let mut ids: Vec<u8> = tree.ids(&nodes).unwrap().iter().map(|id| id[0]).collect();
        ids.sort();
        assert_eq!(ids, [1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn a_link_record_has_its_heap_id_after_the_hash() {
        let mut tree = Tree::attributes(0, 1, 1);
        tree.kind = LINK_NAMES;
        tree.record_size = 11;
        let mut record = node(BTLF_SIGNATURE, LINK_NAMES, &[], &[]);
        record.extend_from_slice(&[9, 9, 9, 9, 1, 2, 3, 4, 5, 6, 7]);
        let ids = heap_ids(&tree.file(&[(ROOT, record)]), LINK_NAMES, 7).unwrap();
        assert_eq!(ids, [vec![1, 2, 3, 4, 5, 6, 7]]);
    }

    #[test]
    fn an_index_of_another_kind_is_refused() {
        let mut tree = Tree::attributes(0, 1, 1);
        tree.kind = LINK_NAMES;
        let error = heap_ids(&tree.file(&[(ROOT, leaf(&[1]))]), ATTRIBUTE_NAMES, 8);
        assert!(error.is_err());
        let tree = Tree::attributes(0, 1, 1);
        let other = node(BTLF_SIGNATURE, LINK_NAMES, &[1], &[]);
        assert!(tree.ids(&[(ROOT, other)]).is_err());
    }

    #[test]
    fn records_and_heap_ids_are_of_the_sizes_libhdf5_gives_them() {
        let tree = Tree::attributes(0, 1, 1);
        let file = tree.file(&[(ROOT, leaf(&[1]))]);
        assert!(heap_ids(&file, ATTRIBUTE_NAMES, 8).is_ok());
        // Attribute heap IDs of 8 bytes.
        assert!(heap_ids(&file, ATTRIBUTE_NAMES, 7).is_err());
        // Records of 17 bytes: one byte less or more is refused.
        for record_size in [16, 18] {
            let mut tree = Tree::attributes(0, 1, 1);
            tree.record_size = record_size;
            let mut node = leaf(&[1]);
            node.resize(node.len() + 1, 0);
            assert!(tree.ids(&[(ROOT, node)]).is_err(), "{record_size}");
        }
        // Link records of 11 bytes, heap IDs of 7.
        let mut tree = Tree::attributes(0, 1, 1);
        tree.kind = LINK_NAMES;
        tree.record_size = 11;
        let mut record = node(BTLF_SIGNATURE, LINK_NAMES, &[], &[]);
        record.extend_from_slice(&[9, 9, 9, 9, 1, 2, 3, 4, 5, 6, 7]);
        let file = tree.file(&[(ROOT, record)]);
        assert!(heap_ids(&file, LINK_NAMES, 7).is_ok());
        assert!(heap_ids(&file, LINK_NAMES, 8).is_err());
    }

    /// An internal node at `level` of a tree of 160-byte nodes: its
    /// records, then a pointer to each child, the child's record count in a
    /// byte and, above level 1, the records under it in as many bytes as
    /// the level below needs.
    fn internal(level: usize, records: &[u8], children: &[(u64, u8)]) -> Vec<u8> {
        let mut node = node(BTIN_SIGNATURE, ATTRIBUTE_NAMES, records, &[]);
        let total_size = Levels::new(160, 17, 3, 8).unwrap().total_size;
        for (address, count) in children {
            node.extend_from_slice(&address.to_le_bytes());
            node.push(*count);
            if level > 1 {
                node.resize(node.len() + total_size[level - 1], 0);
            }
        }
        node
    }

    #[test]
    fn each_level_reads_its_childrens_totals_at_their_size() {
        // The totals under a child of level 1 take 1 byte, under a child of
        // level 2 two: the root and the level 2 nodes each read theirs.
        let levels = Levels::new(160, 17, 3, 8).unwrap();
        assert_eq!(levels.total_size, [0, 1, 2, 2]);
        let mut tree = Tree::attributes(3, 1, 5);
        tree.node_size = 160;
        let nodes = [
            (ROOT, internal(3, &[1], &[(256, 1), (416, 0)])),
            // Two children, the first one's total before the second.
            (256, internal(2, &[4], &[(576, 0), (736, 0)])),
            (416, internal(2, &[], &[(896, 0)])),
            (576, internal(1, &[], &[(1056, 1)])),
            (736, internal(1, &[], &[(1216, 1)])),
            (896, internal(1, &[], &[(1376, 1)])),
            (1056, leaf(&[2])),
            (1216, leaf(&[3])),
            (1376, leaf(&[5])),
        ];
        let mut ids: Vec<u8> = tree.ids(&nodes).unwrap().iter().map(|id| id[0]).collect();
        ids.sort();
        assert_eq!(ids, [1, 2, 3, 4, 5]);
    }

    #[test]
    fn more_records_than_a_node_holds_are_refused() {
        let tree = Tree::attributes(0, 4, 4);
        assert!(tree.ids(&[(ROOT, leaf(&[1, 2, 3, 4]))]).is_err());
        let tree = Tree::attributes(0, 3, 3);
        assert!(tree.ids(&[(ROOT, leaf(&[1, 2, 3]))]).is_ok());
    }

    #[test]
    fn more_records_than_an_internal_node_holds_are_refused() {
        // 64-byte internal nodes above leaves hold one record: this one holds
        // two, and runs past its 64 bytes into the next.
        let tree = Tree::attributes(1, 2, 11);
        let nodes = [
            (
                ROOT,
                node(
                    BTIN_SIGNATURE,
                    ATTRIBUTE_NAMES,
                    &[1, 2],
                    &[(192, 3), (256, 3), (320, 3)],
                ),
            ),
            (192, leaf(&[3, 4, 5])),
            (256, leaf(&[6, 7, 8])),
            (320, leaf(&[9, 10, 11])),
        ];
        let error = tree.ids(&nodes).unwrap_err();
        assert!(
            format!("{error:?}").contains("v2 B-tree node records"),
            "{error:?}"
        );
    }

    #[test]
    fn more_records_than_the_header_counts_are_refused() {
        let tree = Tree::attributes(0, 3, 2);
        assert!(tree.ids(&[(ROOT, leaf(&[1, 2, 3]))]).is_err());
    }

    #[test]
    fn a_node_listed_twice_is_refused() {
        let tree = Tree::attributes(1, 1, 7);
        let nodes = [
            (
                ROOT,
                node(BTIN_SIGNATURE, ATTRIBUTE_NAMES, &[1], &[(128, 3), (128, 3)]),
            ),
            (128, leaf(&[2, 3, 4])),
        ];
        assert!(tree.ids(&nodes).is_err());
    }

    #[test]
    fn nodes_larger_than_the_file_are_refused() {
        // Nodes of 4 KiB, of which the file holds none.
        let mut tree = Tree::attributes(0, 1, 1);
        tree.node_size = 4096;
        let file = tree.file(&[(ROOT, leaf(&[1]))]);
        let file = &file[..ROOT as usize + 64];
        assert!(heap_ids(file, ATTRIBUTE_NAMES, 8).is_err());
        assert!(heap_ids(&tree.file(&[(ROOT, leaf(&[1]))]), ATTRIBUTE_NAMES, 8).is_ok());
    }
}
