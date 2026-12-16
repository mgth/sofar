//! A chunk index that lies about its own shape is refused, not walked.
//!
//! The addresses and levels of a version 1 B-tree come from the file. The
//! reader followed them as given: a node listed twice was read twice, and a
//! node listing itself was read again at every level, up to 4096 children a
//! node and 8 levels deep. Each case below damages the index of `Data.IR` in
//! the chunked fixture (6 × 2 × 3 × 1000 doubles in chunks of 1 × 1 × 1 × 300:
//! a root at level 1 over three leaves of 57, 57 and 30 chunks).

use sofar::hdf;

/// The root node of `Data.IR`'s chunk index, and its three leaves.
const ROOT: usize = 0xd094;
const LEAVES: [usize; 3] = [0x120ce, 0x12f16, 0x1820a];
/// Signature, type, level, entry count, then the two sibling addresses.
const NODE_HEADER: usize = 8 + 2 * 8;
/// A key of a four-dimensional dataset: chunk size, filter mask, one offset
/// per dimension and the element-size offset.
const KEY: usize = 4 + 4 + 8 * 5;
/// A key and the address of the child it opens.
const ENTRY: usize = KEY + 8;

fn fixture() -> Vec<u8> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/chunked_multispeaker_brir.sofa"
    );
    let bytes = std::fs::read(path).expect("read fixture");
    // The offsets above are those of this fixture.
    assert_eq!(&bytes[ROOT..ROOT + 6], b"TREE\x01\x01");
    for leaf in LEAVES {
        assert_eq!(&bytes[leaf..leaf + 6], b"TREE\x01\x00");
        let listed = (0..3).any(|i| child(&bytes, ROOT, i) == leaf as u64);
        assert!(listed, "the root lists the leaf at {leaf:#x}");
    }
    bytes
}

/// Where the address of child `i` of the node at `node` is stored.
fn child_at(node: usize, i: usize) -> usize {
    node + NODE_HEADER + i * ENTRY + KEY
}

fn child(bytes: &[u8], node: usize, i: usize) -> u64 {
    let at = child_at(node, i);
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

fn set_child(bytes: &mut [u8], node: usize, i: usize, address: u64) {
    let at = child_at(node, i);
    bytes[at..at + 8].copy_from_slice(&address.to_le_bytes());
}

/// The error reading the whole of `Data.IR` from `bytes`.
fn refusal(bytes: &[u8]) -> String {
    let parsed = hdf::parse_with_children(bytes).expect("the file itself parses");
    let error = parsed
        .get_child("Data.IR")
        .expect("Data.IR is listed")
        .expect_err("a damaged chunk index is refused");
    format!("{error:?}")
}

#[test]
fn the_untouched_index_is_read() {
    let bytes = fixture();
    let parsed = hdf::parse_with_children(&bytes).unwrap();
    let ir = parsed.get_child("Data.IR").unwrap().expect("read");
    assert_eq!(ir.data.len(), 6 * 2 * 3 * 1000 * 8);
}

#[test]
fn a_node_listed_twice_is_refused() {
    let mut bytes = fixture();
    let first = child(&bytes, ROOT, 0);
    set_child(&mut bytes, ROOT, 1, first);
    let error = refusal(&bytes);
    assert!(error.contains("Tree node listed twice"), "{error}");
}

#[test]
fn a_node_listing_itself_is_refused() {
    let mut bytes = fixture();
    set_child(&mut bytes, ROOT, 0, ROOT as u64);
    let error = refusal(&bytes);
    assert!(
        error.contains("Tree node not one level below its parent"),
        "{error}"
    );
}

#[test]
fn a_child_at_the_wrong_level_is_refused() {
    let mut bytes = fixture();
    // The root now claims level 2 over what are still leaves.
    bytes[ROOT + 5] = 2;
    let error = refusal(&bytes);
    assert!(
        error.contains("Tree node not one level below its parent"),
        "{error}"
    );
}

#[test]
fn a_root_above_the_deepest_level_is_refused() {
    let mut bytes = fixture();
    bytes[ROOT + 5] = 9;
    let error = refusal(&bytes);
    assert!(error.contains("Tree deeper than supported"), "{error}");
}

/// Reading one row unfilters the chunks of that row and no more: an index
/// claiming that every chunk of a leaf starts in row 0 lists 57 chunks for a
/// row that holds 2 × 3 × 4 of them.
#[test]
fn more_chunks_than_the_rows_read_hold_are_refused() {
    let mut bytes = fixture();
    let leaf = LEAVES[0];
    for i in 0..57 {
        // The first offset of the key: past the chunk size and filter mask.
        let at = leaf + NODE_HEADER + i * ENTRY + 8;
        bytes[at..at + 8].copy_from_slice(&0u64.to_le_bytes());
    }
    let parsed = hdf::parse_with_children(&bytes).unwrap();
    let ir = parsed.get_child_header("Data.IR").unwrap().expect("header");
    let error = parsed.read_rows(&ir, 0, 1).expect_err("the row is refused");
    let error = format!("{error:?}");
    assert!(
        error.contains("Tree lists more chunks than the rows read hold"),
        "{error}"
    );
    // The untouched index reads the same row.
    let bytes = fixture();
    let parsed = hdf::parse_with_children(&bytes).unwrap();
    let ir = parsed.get_child_header("Data.IR").unwrap().unwrap();
    assert_eq!(parsed.read_rows(&ir, 0, 1).unwrap().len(), 2 * 3 * 1000 * 8);
}
