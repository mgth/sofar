//! Attributes stored in a fractal heap whose root block is an indirect block
//! of several rows, as the SOFA C++ API writes the IRCAM LISTEN sets: their
//! `License` and `Comment` sit past the heap's first row.
//!
//! The fixtures are `sofasonix_netcdf4.sofa` with string attributes added to
//! its root group by `tests/data/gen_multirow_attributes.py`. The tests that
//! damage one rewrite its root attribute heap in memory.

use sofar::hdf;

fn read_fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(path).expect("read fixture")
}

fn fixture() -> Vec<u8> {
    read_fixture("multirow_attributes.sofa")
}

/// The value the generator gives attribute `ExtraNNN`.
fn extra(i: usize) -> String {
    let words: Vec<String> = (0..28)
        .map(|j| format!("word{:02}", (i * 7 + j) % 97))
        .collect();
    format!("Extra attribute {i:03}: {}.", words.join(" "))
}

#[test]
fn every_row_of_the_root_attribute_heap_is_read() {
    let bytes = fixture();
    let parsed = hdf::parse_with_children(&bytes).unwrap();
    let root = &parsed.root;
    // The layout under test: a root indirect block of more than one row.
    assert!(
        root.attributes_heap.current_row >= 2,
        "rows {}",
        root.attributes_heap.current_row
    );
    // The base file's 23, then the 64 added.
    assert_eq!(root.parsed_attributes.len(), 23 + 64);
    for i in 0..64 {
        let name = format!("Extra{i:03}");
        let found = root
            .parsed_attributes
            .iter()
            .find(|a| a.name == name)
            .unwrap_or_else(|| panic!("{name} missing"));
        assert_eq!(found.value.as_deref(), Some(extra(i).as_str()), "{name}");
    }
    let conventions = root
        .parsed_attributes
        .iter()
        .find(|a| a.name == "Conventions");
    assert_eq!(conventions.and_then(|a| a.value.as_deref()), Some("SOFA"));
}

/// The value the generator gives attribute `XNNNN` of the full-block fixture.
fn full_block_value(i: usize) -> String {
    format!("v{i:04}").repeat(100)[..if i < 9 { 300 } else { 306 }].to_string()
}

/// A direct block that its objects fill to the last byte has no zero type
/// after them: its objects end at the block's end, as its row sets it, and
/// what follows is another block.
#[test]
fn a_direct_block_full_to_its_end_is_read_to_its_end() {
    let bytes = read_fixture("full_block_attributes.sofa");
    let parsed = hdf::parse_with_children(&bytes).unwrap();
    let root = &parsed.root;
    assert!(root.attributes_heap.current_row >= 2);
    let heap = root_heap(&bytes);
    let start = read_u64(&bytes, heap + STARTING_BLOCK) as usize;
    let first = entries(&bytes, heap);
    // The layout under test: a block past row 0 whose last bytes are an
    // object's rather than the zeros of free space, followed by another
    // block.
    let rows = usize::from(root.attributes_heap.current_row);
    let full = (0..rows * 4)
        .map(|entry| (entry, read_u64(&bytes, first + 8 * entry)))
        .filter(|(_, address)| *address != UNDEFINED)
        .find(|(entry, address)| {
            let size = start << (entry / 4).saturating_sub(1);
            let end = *address as usize + size;
            bytes[end - 8..end].iter().any(|b| *b != 0) && bytes.get(end..end + 4) == Some(b"FHDB")
        });
    assert_eq!(
        full.map(|(entry, _)| entry / 4),
        Some(1),
        "a full row 1 block"
    );

    assert_eq!(root.parsed_attributes.len(), 23 + 21);
    for i in 0..21 {
        let name = format!("X{i:04}");
        let found = root.parsed_attributes.iter().find(|a| a.name == name);
        assert_eq!(
            found.and_then(|a| a.value.clone()),
            Some(full_block_value(i)),
            "{name}"
        );
    }
}

/// Where the root attribute heap's header starts: the one `FRHP` of the file
/// whose root block is an indirect block.
fn root_heap(bytes: &[u8]) -> usize {
    let heaps: Vec<usize> = bytes
        .windows(4)
        .enumerate()
        .filter(|(_, w)| *w == b"FRHP")
        .map(|(i, _)| i)
        .filter(|&at| {
            u16::from_le_bytes([bytes[at + CURRENT_ROW], bytes[at + CURRENT_ROW + 1]]) > 0
        })
        .collect();
    assert_eq!(heaps.len(), 1, "one heap with an indirect root");
    heaps[0]
}

// Offsets in a fractal heap header of 8-byte offsets and lengths: signature,
// version, heap ID length, filter info length, flags, maximum managed object
// size, then twelve 8-byte fields before the doubling table.
const TABLE_WIDTH: usize = 4 + 1 + 2 + 2 + 1 + 4 + 12 * 8;
const STARTING_BLOCK: usize = TABLE_WIDTH + 2;
const MAX_DIRECT_BLOCK: usize = STARTING_BLOCK + 8;
const MAX_HEAP_BITS: usize = MAX_DIRECT_BLOCK + 8;
const ROOT_BLOCK: usize = MAX_HEAP_BITS + 2 + 2;
const CURRENT_ROW: usize = ROOT_BLOCK + 8;

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

fn refusal(bytes: &[u8]) -> String {
    match hdf::parse_with_children(bytes) {
        Ok(_) => panic!("the damaged heap is read"),
        Err(error) => format!("{error:?}"),
    }
}

#[test]
fn the_fixture_heap_is_as_the_offsets_say() {
    let bytes = fixture();
    let heap = root_heap(&bytes);
    // HDF5's doubling table for dense attribute storage in this file.
    assert_eq!(
        u16::from_le_bytes([bytes[heap + TABLE_WIDTH], bytes[heap + TABLE_WIDTH + 1]]),
        4
    );
    assert_eq!(read_u64(&bytes, heap + STARTING_BLOCK), 1024);
    assert_eq!(read_u64(&bytes, heap + MAX_DIRECT_BLOCK), 65536);
    let root = read_u64(&bytes, heap + ROOT_BLOCK) as usize;
    assert_eq!(&bytes[root..root + 4], b"FHIB");
}

/// Row counts and sizes come from the file: a table they cannot describe is
/// refused, not used to size a walk. (A zero starting size panicked in
/// `ilog2`, direct blocks smaller than the first underflowed a subtraction.)
#[test]
fn a_doubling_table_the_heap_cannot_have_is_refused() {
    let table = "fractal heap doubling table";
    let damage: [(&str, usize, &[u8], &str); 9] = [
        (
            "starting block size 0",
            STARTING_BLOCK,
            &0u64.to_le_bytes(),
            table,
        ),
        (
            "starting block size 768",
            STARTING_BLOCK,
            &768u64.to_le_bytes(),
            table,
        ),
        (
            "direct blocks smaller than the first",
            MAX_DIRECT_BLOCK,
            &256u64.to_le_bytes(),
            table,
        ),
        ("table width 0", TABLE_WIDTH, &0u16.to_le_bytes(), table),
        ("table width 3", TABLE_WIDTH, &3u16.to_le_bytes(), table),
        (
            "a heap wider than 64 bits",
            MAX_HEAP_BITS,
            &65u16.to_le_bytes(),
            table,
        ),
        // A heap of 56 bits has offsets of 7 bytes, which with a length
        // do not fit in the 8-byte heap IDs of an attribute heap.
        (
            "heap IDs too short for the heap",
            MAX_HEAP_BITS,
            &56u16.to_le_bytes(),
            "fractal heap ID length",
        ),
        // 40 bits, rows of 4 blocks of 1024 bytes from 2^12: 29 rows.
        (
            "one row more than the heap's size allows",
            CURRENT_ROW,
            &30u16.to_le_bytes(),
            "fractal heap root rows",
        ),
        (
            "the most rows a header can give",
            CURRENT_ROW,
            &u16::MAX.to_le_bytes(),
            "fractal heap root rows",
        ),
    ];
    for (what, field, value, label) in damage {
        let mut bytes = fixture();
        let at = root_heap(&bytes) + field;
        bytes[at..at + value.len()].copy_from_slice(value);
        let error = refusal(&bytes);
        assert!(error.contains(label), "{what}: {error}");
    }
}

/// Each block of a heap is read once: a root listing one direct block twice
/// is refused, rather than its attributes read twice (or, through indirect
/// blocks listing their parent, a number of times exponential in the depth).
#[test]
fn a_heap_block_listed_twice_is_refused() {
    let mut bytes = fixture();
    let heap = root_heap(&bytes);
    let first = entries(&bytes, heap);
    let first_block = read_u64(&bytes, first);
    assert_eq!(
        &bytes[first_block as usize..first_block as usize + 4],
        b"FHDB"
    );
    bytes[first + 8..first + 16].copy_from_slice(&first_block.to_le_bytes());
    let error = refusal(&bytes);
    assert!(error.contains("repeated fractal heap block"), "{error}");
}

/// Where the entries of the root indirect block of the heap at `heap` start:
/// past its signature, version, heap header address and block offset (the
/// heap's maximum size in bits, in bytes).
fn entries(bytes: &[u8], heap: usize) -> usize {
    root_block(bytes, heap) + 4 + 1 + 8 + offset_len(bytes, heap)
}

fn root_block(bytes: &[u8], heap: usize) -> usize {
    read_u64(bytes, heap + ROOT_BLOCK) as usize
}

fn offset_len(bytes: &[u8], heap: usize) -> usize {
    let bits = u16::from_le_bytes([bytes[heap + MAX_HEAP_BITS], bytes[heap + MAX_HEAP_BITS + 1]]);
    usize::from(bits).div_ceil(8)
}

/// An address no block has.
const UNDEFINED: u64 = u64::MAX;

/// The end-of-file address of the fixture's version 2 superblock.
const END_OF_FILE: usize = 8 + 4 + 8 + 8;

/// Append `block` to the file, and the file's end with it; its address.
fn append(bytes: &mut Vec<u8>, block: &[u8]) -> u64 {
    assert_eq!(bytes[8], 2, "superblock version 2");
    let at = bytes.len() as u64;
    bytes.extend_from_slice(block);
    let end = bytes.len() as u64;
    bytes[END_OF_FILE..END_OF_FILE + 8].copy_from_slice(&end.to_le_bytes());
    at
}

/// An indirect block of `heap` listing `addresses`, as the file would hold it.
fn indirect_block(bytes: &[u8], heap: usize, addresses: &[u64]) -> Vec<u8> {
    let header_address = read_u64(bytes, root_block(bytes, heap) + 5);
    let mut block = b"FHIB\0".to_vec();
    block.extend_from_slice(&header_address.to_le_bytes());
    block.extend(std::iter::repeat_n(0, offset_len(bytes, heap)));
    for address in addresses {
        block.extend_from_slice(&address.to_le_bytes());
    }
    block.extend_from_slice(&[0; 4]);
    block
}

fn set_u64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

/// Rows past the direct ones hold indirect blocks, read with the rows their
/// size spans. With direct blocks of at most 4096 bytes the fixture's 4 rows
/// of 4 stay direct, and a root of 5 rows lists indirect blocks of 2 rows in
/// its row 4: `log2(1024 << 3) - log2(1024 * 4) + 1`. The test moves the
/// root's row 1 into row 1 of such a block, which a child of fewer rows
/// would not reach, and of the 1024 bytes its blocks have there; a child of
/// more rows would read on past its checksum, where one of them is listed
/// again.
#[test]
fn the_indirect_blocks_of_a_heap_are_read() {
    let mut bytes = fixture();
    let heap = root_heap(&bytes);
    set_u64(&mut bytes, heap + MAX_DIRECT_BLOCK, 4096);
    let old = entries(&bytes, heap);
    let mut root: Vec<u64> = (0..16).map(|i| read_u64(&bytes, old + 8 * i)).collect();
    let row_1: Vec<u64> = root[4..8].to_vec();
    let first = row_1[0] as usize;
    assert_eq!(&bytes[first..first + 4], b"FHDB", "row 1 holds attributes");

    let mut child = vec![UNDEFINED; 4];
    child.extend(&row_1);
    let child = indirect_block(&bytes, heap, &child);
    let child = append(&mut bytes, &child);
    // Past the child's checksum, where a child given more rows would find
    // the entries of its row 2: a block it has already read.
    let mut past = vec![0xff; 4];
    past.extend_from_slice(&row_1[0].to_le_bytes());
    append(&mut bytes, &past);
    root[4..8].fill(UNDEFINED);
    root.extend([child, UNDEFINED, UNDEFINED, UNDEFINED]);
    let new_root = indirect_block(&bytes, heap, &root);
    let new_root = append(&mut bytes, &new_root);
    set_u64(&mut bytes, heap + ROOT_BLOCK, new_root);
    bytes[heap + CURRENT_ROW..heap + CURRENT_ROW + 2].copy_from_slice(&5u16.to_le_bytes());

    let parsed = hdf::parse_with_children(&bytes).unwrap();
    let attributes = &parsed.root.parsed_attributes;
    assert_eq!(attributes.len(), 23 + 64);
    for i in 0..64 {
        let name = format!("Extra{i:03}");
        let found = attributes.iter().find(|a| a.name == name);
        assert_eq!(
            found.and_then(|a| a.value.clone()),
            Some(extra(i)),
            "{name}"
        );
    }

    // The attributes of row 1 come through that block: without it, fewer.
    let row_4 = entries(&bytes, heap) + 16 * 8;
    set_u64(&mut bytes, row_4, UNDEFINED);
    let parsed = hdf::parse_with_children(&bytes).unwrap();
    assert!(parsed.root.parsed_attributes.len() < 23 + 64);
}

/// A direct block is counted at its row's size, which the file must have
/// room for, however few of its bytes its objects use: here a block of row 0
/// listed in row 7, whose blocks are 64 KiB, in a file of some 44 kB.
#[test]
fn a_direct_block_larger_than_the_file_is_refused() {
    let mut bytes = fixture();
    let heap = root_heap(&bytes);
    let old = entries(&bytes, heap);
    let mut root: Vec<u64> = (0..16).map(|i| read_u64(&bytes, old + 8 * i)).collect();
    root.resize(8 * 4, UNDEFINED);
    root.swap(0, 7 * 4);
    let root = indirect_block(&bytes, heap, &root);
    let root = append(&mut bytes, &root);
    set_u64(&mut bytes, heap + ROOT_BLOCK, root);
    bytes[heap + CURRENT_ROW..heap + CURRENT_ROW + 2].copy_from_slice(&8u16.to_le_bytes());
    assert!(bytes.len() < 65536);

    let error = refusal(&bytes);
    assert!(
        error.contains("fractal heap blocks larger than the file"),
        "{error}"
    );
}

/// The attributes of `bytes` by name, sorted.
fn attributes(bytes: &[u8]) -> Vec<(String, Option<String>)> {
    let parsed = hdf::parse_with_children(bytes).unwrap();
    let mut attributes: Vec<_> = parsed
        .root
        .parsed_attributes
        .iter()
        .map(|a| (a.name.clone(), a.value.clone()))
        .collect();
    attributes.sort();
    attributes
}

/// A block spans the bytes its row gives it, and an object outside that span
/// is not read from it: here a block of row 2, of 2048 bytes, listed in row
/// 1, whose blocks are 1024. Its objects up to `Extra031` end within 1024
/// bytes; `Extra032` runs past them, and the objects after it lie past them.
#[test]
fn an_object_past_its_block_is_dropped() {
    let mut bytes = fixture();
    let all = attributes(&bytes);
    let heap = root_heap(&bytes);
    let first = entries(&bytes, heap);
    let (row_1, row_2) = (first + 4 * 8, first + 8 * 8);
    let (small, large) = (read_u64(&bytes, row_1), read_u64(&bytes, row_2));
    set_u64(&mut bytes, row_1, large);
    set_u64(&mut bytes, row_2, small);

    let dropped = ["Extra032", "Extra033", "Extra034", "Extra035"];
    let kept: Vec<_> = all
        .iter()
        .filter(|(name, _)| !dropped.contains(&name.as_str()))
        .cloned()
        .collect();
    assert_eq!(attributes(&bytes), kept);
}

/// A heap whose root is a direct block, as in the base file: the block is
/// read to the starting block size, the size such a root has, and no further.
#[test]
fn a_root_direct_block_ends_at_the_starting_block_size() {
    let mut bytes = read_fixture("sofasonix_netcdf4.sofa");
    let all = attributes(&bytes);
    assert_eq!(all.len(), 23);
    let parsed = hdf::parse_with_children(&bytes).unwrap();
    let root = &parsed.root;
    assert_eq!(root.attributes_heap.current_row, 0, "a root direct block");
    let address = root.attributes_heap.address_of_root_block.to_le_bytes();
    let heap = bytes
        .windows(4)
        .enumerate()
        .filter(|(_, w)| *w == b"FRHP")
        .map(|(at, _)| at)
        .find(|at| bytes[at + ROOT_BLOCK..at + ROOT_BLOCK + 8] == address)
        .expect("the root attribute heap");
    drop(parsed);

    // The four objects within the first 256 bytes, and none of the rest.
    set_u64(&mut bytes, heap + STARTING_BLOCK, 256);
    let kept = ["Conventions", "SOFAConventions", "Version", "_NCProperties"];
    let expected: Vec<_> = all
        .iter()
        .filter(|(name, _)| kept.contains(&name.as_str()))
        .cloned()
        .collect();
    assert_eq!(attributes(&bytes), expected);
}

/// libhdf5 rewrites an attribute by deleting it and writing the new one
/// into free space; the old bytes stay, whole or in part, between live
/// objects or in a later block. A deleted attribute's bytes stay too. Only
/// the objects the attribute name index lists are read: the values are
/// libhdf5's, and the deleted attribute is gone.
#[test]
fn only_the_attributes_the_name_index_lists_are_read() {
    let mut expected = attributes(&fixture());
    expected.retain(|(name, _)| name != "Extra010");
    for (name, value) in &mut expected {
        match name.as_str() {
            "Extra040" => *value = Some("y".repeat(150)),
            "Extra063" => *value = Some("short".into()),
            _ => {}
        }
    }
    let bytes = read_fixture("rewritten_attributes.sofa");
    assert_eq!(attributes(&bytes), expected);
}

/// The heap offset of the block at `block` in the file, from its header.
fn block_heap_offset(bytes: &[u8], heap: usize, block: usize) -> u64 {
    let at = block + 4 + 1 + 8;
    let mut offset = [0; 8];
    offset[..offset_len(bytes, heap)].copy_from_slice(&bytes[at..at + offset_len(bytes, heap)]);
    u64::from_le_bytes(offset)
}

/// Where the heap IDs of attribute `name` of the fixture sit: in the name
/// index and in the creation order index netCDF4 adds. Each is its type
/// byte, then its offset and length in 5 and 2 bytes.
fn heap_id_copies(bytes: &[u8], name: &str) -> Vec<usize> {
    let heap = root_heap(bytes);
    // The object: a version 3 attribute message, 9 bytes before its name.
    let mut key = name.as_bytes().to_vec();
    key.push(0);
    let at = bytes.windows(key.len()).position(|w| w == key).unwrap();
    let object = at - 9;
    let block = bytes[..object]
        .windows(4)
        .rposition(|w| w == b"FHDB")
        .unwrap();
    let offset = block_heap_offset(bytes, heap, block) + (object - block) as u64;
    let mut id = vec![0];
    id.extend_from_slice(&offset.to_le_bytes()[..5]);
    let copies: Vec<usize> = (0..bytes.len() - 8)
        .filter(|at| bytes[*at..*at + 6] == id[..])
        .collect();
    assert_eq!(copies.len(), 2, "{name}: {copies:?}");
    copies
}

/// An object is parsed from the bytes its heap ID gives it and no further:
/// with `Extra005`'s length in the name index cut short, its attribute no
/// longer fits and is not read, and nothing else changes.
#[test]
fn an_object_is_read_within_its_heap_id() {
    let mut bytes = fixture();
    let mut expected = attributes(&bytes);
    expected.retain(|(name, _)| name != "Extra005");
    for at in heap_id_copies(&bytes, "Extra005") {
        let length = u16::from_le_bytes([bytes[at + 6], bytes[at + 7]]);
        assert!(length > 20, "{length}");
        bytes[at + 6..at + 8].copy_from_slice(&20u16.to_le_bytes());
    }
    assert_eq!(attributes(&bytes), expected);
}

/// A heap ID of a huge or tiny object, which the heap's header says it has
/// none of, is not read as a managed one.
#[test]
fn only_managed_heap_ids_are_read() {
    let mut bytes = fixture();
    let mut expected = attributes(&bytes);
    expected.retain(|(name, _)| name != "Extra006");
    for at in heap_id_copies(&bytes, "Extra006") {
        bytes[at] = 0x10;
    }
    assert_eq!(attributes(&bytes), expected);
}

/// Two records of the name index that give the same object read it once,
/// even when their lengths differ.
#[test]
fn an_object_listed_twice_is_read_once() {
    // Each attribute's record in turn names the other's object, with a
    // length one byte longer, then one past the block. The object is read
    // once (the first case), and whichever record comes first in the index,
    // the shorter is kept, the length of the object (the second).
    for (named, other) in [("Extra005", "Extra006"), ("Extra006", "Extra005")] {
        let bytes = fixture();
        let mut expected = attributes(&bytes);
        expected.retain(|(name, _)| name != other);
        let id: Vec<u8> = {
            let at = heap_id_copies(&bytes, named)[0];
            bytes[at..at + 8].to_vec()
        };
        for longer in [u16::from_le_bytes([id[6], id[7]]) + 1, u16::MAX] {
            let mut bytes = bytes.clone();
            let mut copy = id.clone();
            copy[6..8].copy_from_slice(&longer.to_le_bytes());
            for at in heap_id_copies(&bytes, other) {
                bytes[at..at + 8].copy_from_slice(&copy);
            }
            assert_eq!(attributes(&bytes), expected, "{other} as {named}, {longer}");
        }
    }
}

/// An attribute whose record says it is shared has its heap ID in the
/// file's shared message heap, not in this one: it is not read from this
/// one.
#[test]
fn a_shared_attribute_is_not_read_from_the_group_heap() {
    let mut bytes = fixture();
    let mut expected = attributes(&bytes);
    expected.retain(|(name, _)| name != "Extra007");
    // The message flags follow the 8-byte heap ID in both indexes.
    for at in heap_id_copies(&bytes, "Extra007") {
        assert_eq!(bytes[at + 8], 0);
        bytes[at + 8] = 0x02;
    }
    assert_eq!(attributes(&bytes), expected);
}

/// The root group's link name index: where its header starts, and where
/// the heap IDs of its records start, its root being a leaf of records of
/// a 4-byte hash and a 7-byte heap ID.
fn link_ids(bytes: &[u8]) -> (usize, Vec<usize>) {
    let header = bytes
        .windows(6)
        .position(|w| w == b"BTHD\0\x05")
        .expect("the link name index");
    let depth = u16::from_le_bytes([bytes[header + 12], bytes[header + 13]]);
    assert_eq!(depth, 0, "a leaf for a root");
    let records = u16::from_le_bytes([bytes[header + 24], bytes[header + 25]]);
    let leaf = read_u64(bytes, header + 16) as usize;
    assert_eq!(&bytes[leaf..leaf + 6], b"BTLF\0\x05");
    let ids = (0..usize::from(records))
        .map(|i| leaf + 6 + i * 11 + 4)
        .collect();
    (header, ids)
}

/// The root group's link heap: the heap that the link info message names
/// just before its name index.
fn link_heap(bytes: &[u8], index: usize) -> usize {
    let address = (index as u64).to_le_bytes();
    let at: Vec<usize> = (8..bytes.len() - 8)
        .filter(|at| bytes[*at..*at + 8] == address)
        .collect();
    assert_eq!(at.len(), 1, "one link info message");
    let heap = read_u64(bytes, at[0] - 8) as usize;
    assert_eq!(&bytes[heap..heap + 4], b"FRHP");
    heap
}

/// A change to a file: its bytes, then where a heap ID starts, where the
/// ID's length starts, and where the name index starts.
type Damage = fn(&mut [u8], usize, usize, usize);

/// A link that cannot be read names a variable or group the file then
/// lacks: the file is refused, whichever way the link cannot be read, where
/// an attribute that cannot be read is left out.
#[test]
fn a_link_that_cannot_be_read_refuses_the_file() {
    let bytes = fixture();
    let (index, ids) = link_ids(&bytes);
    let heap = link_heap(&bytes, index);
    // A heap ID: its type, its offset in the heap, then its length.
    let length = 1 + offset_len(&bytes, heap);
    let first = ids[0];
    assert_eq!(bytes[first], 0, "a managed object");
    assert!(hdf::parse_with_children(&bytes).is_ok());

    let damages: [(&str, &str, Damage); 6] = [
        (
            "not managed",
            "fractal heap ID not of a managed object",
            |b, id, _, _| b[id] = 0x10,
        ),
        (
            "in no block",
            "fractal heap objects in no block",
            |b, id, length, _| b[id + 1..id + length].fill(0xff),
        ),
        (
            "past its block",
            "fractal heap object past its block",
            |b, id, length, _| b[id + length..id + 7].fill(0xff),
        ),
        // The message's last byte, of its object header's address, left out.
        (
            "cut short",
            "fractal heap link not read",
            |b, id, length, _| b[id + length] -= 1,
        ),
        // 40 bits: offsets of 5 bytes, which with a length of 2 do not fit
        // in the 7-byte heap IDs of a link heap.
        (
            "IDs too short",
            "fractal heap ID length",
            |b, _, _, index| {
                let heap = link_heap(b, index);
                b[heap + MAX_HEAP_BITS..heap + MAX_HEAP_BITS + 2]
                    .copy_from_slice(&40u16.to_le_bytes())
            },
        ),
        (
            "no index",
            "fractal heap without a name index",
            |b, _, _, index| {
                let address = (index as u64).to_le_bytes();
                let at = (8..b.len() - 8)
                    .find(|at| b[*at..*at + 8] == address)
                    .unwrap();
                b[at..at + 8].fill(0xff)
            },
        ),
    ];
    for (what, expected, damage) in damages {
        let mut damaged = bytes.clone();
        damage(&mut damaged, first, length, index);
        let error = refusal(&damaged);
        assert!(error.contains(expected), "{what}: {error}");
    }
}

/// The objects a walk reads hold no more bytes than the file: an index of
/// 3000 objects of 1000 bytes, each one byte after the one before in the
/// same 4 KiB block, is refused rather than each read.
#[test]
fn overlapping_objects_are_refused() {
    let mut bytes = fixture();
    let heap = root_heap(&bytes);
    let first = entries(&bytes, heap);
    let block = read_u64(&bytes, first + 12 * 8) as usize;
    assert_eq!(&bytes[block..block + 4], b"FHDB", "a row 3 block");
    let base = block_heap_offset(&bytes, heap, block);

    // A leaf of 64 KiB, the index's root.
    let count: u16 = 3000;
    let mut leaf = b"BTLF\0\x08".to_vec();
    for k in 0..u64::from(count) {
        leaf.push(0);
        leaf.extend_from_slice(&(base + k).to_le_bytes()[..5]);
        leaf.extend_from_slice(&1000u16.to_le_bytes());
        leaf.extend_from_slice(&[0; 9]);
    }
    leaf.extend_from_slice(&[0; 4]);
    let leaf = append(&mut bytes, &leaf);
    let mut header = b"BTHD\0\x08".to_vec();
    header.extend_from_slice(&65536u32.to_le_bytes());
    header.extend_from_slice(&17u16.to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes());
    header.extend_from_slice(&[100, 40]);
    header.extend_from_slice(&leaf.to_le_bytes());
    header.extend_from_slice(&count.to_le_bytes());
    header.extend_from_slice(&u64::from(count).to_le_bytes());
    header.extend_from_slice(&[0; 4]);
    let header = append(&mut bytes, &header);
    assert!(bytes.len() > 65536 && bytes.len() < 3000 * 1000);

    // The attribute info message: the heap's address, then the index's.
    let heap_address = (heap as u64).to_le_bytes();
    let info = (0..bytes.len() - 16)
        .find(|at| {
            let index = read_u64(&bytes, at + 8) as usize;
            bytes[*at..*at + 8] == heap_address
                && bytes.get(index..index + 6) == Some(b"BTHD\0\x08")
        })
        .expect("the attribute info message");
    set_u64(&mut bytes, info + 8, header);

    let error = refusal(&bytes);
    assert!(
        error.contains("fractal heap objects larger than the file"),
        "{error}"
    );
}

/// An attribute name index of three levels: 623 records, more than two
/// levels of 512-byte nodes hold. Its internal nodes count the records
/// under each child in sizes derived from the node size; read with the
/// wrong ones, the walk lands between records.
#[test]
fn a_name_index_of_three_levels_is_read() {
    let bytes = read_fixture("many_attributes.sofa");
    let attributes = attributes(&bytes);
    assert_eq!(attributes.len(), 23 + 600);
    for i in 0..600 {
        let name = format!("M{i:03}");
        let found = attributes.iter().find(|(n, _)| *n == name);
        assert_eq!(
            found.and_then(|(_, v)| v.clone()),
            Some(format!("value {i}"))
        );
    }
}

/// The blocks a walk reads hold no more bytes than the file: indirect blocks
/// a few bytes apart, each listing entries over the same bytes, are refused
/// rather than each read in full. Here 336 of them, of 2 to 22 rows of 16
/// entries, over some 9 kB: half a megabyte of entries to read.
#[test]
fn overlapping_heap_blocks_are_refused() {
    let mut bytes = fixture();
    let heap = root_heap(&bytes);
    // 16 blocks to a row, direct blocks up to 16 KiB (rows 0-5), 27 rows.
    let width = 16;
    bytes[heap + TABLE_WIDTH..heap + TABLE_WIDTH + 2].copy_from_slice(&16u16.to_le_bytes());
    set_u64(&mut bytes, heap + MAX_DIRECT_BLOCK, 16384);
    let rows = 40 - (10 + 4) + 1;
    bytes[heap + CURRENT_ROW..heap + CURRENT_ROW + 2].copy_from_slice(&(rows as u16).to_le_bytes());
    let direct_rows = 14 - 10 + 2;

    // The children, each header right after the one before: every entry of
    // one reads the headers of the next ones, and then the same padding.
    let header = 4 + 1 + 8 + offset_len(&bytes, heap);
    let count = (rows - direct_rows) * width;
    let mut children = Vec::new();
    for _ in 0..count {
        children.extend_from_slice(b"FHIB\0");
        children.extend(std::iter::repeat_n(0xff, header - 5));
    }
    children.extend(std::iter::repeat_n(0xff, 22 * width * 8 + 4));
    let first_child = append(&mut bytes, &children);

    // A new root: the original row 0 first, its blocks of the starting size
    // in either table, then the children.
    let old = entries(&bytes, heap);
    let mut addresses: Vec<u64> = (0..4).map(|i| read_u64(&bytes, old + 8 * i)).collect();
    addresses.resize(direct_rows * width, UNDEFINED);
    addresses.extend((0..count as u64).map(|k| first_child + k * header as u64));
    let root = indirect_block(&bytes, heap, &addresses);
    let root = append(&mut bytes, &root);
    set_u64(&mut bytes, heap + ROOT_BLOCK, root);

    let error = refusal(&bytes);
    assert!(
        error.contains("fractal heap blocks larger than the file"),
        "{error}"
    );
}
