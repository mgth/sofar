use std::collections::HashSet;
use std::ops::Range;

use winnow::binary::{le_u8, le_u16, le_u32, le_u64};
use winnow::error::StrContext;
use winnow::stream::{LocatingSlice, Location, Stateful, Stream};
use winnow::token::{literal, take};
use winnow::{ModalResult, Parser};

use super::btree2;
use super::helpers::{invalid_data, varint_size};
use super::parser::Input;

/// Fractal Heap Header signature
pub const FRHP_SIGNATURE: [u8; 4] = [0x46, 0x52, 0x48, 0x50];
/// Fractal Heap Direct Block signature
pub const FHDB_SIGNATURE: [u8; 4] = [0x46, 0x48, 0x44, 0x42];
/// Fractal Heap Indirect Block signature
pub const FHIB_SIGNATURE: [u8; 4] = [0x46, 0x48, 0x49, 0x42];

const MAX_NAME_LENGTH: usize = 0x100;
const MAX_RECURSIVE_DEPTH: u32 = 20;

#[derive(Clone, Debug, Default)]
pub struct FractalHeap {
    pub flags: u8,
    pub heap_id_length: u16,
    pub encoded_length: u16,
    pub table_width: u16,
    pub maximum_heap_size: u16,
    pub starting_row: u16,
    pub current_row: u16,
    pub maximum_size: u32,
    pub filter_mask: u32,
    pub next_huge_object_id: u64,
    pub btree_address_of_huge_objects: u64,
    pub free_space: u64,
    pub address_free_space: u64,
    pub amount_managed_space: u64,
    pub amount_allocated_space: u64,
    pub offset_managed_space: u64,
    pub number_managed_objects: u64,
    pub size_huge_objects: u64,
    pub number_huge_objects: u64,
    pub size_tiny_objects: u64,
    pub number_tiny_objects: u64,
    pub starting_block_size: u64,
    pub maximum_direct_block_size: u64,
    pub address_of_root_block: u64,
    pub size_of_filtered_block: u64,
    pub filter_information: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct Attribute {
    pub name: String,
    pub value: Option<String>,
}

#[derive(Clone, Debug)]
pub struct DirectoryEntry {
    pub name: String,
    pub address: u64,
}

#[derive(Clone, Debug)]
pub struct FractalHeapData {
    pub attributes: Vec<Attribute>,
    pub directories: Vec<DirectoryEntry>,
}

/// Read the fractal heap whose header is at the input's position: the live
/// objects that the name index at `name_index`, a v2 B-tree of record type
/// `kind`, lists. A group's dense attributes or links are such a heap and
/// index.
pub(crate) fn fractal_heap_read(
    input: &mut Input,
    name_index: u64,
    kind: u8,
) -> ModalResult<(FractalHeap, FractalHeapData)> {
    let size_of_offsets = input.state.size_of_offsets();
    let size_of_lengths = input.state.size_of_lengths();

    let _signature = literal(FRHP_SIGNATURE).parse_next(input)?;

    let _version = le_u8
        .verify(|v| *v == 0)
        .context(StrContext::Label("Fractal heap version"))
        .context(StrContext::Expected("0".into()))
        .parse_next(input)?;

    let heap_id_length = le_u16.parse_next(input)?;
    let encoded_length = le_u16
        .verify(|l| *l <= 0x8000)
        .context(StrContext::Label("Fractal heap encoded length"))
        .context(StrContext::Expected("<= 0x8000".into()))
        .parse_next(input)?;

    let flags = le_u8.parse_next(input)?;
    let maximum_size = le_u32.parse_next(input)?;

    let next_huge_object_id = varint_size(size_of_lengths).parse_next(input)?;
    let btree_address_of_huge_objects = varint_size(size_of_offsets).parse_next(input)?;
    let free_space = varint_size(size_of_lengths).parse_next(input)?;
    let address_free_space = varint_size(size_of_offsets).parse_next(input)?;
    let amount_managed_space = varint_size(size_of_lengths).parse_next(input)?;
    let amount_allocated_space = varint_size(size_of_lengths).parse_next(input)?;
    let offset_managed_space = varint_size(size_of_lengths).parse_next(input)?;
    let number_managed_objects = varint_size(size_of_lengths).parse_next(input)?;
    let size_huge_objects = varint_size(size_of_lengths).parse_next(input)?;
    let number_huge_objects = varint_size(size_of_lengths).parse_next(input)?;
    let size_tiny_objects = varint_size(size_of_lengths).parse_next(input)?;
    let number_tiny_objects = varint_size(size_of_lengths).parse_next(input)?;

    let table_width = le_u16.parse_next(input)?;
    let starting_block_size = varint_size(size_of_lengths).parse_next(input)?;
    let maximum_direct_block_size = varint_size(size_of_lengths).parse_next(input)?;
    let maximum_heap_size = le_u16.parse_next(input)?;
    let starting_row = le_u16.parse_next(input)?;
    let address_of_root_block = varint_size(size_of_offsets).parse_next(input)?;
    let current_row = le_u16.parse_next(input)?;

    let (size_of_filtered_block, filter_mask, filter_information) = if encoded_length > 0 {
        let size_of_filtered_block = varint_size(size_of_lengths).parse_next(input)?;
        let filter_mask = le_u32.parse_next(input)?;
        let filter_information = take(encoded_length).parse_next(input)?.to_vec();
        (size_of_filtered_block, filter_mask, filter_information)
    } else {
        (0, 0, Vec::new())
    };

    // Skip checksum
    let _checksum = take(4usize).parse_next(input)?;

    // Validate constraints from C code
    if number_huge_objects > 0 {
        return Err(invalid_data("fractal heap huge-object count"));
    }

    if number_tiny_objects > 0 {
        return Err(invalid_data("fractal heap tiny-object count"));
    }

    let fractal_heap = FractalHeap {
        flags,
        heap_id_length,
        encoded_length,
        table_width,
        maximum_heap_size,
        starting_row,
        current_row,
        maximum_size,
        filter_mask,
        next_huge_object_id,
        btree_address_of_huge_objects,
        free_space,
        address_free_space,
        amount_managed_space,
        amount_allocated_space,
        offset_managed_space,
        number_managed_objects,
        size_huge_objects,
        number_huge_objects,
        size_tiny_objects,
        number_tiny_objects,
        starting_block_size,
        maximum_direct_block_size,
        address_of_root_block,
        size_of_filtered_block,
        filter_information,
    };

    let mut heap_data = FractalHeapData {
        attributes: Vec::new(),
        directories: Vec::new(),
    };

    // Process root block if valid address
    if input.state.is_address_valid(address_of_root_block) {
        let cp = input.checkpoint();

        // A root indirect block of `current_row` rows, in a table checked
        // before any size is derived from it.
        let table = if current_row > 0 {
            let table = DoublingTable::new(&fractal_heap)?;
            if u32::from(current_row) > table.max_root_rows {
                return Err(invalid_data("fractal heap root rows"));
            }
            Some(table)
        } else {
            None
        };

        // The whole file, for the name index and the objects.
        input.input.reset_to_start();
        let file: &[u8] = input.input.peek_finish();
        let objects = live_objects(file, &input.state, &fractal_heap, name_index, kind)?;

        // Seek to root block
        take(address_of_root_block as usize).parse_next(input)?;

        let mut walk = Walk {
            read: HashSet::from([address_of_root_block]),
            bytes_left: input.state.end_of_file_address(),
            file,
            objects,
            object_bytes_left: input.state.end_of_file_address(),
        };
        if let Some(table) = table {
            let block_data = indirect_block_read(
                input,
                &fractal_heap,
                &table,
                u32::from(current_row),
                true,
                &mut walk,
            )?;
            heap_data.attributes.extend(block_data.attributes);
            heap_data.directories.extend(block_data.directories);
        } else {
            // A root direct block, of the starting block size.
            let size = if encoded_length > 0 {
                size_of_filtered_block
            } else {
                starting_block_size
            };
            walk.charge(size)?;
            let block_data = direct_block_read(input, &fractal_heap, size, &mut walk)?;
            heap_data.attributes.extend(block_data.attributes);
            heap_data.directories.extend(block_data.directories);
        }
        let unread = walk.objects.read.iter().filter(|read| !**read).count();
        if unread > 0 {
            walk.objects
                .unread(unread as u64, "fractal heap objects in no block")?;
        }

        input.reset(&cp);
    }

    Ok((fractal_heap, heap_data))
}

/// Read the direct block at the input's position, `size` bytes as the file
/// stores it.
fn direct_block_read(
    input: &mut Input,
    fractal_heap: &FractalHeap,
    size: u64,
    walk: &mut Walk,
) -> ModalResult<FractalHeapData> {
    nested(input, |input| {
        direct_block_contents(input, fractal_heap, size, walk)
    })
}

/// The bytes of a managed object's offset and length in its heap ID, after
/// the version and type byte, as HDF5 sizes them (`H5HF__hdr_finish_init`):
/// the offset spans the heap's maximum size, and the length the smaller of
/// a direct block and the largest managed object.
fn heap_id_sizes(heap: &FractalHeap) -> (usize, usize) {
    let offset = usize::from(heap.maximum_heap_size).div_ceil(8);
    let direct = (heap.maximum_direct_block_size.checked_ilog2().unwrap_or(0) as usize).div_ceil(8);
    let object = u64::from(heap.maximum_size).checked_ilog2().unwrap_or(0) as usize / 8 + 1;
    (offset, direct.min(object))
}

/// The live objects of a heap, from its name index: their offsets in the
/// heap's address space, in order, and their lengths.
struct Objects {
    kind: u8,
    list: Vec<(u64, u64)>,
    read: Vec<bool>,
}

impl Objects {
    /// The objects whose offsets lie in `span`, as indices into the list.
    fn in_span(&self, span: &Range<u64>) -> Range<usize> {
        let start = self
            .list
            .partition_point(|(offset, _)| *offset < span.start);
        let end = self.list.partition_point(|(offset, _)| *offset < span.end);
        start..end
    }

    /// Objects listed, `what` (an offset, or a count), that are not read:
    /// an attribute is left out with a warning, but a link names a
    /// variable or group, and the file is refused without it.
    fn unread(&self, what: u64, why: &'static str) -> ModalResult<()> {
        if self.kind == btree2::LINK_NAMES {
            return Err(invalid_data(why));
        }
        log::warn!("{why}: {what:#x}");
        Ok(())
    }
}

/// The live objects of a heap that its name index at `address`, of record
/// type `kind`, lists. No index, no live object, which a heap of links
/// cannot be.
fn live_objects(
    file: &[u8],
    state: &super::parser::State,
    heap: &FractalHeap,
    address: u64,
    kind: u8,
) -> ModalResult<Objects> {
    let mut objects = Objects {
        kind,
        list: Vec::new(),
        read: Vec::new(),
    };
    if !state.is_address_valid(address) {
        objects.unread(address, "fractal heap without a name index")?;
        return Ok(objects);
    }
    let id_len = usize::from(heap.heap_id_length);
    let (offset_size, length_size) = heap_id_sizes(heap);
    if 1 + offset_size + length_size > id_len || offset_size > 8 || length_size > 8 {
        return Err(invalid_data("fractal heap ID length"));
    }
    let uint = |bytes: &[u8]| {
        let mut le = [0u8; 8];
        le[..bytes.len()].copy_from_slice(bytes);
        u64::from_le_bytes(le)
    };
    btree2::records(
        file,
        state.size_of_offsets(),
        state.size_of_lengths(),
        address,
        kind,
        id_len,
        |record| {
            let id = &record[..id_len];
            // An attribute record's message flags follow its heap ID: a
            // shared attribute's ID is in the shared message heap, not this
            // one.
            if kind == btree2::ATTRIBUTE_NAMES && record.get(id_len).is_some_and(|f| f & 0x02 != 0)
            {
                log::warn!("shared attribute message: not read");
                return Ok(());
            }
            // Version 0, managed: tiny and huge objects the header refuses.
            if id[0] & 0xf0 != 0 {
                return objects.unread(u64::from(id[0]), "fractal heap ID not of a managed object");
            }
            let offset = uint(&id[1..1 + offset_size]);
            let length = uint(&id[1 + offset_size..1 + offset_size + length_size]);
            objects.list.push((offset, length));
            Ok(())
        },
    )?;
    objects.list.sort_unstable();
    objects.list.dedup_by_key(|(offset, _)| *offset);
    objects.read = vec![false; objects.list.len()];
    Ok(objects)
}

/// Run `read` one level deeper in the heap's blocks, refused past
/// [`MAX_RECURSIVE_DEPTH`]; the level is given back however `read` ends, an
/// error included.
fn nested(
    input: &mut Input,
    read: impl FnOnce(&mut Input) -> ModalResult<FractalHeapData>,
) -> ModalResult<FractalHeapData> {
    if input.state.recursive_counter() >= MAX_RECURSIVE_DEPTH {
        return Err(invalid_data("fractal heap nesting depth"));
    }
    input.state.recursive_counter_inc();
    let result = read(input);
    input.state.recursive_counter_dec();
    result
}

fn direct_block_contents(
    input: &mut Input,
    fractal_heap: &FractalHeap,
    size: u64,
    walk: &mut Walk,
) -> ModalResult<FractalHeapData> {
    let size_of_offsets = input.state.size_of_offsets();
    let block = input.current_token_start() as u64;

    let _signature = literal(FHDB_SIGNATURE).parse_next(input)?;

    let _version = le_u8
        .verify(|v| *v == 0)
        .context(StrContext::Label("FHDB version"))
        .context(StrContext::Expected("0".into()))
        .parse_next(input)?;

    // Skip heap header address
    let _heap_header_address = varint_size(size_of_offsets).parse_next(input)?;

    let heap_offset_size = fractal_heap.maximum_heap_size.div_ceil(8);
    let heap_offset = varint_size(heap_offset_size as u8).parse_next(input)?;

    if fractal_heap.flags & 2 != 0 {
        let _skip = take(4usize).parse_next(input)?;
    }

    let offset_size = ((fractal_heap.maximum_heap_size as f32).log2() / 8.0).ceil() as u8;
    let length_size = if fractal_heap.maximum_direct_block_size < fractal_heap.maximum_size as u64 {
        ((fractal_heap.maximum_direct_block_size as f32).log2() / 8.0).ceil() as u8
    } else {
        ((fractal_heap.maximum_size as f32).log2() / 8.0).ceil() as u8
    };

    let mut block_data = FractalHeapData {
        attributes: Vec::new(),
        directories: Vec::new(),
    };

    // The live objects in the block's span of the heap, each parsed from its
    // own bytes. The block's other bytes are its header, free space, and
    // objects deleted or rewritten, which may still look like live ones.
    let span = heap_offset..heap_offset.saturating_add(size);
    for i in walk.objects.in_span(&span) {
        if walk.objects.read[i] {
            continue;
        }
        walk.objects.read[i] = true;
        let (offset, length) = walk.objects.list[i];
        let at = block.saturating_add(offset - heap_offset);
        let bytes = offset
            .checked_add(length)
            .filter(|end| *end <= span.end)
            .and_then(|_| {
                walk.file
                    .get(at as usize..at.saturating_add(length) as usize)
            });
        let Some(bytes) = bytes else {
            walk.objects
                .unread(offset, "fractal heap object past its block")?;
            continue;
        };
        walk.charge_object(length)?;
        if walk.objects.kind == btree2::LINK_NAMES {
            match link_message(bytes, input.state.size_of_offsets()) {
                Ok(Some(entry)) => block_data.directories.push(entry),
                Ok(None) => {}
                Err(_) => walk.objects.unread(offset, "fractal heap link not read")?,
            }
            continue;
        }
        let mut object: Input = Stateful {
            input: LocatingSlice::new(bytes),
            state: input.state.clone(),
        };
        match direct_block_object(&mut object, offset_size, length_size) {
            Ok(Some(data)) => {
                block_data.attributes.extend(data.attributes);
                block_data.directories.extend(data.directories);
            }
            Ok(None) => walk.objects.unread(offset, "fractal heap object empty")?,
            Err(_) => walk
                .objects
                .unread(offset, "fractal heap object not read")?,
        }
    }

    Ok(block_data)
}

/// The link that a link message (HDF5 message type 6) gives, the message
/// filling `bytes`: a hard link is a child of the group, its name and the
/// address of its object header. A soft, external or user-defined link
/// names no object header of this file: `None`.
fn link_message(bytes: &[u8], size_of_offsets: u8) -> ModalResult<Option<DirectoryEntry>> {
    fn field<'a>(bytes: &'a [u8], at: &mut usize, n: usize) -> ModalResult<&'a [u8]> {
        let end = at
            .checked_add(n)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| invalid_data("link message past its object"))?;
        let field = &bytes[*at..end];
        *at = end;
        Ok(field)
    }
    fn uint(bytes: &[u8], at: &mut usize, n: usize) -> ModalResult<u64> {
        if n > 8 {
            return Err(invalid_data("link message field size"));
        }
        let mut le = [0u8; 8];
        le[..n].copy_from_slice(field(bytes, at, n)?);
        Ok(u64::from_le_bytes(le))
    }

    let mut at = 0;
    let version = uint(bytes, &mut at, 1)?;
    let flags = uint(bytes, &mut at, 1)? as u8;
    // Bits 0-1: the size of the name's length; 2: a creation order; 3: a
    // link type; 4: a character set; 5-7 reserved.
    if version != 1 {
        return Err(invalid_data("link message version"));
    }
    if flags & 0xe0 != 0 {
        return Err(invalid_data("link message flags"));
    }
    let link_type = if flags & 0x08 != 0 {
        uint(bytes, &mut at, 1)?
    } else {
        0
    };
    if flags & 0x04 != 0 {
        field(bytes, &mut at, 8)?;
    }
    if flags & 0x10 != 0 && uint(bytes, &mut at, 1)? > 1 {
        return Err(invalid_data("link name character set"));
    }
    let name_length = uint(bytes, &mut at, 1 << (flags & 0x03))?;
    let name_length = usize::try_from(name_length)
        .ok()
        .filter(|length| *length > 0)
        .ok_or_else(|| invalid_data("link name length"))?;
    // An ASCII name may hold any byte, as libhdf5 lets it: read lossily, as
    // attribute names are.
    let name = String::from_utf8_lossy(field(bytes, &mut at, name_length)?).into_owned();
    let link = match link_type {
        0 => Some(DirectoryEntry {
            name,
            address: uint(bytes, &mut at, usize::from(size_of_offsets))?,
        }),
        1 | 64..=255 => {
            let length = uint(bytes, &mut at, 2)? as usize;
            // As libhdf5 decodes them: a soft link has a path, an external
            // link its flags and two strings; a user-defined one may be
            // empty.
            let least = match link_type {
                1 => 1,
                64 => 3,
                _ => 0,
            };
            if length < least {
                return Err(invalid_data("link value length"));
            }
            field(bytes, &mut at, length)?;
            log::warn!("link {name:?} is not a hard link: not followed");
            None
        }
        _ => return Err(invalid_data("link type")),
    };
    if at != bytes.len() {
        return Err(invalid_data("link message shorter than its object"));
    }
    Ok(link)
}

/// The heap object that the input holds, from its first byte: an attribute
/// message, or `None` for a zero type.
fn direct_block_object(
    input: &mut Input,
    offset_size: u8,
    length_size: u8,
) -> ModalResult<Option<FractalHeapData>> {
    let type_and_version = le_u8.parse_next(input)?;
    if type_and_version == 0 {
        return Ok(None);
    }

    let _offset = varint_size(offset_size).parse_next(input)?;
    let length = varint_size(length_size).parse_next(input)?;

    if length > 0x10000000 {
        return Err(invalid_data("FHDB object length"));
    }

    let mut object = FractalHeapData {
        attributes: Vec::new(),
        directories: Vec::new(),
    };
    match type_and_version {
        3 => {
            // Name-value pair attribute
            object
                .attributes
                .push(parse_type_3_attribute(input, length as usize)?);
        }
        1 => {
            // Directory entry or complex attribute
            object = parse_type_1_entry(input, length as usize)?;
        }
        _ => {
            log::warn!("Unknown fractal heap type: {type_and_version}");
            // Skip unknown types gracefully to continue parsing
            let _skip = take(length as usize).parse_next(input)?;
        }
    }
    Ok(Some(object))
}

/// Whether `bits` is a valid bit field of a string datatype (HDF5 datatype
/// message, class 3): padding type in bits 0-3 (null-terminated, null-padded
/// or space-padded), character set in bits 4-7 (ASCII or UTF-8), bits 8-23
/// reserved. libmysofa takes all of it for reserved and so refuses every
/// UTF-8 attribute, which the SOFA C++ API writes (the IRCAM LISTEN sets
/// among others).
fn string_bit_field(bits: u64) -> bool {
    bits & 0x0f <= 2 && (bits >> 4) & 0x0f <= 1 && bits >> 8 == 0
}

fn parse_type_3_attribute(input: &mut Input, length: usize) -> ModalResult<Attribute> {
    // Parse the magic number first
    let _magic = varint_size(5usize)
        .verify(|v| *v == 0x0000040008)
        .context(StrContext::Label("FHDB type 3 magic"))
        .context(StrContext::Expected("0x0000040008".into()))
        .parse_next(input)?;

    // Read the name with the specified length (may contain non-UTF8 bytes)
    let name_bytes: &[u8] = take(length).parse_next(input)?;
    let name = String::from_utf8_lossy(name_bytes)
        .trim_matches(|c: char| c.is_whitespace() || c == '\0')
        .to_string();

    // The string datatype's class and version (0x13), then its bit field -
    // see `string_bit_field`.
    let _magic2 = le_u32
        .verify(|v| *v & 0xff == 0x13 && string_bit_field(u64::from(*v >> 8)))
        .context(StrContext::Label("FHDB type 3 magic2"))
        .context(StrContext::Expected(
            "0x13, padding 0-2, ASCII or UTF-8, reserved bits 0".into(),
        ))
        .parse_next(input)?;

    let value_len = le_u16
        .verify(|l| *l <= 0x1000)
        .context(StrContext::Label("FHDB type 3 value length"))
        .context(StrContext::Expected("<= 0x1000".into()))
        .parse_next(input)? as usize;

    let unknown1 = varint_size(6usize).parse_next(input)?;

    let value = match unknown1 {
        0x000000020200 => None,
        0x000000020000 => {
            let val_bytes: &[u8] = take(value_len).parse_next(input)?;
            Some(
                String::from_utf8_lossy(val_bytes)
                    .trim_matches(|c: char| c.is_whitespace() || c == '\0')
                    .to_string(),
            )
        }
        0x20000020000 => Some(String::new()),
        _ => {
            log::warn!("Unsupported FHDB type 3 value format: {unknown1:#x}");
            return Err(invalid_data("FHDB type 3 value format"));
        }
    };

    Ok(Attribute { name, value })
}

fn parse_type_1_entry(input: &mut Input, _length: usize) -> ModalResult<FractalHeapData> {
    let size_of_offsets = input.state.size_of_offsets();
    let mut entry_data = FractalHeapData {
        attributes: Vec::new(),
        directories: Vec::new(),
    };

    let unknown2 = le_u32.parse_next(input)?;

    match unknown2 {
        0 => {
            // Directory entry case
            let _unknown3 = le_u16
                .verify(|v| *v == 0x0000)
                .context(StrContext::Label("FHDB type 1 unknown3"))
                .context(StrContext::Expected("0x0000".into()))
                .parse_next(input)?;

            let name_len = le_u8
                .verify(|l| (*l as usize) < MAX_NAME_LENGTH)
                .context(StrContext::Label("FHDB type 1 name length"))
                .context(StrContext::Expected("reasonable name length".into()))
                .parse_next(input)? as usize;

            let name = take(name_len).parse_to::<String>().parse_next(input)?;
            let heap_header_address = varint_size(size_of_offsets).parse_next(input)?;

            log::info!("Directory entry: {name} at address {heap_header_address:#x}");

            entry_data.directories.push(DirectoryEntry {
                name,
                address: heap_header_address,
            });
        }
        0x00080008 | 0x00040008 => {
            // Complex attribute cases
            let attr = parse_complex_attribute(input)?;
            entry_data.attributes.push(attr);
        }
        _ => {
            log::warn!("FHDB type 1 unsupported values {unknown2:#08x}");
            return Err(invalid_data("FHDB type 1 entry format"));
        }
    }

    Ok(entry_data)
}

fn parse_complex_attribute(input: &mut Input) -> ModalResult<Attribute> {
    // Both 0x00080008 and 0x00040008 use the same name parsing logic
    // Use stack-allocated buffer to avoid heap allocation for each attribute
    let mut name_bytes = [0u8; MAX_NAME_LENGTH];
    let mut len: Option<usize> = None;

    for (i, name_byte) in name_bytes.iter_mut().enumerate().take(MAX_NAME_LENGTH) {
        let c = le_u8.parse_next(input)?;
        *name_byte = c;

        if len.is_none() && c == 0 {
            len = Some(i);
        }
        if c == 0x13 {
            if len.is_none() {
                // No null terminator found before sentinel; use position up to sentinel
                len = Some(i);
            }
            break;
        }
    }

    let name_end = len.unwrap_or(0);

    // Convert to string up to the null terminator
    let name = String::from_utf8_lossy(&name_bytes[..name_end]).to_string();

    // The string datatype's bit field; the 0x13 above is its class and
    // version - see `string_bit_field`.
    let _bit_field = varint_size(3usize)
        .verify(|v| string_bit_field(*v))
        .context(StrContext::Label("Complex attribute string bit field"))
        .context(StrContext::Expected(
            "padding 0-2, ASCII or UTF-8, reserved bits 0".into(),
        ))
        .parse_next(input)?;

    let value_len = le_u32
        .verify(|l| *l <= 0x1000)
        .context(StrContext::Label("Complex attribute value length"))
        .context(StrContext::Expected("<= 0x1000".into()))
        .parse_next(input)? as usize;

    let unknown4 = le_u64.parse_next(input)?;

    let value = match unknown4 {
        0x00000001 => {
            let val = take(value_len).parse_to::<String>().parse_next(input)?;
            Some(val)
        }
        0x02000002 => None, // No value
        _ => {
            log::warn!("Unknown complex attribute format: {unknown4:#x}");
            return Err(invalid_data("complex attribute value format"));
        }
    };

    log::info!("Complex attribute: {name} = {value:?}");
    Ok(Attribute {
        name: name
            .trim_matches(|c: char| c.is_whitespace() || c == '\0')
            .to_string(),
        value,
    })
}

/// The doubling table of a fractal heap's managed blocks, as its header
/// describes it: `width` blocks to a row, rows 0 and 1 of the starting block
/// size, each later row twice the one before, up to the maximum direct block
/// size; rows past that hold indirect blocks. The sizes come from the file,
/// so they are checked here before any row count is derived from them.
struct DoublingTable {
    width: u32,
    start: u64,
    /// log2 of the starting block size.
    start_bits: u32,
    /// log2 of the starting block size times the width: the span of row 0.
    first_row_bits: u32,
    /// Rows of direct blocks an indirect block may hold.
    direct_rows: u32,
    /// Rows the root indirect block may have within the heap's maximum size.
    max_root_rows: u32,
}

impl DoublingTable {
    fn new(heap: &FractalHeap) -> ModalResult<Self> {
        let width = u32::from(heap.table_width);
        let start = heap.starting_block_size;
        let max_direct = heap.maximum_direct_block_size;
        let max_heap_bits = u32::from(heap.maximum_heap_size);
        if !width.is_power_of_two()
            || !start.is_power_of_two()
            || !max_direct.is_power_of_two()
            || max_direct < start
            || max_heap_bits > 64
        {
            return Err(invalid_data("fractal heap doubling table"));
        }
        let start_bits = start.ilog2();
        let first_row_bits = start_bits + width.ilog2();
        if first_row_bits > max_heap_bits {
            return Err(invalid_data("fractal heap doubling table"));
        }
        Ok(Self {
            width,
            start,
            start_bits,
            first_row_bits,
            direct_rows: max_direct.ilog2() - start_bits + 2,
            max_root_rows: max_heap_bits - first_row_bits + 1,
        })
    }

    /// The size of the direct blocks in row `row` of an indirect block, one
    /// of its [`direct_rows`](Self::direct_rows): no more than the maximum
    /// direct block size.
    fn direct_block_size(&self, row: u32) -> u64 {
        self.start << row.saturating_sub(1)
    }

    /// The rows of an indirect block listed in row `row` of its parent:
    /// as many as a block of that row's size spans.
    fn child_rows(&self, row: u32) -> u32 {
        // Row `row` >= 1 holds blocks of `start << (row - 1)` bytes, which
        // span `log2(size) - first_row_bits + 1` rows.
        (self.start_bits + row).saturating_sub(self.first_row_bits)
    }
}

/// What walking one heap's blocks has used so far.
///
/// The blocks of a heap are disjoint parts of the file, so a valid heap's
/// blocks hold no more bytes in all than the file does. Their addresses come
/// from the file, though, and blocks that overlap would each be read in full:
/// thousands of indirect blocks a few bytes apart, each listing entries over
/// the same bytes, cost the square of the file's size. A walk is refused once
/// the blocks it has read hold more bytes than the file, and a block is never
/// read twice. The objects of the name index are counted the same way: each
/// is parsed from its own bytes, and a valid heap's objects are disjoint.
struct Walk<'a> {
    read: HashSet<u64>,
    bytes_left: u64,
    /// The whole file.
    file: &'a [u8],
    /// The live objects, and which of them are read.
    objects: Objects,
    /// The bytes that the objects still to read may hold: a valid heap's
    /// objects are disjoint parts of its blocks.
    object_bytes_left: u64,
}

impl Walk<'_> {
    /// Count `bytes` more of objects read, if the file can hold them.
    fn charge_object(&mut self, bytes: u64) -> ModalResult<()> {
        self.object_bytes_left = self
            .object_bytes_left
            .checked_sub(bytes)
            .ok_or_else(|| invalid_data("fractal heap objects larger than the file"))?;
        Ok(())
    }

    /// Count `bytes` more of blocks read, if the file can hold them.
    fn charge(&mut self, bytes: u64) -> ModalResult<()> {
        self.bytes_left = self
            .bytes_left
            .checked_sub(bytes)
            .ok_or_else(|| invalid_data("fractal heap blocks larger than the file"))?;
        Ok(())
    }

    /// Note the block at `address` as read, unless it already was.
    fn first_read(&mut self, address: u64) -> ModalResult<()> {
        if self.read.insert(address) {
            Ok(())
        } else {
            Err(invalid_data("repeated fractal heap block"))
        }
    }
}

/// Read an indirect block of `nrows` rows, the heap's root block or one of
/// its children: its direct blocks, then the indirect blocks of its rows past
/// [`DoublingTable::direct_rows`], each with fewer rows than this one.
fn indirect_block_read(
    input: &mut Input,
    fractal_heap: &FractalHeap,
    table: &DoublingTable,
    nrows: u32,
    root: bool,
    walk: &mut Walk,
) -> ModalResult<FractalHeapData> {
    nested(input, |input| {
        indirect_block_contents(input, fractal_heap, table, nrows, root, walk)
    })
}

fn indirect_block_contents(
    input: &mut Input,
    fractal_heap: &FractalHeap,
    table: &DoublingTable,
    nrows: u32,
    root: bool,
    walk: &mut Walk,
) -> ModalResult<FractalHeapData> {
    let size_of_offsets = input.state.size_of_offsets();
    let size_of_lengths = input.state.size_of_lengths();

    let _signature = literal(FHIB_SIGNATURE).parse_next(input)?;

    let _version = le_u8
        .verify(|v| *v == 0)
        .context(StrContext::Label("FHIB version"))
        .context(StrContext::Expected("0".into()))
        .parse_next(input)?;

    // Skip heap header address
    let _heap_header_address = varint_size(size_of_offsets).parse_next(input)?;

    let size = fractal_heap.maximum_heap_size.div_ceil(8);
    let block_offset = varint_size(size as u8).parse_next(input)?;

    if root && block_offset != 0 {
        return Err(invalid_data("FHIB block offset"));
    }

    // The entries: direct blocks row by row, then indirect blocks. The block
    // is counted whole before any of them is read.
    let direct_rows = nrows.min(table.direct_rows);
    let direct = direct_rows * table.width;
    let indirect_rows = nrows - direct_rows;
    let offsets = u64::from(size_of_offsets);
    let direct_entry = if fractal_heap.encoded_length > 0 {
        offsets + u64::from(size_of_lengths) + 4
    } else {
        offsets
    };
    let header = 4 + 1 + offsets + u64::from(size);
    let entries = u64::from(direct) * direct_entry
        + u64::from(indirect_rows) * u64::from(table.width) * offsets;
    walk.charge(header + entries + 4)?;

    let mut block_data = FractalHeapData {
        attributes: Vec::new(),
        directories: Vec::new(),
    };

    // Process direct blocks
    for entry in 0..direct {
        let child_direct_block = varint_size(size_of_offsets).parse_next(input)?;

        let size = if fractal_heap.encoded_length > 0 {
            let size_filtered = varint_size(size_of_lengths).parse_next(input)?;
            let _filter_mask = le_u32.parse_next(input)?;
            size_filtered
        } else {
            table.direct_block_size(entry / table.width)
        };

        log::info!("Processing direct block at {child_direct_block:#x}");

        if input.state.is_address_valid(child_direct_block) {
            walk.first_read(child_direct_block)?;
            walk.charge(size)?;
            let cp = input.checkpoint();

            input.input.reset_to_start();
            take(child_direct_block as usize).parse_next(input)?;

            let direct_data = direct_block_read(input, fractal_heap, size, walk)?;
            block_data.attributes.extend(direct_data.attributes);
            block_data.directories.extend(direct_data.directories);

            input.reset(&cp);
        }
    }

    // Process indirect blocks
    for row in table.direct_rows..table.direct_rows + indirect_rows {
        let child_rows = table.child_rows(row);
        // A row of blocks too small to hold a row of their own: a table no
        // heap of indirect blocks can have. (A child always has fewer rows
        // than its parent: `child_rows` is `row - log2(width)`.)
        if child_rows == 0 {
            return Err(invalid_data("fractal heap child rows"));
        }
        for _ in 0..table.width {
            let child_indirect_block = varint_size(size_of_offsets).parse_next(input)?;

            log::info!("Processing indirect block at {child_indirect_block:#x}");

            if input.state.is_address_valid(child_indirect_block) {
                walk.first_read(child_indirect_block)?;
                let cp = input.checkpoint();

                input.input.reset_to_start();
                take(child_indirect_block as usize).parse_next(input)?;

                let indirect_data =
                    indirect_block_read(input, fractal_heap, table, child_rows, false, walk)?;
                block_data.attributes.extend(indirect_data.attributes);
                block_data.directories.extend(indirect_data.directories);

                input.reset(&cp);
            }
        }
    }

    Ok(block_data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heap(bits: u16, max_direct: u64, max_object: u32) -> FractalHeap {
        FractalHeap {
            maximum_heap_size: bits,
            maximum_direct_block_size: max_direct,
            maximum_size: max_object,
            ..FractalHeap::default()
        }
    }

    #[test]
    fn heap_id_fields_are_sized_as_hdf5_sizes_them() {
        // netCDF4's attribute heaps: 40 bits, 64 KiB blocks, 4 KiB objects.
        assert_eq!(heap_id_sizes(&heap(40, 65536, 4096)), (5, 2));
        // A size of bits that is no whole byte rounds up.
        assert_eq!(heap_id_sizes(&heap(33, 65536, 4096)), (5, 2));
        // Objects of at most 255 bytes: their length in one byte.
        assert_eq!(heap_id_sizes(&heap(32, 65536, 255)), (4, 1));
        // Objects as large as the blocks or larger: the blocks' size.
        assert_eq!(heap_id_sizes(&heap(32, 512, 1 << 20)), (4, 2));
        assert_eq!(heap_id_sizes(&heap(32, 256, 1 << 20)), (4, 1));
    }

    /// A link message of `flags`, its optional fields given, then the name
    /// and `rest`.
    fn link(flags: u8, optional: &[u8], name: &[u8], rest: &[u8]) -> Vec<u8> {
        let mut message = vec![1, flags];
        message.extend_from_slice(optional);
        let size = 1 << (flags & 0x03);
        message.extend_from_slice(&(name.len() as u64).to_le_bytes()[..size]);
        message.extend_from_slice(name);
        message.extend_from_slice(rest);
        message
    }

    fn child(message: &[u8]) -> Option<(String, u64)> {
        link_message(message, 8)
            .unwrap()
            .map(|entry| (entry.name, entry.address))
    }

    #[test]
    fn a_hard_link_is_a_child() {
        let address = 0x1234u64.to_le_bytes();
        // netCDF4's links: a creation order, a 1-byte name length.
        let message = link(0x04, &[7; 8], b"Data.IR", &address);
        assert_eq!(child(&message), Some(("Data.IR".into(), 0x1234)));
        // Every optional field: a hard link type, then the creation order,
        // then UTF-8, and a 2-byte name length.
        let mut optional = vec![0];
        optional.extend_from_slice(&[7; 8]);
        optional.push(1);
        let name = "é".repeat(150);
        let message = link(0x1d, &optional, name.as_bytes(), &address);
        assert_eq!(child(&message), Some((name, 0x1234)));
        // None of them, a 4-byte then an 8-byte name length.
        let message = link(0x02, &[], b"x", &address);
        assert_eq!(child(&message), Some(("x".into(), 0x1234)));
        let message = link(0x03, &[], b"x", &address);
        assert_eq!(child(&message), Some(("x".into(), 0x1234)));
        // An ASCII name that is not UTF-8, as libhdf5 takes it.
        let message = link(0x00, &[], b"caf\xe9", &address);
        assert_eq!(child(&message), Some(("caf\u{fffd}".into(), 0x1234)));
    }

    #[test]
    fn soft_and_external_links_are_no_children() {
        let soft = link(0x08, &[1], b"alias", b"\x05\x00/Data");
        assert_eq!(child(&soft), None);
        let external = link(0x08, &[64], b"other", b"\x04\x00\x00f\x00/");
        assert_eq!(child(&external), None);
        let user_defined = link(0x08, &[200], b"mine", b"\x01\x00?");
        assert_eq!(child(&user_defined), None);
        let empty = link(0x08, &[200], b"mine", b"\x00\x00");
        assert_eq!(child(&empty), None);
        // The shortest values libhdf5 takes: a 1-byte path, a 3-byte
        // external value (flags, then two empty strings).
        let shortest = link(0x08, &[1], b"alias", b"\x01\x00/");
        assert_eq!(child(&shortest), None);
        let shortest = link(0x08, &[64], b"other", b"\x03\x00\x00\x00\x00");
        assert_eq!(child(&shortest), None);
        // A soft link's value has a 2-byte length.
        let mut target = 300u16.to_le_bytes().to_vec();
        target.extend_from_slice(&[b'/'; 300]);
        let long = link(0x08, &[1], b"alias", &target);
        assert_eq!(child(&long), None);
    }

    #[test]
    fn a_malformed_link_message_is_refused() {
        let address = 0x1234u64.to_le_bytes();
        let good = link(0x04, &[7; 8], b"Data.IR", &address);
        let damages: [(&str, Vec<u8>); 15] = [
            ("one byte short", good[..good.len() - 1].to_vec()),
            ("one byte more", [&good[..], &[0]].concat()),
            ("version 2", [&[2], &good[1..]].concat()),
            ("reserved flag 5", [&[1, 0x24], &good[2..]].concat()),
            ("reserved flag 6", [&[1, 0x44], &good[2..]].concat()),
            ("reserved flag 7", [&[1, 0x84], &good[2..]].concat()),
            ("an empty name", link(0x00, &[], b"", &address)),
            ("an empty soft link", link(0x08, &[1], b"x", b"\x00\x00")),
            (
                "a 2-byte external link",
                link(0x08, &[64], b"x", b"\x02\x00\x00f"),
            ),
            (
                "a soft link with a byte more",
                link(0x08, &[1], b"x", b"\x01\x00/!"),
            ),
            (
                "a name past the object",
                link(0x00, &[], b"x", &[])[..2].to_vec(),
            ),
            // Of a type between soft and external, its value as a soft one's.
            ("a link type of 2", link(0x08, &[2], b"x", b"\x01\x00x")),
            ("a character set of 2", link(0x10, &[2], b"x", &address)),
            (
                "an external link with a byte more",
                link(0x08, &[64], b"x", b"\x03\x00\x00\x00\x00!"),
            ),
            (
                "a soft link cut short",
                link(0x08, &[1], b"x", b"\x05\x00/Da"),
            ),
        ];
        for (what, message) in damages {
            assert!(link_message(&message, 8).is_err(), "{what}");
        }
        assert!(link_message(&good, 9).is_err(), "9-byte offsets");
        let error = link_message(&[&[1, 0x44], &good[2..]].concat(), 8).unwrap_err();
        assert!(
            format!("{error:?}").contains("link message flags"),
            "{error:?}"
        );
    }
}
