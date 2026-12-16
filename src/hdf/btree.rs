pub(crate) use super::{
    data_object::{DataLayout, DataSpace, MAX_DATASET_BYTES},
    helpers::varint_size,
    parser::Input,
};

use std::collections::HashSet;

use miniz_oxide::inflate::decompress_to_vec_zlib_with_limit;
use winnow::ModalResult;
use winnow::Parser;
use winnow::binary::{le_u8, le_u16, le_u32, le_u64};
use winnow::combinator::repeat;
use winnow::error::StrContext;
use winnow::stream::Stream;
use winnow::token::{literal, take};

use log::info;

/// ASCII C format:                 [   T,    R,    E,    E]
pub const TREE_SIGNATURE: [u8; 4] = [0x54, 0x52, 0x45, 0x45];

/// Filter identifiers of the HDF5 filter pipeline (spec, "Filter Pipeline
/// Message").
const FILTER_DEFLATE: u16 = 1;
const FILTER_SHUFFLE: u16 = 2;

/// Highest level accepted for the root of a chunk B-tree (a leaf-only tree
/// is level 0).
const MAX_TREE_DEPTH: u8 = 8;

/// What a walk may unfilter beyond the rows it reads, bytes: room for a
/// chunk larger than its dataset, as a dataset with an unlimited dimension
/// has while it is still short. A dataset whose chunks overhang it by more
/// than this in all is refused: unfiltering it whole for the little kept of
/// each chunk is the cost this bounds.
const OVERHANG_ALLOWANCE: u64 = 0x400_0000;

/// What bounds one walk of a chunk B-tree, whatever the file claims.
///
/// The node addresses, the level a node declares and the chunk extent come
/// from the file. A node listed twice, or a node listing itself, would
/// otherwise be read once per reference: with up to 4096 entries a node and 8
/// levels, a file of a few kilobytes kept the reader busy for good. And a
/// chunk declared far larger than its dataset is unfiltered whole for the few
/// elements kept of it: 256 MB inflated per 56-byte leaf entry. So a node is
/// read once, a child sits exactly one level below its parent, no more chunks
/// are unfiltered than the rows read can hold, and the bytes unfiltered stay
/// in proportion to the bytes read.
struct Walk {
    /// Addresses of the nodes already read.
    nodes: HashSet<u64>,
    /// Chunks that may still be unfiltered.
    chunks_left: u64,
    /// Bytes that may still be unfiltered.
    bytes_left: u64,
    /// Entries that may still be read, over every node. Nodes may overlap in
    /// the file, each claiming 4096 entries a few bytes apart, so reading a
    /// node once does not bound the entries read.
    entries_left: u64,
}
/// Largest single chunk accepted once unfiltered, bytes.
const MAX_CHUNK_BYTES: u64 = 0x1000_0000;

/// What the chunk reader needs to know about the dataset.
struct Geometry {
    /// Rank of the dataset (1 to 4).
    dims: usize,
    /// Chunk extent per dimension, elements.
    chunk: Vec<u64>,
    /// Dataset extent per dimension, elements.
    dataset: Vec<u64>,
    /// Row-major dataset stride per dimension, elements.
    stride: Vec<u64>,
    /// Element size, bytes.
    size: u64,
    /// Elements per chunk.
    elements: u64,
    /// Whether the pipeline holds the deflate / shuffle filters.
    deflate: bool,
    shuffle: bool,
    /// The rows of the first dimension read, `lo..hi`; every other
    /// dimension is read whole.
    lo: u64,
    hi: u64,
}

impl Geometry {
    /// Elements of dimension `d` read: `lo..hi` of the first, all of the
    /// others.
    fn window(&self, d: usize) -> (u64, u64) {
        if d == 0 {
            (self.lo, self.hi)
        } else {
            (0, self.dataset[d])
        }
    }

    /// Whether the chunk at `start` holds any of the rows read.
    fn holds_rows(&self, start: &[u64]) -> bool {
        start[0] < self.hi && start[0].saturating_add(self.chunk[0]) > self.lo
    }

    /// The most entries a well-formed index holds: one a chunk of the
    /// dataset's grid in its leaves, and no more than that at each level above.
    fn entries(&self) -> u64 {
        (0..self.dims)
            .fold(1u64, |n, d| {
                n.saturating_mul(self.dataset[d].div_ceil(self.chunk[d]))
            })
            .saturating_mul(u64::from(MAX_TREE_DEPTH) + 1)
    }

    /// How many chunks of the dataset's grid hold any of the rows read: the
    /// most a well-formed index lists for them.
    fn chunks_holding_rows(&self) -> u64 {
        if self.hi <= self.lo {
            return 0;
        }
        let rows = (self.hi - 1) / self.chunk[0] - self.lo / self.chunk[0] + 1;
        (1..self.dims).fold(rows, |n, d| {
            n.saturating_mul(self.dataset[d].div_ceil(self.chunk[d]))
        })
    }

    /// The most bytes a well-formed index has unfiltered for the rows read.
    ///
    /// Where the chunk is no larger than the dataset in a dimension, the
    /// chunks holding the rows are whole in it: the extent rounded up to
    /// chunks. Where it is larger, a single chunk spans the dimension and only
    /// the dataset's extent is counted, so that what a chunk holds beyond its
    /// dataset comes out of [`OVERHANG_ALLOWANCE`] and nothing else.
    fn bytes_holding_rows(&self) -> u64 {
        if self.hi <= self.lo {
            return 0;
        }
        let whole = |extent: u64, chunk: u64| {
            if chunk <= extent {
                extent.div_ceil(chunk).saturating_mul(chunk)
            } else {
                extent
            }
        };
        let rows = if self.chunk[0] <= self.dataset[0] {
            (self.hi.div_ceil(self.chunk[0]) - self.lo / self.chunk[0])
                .saturating_mul(self.chunk[0])
        } else {
            self.dataset[0]
        };
        (1..self.dims)
            .fold(rows, |n, d| {
                n.saturating_mul(whole(self.dataset[d], self.chunk[d]))
            })
            .saturating_mul(self.size)
            .saturating_add(OVERHANG_ALLOWANCE)
    }
}

/// Read rows `first..first + count` of the first dimension of a chunked
/// dataset through its version 1 B-tree (node type 1), scattering the chunks
/// that hold them into a row-major buffer; chunks holding none of them are
/// neither read nor unfiltered. The whole dataset is `first = 0`, `count` =
/// its first extent.
///
/// Chunks pass through `filters`, the pipeline the object declared (deflate,
/// shuffle; nothing else is supported), the tree may have inner nodes, and
/// the dataset may have up to four dimensions — what a `MultiSpeakerBRIR`
/// written by netCDF4 needs (`Data.IR` is `[M][R][E][N]`, chunked, deflated
/// and shuffled, hundreds of MB).
pub(crate) fn tree(
    data_space: DataSpace,
    data_layout: DataLayout,
    filters: Vec<u16>,
    first: u64,
    count: u64,
) -> impl FnMut(&mut Input) -> ModalResult<Vec<u8>> {
    move |input| {
        let dims = data_space.dimensionality as usize;
        if dims == 0 || dims > data_space.dimension_size.len() || dims >= data_layout.len() {
            return Err(crate::hdf::helpers::invalid(
                input,
                "Tree dimensionality unsupported",
            ));
        }
        let chunk: Vec<u64> = data_layout[..dims].iter().map(|&c| c as u64).collect();
        let size = data_layout[dims] as u64;
        let elements = chunk
            .iter()
            .try_fold(1u64, |acc, &c| acc.checked_mul(c))
            .unwrap_or(0);
        if elements == 0
            || size == 0
            || size > 0x10
            || elements
                .checked_mul(size)
                .is_none_or(|b| b > MAX_CHUNK_BYTES)
        {
            return Err(crate::hdf::helpers::invalid(
                input,
                "Invalid tree elements or size",
            ));
        }
        let dataset: Vec<u64> = data_space.dimension_size[..dims].to_vec();
        let mut stride = vec![1u64; dims];
        for d in (0..dims.saturating_sub(1)).rev() {
            stride[d] = stride[d + 1].saturating_mul(dataset[d + 1]);
        }
        let hi = first
            .checked_add(count)
            .filter(|&hi| hi <= dataset[0])
            .ok_or_else(|| crate::hdf::helpers::invalid(input, "Tree rows beyond the dataset"))?;
        let data_len = count
            .checked_mul(stride[0])
            .and_then(|e| e.checked_mul(size))
            .filter(|&b| b <= MAX_DATASET_BYTES)
            .ok_or_else(|| {
                crate::hdf::helpers::invalid(input, "Tree data_len exceeds maximum allowed size")
            })?;
        let geometry = Geometry {
            dims,
            chunk,
            dataset,
            stride,
            size,
            elements,
            deflate: filters.contains(&FILTER_DEFLATE),
            shuffle: filters.contains(&FILTER_SHUFFLE),
            lo: first,
            hi,
        };
        info!(
            "Tree: {} dims, chunk {:?}, dataset {:?}, element size {}, filters {:?}, rows {}..{}",
            dims, geometry.chunk, geometry.dataset, size, filters, first, hi
        );

        // No rows: nothing to read, wherever `first` falls in a chunk.
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut data = vec![0u8; data_len as usize];
        let mut walk = Walk {
            nodes: HashSet::new(),
            chunks_left: geometry.chunks_holding_rows(),
            bytes_left: geometry.bytes_holding_rows(),
            entries_left: geometry.entries(),
        };
        read_node(input, &geometry, &mut data, None, &mut walk)?;
        Ok(data)
    }
}

/// One B-tree node at the current position: its keys and children, reading
/// chunks at the leaves and recursing into inner nodes.
///
/// `level` is the level the parent expects of this node, `None` for the
/// root, which declares its own.
fn read_node(
    input: &mut Input,
    geometry: &Geometry,
    data: &mut [u8],
    level: Option<u8>,
    walk: &mut Walk,
) -> ModalResult<()> {
    let size_of_offsets = input.state.size_of_offsets();

    let _signature = literal(TREE_SIGNATURE).parse_next(input)?;
    let _node_type = le_u8
        .verify(|t| *t == 1)
        .context(StrContext::Label("Tree node type"))
        .context(StrContext::Expected("1 (raw data chunks)".into()))
        .parse_next(input)?;
    let node_level = le_u8.parse_next(input)?;
    match level {
        None if node_level > MAX_TREE_DEPTH => {
            return Err(crate::hdf::helpers::invalid(
                input,
                "Tree deeper than supported",
            ));
        }
        Some(expected) if node_level != expected => {
            return Err(crate::hdf::helpers::invalid(
                input,
                "Tree node not one level below its parent",
            ));
        }
        _ => {}
    }
    let entries_used = le_u16
        .verify(|e| *e <= 0x1000)
        .context(StrContext::Label("Tree entries used"))
        .context(StrContext::Expected("<= 0x1000".into()))
        .parse_next(input)?;
    let _address_of_left_sibling = varint_size(size_of_offsets).parse_next(input)?;
    let _address_of_right_sibling = varint_size(size_of_offsets).parse_next(input)?;

    walk.entries_left = walk
        .entries_left
        .checked_sub(u64::from(entries_used))
        .ok_or_else(|| {
            crate::hdf::helpers::invalid(
                input,
                "Tree lists more entries than its dataset has chunks",
            )
        })?;
    for _ in 0..entries_used {
        // Key: chunk size on disk, filter mask, one offset per dimension
        // plus the (always zero) offset in the element-size dimension.
        let chunk_bytes = le_u32.parse_next(input)?;
        let filter_mask = le_u32
            .verify(|m| *m == 0)
            .context(StrContext::Label("TREE filter mask"))
            .context(StrContext::Expected(
                "all filters must be enabled (0)".into(),
            ))
            .parse_next(input)?;
        let start: Vec<u64> = repeat(geometry.dims, le_u64).parse_next(input)?;
        let _element_offset = le_u64.parse_next(input)?;
        let child = varint_size(size_of_offsets).parse_next(input)?;
        if !input.state.is_address_valid(child) {
            return Err(crate::hdf::helpers::invalid(
                input,
                "Invalid child pointer address",
            ));
        }
        let _ = filter_mask;

        let cp = input.checkpoint();
        input.input.reset_to_start();
        let _skip = take(child as usize).parse_next(input)?;
        if node_level > 0 {
            if !walk.nodes.insert(child) {
                return Err(crate::hdf::helpers::invalid(
                    input,
                    "Tree node listed twice",
                ));
            }
            read_node(input, geometry, data, Some(node_level - 1), walk)?;
        } else if geometry.holds_rows(&start) {
            walk.chunks_left = walk.chunks_left.checked_sub(1).ok_or_else(|| {
                crate::hdf::helpers::invalid(
                    input,
                    "Tree lists more chunks than the rows read hold",
                )
            })?;
            walk.bytes_left = walk
                .bytes_left
                .checked_sub(geometry.elements.saturating_mul(geometry.size))
                .ok_or_else(|| {
                    crate::hdf::helpers::invalid(
                        input,
                        "Tree unfilters more bytes than the rows read hold",
                    )
                })?;
            info!(" chunk at {child:#x} len {chunk_bytes} start {start:?}");
            read_chunk(input, geometry, data, chunk_bytes as usize, &start)?;
        }
        input.reset(&cp);
    }
    // The trailing key closes the last child; nothing in it is needed.
    let _trailing = take(4 + 4 + 8 * (geometry.dims + 1)).parse_next(input)?;
    Ok(())
}

/// One chunk at the current position: unfilter it and scatter its elements
/// into `data` at `start`, dropping whatever lies outside the rows read or
/// beyond the dataset (the edge chunks of a dataset whose extent is not a
/// multiple of the chunk).
fn read_chunk(
    input: &mut Input,
    g: &Geometry,
    data: &mut [u8],
    chunk_bytes: usize,
    start: &[u64],
) -> ModalResult<()> {
    let raw = take(chunk_bytes).parse_next(input)?;
    let olen = (g.elements * g.size) as usize;
    let inflated;
    let buf: &[u8] = if g.deflate {
        inflated = decompress_to_vec_zlib_with_limit(raw, olen)
            .map_err(|_err| crate::hdf::helpers::invalid(input, "Failed to inflate btree data"))?;
        &inflated
    } else {
        raw
    };
    if buf.len() != olen {
        return Err(crate::hdf::helpers::invalid(
            input,
            "Invalid tree chunk length",
        ));
    }

    let last = g.dims - 1;
    let run_len = g.chunk[last];
    let runs = g.elements / run_len;
    // Elements of the innermost dimension, within a run, that fall inside
    // what is read: `begin..end`.
    let (lo_last, hi_last) = g.window(last);
    let begin = lo_last.saturating_sub(start[last]).min(run_len);
    let end = hi_last.saturating_sub(start[last]).min(run_len);
    let size = g.size as usize;
    let elements = g.elements as usize;
    for run in 0..runs {
        // Multi-index of the run over the outer dimensions, row-major, as
        // an offset into what is read.
        let mut rem = run;
        let mut base = 0u64;
        let mut inside = true;
        for d in (0..last).rev() {
            let local = rem % g.chunk[d];
            rem /= g.chunk[d];
            let x = start[d].saturating_add(local);
            let (lo, hi) = g.window(d);
            if x < lo || x >= hi {
                inside = false;
                break;
            }
            base = base.saturating_add((x - lo).saturating_mul(g.stride[d]));
        }
        if !inside {
            continue;
        }
        let first = (run * run_len) as usize;
        for k in begin..end {
            let e = first + k as usize;
            // `begin` puts `start[last] + k` at or past `lo_last`.
            let at = base.saturating_add(start[last].saturating_add(k).saturating_sub(lo_last));
            let Some(dst) = usize::try_from(at).ok().and_then(|a| a.checked_mul(size)) else {
                break;
            };
            if dst.saturating_add(size) > data.len() {
                break;
            }
            if g.shuffle {
                for b in 0..size {
                    data[dst + b] = buf[b * elements + e];
                }
            } else {
                data[dst..dst + size].copy_from_slice(&buf[e * size..e * size + size]);
            }
        }
    }
    Ok(())
}
