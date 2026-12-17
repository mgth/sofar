use super::helpers::invalid_data;
pub(crate) use super::{
    data_object::{DataLayout, DataSpace, MAX_DATASET_BYTES},
    helpers::varint_size,
    parser::Input,
};

use std::borrow::Cow;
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

/// Supported filters actually applied to one chunk.
struct ChunkEncoding {
    shuffled: bool,
    deflated: bool,
    checksummed: bool,
}

impl ChunkEncoding {
    /// Recognize optional shuffle, deflate, and Fletcher32 in write order, skipping masked filters.
    fn from_pipeline(pipeline: &[u16], mask: u32) -> Option<Self> {
        const DEFLATE: u16 = 1;
        const SHUFFLE: u16 = 2;
        const FLETCHER32: u16 = 3;

        let mut active = pipeline
            .iter()
            .enumerate()
            .filter_map(|(index, &id)| (mask & (1 << index) == 0).then_some(id))
            .peekable();

        let shuffled = active.next_if_eq(&SHUFFLE).is_some();
        let deflated = active.next_if_eq(&DEFLATE).is_some();
        let checksummed = active.next_if_eq(&FLETCHER32).is_some();

        active.next().is_none().then_some(Self {
            shuffled,
            deflated,
            checksummed,
        })
    }
}

/// Verify and strip the Fletcher32 trailer. HDF5 sums big-endian words,
/// padding an odd final byte with a zero low byte.
fn verify_fletcher32(chunk: &[u8]) -> ModalResult<&[u8]> {
    let (data, trailer) = chunk
        .split_last_chunk::<4>()
        .ok_or_else(|| invalid_data("truncated Fletcher32 checksum"))?;
    let fold = |sum: u32| (sum & 0xffff) + (sum >> 16);
    let mut sum1 = 0;
    let mut sum2 = 0;

    for pair in data.chunks(2) {
        let word = u16::from_be_bytes([pair[0], pair.get(1).copied().unwrap_or(0)]);
        sum1 = fold(sum1 + u32::from(word));
        sum2 = fold(sum2 + sum1);
    }

    let expected = ((sum2 << 16) | sum1).to_le_bytes();
    let [a, b, c, d] = *trailer;

    // Older HDF5 writers swapped the bytes within each 16-bit sum.
    if expected != *trailer && expected != [b, a, d, c] {
        return Err(invalid_data("Fletcher32 checksum mismatch"));
    }

    Ok(data)
}

/// Header of a v1 raw-data chunk index node. Only level zero points to chunks.
struct ChunkNode {
    level: u8,
    entries: u16,
}

impl ChunkNode {
    /// Read the node header and leave the cursor at its first key.
    fn read(input: &mut Input) -> ModalResult<Self> {
        literal(TREE_SIGNATURE).parse_next(input)?;
        le_u8
            .verify(|&kind| kind == 1)
            .context(StrContext::Label("raw-data chunk B-tree node type"))
            .parse_next(input)?;

        let level = le_u8.parse_next(input)?;
        let entries = le_u16
            .verify(|e| *e <= 0x1000)
            .context(StrContext::Label("Tree entries used"))
            .context(StrContext::Expected("<= 0x1000".into()))
            .parse_next(input)?;

        // The parent indexes every child; there is no need to follow sibling links.
        take(2 * usize::from(input.state.size_of_offsets())).parse_next(input)?;

        Ok(Self { level, entries })
    }

    /// Walk child pointers iteratively, visiting each leaf's records once.
    /// Internal keys delimit subtrees; their sizes and filter masks are not chunk metadata.
    ///
    /// No more than `entries_left` entries are read over every node. Nodes
    /// may overlap in the file, each claiming 4096 entries a few bytes apart,
    /// so reading a node once does not bound the entries read.
    fn visit_leaves(
        mut self,
        input: &mut Input,
        rank: usize,
        mut entries_left: u64,
        mut visit: impl FnMut(&mut Input, u16) -> ModalResult<()>,
    ) -> ModalResult<()> {
        let key_size = 2 * size_of::<u32>() + (rank + 1) * size_of::<u64>();
        let mut pending = Vec::new();
        let mut seen = HashSet::new();

        loop {
            entries_left = entries_left
                .checked_sub(u64::from(self.entries))
                .ok_or_else(|| invalid_data("chunk-index entry count"))?;

            if self.level == 0 {
                visit(input, self.entries)?;
            } else {
                for _ in 0..self.entries {
                    take(key_size).parse_next(input)?;
                    let addr = child_address
                        .verify(|addr| seen.insert(*addr))
                        .context(StrContext::Label("repeated chunk-index node"))
                        .parse_next(input)?;

                    pending.push((addr, self.level - 1));
                }
            }

            let Some((address, expected_level)) = pending.pop() else {
                return Ok(());
            };

            input.input.reset_to_start();
            take(address).parse_next(input)?;

            self = Self::read
                .verify(|node| node.level == expected_level)
                .context(StrContext::Label("chunk-index child level"))
                .parse_next(input)?;
        }
    }
}

/// Read a chunk or subtree address within this file.
fn child_address(input: &mut Input) -> ModalResult<usize> {
    let valid = 1..input.state.end_of_file_address();

    varint_size(input.state.size_of_offsets())
        .verify(|address| valid.contains(address))
        .try_map(usize::try_from)
        .context(StrContext::Label("chunk-index child address"))
        .parse_next(input)
}

/// Largest single chunk accepted once its filters are undone, bytes.
const MAX_CHUNK_BYTES: u64 = 0x1000_0000;

/// Highest level accepted for the root of a chunk index (a leaf-only index is
/// level 0).
const MAX_TREE_DEPTH: u8 = 8;

/// What a walk may unfilter beyond the rows it reads, bytes: room for a chunk
/// larger than its dataset, as a dataset with an unlimited dimension has
/// while it is still short. A dataset whose chunks overhang it by more than
/// this in all is refused: unfiltering it whole for the little kept of each
/// chunk is the cost this bounds.
const OVERHANG_ALLOWANCE: u64 = 0x400_0000;

/// The shape of a chunked dataset and of its chunks.
struct Geometry {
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
    /// The rows of the first dimension read, `lo..hi`; every other dimension
    /// is read whole.
    lo: u64,
    hi: u64,
}

impl Geometry {
    /// Check the layout against the dataspace: one chunk extent per dimension,
    /// then the element size. `first` and `count` pick the rows read.
    fn new(
        data_space: &DataSpace,
        data_layout: &DataLayout,
        first: u64,
        count: u64,
    ) -> ModalResult<Self> {
        let rank = data_space.dimensionality as usize;

        if rank == 0 || rank > data_space.dimension_size.len() || rank >= data_layout.len() {
            return Err(invalid_data("chunk index dimensionality"));
        }

        let chunk: Vec<u64> = data_layout[..rank].iter().map(|&c| u64::from(c)).collect();
        let size = u64::from(data_layout[rank]);
        let elements = chunk
            .iter()
            .try_fold(1u64, |n, &c| n.checked_mul(c))
            .unwrap_or(0);

        info!("Tree elements: {elements}, size: {size}");

        if elements == 0
            || size == 0
            || size > 0x10
            || elements
                .checked_mul(size)
                .is_none_or(|bytes| bytes > MAX_CHUNK_BYTES)
        {
            return Err(invalid_data("chunk element count or size"));
        }

        let dataset = data_space.dimension_size[..rank].to_vec();
        let mut stride = vec![1u64; rank];

        for d in (0..rank - 1).rev() {
            stride[d] = stride[d + 1].saturating_mul(dataset[d + 1]);
        }

        let hi = first
            .checked_add(count)
            .filter(|&hi| hi <= dataset[0])
            .ok_or_else(|| invalid_data("chunked dataset rows"))?;

        Ok(Self {
            chunk,
            dataset,
            stride,
            size,
            elements,
            lo: first,
            hi,
        })
    }

    fn rank(&self) -> usize {
        self.chunk.len()
    }

    /// Elements of dimension `d` read: `lo..hi` of the first, all of the others.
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
        self.grid(0..self.rank())
            .saturating_mul(u64::from(MAX_TREE_DEPTH) + 1)
    }

    /// Chunks of the dataset's grid across `dimensions`.
    fn grid(&self, dimensions: std::ops::Range<usize>) -> u64 {
        dimensions.fold(1u64, |n, d| {
            n.saturating_mul(self.dataset[d].div_ceil(self.chunk[d]))
        })
    }

    /// How many chunks of the dataset's grid hold any of the rows read: the
    /// most a well-formed index lists for them.
    fn chunks_holding_rows(&self) -> u64 {
        if self.hi <= self.lo {
            return 0;
        }

        let rows = (self.hi - 1) / self.chunk[0] - self.lo / self.chunk[0] + 1;

        rows.saturating_mul(self.grid(1..self.rank()))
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

        (1..self.rank())
            .fold(rows, |n, d| {
                n.saturating_mul(whole(self.dataset[d], self.chunk[d]))
            })
            .saturating_mul(self.size)
            .saturating_add(OVERHANG_ALLOWANCE)
    }

    /// Bytes of the rows read, if they may be read into memory.
    fn data_len(&self) -> ModalResult<usize> {
        (self.hi - self.lo)
            .checked_mul(self.stride[0])
            .and_then(|elements| elements.checked_mul(self.size))
            .filter(|&bytes| bytes <= MAX_DATASET_BYTES)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| invalid_data("chunked dataset byte length"))
    }
}

/// Read rows `first..first + count` of the first dimension of a chunked
/// dataset, undoing the active filters of the chunks that hold them and
/// placing in-bounds elements at their dataspace coordinates. Chunks holding
/// none of those rows are neither read nor unfiltered. The whole dataset is
/// `first = 0`, `count` = its first extent.
///
/// The node addresses, the level a node declares and the chunk extent come
/// from the file, so the walk is bounded whatever they claim: beyond each node
/// being read once, one level below its parent, it reads no more entries than
/// the dataset's chunk grid holds, and unfilters no more chunks or bytes than
/// the rows read hold. Without the last two, a chunk declared far larger than
/// its dataset is unfiltered whole for the few elements kept of it, once per
/// leaf entry: hundreds of MB inflated per 56 bytes of index.
///
/// The dataset may have up to four dimensions, what a `MultiSpeakerBRIR`
/// written by netCDF4 needs: its `Data.IR` is `[M][R][E][N]`, chunked,
/// deflated and shuffled, hundreds of MB.
pub(crate) fn tree(
    data_space: &DataSpace,
    data_layout: &DataLayout,
    filters: &[u16],
    first: u64,
    count: u64,
) -> impl FnMut(&mut Input) -> ModalResult<Vec<u8>> {
    move |input| {
        let geometry = Geometry::new(data_space, data_layout, first, count)?;
        let rank = geometry.rank();
        let mut data = vec![0; geometry.data_len()?];

        // No rows: nothing to read, wherever `first` falls in a chunk.
        if count == 0 {
            return Ok(data);
        }

        let root = ChunkNode::read
            .verify(|root| root.level <= MAX_TREE_DEPTH)
            .context(StrContext::Label("chunk-index depth"))
            .parse_next(input)?;
        let mut chunks_left = geometry.chunks_holding_rows();
        let mut bytes_left = geometry.bytes_holding_rows();

        root.visit_leaves(input, rank, geometry.entries(), |input, entries| {
            // The trailing boundary key has no child chunk or filters to decode.
            for _ in 0..entries {
                let size_of_chunk = le_u32.parse_next(input)?;
                let encoding = le_u32
                    .verify_map(|mask| ChunkEncoding::from_pipeline(filters, mask))
                    .context(StrContext::Label("unsupported TREE chunk filters"))
                    .parse_next(input)?;

                let start: Vec<u64> = repeat(rank, le_u64).parse_next(input)?;
                info!("start {start:#?}");

                le_u64
                    .verify(|&offset| offset == 0)
                    .context(StrContext::Label("chunk byte offset within element"))
                    .parse_next(input)?;

                let child_pointer = child_address(input)?;

                if !geometry.holds_rows(&start) {
                    continue;
                }

                chunks_left = chunks_left
                    .checked_sub(1)
                    .ok_or_else(|| invalid_data("chunk-index chunk count"))?;
                bytes_left = bytes_left
                    .checked_sub(geometry.elements * geometry.size)
                    .ok_or_else(|| invalid_data("chunk-index unfiltered bytes"))?;

                info!(" data at {child_pointer:#x} len {size_of_chunk}");

                let cp = input.checkpoint();
                input.input.reset_to_start();

                let _skip = take(child_pointer).parse_next(input)?;
                read_chunk(
                    input,
                    &geometry,
                    &mut data,
                    size_of_chunk,
                    &encoding,
                    &start,
                )?;

                input.reset(&cp);
            }

            Ok(())
        })?;

        Ok(data)
    }
}

/// Undo the filters of the chunk at the cursor and scatter its elements into
/// `data` from `start`, dropping whatever lies outside the rows read or beyond
/// the dataset: the edge chunks of a dataset whose extent is not a multiple of
/// the chunk.
fn read_chunk(
    input: &mut Input,
    g: &Geometry,
    data: &mut [u8],
    size_of_chunk: u32,
    encoding: &ChunkEncoding,
    start: &[u64],
) -> ModalResult<()> {
    let chunk = take(size_of_chunk).parse_next(input)?;
    let chunk = if encoding.checksummed {
        verify_fletcher32(chunk)?
    } else {
        chunk
    };
    let olen = (g.elements * g.size) as usize;

    let output = if encoding.deflated {
        let inflated = decompress_to_vec_zlib_with_limit(chunk, olen)
            .map_err(|_| invalid_data("deflated chunk data"))?;
        Cow::Owned(inflated)
    } else {
        Cow::Borrowed(chunk)
    };

    if output.len() != olen {
        return Err(invalid_data("decoded chunk length"));
    }

    let last = g.rank() - 1;
    let run_len = g.chunk[last];
    let runs = g.elements / run_len;
    // Elements of a run along the innermost dimension that are read:
    // `begin..end`.
    let (lo_last, hi_last) = g.window(last);
    let begin = lo_last.saturating_sub(start[last]).min(run_len);
    let end = hi_last.saturating_sub(start[last]).min(run_len);
    let size = g.size as usize;
    let elements = g.elements as usize;

    'runs: for run in 0..runs {
        // Row-major position of the run over the outer dimensions, within
        // what is read.
        let mut rest = run;
        let mut base = 0u64;

        for d in (0..last).rev() {
            let x = start[d].saturating_add(rest % g.chunk[d]);
            rest /= g.chunk[d];

            let (lo, hi) = g.window(d);

            if x < lo || x >= hi {
                continue 'runs;
            }

            base = base.saturating_add((x - lo).saturating_mul(g.stride[d]));
        }

        let first = (run * run_len) as usize;

        for k in begin..end {
            let e = first + k as usize;
            // `begin` puts `start[last] + k` at or past `lo_last`.
            let at = base.saturating_add(start[last].saturating_add(k).saturating_sub(lo_last));
            let Some(dst) = usize::try_from(at).ok().and_then(|a| a.checked_mul(size)) else {
                break;
            };
            let Some(element) = data.get_mut(dst..dst.saturating_add(size)) else {
                break;
            };

            if encoding.shuffled {
                for (b, byte) in element.iter_mut().enumerate() {
                    *byte = output[b * elements + e];
                }
            } else {
                element.copy_from_slice(&output[e * size..e * size + size]);
            }
        }
    }

    Ok(())
}
