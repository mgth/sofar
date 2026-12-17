//! A chunked, deflated and shuffled four-dimensional dataset, as netCDF4
//! writes a `MultiSpeakerBRIR` (`Data.IR` is `[M][R][E][N]`).
//!
//! The fixture is 6 × 2 × 3 × 1000 doubles in chunks of 1 × 1 × 1 × 300:
//! 144 chunks, so the version 1 B-tree has an inner node, and the last chunk
//! of every row is an edge chunk. Every element is its own row-major index,
//! so a wrong stride, offset, unshuffle or edge handling shows up as a value.

use sofar::hdf;

const FIXTURE: &[u8] = include_bytes!("data/chunked_multispeaker_brir.sofa");

fn doubles(parsed: &hdf::ParsedHdf<'_>, name: &str) -> Vec<f64> {
    let object = parsed.get_child(name).expect("listed").expect("read");
    let (values, rest) = object.data.as_chunks::<8>();
    assert!(rest.is_empty(), "{name}");
    values.iter().map(|b| f64::from_le_bytes(*b)).collect()
}

#[test]
fn chunked_four_dimensional_dataset_reads_every_element() {
    let parsed = hdf::parse_with_children(FIXTURE).expect("parse");
    let (m, r, e, n) = (6usize, 2usize, 3usize, 1000usize);

    let ir = doubles(&parsed, "Data.IR");
    assert_eq!(ir.len(), m * r * e * n);
    for (i, &v) in ir.iter().enumerate() {
        assert_eq!(v, i as f64, "element {i}");
    }

    // The small chunked datasets came through the same reader.
    assert_eq!(doubles(&parsed, "EmitterPosition").len(), e * 3);
    assert_eq!(doubles(&parsed, "ListenerView").len(), m * 3);
    assert_eq!(doubles(&parsed, "Data.Delay").len(), r * e);
    assert_eq!(doubles(&parsed, "Data.SamplingRate"), [48000.0]);
}
