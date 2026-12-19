#!/usr/bin/env python3
"""Regenerate the fractal heap fixtures beside this script.

Both are sofasonix_netcdf4.sofa with string attributes added to its root
group, enough for the fractal heap that stores the root's attributes to grow
from one direct block to a root indirect block of several rows: the layout
of the IRCAM LISTEN sets, whose License and Comment sit past the heap's first
row.

- multirow_attributes.sofa: 64 attributes of about 200 bytes.
- full_block_attributes.sofa: 21 attributes, 9 of 300 bytes then 12 of 306,
  sized so that objects fill a direct block past the heap's first row to its
  last byte, with no room left for the zero that ends a block's objects.
- rewritten_attributes.sofa: the 64 of multirow_attributes.sofa, then
  Extra040 set again to 150 bytes and Extra063 to "short", and Extra010
  deleted. libhdf5 rewrites an attribute by deleting it and writing the new
  one into free space: the old bytes stay, whole or in part, between live
  objects or in a later block than the new ones.
- many_attributes.sofa: 600 short attributes, more than an attribute name
  index of 512-byte nodes holds in two levels (569 records), so its
  B-tree has three.

Requires Python's standard library and a shared HDF5 >= 1.10 library pair
(libhdf5 and libhdf5_hl; the Debian libhdf5_serial names also work).
Neither h5py nor netCDF4 is needed. Run from anywhere:

    python3 tests/data/gen_multirow_attributes.py
"""

import ctypes as C
from ctypes.util import find_library
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
BASE = HERE / "sofasonix_netcdf4.sofa"


def libraries():
    for name in ("hdf5", "hdf5_serial"):
        core, high = find_library(name), find_library(name + "_hl")
        if core and high:
            return C.CDLL(core), C.CDLL(high)
    raise RuntimeError("install shared libhdf5 and libhdf5_hl to regenerate the fixture")


def checked(result, function, _args):
    if result < 0:
        raise RuntimeError(f"{function.__name__} failed")
    return result


def bind(lib, name, result, *args):
    function = getattr(lib, name)
    function.restype = result
    function.argtypes = args
    function.errcheck = checked
    return function


def multirow(count=64):
    """`count` attributes of about 200 deterministic bytes."""
    for i in range(count):
        words = " ".join(f"word{(i * 7 + j) % 97:02d}" for j in range(28))
        yield f"Extra{i:03d}", f"Extra attribute {i:03d}: {words}."


def full_block():
    """9 attributes of 300 bytes, then 12 of 306."""
    for i in range(21):
        yield f"X{i:04d}", (f"v{i:04d}" * 100)[:300 if i < 9 else 306]


def rewritten():
    """multirow(), then two set again, shorter, and one deleted (None)."""
    yield from multirow()
    yield "Extra040", "y" * 150
    yield "Extra063", "short"
    yield "Extra010", None


def many():
    """600 short attributes."""
    for i in range(600):
        yield f"M{i:03d}", f"value {i}"


OUTPUTS = {
    "multirow_attributes.sofa": multirow,
    "full_block_attributes.sofa": full_block,
    "rewritten_attributes.sofa": rewritten,
    "many_attributes.sofa": many,
}


def main():
    hdf, high = libraries()
    version = (C.c_uint(), C.c_uint(), C.c_uint())
    bind(hdf, "H5get_libversion", C.c_int, *([C.POINTER(C.c_uint)] * 3))(
        *(C.byref(part) for part in version))
    version = tuple(part.value for part in version)
    if version < (1, 10, 0):
        raise RuntimeError(f"HDF5 >= 1.10 is required; found {'.'.join(map(str, version))}")
    hid = C.c_int64
    bind(hdf, "H5open", C.c_int)()
    file_open = bind(hdf, "H5Fopen", hid, C.c_char_p, C.c_uint, hid)
    file_close = bind(hdf, "H5Fclose", C.c_int, hid)
    set_string = bind(high, "H5LTset_attribute_string", C.c_int,
                      hid, C.c_char_p, C.c_char_p, C.c_char_p)
    delete = bind(hdf, "H5Adelete", C.c_int, hid, C.c_char_p)

    rdwr, default = 0x0001, 0
    for name, attributes in OUTPUTS.items():
        out = HERE / name
        shutil.copyfile(BASE, out)
        handle = file_open(str(out).encode(), rdwr, default)
        try:
            for key, text in attributes():
                if text is None:
                    delete(handle, key.encode())
                else:
                    set_string(handle, b"/", key.encode(), text.encode())
        finally:
            file_close(handle)
        print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
