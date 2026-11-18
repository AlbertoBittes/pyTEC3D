"""A reader of VTK XML unstructured grids (.vtu) in numpy - the mesh format of the pyTEC3D models up to 0.5, read
without VTK for the conversion to MFEM meshes (convert.py).

Supported: ascii and inline binary (base64) data arrays, uncompressed or zlib compressed (vtkZLibDataCompressor),
UInt32 or UInt64 headers; appended data (raw or base64). Points, cells (connectivity, offsets, types), point, cell and
field data.
"""

from __future__ import annotations

import base64
import struct
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_TYPES = {"Int8": np.int8, "UInt8": np.uint8, "Int16": np.int16, "UInt16": np.uint16, "Int32": np.int32,
          "UInt32": np.uint32, "Int64": np.int64, "UInt64": np.uint64, "Float32": np.float32, "Float64": np.float64,
          "String": np.uint8}


@dataclass
class UnstructuredGrid:
    points: np.ndarray                     # (n, 3)
    connectivity: np.ndarray
    offsets: np.ndarray                    # end offsets (VTK)
    types: np.ndarray                      # VTK cell types
    point_data: dict[str, np.ndarray] = field(default_factory=dict)
    cell_data: dict[str, np.ndarray] = field(default_factory=dict)
    field_data: dict[str, np.ndarray] = field(default_factory=dict)

    def cell(self, i: int) -> np.ndarray:
        start = self.offsets[i - 1] if i else 0
        return self.connectivity[start:self.offsets[i]]


class _Decoder:
    def __init__(self, root: ET.Element, appended: bytes | None, appended_encoding: str | None):
        self.compressed = root.get("compressor") == "vtkZLibDataCompressor"
        self.header = np.uint64 if root.get("header_type") == "UInt64" else np.uint32
        self.little = root.get("byte_order", "LittleEndian") == "LittleEndian"
        self.appended, self.appended_encoding = appended, appended_encoding

    def _blocks(self, raw: bytes, b64: bool) -> bytes:
        hsize = np.dtype(self.header).itemsize
        if not self.compressed:
            if b64:
                data = base64.b64decode(raw)
                n = int(np.frombuffer(data[:hsize], self.header)[0])
                return data[hsize:hsize + n]
            n = int(np.frombuffer(raw[:hsize], self.header)[0])
            return raw[hsize:hsize + n]
        # compressed: header [nblocks, block size, last block size, compressed sizes...]
        if b64:
            first = base64.b64decode(raw[: 4 * ((3 * hsize + 2) // 3) + 4])
            nb = int(np.frombuffer(first[:hsize], self.header)[0])
            hlen = (3 + nb) * hsize
            hchars = 4 * ((hlen + 2) // 3)
            head = np.frombuffer(base64.b64decode(raw[:hchars])[:hlen], self.header)
            body = base64.b64decode(raw[hchars:])
        else:
            nb = int(np.frombuffer(raw[:hsize], self.header)[0])
            hlen = (3 + nb) * hsize
            head = np.frombuffer(raw[:hlen], self.header)
            body = raw[hlen:]
        sizes = head[3:3 + nb].astype(np.int64)
        out, pos = [], 0
        for s in sizes:
            out.append(zlib.decompress(body[pos:pos + s]))
            pos += s
        return b"".join(out)

    def array(self, el: ET.Element) -> np.ndarray:
        dtype = np.dtype(_TYPES[el.get("type")]).newbyteorder("<" if self.little else ">")
        ncomp = int(el.get("NumberOfComponents", "1"))
        fmt = el.get("format", "ascii")
        if fmt == "ascii":
            values = np.array((el.text or "").split(), dtype=dtype)
        elif fmt == "binary":
            values = np.frombuffer(self._blocks((el.text or "").strip().encode(), True), dtype)
        elif fmt == "appended":
            offset = int(el.get("offset"))
            if self.appended_encoding == "base64":
                values = np.frombuffer(self._blocks(self.appended[offset:].split(b"=")[0] + b"==", True), dtype)
            else:
                values = np.frombuffer(self._blocks(self.appended[offset:], False), dtype)
        else:
            raise ValueError(f"unknown data array format {fmt}")
        values = values.astype(dtype.newbyteorder("="))
        return values.reshape(-1, ncomp) if ncomp > 1 else values


def read(path: str | Path) -> UnstructuredGrid:
    text = Path(path).read_bytes()
    appended, encoding = None, None
    marker = text.find(b"<AppendedData")
    if marker >= 0:
        start = text.index(b"_", text.index(b">", marker)) + 1
        end = text.rindex(b"</AppendedData>")
        appended = text[start:end].rstrip()
        encoding = "base64" if b'encoding="base64"' in text[marker:start] else "raw"
        text = text[:marker] + b"</VTKFile>"
    root = ET.fromstring(text)
    dec = _Decoder(root, appended, encoding)
    grid = root.find("UnstructuredGrid")
    piece = grid.find("Piece")

    def arrays(node: ET.Element | None) -> dict[str, np.ndarray]:
        return {} if node is None else {a.get("Name"): dec.array(a) for a in node if a.tag in ("DataArray", "Array")}

    pts = dec.array(piece.find("Points").find("DataArray")).reshape(-1, 3).astype(float)
    cells = {a.get("Name"): dec.array(a) for a in piece.find("Cells")}
    return UnstructuredGrid(pts, cells["connectivity"].astype(np.int64), cells["offsets"].astype(np.int64),
                            cells["types"].astype(np.int64), arrays(piece.find("PointData")),
                            arrays(piece.find("CellData")), arrays(grid.find("FieldData")))
