"""Output for ParaView without a vtk dependency, and ParaView colormaps for matplotlib.

Legacy binary `.vtk` (`write_vtk`), or one zlib-compressed `.vti` per snapshot, where a
uniform region costs next to nothing on disk, and a `.pvd` collection carrying the
timestamps, so the sequence loads as one animation (`write_vti`, `write_pvd`).
"""

import json
import os
import struct
import zlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import numpy.typing as npt

BLOCK = 2**15  # bytes per zlib block, vtk's own default
LEVEL = 1  # zlib level: 1 packs a field nearly as well as 6 at twice the speed
THREADS = os.cpu_count()  # zlib releases the GIL, so the blocks pack in parallel
TYPES = {"float32": "Float32", "float64": "Float64", "uint8": "UInt8", "int32": "Int32"}


# ------------------------------------- vtk output ------------------------------------
def _compress(data: bytes) -> bytes:
    """One appended payload: the UInt64 block header, then the zlib blocks."""
    blocks = [data[i : i + BLOCK] for i in range(0, len(data), BLOCK)]
    with ThreadPoolExecutor(THREADS) as pool:
        packed = list(pool.map(lambda block: zlib.compress(block, LEVEL), blocks))
    # a zero last size tells vtk the final block is a full one
    last = len(blocks[-1]) if len(blocks[-1]) != BLOCK else 0
    header = struct.pack("<3Q", len(blocks), BLOCK, last)
    header += struct.pack(f"<{len(packed)}Q", *map(len, packed))
    return header + b"".join(packed)


def write_vti(
    path: Path,
    origin: Sequence[float],
    dx: Sequence[float],
    **fields: npt.NDArray,
) -> None:
    """Write nodal `fields` on the uniform grid with `origin` and spacing `dx` as `.vti`.

    Args:
        path: the file to write.
        origin: (3,) coordinates of node (0, 0, 0).
        dx: (3,) spacing per axis.
        fields: name to (nx, ny, nz) array, every dtype in `TYPES`, all one shape.
    """
    shape = next(iter(fields.values())).shape
    extent = " ".join(f"0 {n - 1}" for n in shape)
    arrays, payload = [], b""
    for name, field in fields.items():
        if field.shape != shape:
            raise ValueError(f"field {name} has shape {field.shape}, expected {shape}")
        arrays.append(
            f'<DataArray type="{TYPES[str(field.dtype)]}" Name="{name}" '
            f'format="appended" offset="{len(payload)}"/>'
        )
        # vtk runs x fastest, which is Fortran order for an (nx, ny, nz) array
        payload += _compress(np.asfortranarray(field).tobytes(order="F"))
    header = "\n".join(
        [
            '<?xml version="1.0"?>',
            '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" '
            'header_type="UInt64" compressor="vtkZLibDataCompressor">',
            f'<ImageData WholeExtent="{extent}" Origin="{" ".join(map(str, origin))}" '
            f'Spacing="{" ".join(map(str, dx))}">',
            f'<Piece Extent="{extent}">',
            f'<PointData Scalars="{next(iter(fields))}">',
            *arrays,
            "</PointData>",
            "</Piece>",
            "</ImageData>",
            '<AppendedData encoding="raw">',
            "_",
        ]
    )
    footer = "\n</AppendedData>\n</VTKFile>\n"
    path.write_bytes(header.encode() + payload + footer.encode())


def write_pvd(path: Path, files: Sequence[Path], times: Sequence[float]) -> None:
    """Write the collection `path` listing `files` (relative to it) at `times`."""
    if len(files) != len(times):
        raise ValueError(f"{len(files)} files for {len(times)} times")
    entries = [
        f'<DataSet timestep="{t}" file="{f.relative_to(path.parent)}"/>'
        for f, t in zip(files, times)
    ]
    path.write_text(
        "\n".join(
            [
                '<?xml version="1.0"?>',
                '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
                "<Collection>",
                *entries,
                "</Collection>",
                "</VTKFile>",
                "",
            ]
        )
    )


def write_vtk(
    path: Path,
    origin: Sequence[float],
    dx: Sequence[float],
    points: dict[str, npt.NDArray] | None = None,
    cells: dict[str, npt.NDArray] | None = None,
) -> None:
    """Write fields of a uniform grid as legacy binary VTK.

    Args:
        path: the `.vtk` file to write.
        origin: (3,) coordinates of point (0, 0, 0).
        dx: (3,) spacing per axis.
        points: name to (nx, ny, nz) scalar or (3, nx, ny, nz) vector field on the
            points, written as float32.
        cells: the same on the cells between the points (voxels), one less per axis.
    """
    points, cells = points or {}, cells or {}
    if points:
        dims = next(iter(points.values())).shape[-3:]
    else:
        dims = tuple(n + 1 for n in next(iter(cells.values())).shape[-3:])
    header = [
        "# vtk DataFile Version 3.0",
        "cuvox",
        "BINARY",
        "DATASET STRUCTURED_POINTS",
        f"DIMENSIONS {' '.join(map(str, dims))}",
        f"ORIGIN {' '.join(map(str, origin))}",
        f"SPACING {' '.join(map(str, dx))}",
    ]
    # the header, then the point and the cell fields
    with open(path, "wb") as file:
        file.write(("\n".join(header) + "\n").encode())
        for kind, fields, shape in (
            ("POINT", points, dims),
            ("CELL", cells, tuple(n - 1 for n in dims)),
        ):
            if fields:
                file.write(f"{kind}_DATA {int(np.prod(shape))}\n".encode())
            for name, field in fields.items():
                if field.shape[-3:] != shape or field.ndim not in (3, 4):
                    raise ValueError(
                        f"{kind.lower()} field {name} has shape {field.shape}, "
                        f"expected {shape} or (3, *{shape})"
                    )
                if field.ndim == 3:
                    file.write(
                        f"SCALARS {name} float 1\nLOOKUP_TABLE default\n".encode()
                    )
                else:
                    file.write(f"VECTORS {name} float\n".encode())
                # x runs fastest in VTK (after the components of a vector)
                values = np.asarray(field, ">f4")
                if values.ndim == 4:
                    values = np.moveaxis(values, 0, -1)
                order = (2, 1, 0, *range(3, values.ndim))
                file.write(values.transpose(order).tobytes() + b"\n")


# ------------------------------------- colormaps -------------------------------------
def load_cmap(path: Path):
    """A matplotlib colormap from a ParaView .cmap (JSON) file, scaled to [0, 1]."""
    from matplotlib.colors import LinearSegmentedColormap  # an optional dependency

    data = json.loads(Path(path).read_text())
    x, r, g, b = (data["RGBPoints"][i::4] for i in range(4))
    stops = [((xi - x[0]) / (x[-1] - x[0]), c) for xi, *c in zip(x, r, g, b)]
    return LinearSegmentedColormap.from_list(data.get("Name", "cmap"), stops)
