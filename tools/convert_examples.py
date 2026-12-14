"""The model files of the examples (examples/<name>/<name>.mfem_root), converted once from the VTU models of pyTEC3D
0.5 (git show main:examples/<name>/<name>.vtu): ``python tools/convert_examples.py <name> [...]``.

The mesh of the cells' corners (the meshes are straight: the solver sets the order), attribute = the MATERIAL cell data
(pytec3d.convert); the other cell arrays of the old models (TYPE, CONSTANT, the components) are not kept: the macros
select by attribute and position. Needs pyvista.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np
import pyvista as pv

from pytec3d.convert import MeshConverter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def convert(name: str) -> None:
    folder = os.path.join(ROOT, "examples", name)
    os.makedirs(folder, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, f"{name}_old.vtu")
        with open(source, "wb") as f:
            f.write(subprocess.run(["git", "-C", ROOT, "show", f"main:examples/{name}/{name}.vtu"],
                                   check=True, capture_output=True).stdout)
        grid = pv.read(source)
        material = np.asarray(grid.cell_data["MATERIAL"], dtype=np.int32)
        linear, _ = MeshConverter.linear_grid(grid)
        linear.clear_data()
        linear.cell_data["material"] = material
        vtu = os.path.join(tmp, f"{name}.vtu")
        linear.save(vtu, binary=True, compression=None)   # (MFEM cannot read pyvista's compressed blocks)
        root = MeshConverter.to_mfem(vtu, os.path.join(folder, name))
    print(f"{name}: {linear.n_cells} cells, materials {sorted(set(material.tolist()))} -> "
          f"{os.path.relpath(root, ROOT)}")


if __name__ == "__main__":
    for example in sys.argv[1:]:
        convert(example)
