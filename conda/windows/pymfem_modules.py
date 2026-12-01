"""The extension modules of PyMFEM's parallel package (mfem._par), as its own build makes them: the list ``modules`` of
mfem/_par/setup.py, plus the modules it adds for this configuration (no CUDA: navier_solver; GSLIB: gslib). PyMFEM's
build system refuses Windows, so conda/build_windows.sh generates and compiles these modules itself.

    python pymfem_modules.py <PyMFEM source>      prints the module names, separated by ';' (a CMake list)
"""
import ast
import sys
from pathlib import Path


def modules(source):
    tree = ast.parse((Path(source) / "mfem" / "_par" / "setup.py").read_text())
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "modules" and isinstance(node.value, ast.List)):
            names = [ast.literal_eval(item) for item in node.value.elts]
            return names + [name for name in ("navier_solver", "gslib") if name not in names]
    sys.exit(f"{source}: no list 'modules' in mfem/_par/setup.py")


if __name__ == "__main__":
    print(";".join(modules(sys.argv[1])))
