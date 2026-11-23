# pytec3d-element-library

The element library of pyTEC3D: the JSON definitions of the domains, fields, element types (the formulations) and
nonlinear laws (`pytec3d_element_library/data/`), read by the solver (`pytec3d.fem.library`).

```python
import pytec3d_element_library as library
library.data_dir()                    # the directory of the JSON files
library.load("element_types.json")    # the content of one of them
```
