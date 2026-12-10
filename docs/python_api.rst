Python API
==========

The public modules of the package ``pytec3d``; the classes most scripts use are exported by the package itself
(``from pytec3d import Model, Material, AV, LinearSystem, ...``). The modules whose names start with an underscore are
internal.

.. autosummary::
   :toctree: _autosummary

   pytec3d.model
   pytec3d.materials
   pytec3d.selection
   pytec3d.formulation
   pytec3d.domain
   pytec3d.field
   pytec3d.system
   pytec3d.loads_boundary_conditions
   pytec3d.circuit
   pytec3d.periodic
   pytec3d.convert
   pytec3d.errors
