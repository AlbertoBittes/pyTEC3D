Boundary conditions, fluxes, loads and DOF values
=================================================

The analysis data, set on the system once the model is loaded. It may change between the steps, and is not saved with
the model. Later settings replace earlier ones; ``None`` removes a setting. Every method takes its target: a set
(:doc:`selection`), an attribute set name, attribute(s), or the material of a scalar unknown (``instance=``).

Fixing DOFs
-----------

``system.fix(field, value, on=..., instance=None, component=None)`` fixes DOFs (essential DOFs); ``system.free`` (or a
value ``None``) frees them. What is fixed depends on the target:

* **boundary elements**, a boundary attribute set name, boundary attribute(s): a boundary condition, with MFEM's
  essential DOFs at any order - an H1 field takes its value (a component: ``component=``, or ``"A_z"``), an edge (ND)
  field its tangential trace (``A x n``, ``n x T``), an RT field its normal trace. A set of boundary elements must hold
  whole attributes (give a surface its own attribute first);
* **elements**: every DOF of the elements (their edges and faces too), the value projected on the field's space - ``T =
  0`` in the conductors of a static step, freed for the transient ones; a coil as T fixed on its edges;
* **vertices**: the vertex DOFs of an H1 field - a gauge (``V = 0`` at one vertex, ``PHI = 0`` inside a conductor),
  one value or one per vertex;
* ``instance=``: the scalar unknown of a material - a coil's current ``ICOIL``, a cut's ``ICUT``, the 2D ``V`` of a conductor.

The value is a number, a vector, or a vectorized function of the coordinates ``(n, dim) -> values``. DOFs fixed on
elements, vertices or instances win over the boundary conditions.

.. code-block:: python

   system.fix("A", 0.0, on="box")
   system.fix("PHI", lambda p: -h0 * p[:, 2], on=[1, 2])
   system.fix("V", 0.0, on=system.elements.attribute(24).vertices().lowest())
   ring = system.elements.attribute(2)
   system.fix("PHI", 0.0, on=ring.vertices() - system.boundary.attribute(40).vertices())   # interior vertices

Prefer boundary conditions on attributes to DOF values on vertices: they hold at any order.

Natural boundary fluxes
-----------------------

``system.flux(name, value, on, total=False)`` loads the right-hand side with a flux of the formulation
(:doc:`element_library`, *boundary fluxes*): ``J_in``, a current density entering a conductor (``total=True``: a total
current spread over the target); ``B_in``, a flux density entering through PHI; ``K_s``, a surface current density.
It holds on interior boundary elements too.

Element loads
-------------

``system.load(name, value, on, component=None)`` sets an element load of the formulation (``Js``) or an element array
on elements (a set, an attribute set name, material(s)): one value, or one per element in increasing order. Loads are
given in the element frames.

.. code-block:: python

   coil = system.elements.attribute(3)
   system.load("Js", ni * j_unit, on=coil)        # one vector per element of the coil

Point loads
-----------

``system.point_load(name, value, on=None, instance=None)`` puts a load on DOFs (the element library's *point loads*):

* at the scalar unknown of a material (``instance=``): ``U``, the terminal voltage of a stranded coil; ``AMPS``, the current
  of a 2D circuit-coupled conductor; ``VLTG``, the voltage around a cut;
* at vertices of an H1 field (``on=``): ``AMPS`` into ``V`` of a 3D conductor.

.. code-block:: python

   system.fix("ICOIL", 100.0, instance=23)          # current driven
   system.point_load("U", None, instance=23)
   ...
   system.fix("ICOIL", None, instance=23)           # voltage driven
   system.point_load("U", 1e4, instance=23)

A circuit's switchable source does the same (:doc:`circuits_and_cuts`).
