"""Electric circuits connecting the model's coils and conductors: modified nodal analysis on the scalar DOFs.

A ``Circuit`` is a network of nodes (integers; node 0 is the ground) and branches between two nodes (``(a, b)``: the
branch current flows from a to b through the branch, its voltage is ``phi_a - phi_b``):

* ``coil(material, nodes)``: a model instance, the scalar DOF field that has the material as an instance and a point
  load (``point_loads`` of the element library) - either a stranded coil, whose unknown ``ICOIL`` is its current (the
  point load ``U``, ``"quantity": "voltage"``: its terminal voltage), or a 2D circuit-coupled conductor, whose unknown
  ``V`` is its terminal voltage (the point load ``AMPS``: its current);
* ``resistor(nodes, R)``, ``inductor(nodes, L)``, ``capacitor(nodes, C)``;
* ``source(nodes, voltage=U)`` or ``source(nodes, current=I)``: a supply whose mode may switch between the steps
  (``set_voltage``, ``set_current``); ``voltage_source(nodes, U)``, ``current_source(nodes, I)``: fixed kinds (their
  values change with ``set_source``).

The circuit is analysis data, given to the model before it is loaded (``attach``: its unknowns join the system - one
block ``CIRCUIT`` on the first rank: the node potentials, then the currents of the coils, voltage sources and
inductors). Its equations, with the instance rows of the formulation:

* a coil whose unknown is its current (a stranded coil's ``ICOIL``): that unknown is the branch current - KCL at its
  nodes (in the form of the field's own diagonal kernel: C for the time-integrated types, whose unknown is the time
  integral of the current) - and its row (its voltage equation, ``R ICOIL + EMF = U``) gets ``U = phi_a - phi_b``;
* a coil whose unknown is its voltage (a 2D conductor's ``V``): a branch current unknown ``I_k``; the instance's row
  (its current equals the point load) gets ``- sign * I_k``, and KVL ``phi_a - phi_b - V = 0``;
* KCL at every node but the ground: the currents leaving it (branches, resistors ``G (phi_a - phi_b)``, capacitors
  ``C d(phi_a - phi_b)/dt``) equal the current sources' entering;
* KVL of the sources and inductors (their current unknowns): ``phi_a - phi_b = U`` (a source in voltage mode; in
  current mode its current is fixed - an essential DOF of the system - and its voltage follows), ``- L dI/dt = 0``.

The system solves the circuit with the fields (FGMRES; the scalar DOFs and the circuit: one exact dense block of the
field split). ``values(system)`` reads the potentials and the currents.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .errors import ModelError


@dataclass
class Branch:
    """A branch of a circuit."""

    #: Its kind: "coil", "resistor", "inductor", "capacitor", "voltage", "current".
    kind: str
    #: Its name (unique in the circuit).
    name: str
    #: Its nodes (a, b): the branch current from a to b.
    nodes: tuple[int, int]
    #: Its value: R, L, C, U or I (None for a coil).
    value: float | None = None
    #: A coil: its material (the instance).
    material: int | None = None
    #: A source: "voltage" or "current" (its value is that quantity).
    mode: str | None = None
    #: A source's value as a time history (pytec3d.transient): ``value`` is it at the end of each step.
    history: Any = None


@dataclass
class Circuit:
    """A network of the model's instances and lumped elements (see the module documentation)."""

    #: The branches, in order.
    branches: list[Branch] = field(default_factory=list)

    # ---- the network ----------------------------------------------------------------------------------------------

    def coil(self, material: int, nodes: tuple[int, int], name: str | None = None) -> Circuit:
        """Connect a model instance (a stranded coil, a 2D circuit-coupled conductor) between two nodes."""
        return self._add(Branch("coil", name or f"coil_{int(material)}", self._nodes(nodes), None, int(material)))

    def resistor(self, nodes: tuple[int, int], R: float, name: str | None = None) -> Circuit:
        """A resistor R (ohm) between two nodes."""
        return self._add(Branch("resistor", name or f"R{len(self.branches)}", self._nodes(nodes), self._positive(R)))

    def inductor(self, nodes: tuple[int, int], L: float, name: str | None = None) -> Circuit:
        """An inductor L (henry) between two nodes."""
        return self._add(Branch("inductor", name or f"L{len(self.branches)}", self._nodes(nodes), self._positive(L)))

    def capacitor(self, nodes: tuple[int, int], C: float, name: str | None = None) -> Circuit:
        """A capacitor C (farad) between two nodes."""
        return self._add(Branch("capacitor", name or f"C{len(self.branches)}", self._nodes(nodes), self._positive(C)))

    def voltage_source(self, nodes: tuple[int, int], U: float, name: str | None = None) -> Circuit:
        """A voltage source: phi_a - phi_b = U (volt)."""
        return self._add(Branch("voltage", name or f"U{len(self.branches)}", self._nodes(nodes), float(U)))

    def current_source(self, nodes: tuple[int, int], I: float, name: str | None = None) -> Circuit:   # noqa: E741
        """A current source: I (ampere) from a to b through the source (leaving a, entering b)."""
        return self._add(Branch("current", name or f"I{len(self.branches)}", self._nodes(nodes), float(I)))

    def source(self, nodes: tuple[int, int], voltage: float | None = None, current: float | None = None,
               name: str | None = None) -> Circuit:
        """A supply between two nodes, driving a voltage ``phi_a - phi_b = U`` or a current ``I`` (delivered out of a
        into the circuit and back into b: positive with a positive voltage into a resistive load); its mode and value
        may change between the steps (``set_voltage``, ``set_current``). Its current in ``values``: the one
        delivered.

        Raises:
            ModelError: If neither or both of voltage and current are given.
        """
        if (voltage is None) == (current is None):
            raise ModelError("circuit: a source drives a voltage or a current (one of them)")
        mode, value = ("voltage", voltage) if voltage is not None else ("current", current)
        return self._add(Branch("source", name or f"S{len(self.branches)}", self._nodes(nodes), float(value),
                                mode=mode))

    def set_voltage(self, name: str, voltage: Any) -> None:
        """Drive a source by its voltage from the next step on (its current follows): a number or a time history
        (pytec3d.transient: ``Sine(325.0, 50.0)``, evaluated at the end of every step)."""
        self._source(name).mode = "voltage"
        self._set(self._source(name), voltage)

    def set_current(self, name: str, current: Any) -> None:
        """Drive a source by its current from the next step on (its voltage follows): a number or a time history."""
        self._source(name).mode = "current"
        self._set(self._source(name), current)

    def set_source(self, name: str, value: Any) -> None:
        """Change a source's value in its present mode (the next steps take it): a number or a time history.

        Raises:
            ModelError: If there is no source of that name.
        """
        branch = self._branch(name)
        if branch.kind not in ("voltage", "current", "source"):
            raise ModelError(f"circuit: {name!r} is a {branch.kind}, not a source")
        self._set(branch, value)

    def at(self, time: float) -> None:
        """Evaluate the sources given as time histories at a time (the system: at the end of every step)."""
        for branch in self.branches:
            if branch.history is not None:
                branch.value = float(branch.history(time))

    @staticmethod
    def _set(branch: Branch, value: Any) -> None:
        from .transient import History
        if isinstance(value, History):
            branch.history, branch.value = value, float(value(0.0))
        else:
            branch.history, branch.value = None, float(value)

    def _source(self, name: str) -> Branch:
        branch = self._branch(name)
        if branch.kind != "source":
            raise ModelError(f"circuit: {name!r} is a {branch.kind}, not a switchable source (Circuit.source)")
        return branch

    def attach(self, model: Any) -> None:
        """Give the circuit to a model, before it is loaded (its unknowns join the system's layout).

        Raises:
            ModelError: If the model is loaded already.
        """
        model._unloaded("the circuit")
        model._circuit = self

    # ---- the solution ---------------------------------------------------------------------------------------------

    def values(self, system: Any) -> dict[str, dict[Any, float]]:
        """The node potentials and the branch currents of the current solution, on every rank. Collective.

        Args:
            system: The system.

        Returns:
            ``{"potentials": {node: phi}, "currents": {name: I}}``: the currents of the coils, sources and inductors
            (unknowns), of the resistors, capacitors (from the potentials; a capacitor's from their rates) and current
            sources (their values).
        """
        model = system.model
        layout = system.layout.circuit
        block = system.layout.block(CircuitBlock.NAME)

        def read(vector: Any, offset: int, size: int) -> np.ndarray:
            return model.comm.bcast(np.asarray(vector.GetDataArray())[offset:offset + size].copy(), root=0)

        x, v = read(system.x, block.offset, block.size), read(system.v, block.offset, block.size)
        phi = {0: 0.0, **{n: float(x[k]) for n, k in layout.node_index.items()}}
        rate = {0: 0.0, **{n: float(v[k]) for n, k in layout.node_index.items()}}
        currents: dict[Any, float] = {}
        for b in self.branches:
            a, c = b.nodes
            if b.kind == "coil" and b.material in layout.current_coils:   # its unknown is its current
                name, index, _, form, _ = system.forms.circuit_instance(b.material)
                fb = system.layout.field_blocks(name)[0]
                state = system.v if form == "C" else system.x            # (time-integrated: its rate)
                currents[b.name] = float(read(state, fb.offset, fb.size)[index])
            elif b.name in layout.current_index:
                currents[b.name] = float(x[layout.current_index[b.name]])
            elif b.kind == "resistor":
                currents[b.name] = (phi[a] - phi[c]) / float(b.value)
            elif b.kind == "capacitor":
                currents[b.name] = float(b.value) * (rate[a] - rate[c])
            else:   # a current source
                currents[b.name] = float(b.value)
        return {"potentials": phi, "currents": currents}

    # ---- helpers --------------------------------------------------------------------------------------------------

    def _add(self, branch: Branch) -> Circuit:
        if any(b.name == branch.name for b in self.branches):
            raise ModelError(f"circuit: a branch {branch.name!r} exists already")
        if branch.kind == "coil" and any(b.kind == "coil" and b.material == branch.material for b in self.branches):
            raise ModelError(f"circuit: material {branch.material} is connected already")
        self.branches.append(branch)
        return self

    def _branch(self, name: str) -> Branch:
        for b in self.branches:
            if b.name == name:
                return b
        raise ModelError(f"circuit: no branch {name!r} ({', '.join(b.name for b in self.branches) or 'none'})")

    @staticmethod
    def _nodes(nodes: Any) -> tuple[int, int]:
        a, b = (int(n) for n in nodes)
        if a == b or a < 0 or b < 0:
            raise ModelError(f"circuit: a branch joins two different nodes >= 0, not {tuple(nodes)}")
        return a, b

    @staticmethod
    def _positive(value: float) -> float:
        if not float(value) > 0.0:
            raise ModelError(f"circuit: a resistance, inductance or capacitance is positive, not {value!r}")
        return float(value)


class CircuitBlock:
    """The unknowns of a circuit and its stamps (internal: the layout, the forms)."""

    #: The name of the circuit's block (and field) in the layout.
    NAME = "CIRCUIT"

    def __init__(self, circuit: Circuit, current_coils: frozenset[int] = frozenset()) -> None:
        """Number the unknowns of a circuit.

        Args:
            circuit: The circuit.
            current_coils: The coils' materials whose instance unknown is their current (no branch current unknown).

        Raises:
            ModelError: If the circuit has no branch or no ground (node 0).
        """
        if not circuit.branches:
            raise ModelError("circuit: no branch")
        nodes = sorted({n for b in circuit.branches for n in b.nodes})
        if 0 not in nodes:
            raise ModelError("circuit: no ground (node 0)")
        #: The circuit.
        self.circuit = circuit
        #: The coils whose instance unknown is their current.
        self.current_coils = frozenset(current_coils)
        #: The unknown of each node but the ground.
        self.node_index = {n: k for k, n in enumerate(n for n in nodes if n != 0)}
        with_current = [b.name for b in circuit.branches if b.kind in ("voltage", "source", "inductor")
                        or (b.kind == "coil" and b.material not in self.current_coils)]
        #: The unknown of each branch current (coils with a voltage unknown, sources, inductors).
        self.current_index = {name: len(self.node_index) + k for k, name in enumerate(with_current)}
        #: The number of unknowns.
        self.size = len(self.node_index) + len(with_current)

    def stamps(self, instance: Any) -> dict[tuple[str, str, str], list[tuple[int, int, float]]]:
        """The circuit's matrix entries, by (form, test block, trial block): (row, column, value) in the blocks'
        numberings - the circuit's, and an instance's index in its field's block.

        Args:
            instance: (material) -> (field, instance index, point load sign, form of the field's own diagonal,
                quantity of the point load: "current" or "voltage").

        Returns:
            The entries; the blocks are "CIRCUIT" or a scalar DOF field's name.
        """
        C = CircuitBlock.NAME
        out: dict[tuple[str, str, str], list[tuple[int, int, float]]] = {}

        def add(form: str, test: str, trial: str, row: int, col: int, value: float) -> None:
            out.setdefault((form, test, trial), []).append((row, col, value))

        def incidence(form: str, a: int, b: int, col: int) -> None:
            """+1 at node a, -1 at node b (KCL rows, the column col)."""
            for node, s in ((a, 1.0), (b, -1.0)):
                if node in self.node_index:
                    add(form, C, C, self.node_index[node], col, s)

        def potentials(form: str, row: int, a: int, b: int, scale: float = 1.0) -> None:
            """phi_a - phi_b in a row."""
            for node, s in ((a, 1.0), (b, -1.0)):
                if node in self.node_index:
                    add(form, C, C, row, self.node_index[node], scale * s)

        for br in self.circuit.branches:
            a, b = br.nodes
            if br.kind in ("resistor", "capacitor"):
                form, g = ("K", 1.0 / br.value) if br.kind == "resistor" else ("C", br.value)
                for na, sa in ((a, 1.0), (b, -1.0)):
                    if na in self.node_index:
                        potentials(form, self.node_index[na], a, b, sa * g)
                continue
            if br.kind == "current":
                continue
            if br.kind == "coil" and br.material in self.current_coils:
                field_name, index, sign, form, _ = instance(br.material)
                for node, s in ((a, 1.0), (b, -1.0)):     # KCL: its current leaves a, enters b
                    if node in self.node_index:
                        add(form, C, field_name, self.node_index[node], index, s)
                        add("K", field_name, C, index, self.node_index[node], -float(sign) * s)   # U = phi_a - phi_b
                continue
            k = self.current_index[br.name]
            if br.kind == "source":          # KCL: its current, delivered out of a into the circuit, back into b
                incidence("K", b, a, k)
                add("K", C, C, k, k, 0.0)    # (a structural diagonal: in current mode the row is eliminated)
            else:
                incidence("K", a, b, k)      # KCL: the branch current leaves a, enters b
            potentials("K", k, a, b)         # KVL: phi_a - phi_b ...
            if br.kind == "inductor":
                add("C", C, C, k, k, -br.value)   # ... - L dI/dt = 0
            elif br.kind == "coil":
                field_name, index, sign, form, _ = instance(br.material)
                add(form, C, field_name, k, index, -1.0)       # ... - V_k = 0 (the instance's voltage)
                add("K", field_name, C, index, k, -float(sign))  # the instance's row: - sign I_k
        return out

    def rhs(self) -> np.ndarray:
        """The right-hand side of the circuit's rows: the voltage sources (KVL) and the current sources (KCL)."""
        out = np.zeros(self.size)
        for br in self.circuit.branches:
            a, b = br.nodes
            if br.kind == "voltage" or (br.kind == "source" and br.mode == "voltage"):
                out[self.current_index[br.name]] += br.value
            elif br.kind == "current":   # (leaving a, entering b: KCL - the currents leaving = those entering)
                if a in self.node_index:
                    out[self.node_index[a]] -= br.value
                if b in self.node_index:
                    out[self.node_index[b]] += br.value
        return out

    def essential(self) -> tuple[np.ndarray, np.ndarray]:
        """The circuit's unknowns fixed now: the currents of the sources in current mode (indices in the block)."""
        fixed = [(self.current_index[b.name], float(b.value)) for b in self.circuit.branches
                 if b.kind == "source" and b.mode == "current"]
        return (np.array([k for k, _ in fixed], dtype=np.int64), np.array([v for _, v in fixed], dtype=float))
