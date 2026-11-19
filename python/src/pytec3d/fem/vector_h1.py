"""Terms of nodal vector fields (vector H1: 3D nodal A, displacements) as blocks of scalar MFEM integrators.

A vector H1 field u has dim components u_c, each in the scalar H1 space (the space of the field is byNODES: the true
DOFs of the components one block after the other). Every operand of the element library is a linear map of
w = [u, grad u] (W = dim + dim^2 entries, grad u_c,b = d_b u_c at dim + dim c + b):

    value: u_c,  grad: d_b u_c,  curl: (curl u)_a = eps_abc d_b u_c,  div: d_c u_c

and a scalar H1 field p (a potential V, a circuit unknown) of w = [p, grad p] (W = 1 + dim). A term
test^T coeff trial is then w_v^T D w_t with D = P_v^T C P_t (P the operand maps, C the coefficient as a matrix), split
by (test component f, trial component c) into the scalar integrators

    D[val f, val c]     (u_c, v_f)                    MassIntegrator
    D[val f, grad c]    (q . grad u_c, v_f)           MixedDirectionalDerivativeIntegrator
    D[grad f, val c]    (u_c, q . grad v_f)           its transpose
    D[grad f, grad c]   (Q grad u_c, grad v_f)        DiffusionIntegrator

exact for any coefficient (tensors, rotated per element). A load g^T (P_v w_v) is the same with a trial of W = 1.

**Cylindrical components** (rotational periodicity on a Mesh::MakePeriodic mesh): the DOFs of the field are its
components in the frame (e_r, e_theta, e_axis) of a rotation axis, u = Q(x) u~, so that the values identified across
a periodic cut are the same physical vector rotated - exact for any sector angle, with no constraint. Then
w = L(x) w~ (grad u = Q grad u~ + (grad Q) u~) and D~(x) = L_v^T D L_t: the same blocks with coefficients of x
(numba, the region data packed in a vector coefficient). On the axis e_r is undefined: u~_r = u~_theta = 0 there,
exact for a rotationally (anti)periodic field (the only vectors invariant by the rotation are axial).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._mfem import mfem

_EPS = np.zeros((3, 3, 3))
for _a, _b, _c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    _EPS[_a, _b, _c], _EPS[_a, _c, _b] = 1.0, -1.0

KINDS = ("vv", "gv", "vg", "gg")   # (trial, test) = (value, value), (grad, value), (value, grad), (grad, grad)


def width(vector: bool, dim: int) -> int:
    return dim + dim * dim if vector else 1 + dim


def val_index(vector: bool, dim: int, f: int) -> int:
    return f if vector else 0


def grad_slice(vector: bool, dim: int, f: int) -> slice:
    start = dim + dim * f if vector else 1
    return slice(start, start + dim)


def operand_map(vector: bool, op: str, dim: int) -> np.ndarray:
    """P (n_op x W): the operand as a linear map of w = [u, grad u] (vector) or [p, grad p] (scalar)."""
    W = width(vector, dim)
    if not vector:
        if op == "value":
            P = np.zeros((1, W)); P[0, 0] = 1.0
            return P
        if op == "grad":
            return np.eye(W)[1:]
        raise ValueError(f"operator {op} of a scalar H1 field")
    if op == "value":
        return np.eye(W)[:dim]
    if op == "grad":
        return np.eye(W)[dim:]
    if op == "div":
        P = np.zeros((1, W))
        for c in range(dim):
            P[0, dim + dim * c + c] = 1.0
        return P
    if op == "curl":
        if dim != 3:
            raise ValueError("the curl of a 2D in-plane vector H1 field")
        P = np.zeros((3, W))
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    P[a, 3 + 3 * c + b] += _EPS[a, b, c]
        return P
    raise ValueError(f"operator {op} of a vector H1 field")


def coefficient_matrix(v: Any, rank: int, n_v: int, n_t: int, dim: int) -> np.ndarray:
    """The coefficient of a term as a (batched) n_v x n_t matrix: a number times I, a vector as the row / column
    against a scalar operand, a tensor (its first dim x dim block)."""
    a = np.asarray(v, dtype=float)
    if rank == 0:
        if n_v != n_t:
            raise ValueError(f"a number between operands of {n_v} and {n_t} components")
        return a[..., None, None] * np.eye(n_v)
    if rank == 1:
        a = a[..., :dim]
        if n_v == 1:
            return a[..., None, :n_t]
        if n_t == 1:
            return a[..., :n_v, None]
        raise ValueError("a vector coefficient between two vector operands")
    if n_t == 1 and n_v == dim * dim:   # a tensor load against grad v: G_cb with d_b v_c
        return a[..., :dim, :dim].reshape(a.shape[:-2] + (dim * dim, 1))
    if a.shape[-1] != n_t or a.shape[-2] != n_v:
        a = a[..., :n_v, :n_t]
    return a


def d_function(Pv: np.ndarray, Pt: np.ndarray, dim: int):
    """(value, rank) -> D = P_v^T C P_t, batched over leading axes."""
    def D(v: Any, rank: int) -> np.ndarray:
        C = coefficient_matrix(v, rank, Pv.shape[0], Pt.shape[0], dim)
        return Pv.T @ C @ Pt   # batched matmul (10x faster than the einsum over many points)
    return D


# ---- Cartesian components: the blocks of D, region / element constants -------------------------------------------

def block(vec_v: bool, vec_t: bool, dim: int, f: int, c: int, kind: str):
    """D -> the coefficient of the (f, c) block of a kind (batched)."""
    iv, it = val_index(vec_v, dim, f), val_index(vec_t, dim, c)
    gv, gt = grad_slice(vec_v, dim, f), grad_slice(vec_t, dim, c)
    if kind == "vv":
        return lambda D: D[..., iv, it]
    if kind == "gv":
        return lambda D: D[..., iv, gt]
    if kind == "vg":
        return lambda D: D[..., gv, it]
    return lambda D: D[..., gv, gt]


def integrator(kind: str, coeff: Any) -> Any:
    if kind == "vv":
        return mfem.MassIntegrator(coeff)
    if kind == "gv":
        return mfem.MixedDirectionalDerivativeIntegrator(coeff)
    if kind == "vg":
        return mfem.TransposeIntegrator(mfem.MixedDirectionalDerivativeIntegrator(coeff))
    return mfem.DiffusionIntegrator(coeff)


def lf_integrator(kind: str, coeff: Any) -> Any:
    return mfem.DomainLFIntegrator(coeff) if kind == "vv" else mfem.DomainLFGradIntegrator(coeff)


# ---- cylindrical components ----------------------------------------------------------------------------------------

def frame(x: np.ndarray, axis: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Q (3 x 3, columns e_r, e_theta, e_axis) and dQ[b, c, j] = d_b Q_cj at a point (numpy; numba below)."""
    p = x - center
    rho = p - (p @ axis) * axis
    r = np.linalg.norm(rho)
    er = rho / r
    et = np.cross(axis, er)
    Q = np.stack([er, et, axis], 1)
    dQ = np.zeros((3, 3, 3))
    dQ[:, :, 0] = np.outer(et, et) / r
    dQ[:, :, 1] = -np.outer(et, er) / r
    return Q, dQ


def lift(Q: np.ndarray, dQ: np.ndarray, vector: bool, W: int) -> np.ndarray:
    """L: w = L w~ for a field in cylindrical components (identity for a scalar field / a load)."""
    L = np.eye(W)
    if not vector or W == 1:
        return L
    L[:3, :3] = Q
    for c in range(3):
        for b in range(3):
            for j in range(3):
                L[3 + 3 * c + b, 3 + 3 * j + b] = Q[c, j]
                L[3 + 3 * c + b, j] = dQ[b, c, j]
    return L


HEADER = 14   # s, f, c, kind, W_v, W_t, frame_v, frame_t, axis (3), center (3): all times s


def pack(D: np.ndarray, f: int, c: int, kind: str, frame_v: bool, frame_t: bool, axis, center) -> np.ndarray:
    """The data of a block coefficient in cylindrical components, batched: the header (scaled with the values: the
    coefficient builder multiplies them by the sign and factor, the function divides by the first entry) and D."""
    lead = D.shape[:-2]
    Wv, Wt = D.shape[-2:]
    head = np.array([1.0, f, c, KINDS.index(kind), Wv, Wt, float(frame_v), float(frame_t), *axis, *center])
    return np.concatenate([np.broadcast_to(head, lead + (HEADER,)), D.reshape(lead + (Wv * Wt,))], -1)


_JIT: dict[str, Any] = {}


def _numba():
    if _JIT:
        return _JIT
    from numba import njit

    @njit(cache=False)
    def dtilde(x, P):
        s = P[0]
        out = np.zeros((P.size - HEADER,))
        if s == 0.0:
            return out, 0, 0, 1, 1
        f = int(round(P[1] / s)); c = int(round(P[2] / s))
        Wv = int(round(P[4] / s)); Wt = int(round(P[5] / s))
        fv = P[6] / s > 0.5; ft = P[7] / s > 0.5
        a = P[8:11] / s; o = P[11:14] / s
        D = P[HEADER:].copy().reshape((Wv, Wt))
        p = x - o
        rho = p - (p[0] * a[0] + p[1] * a[1] + p[2] * a[2]) * a
        r = np.sqrt(rho[0] ** 2 + rho[1] ** 2 + rho[2] ** 2)
        er = rho / r
        et = np.array([a[1] * er[2] - a[2] * er[1], a[2] * er[0] - a[0] * er[2], a[0] * er[1] - a[1] * er[0]])
        Q = np.zeros((3, 3))
        for i in range(3):
            Q[i, 0] = er[i]; Q[i, 1] = et[i]; Q[i, 2] = a[i]
        Lv = np.eye(Wv)
        Lt = np.eye(Wt)
        for side in range(2):
            on = fv if side == 0 else ft
            W = Wv if side == 0 else Wt
            if not on or W != 12:
                continue
            L = np.zeros((12, 12))
            for i in range(3):
                for j in range(3):
                    L[i, j] = Q[i, j]
            for cc in range(3):
                for b in range(3):
                    for j in range(3):
                        L[3 + 3 * cc + b, 3 + 3 * j + b] = Q[cc, j]
                    # d_b Q_cj: j = 0 e_theta_c e_theta_b / r, j = 1 -e_theta_b e_r_c / r
                    L[3 + 3 * cc + b, 0] = et[cc] * et[b] / r
                    L[3 + 3 * cc + b, 1] = -er[cc] * et[b] / r
            if side == 0:
                Lv = L
            else:
                Lt = L
        Dt = Lv.T @ D @ Lt
        return Dt.reshape(Wv * Wt), f, c, Wv, Wt

    @njit(cache=False)
    def idx(W, comp):
        # (value index, first gradient index) of a component in w of width W (12: vector 3D, 4: scalar, 1: load)
        if W == 12:
            return comp, 3 + 3 * comp
        return 0, 1

    def s_vv(ptx, P):
        Dt, f, c, Wv, Wt = dtilde(ptx, P)
        iv, gv = idx(Wv, f); it, gt = idx(Wt, c)
        return Dt[iv * Wt + it]

    def v_gv(ptx, P):
        Dt, f, c, Wv, Wt = dtilde(ptx, P)
        iv, gv = idx(Wv, f); it, gt = idx(Wt, c)
        out = np.zeros(3)
        if Wt > 1:
            for b in range(3):
                out[b] = Dt[iv * Wt + gt + b]
        return out

    def v_vg(ptx, P):
        Dt, f, c, Wv, Wt = dtilde(ptx, P)
        iv, gv = idx(Wv, f); it, gt = idx(Wt, c)
        out = np.zeros(3)
        if Wv > 1:
            for e in range(3):
                out[e] = Dt[(gv + e) * Wt + it]
        return out

    def m_gg(ptx, P):
        Dt, f, c, Wv, Wt = dtilde(ptx, P)
        iv, gv = idx(Wv, f); it, gt = idx(Wt, c)
        out = np.zeros((3, 3))
        if Wv > 1 and Wt > 1:
            for e in range(3):
                for b in range(3):
                    out[e, b] = Dt[(gv + e) * Wt + gt + b]
        return out

    _JIT.update(vv=s_vv, gv=v_gv, vg=v_vg, gg=m_gg)
    return _JIT


def frame_coefficient(kind: str, packed: Any, keep: list[Any]) -> Any:
    """The numba coefficient of a block in cylindrical components, from its packed data (a vector coefficient)."""
    from . import jit
    fns = _numba()
    if kind == "vv":
        c = jit.coefficient("scalar", fns["vv"], (packed,))
    elif kind == "gg":
        c = jit.coefficient("matrix", fns["gg"], (packed,), (3, 3))
    else:
        c = jit.coefficient("vector", fns[kind], (packed,), (3,))
    keep.extend([c, packed])
    return c


_LAW_FNS: dict[str, Any] = {}


def law_block(kind: str, block_of: Any, law: Any, rank: int, keep: list[Any]) -> Any:
    """The coefficient of a block with a nonlinear law: @p block_of(C) (the block of D = P_v^T C P_t, linear in C, a
    scalar (@p rank 0) or a 3 x 3 tensor (2)) applied to the law's coefficient @p law (numba, of the iterate):
    out = L vec(C), L computed once (the images of the unit scalars / tensors), passed as a constant vector; one
    compiled function per (kind, rank)."""
    n = 1 if rank == 0 else 9
    basis = [1.0] if rank == 0 else [np.eye(9)[k].reshape(3, 3) for k in range(9)]
    L = np.stack([np.asarray(block_of(e), dtype=float).reshape(-1) for e in basis], axis=1)   # (out, n)
    if not _LAW_FNS:
        def s_t(ptx, C, Lp):
            v = 0.0
            for k in range(9):
                v += Lp[k] * C[k // 3, k % 3]
            return v

        def v_t(ptx, C, Lp):
            out = np.zeros(3)
            for i in range(3):
                for k in range(9):
                    out[i] += Lp[9 * i + k] * C[k // 3, k % 3]
            return out

        def m_t(ptx, C, Lp):
            out = np.zeros((3, 3))
            for i in range(9):
                for k in range(9):
                    out[i // 3, i % 3] += Lp[9 * i + k] * C[k // 3, k % 3]
            return out

        def s_s(ptx, c, Lp):
            return Lp[0] * c

        def v_s(ptx, c, Lp):
            out = np.zeros(3)
            for i in range(3):
                out[i] = Lp[i] * c
            return out

        def m_s(ptx, c, Lp):
            out = np.zeros((3, 3))
            for i in range(9):
                out[i // 3, i % 3] = Lp[i] * c
            return out

        _LAW_FNS.update({("s", 2): s_t, ("v", 2): v_t, ("m", 2): m_t, ("s", 0): s_s, ("v", 0): v_s, ("m", 0): m_s})
    from . import jit
    packed = mfem.VectorConstantCoefficient(mfem.Vector(np.ascontiguousarray(L.reshape(-1))))
    shape = {"vv": "s", "gg": "m"}.get(kind, "v")
    fn = _LAW_FNS[(shape, 2 if n == 9 else 0)]
    if shape == "s":
        c = jit.coefficient("scalar", fn, (law, packed), key=("law_block", shape, n))
    elif shape == "m":
        c = jit.coefficient("matrix", fn, (law, packed), (3, 3), key=("law_block", shape, n))
    else:
        c = jit.coefficient("vector", fn, (law, packed), (3,), key=("law_block", shape, n))
    keep.extend([c, packed, law])
    return c


def sample_frame(D: np.ndarray, frame_v: bool, frame_t: bool, axis, center, rng) -> np.ndarray:
    """D~ at a random point (numpy): the zero pattern of the blocks in cylindrical components."""
    x = center + rng.standard_normal(3)
    Q, dQ = frame(x, np.asarray(axis, float), np.asarray(center, float))
    Lv = lift(Q, dQ, frame_v, D.shape[-2])
    Lt = lift(Q, dQ, frame_t, D.shape[-1])
    return Lv.T @ D @ Lt


# ---- derived fields in cylindrical components ----------------------------------------------------------------------

def frame_operand(op: str, value: Any, grads: list[Any], axis, center, keep: list[Any]) -> tuple[Any, int]:
    """value / curl / div of u = Q u~ from the coefficients of u~ (vector) and grad u~_j (three vectors)."""
    a = np.asarray(axis, float)
    o = np.asarray(center, float)
    from numba import njit

    # a direction normal to the axis, the frame on the axis itself (where u~_r = u~_theta = 0: any frame gives u)
    n0 = np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))])
    n0 = n0 / np.linalg.norm(n0)

    @njit(cache=False)
    def fr(x):
        p = x - o
        rho = p - (p[0] * a[0] + p[1] * a[1] + p[2] * a[2]) * a
        r = np.sqrt(rho[0] ** 2 + rho[1] ** 2 + rho[2] ** 2)
        if r < 1e-12 * (1.0 + np.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2)):
            rho = n0.copy()
            r = np.inf   # the derivative terms (1 / r) vanish with u~_r = u~_theta = 0
        er = rho / np.sqrt(rho[0] ** 2 + rho[1] ** 2 + rho[2] ** 2)
        et = np.array([a[1] * er[2] - a[2] * er[1], a[2] * er[0] - a[0] * er[2], a[0] * er[1] - a[1] * er[0]])
        Q = np.zeros((3, 3))
        for i in range(3):
            Q[i, 0] = er[i]; Q[i, 1] = et[i]; Q[i, 2] = a[i]
        return Q, er, et, r

    @njit(cache=False)
    def gradu(x, ut, g0, g1, g2):
        # G[c, b] = d_b u_c = Q_cj d_b u~_j + d_b Q_cj u~_j
        Q, er, et, r = fr(x)
        gt = np.zeros((3, 3))
        for b in range(3):
            gt[0, b] = g0[b]; gt[1, b] = g1[b]; gt[2, b] = g2[b]
        G = Q @ gt
        for cc in range(3):
            for b in range(3):
                G[cc, b] += et[cc] * et[b] / r * ut[0] - er[cc] * et[b] / r * ut[1]
        return G

    from . import jit
    key = ("frame_operand", a.tobytes(), o.tobytes())   # the functions depend on the axis and centre only
    if op == "value":
        def fv(ptx, ut):
            Q, er, et, r = fr(ptx)
            return Q @ ut
        c = jit.coefficient("vector", fv, (value,), (3,), key=key + ("value",))
        rank = 1
    elif op == "curl":
        def fc(ptx, ut, g0, g1, g2):
            G = gradu(ptx, ut, g0, g1, g2)
            return np.array([G[2, 1] - G[1, 2], G[0, 2] - G[2, 0], G[1, 0] - G[0, 1]])
        c = jit.coefficient("vector", fc, (value, *grads), (3,), key=key + ("curl",))
        rank = 1
    elif op == "div":
        def fd(ptx, ut, g0, g1, g2):
            G = gradu(ptx, ut, g0, g1, g2)
            return G[0, 0] + G[1, 1] + G[2, 2]
        c = jit.coefficient("scalar", fd, (value, *grads), key=key + ("div",))
        rank = 0
    else:
        raise ValueError(f"operator {op} of a vector H1 field in cylindrical components")
    keep.extend([c, value, *grads])
    return c, rank
