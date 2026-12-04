"""
Witnesses for half-rank uniqueness (Theorem 2 of the manuscript).

Lemma 1 (almost-sure constancy) reduces the two-clause case to exhibiting ONE choice of
clause ground spaces whose intersection is one-dimensional.
`min_coordinate_witness` shows that coordinate subspaces, spanned by product basis vectors
adapted to the planted block states, do not suffice: for S1 = {0,1,2}, S2 = {2,3,4} the
minimum dimension is 4.  `theorem2_witness_dimension` builds the witness used in the proof,
which is spanned by product vectors from a non-adapted choice on the shared block, and
`haar_dimension` confirms dimension 1 for random draws.  (Earlier releases stated that any
witness must be entangled across blocks; that statement was incorrect.)
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pbcore as pb  # noqa: E402


def min_coordinate_witness(M: int, supports, a: int = 1):
    """Smallest intersection dimension achievable by coordinate ground spaces."""
    dim_block = 2 ** a
    labels = list(range(dim_block))
    best = None
    per_clause = []
    for S in supports:
        tups = list(itertools.product(labels, repeat=len(S)))
        zero = tuple([0] * len(S))
        half = len(tups) // 2
        per_clause.append([T for T in itertools.combinations(tups, half) if zero in T])
    for choice in itertools.product(*per_clause):
        sets = [set(T) for T in choice]
        cnt = 0
        for b in itertools.product(labels, repeat=M):
            if all(tuple(b[i] for i in S) in s for S, s in zip(supports, sets)):
                cnt += 1
        if best is None or cnt < best:
            best = cnt
            if best == 1:
                break
    return best


def _embed(P, S, n):
    D = 2 ** n
    out = np.zeros((D, D), dtype=complex)
    I = np.eye(D, dtype=complex)
    for j in range(D):
        out[:, j] = pb.apply_local(I[:, j].reshape((2,) * n), S, P, n).reshape(-1)
    return out


def haar_dimension(M: int, supports, trials: int = 20, seed: int = 0):
    """Kernel dimension for Haar half-rank clause ground spaces containing the planted state."""
    dims = set()
    for t in range(trials):
        rng = np.random.default_rng(seed + t)
        n = M
        B = np.zeros((2 ** n, 2 ** n), dtype=complex)
        for S in supports:
            d = 2 ** len(S)
            psi = np.zeros(d, complex)
            psi[0] = 1.0
            Z = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
            Q, _ = np.linalg.qr(Z)
            cols = []
            for j in range(d):
                v = Q[:, j] - np.vdot(psi, Q[:, j]) * psi
                for c in cols:
                    v = v - np.vdot(c, v) * c
                nv = np.linalg.norm(v)
                if nv > 1e-9:
                    cols.append(v / nv)
            excited = cols[d // 2 - 1:]                      # kernel = psi + (d/2 - 1) vectors
            P = sum(np.outer(v, v.conj()) for v in excited)  # A_k propto projector onto excited
            B += _embed(P, S, n)
        dims.add(int(np.sum(np.linalg.eigvalsh(B) < 1e-9)))
    return dims


def theorem2_witness_dimension(a: int = 4, b: int = 4):
    """Intersection dimension for the explicit witness with a shared qubit (s = 2):
    G1 = span{|0>|0>, |i>|1>}, G2 = span{|0>|0>, |+>|j>}; supports A+O and O+B."""
    z, o = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    p = (z + o) / np.sqrt(2)
    G1 = np.array([np.kron(np.eye(a)[i], z if i == 0 else o) for i in range(a)]).T
    G2 = np.array([np.kron(z if j == 0 else p, np.eye(b)[j]) for j in range(b)]).T
    P = np.kron(np.eye(2 * a) - G1 @ G1.T, np.eye(b)) + np.kron(np.eye(a), np.eye(2 * b) - G2 @ G2.T)
    return int(np.sum(np.linalg.eigvalsh(P) < 1e-9))


if __name__ == "__main__":
    sup = [[0, 1, 2], [2, 3, 4]]
    print("hypergraph S1={0,1,2}, S2={2,3,4} (connected, two distinct supports)")
    print("  min over all coordinate witnesses :", min_coordinate_witness(5, sup))
    print("  Haar draws                        :", sorted(haar_dimension(5, sup)))
    print("  explicit Theorem 2 witness        :", theorem2_witness_dimension())
