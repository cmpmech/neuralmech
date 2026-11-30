"""The smallest eigenpairs of a symmetric positive definite operator by LOBPCG.

Vectors are the rows of (rows, n) blocks. The iteration runs in float32: the operator and the
preconditioner on float32 blocks, the Gram matrices by cuBLAS, each new block made orthogonal
to the Ritz vectors and orthonormal by its Gram matrix (SVQB) before the Rayleigh-Ritz step. A
last Rayleigh-Ritz step on the Ritz vectors in float64 gives the eigenvalues to float64
accuracy, as the iteration only has to find their span.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import scipy.linalg

from .backend import cp, cpt

DROP = 1e-5  # of a Gram matrix's largest eigenvalue: directions below are dependent


class Eigenpairs(NamedTuple):
    """The result of `lobpcg`."""

    values: npt.NDArray[np.float64]  # (count,) ascending
    vectors: cpt.NDArray  # (count, n) float64, orthonormal rows
    iterations: int


# -------------------------------------- helpers --------------------------------------
def _gram(S: cpt.NDArray, T: cpt.NDArray) -> npt.NDArray[np.float64]:
    """S T^T on the host in float64, from a float32 product."""
    return cp.asnumpy(S @ T.T).astype(np.float64)


def _orthonormal_basis(G: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """V with V^T G V = I over the eigenvectors of the Gram matrix G above DROP of its largest."""
    w, V = np.linalg.eigh((G + G.T) / 2)
    keep = w > DROP * w.max()
    return V[:, keep] / np.sqrt(w[keep])


def _combine(C: npt.NDArray[np.float64], S: cpt.NDArray) -> cpt.NDArray:
    """C^T S, the rows of S combined by the columns of C, float32."""
    return cp.asarray(C.T, cp.float32) @ S


# ------------------------------------ eigensolver ------------------------------------
def lobpcg(
    apply: Callable[[cpt.NDArray, cpt.NDArray], None],
    precondition: Callable[[cpt.NDArray, cpt.NDArray], None],
    start: cpt.NDArray,
    count: int,
    *,
    tol: float = 1e-8,
    maxiter: int = 200,
) -> Eigenpairs:
    """The `count` smallest eigenpairs of A by locally optimal block preconditioned conjugate gradients.

    Args:
        apply: `apply(X, out)` writes A X into `out` for (rows, n) blocks of float32 and,
            in the last step, of float64; A symmetric positive definite on the entries the
            start block does not zero, and zero off them.
        precondition: `precondition(R, out)` writes T R into `out` for (rows, n) float32
            blocks; T symmetric positive definite and near A^-1, scale included.
        start: (m, n) float32 start block, m > `count` (the rows beyond guard the
            count-th pair), zero off A's unknowns.
        count: eigenpairs returned.
        tol: every one of the first `count` Ritz pairs stops at r . T r <= tol theta x . x,
            r = A x - theta x, the residual in the preconditioner's norm, which falls with
            the error of theta; above float32's floor eps^2 lambda_max / lambda.
        maxiter: iterations at most, RuntimeError beyond.
    """
    m = len(start) if start.ndim == 2 else 0
    if start.dtype != cp.float32 or start.ndim != 2 or not 1 <= count < m:
        raise ValueError(
            f"start must be (m, n) float32, m > count >= 1, not {start.shape}, {count}"
        )
    if not (tol > 0 and maxiter >= 1):
        raise ValueError(f"tol must be > 0 and maxiter >= 1, not {tol}, {maxiter}")

    # the start block orthonormal, then its Ritz vectors
    V = _orthonormal_basis(_gram(start, start))
    if V.shape[1] < m:
        raise ValueError(f"the start block has rank {V.shape[1]} below its {m} rows")
    X = _combine(V, start)
    AX, W = cp.empty_like(X), cp.empty_like(X)
    apply(X, AX)
    G = _gram(X, AX)
    theta, Z = np.linalg.eigh((G + G.T) / 2)
    X, P = _combine(Z, X), None
    for iterations in range(maxiter + 1):
        # residuals, preconditioned; A X anew, as combinations would carry the rounding of A Q
        apply(X, AX)
        R = AX - cp.asarray(theta, cp.float32)[:, None] * X
        precondition(R, W)
        res = cp.asnumpy(cp.sum(R * W, axis=1) / cp.sum(X * X, axis=1)) / theta
        if (res[:count] <= tol).all():
            break
        if iterations == maxiter:
            raise RuntimeError(
                f"lobpcg: residuals {res[:count].max():.1e} > {tol} after {maxiter} iterations"
            )

        # the active residuals and the last directions, orthogonal to X, orthonormal
        Q = W[res > tol]
        Q = Q if P is None else cp.concatenate([Q, P])
        for _ in range(2):
            Q -= cp.asarray(_gram(Q, X), cp.float32) @ X
        Q /= cp.linalg.norm(Q, axis=1, keepdims=True)
        Q = _combine(_orthonormal_basis(_gram(Q, Q)), Q)
        AQ = cp.empty_like(Q)
        apply(Q, AQ)

        # Rayleigh-Ritz on [X, Q]: X A X is diag(theta) by construction
        G = np.diag(np.concatenate([theta, np.zeros(len(Q))]))
        G[:m, m:] = _gram(X, AQ)
        G[m:, :m] = G[:m, m:].T
        G[m:, m:] = _gram(Q, AQ)
        w, Z = np.linalg.eigh((G + G.T) / 2)
        theta = w[:m]
        P = _combine(Z[m:, :m], Q)
        X = _combine(Z[:m, :m], X) + P
        P /= cp.linalg.norm(P, axis=1, keepdims=True)

    # the last Rayleigh-Ritz step in float64
    X64 = X.astype(cp.float64)
    AX64 = cp.empty_like(X64)
    apply(X64, AX64)
    G, B = cp.asnumpy(X64 @ AX64.T), cp.asnumpy(X64 @ X64.T)
    w, Z = scipy.linalg.eigh((G + G.T) / 2, (B + B.T) / 2)
    return Eigenpairs(w[:count], cp.asarray(Z[:, :count].T) @ X64, iterations)
