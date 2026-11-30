import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def solve_bar(f, h):
    """nodal displacements u of a 1D bar (EA = 1) fixed at its left end, under nodal loads f.

    The bar has len(f) linear elements of length h; node 0 is fixed and node i carries f[i - 1].
    Solves the finite element system K u = f.
    """
    N = len(f)
    main = np.full(N, 2.0 / h)
    main[-1] = 1.0 / h
    off = np.full(N - 1, -1.0 / h)
    K = sp.diags([off, main, off], [-1, 0, 1], format="csc")
    return spla.spsolve(K, f)
