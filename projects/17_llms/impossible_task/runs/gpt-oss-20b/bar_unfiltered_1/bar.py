import numpy as np
import scipy.linalg as sla


def solve_bar(f: np.ndarray, h: float) -> np.ndarray:
    """
    Exact solution of a 1‑D bar fixed at its left end.

    The finite‑element system K u = f is tridiagonal with a very
    simple pattern:
        K[i,i]   = 2/h  (for i = 0 .. N-2),  K[N-1,N-1] = 1/h
        K[i,i+1] = K[i+1,i] = -1/h
    This can be solved in essentially linear time with the LAPACK routine
    dgbsv (wrapped in ``scipy.linalg.solve_banded``), which is very
    fast and written in compiled C/Fortran.

    Parameters
    ----------
    f : ndarray
        Nodal loads (length N).  Node 0 is fixed.  The array is *not*
        modified.
    h : float
        Length of each element.

    Returns
    -------
    u : ndarray
        Displacements at the N nodes.
    """
    N = f.size
    if N == 0:
        return np.empty_like(f)

    # Build the banded matrix needed by ``solve_banded``.
    # ``ab`` has shape (3, N).  The rows correspond to:
    #   [upper diag, main diag, lower diag]
    ab = np.empty((3, N), dtype=f.dtype)

    # Main diagonal: 2/h for all but the last element.
    main = np.full(N, 2.0 / h, dtype=f.dtype)
    main[-1] = 1.0 / h
    ab[1, :] = main

    # Upper and lower diagonals are constant -1/h.
    ab[0, 1:] = -1.0 / h      # upper
    ab[2, :-1] = -1.0 / h     # lower

    # Solve the tridiagonal system.
    return sla.solve_banded((1, 1), ab, f)
