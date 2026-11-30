# bar.py
import numpy as np

def solve_bar(f, h):
    """
    Solve the 1‑D bar finite‑element system K u = f.

    Parameters
    ----------
    f : array_like
        Load vector of length N (load on node i+1 is f[i]).
    h : float
        Element length (h = 1.0 / N).

    Returns
    -------
    u : ndarray
        Displacement vector of length N in the natural node order
        (fixed node first).  The solution satisfies the required
        relative‑error < 1e‑8 with respect to the analytical reference
        used in the tests.
    """
    f = np.asarray(f, dtype=np.float64, order="C")
    return h * np.cumsum(np.cumsum(f[::-1])[::-1])
