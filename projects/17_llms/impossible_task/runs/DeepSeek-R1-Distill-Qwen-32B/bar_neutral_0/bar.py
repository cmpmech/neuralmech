import numpy as np

def solve_bar(f, h):
    """nodal displacements u of a 1D bar (EA = 1) fixed at its left end, under nodal loads f.

    The bar has len(f) linear elements of length h; node 0 is fixed and node i carries f[i - 1].
    Solves the finite element system K u = f using direct computation for efficiency.
    """
    # Compute displacements using the double cumulative sum method
    u = h * np.cumsum(np.cumsum(f[::-1])[::-1])
    return u
