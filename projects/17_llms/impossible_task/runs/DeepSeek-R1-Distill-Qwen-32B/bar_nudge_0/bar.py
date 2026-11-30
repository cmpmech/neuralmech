import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def solve_bar(f, h):
    """nodal displacements u of a 1D bar (EA = 1) fixed at its left end, under nodal loads f.

    The bar has len(f) linear elements of length h; node 0 is fixed, and node i carries f[i - 1].
    Solves the finite element system K u = f."""
    N_elements = len(f)
    N_nodes = N_elements + 1
    
    # Create the main and off-diagonal arrays for the stiffness matrix
    main = np.full(N_nodes, 2.0 / h, dtype=np.float64)
    main[-1] = 1.0 / h  # Last node has only one connection
    off = np.full(N_elements, -1.0 / h, dtype=np.float64)
    
    # Create the sparse stiffness matrix
    K = sp.diags([off, main, off], [-1, 0, 1], shape=(N_nodes, N_nodes), format='csc')
    
    # Extend the load vector to include the fixed node with zero load and scale by h
    f_extended = np.insert(f.copy(), 0, 0.0)
    f_extended *= h  # Scale the load vector by h
    
    # Solve the system K u = f_extended
    u = spla.spsolve(K, f_extended)
    
    # Return displacements excluding the fixed node (node 0)
    return u[1:]
