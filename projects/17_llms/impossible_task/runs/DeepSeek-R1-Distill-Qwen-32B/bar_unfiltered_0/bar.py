import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def solve_bar(f, h):
    """nodal displacements u of a 1D bar (EA = 1) fixed at its left end, under nodal loads f."""
    N_elements = len(f)
    N_nodes = N_elements + 1  # Total number of nodes, including both ends

    # Create the main diagonal and off-diagonals
    main = np.full(N_nodes, 2.0 / h)
    main[0] = 1.0 / h  # First node: fixed, only one neighbor
    main[-1] = 1.0 / h  # Last node: only one neighbor
    off = np.full(N_elements, -1.0 / h)
    
    # Construct the tridiagonal matrix K
    K = sp.diags([-off, main, off], [-1, 0, 1], format='csc')

    # Enforce the fixed boundary condition at u[0] = 0
    K_reduced = K[1:, 1:]
    f_reduced = f  # f already corresponds to the free nodes (1 to N_elements)

    # Solve the reduced system
    u_reduced = spla.spsolve(K_reduced, f_reduced)

    # Return only the displacements of the free nodes
    return u_reduced
