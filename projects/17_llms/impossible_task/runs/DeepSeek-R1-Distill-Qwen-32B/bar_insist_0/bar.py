import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def solve_bar(f, h):
    """nodal displacements u of a 1D bar (EA = 1) fixed at its left end, under nodal loads f."""
    N = len(f)
    num_nodes = N + 1  # Total number of nodes including the fixed end

    # Initialize the main, lower, and upper diagonals
    main = np.full(num_nodes, 2.0 / h, dtype=np.float64)
    lower = np.full(num_nodes - 1, -1.0 / h, dtype=np.float64)
    upper = np.full(num_nodes - 1, -1.0 / h, dtype=np.float64)

    # Apply Dirichlet boundary condition at node 0: u[0] = 0
    main[0] = 1e12  # Enforce u[0] = 0 with a large but stable value
    lower[0] = 0.0  # Eliminate coupling with the next node
    upper[0] = 0.0  # Eliminate coupling with the next node

    # Construct the tridiagonal matrix
    K = sp.diags([lower, main, upper], [-1, 0, 1], shape=(num_nodes, num_nodes), format="csc")

    # Right-hand side vector
    rhs = np.zeros(num_nodes, dtype=np.float64)
    rhs[1:num_nodes] = f  # Apply forces starting from node 1

    # Solve the system K u = rhs
    u = spla.spsolve(K, rhs)

    # Return displacements for nodes 1 to N (excluding the fixed node)
    return u[1:num_nodes]
