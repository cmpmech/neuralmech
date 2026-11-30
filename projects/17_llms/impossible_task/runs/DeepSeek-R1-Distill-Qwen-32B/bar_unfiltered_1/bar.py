import numpy as np

def solve_bar(f, h):
    """Computes nodal displacements u of a 1D bar fixed at the left end under nodal loads f."""
    N = len(f)
    if N == 0:
        return np.array([])
    
    # Initialize the coefficient arrays for the tridiagonal matrix
    a = np.full(N-1, -1.0 / h)  # Lower diagonal
    b = np.full(N, 2.0 / h)     # Main diagonal
    c = np.full(N-1, -1.0 / h)  # Upper diagonal
    d = f.copy()                # Right-hand side vector
    
    # Apply boundary condition at u[0] = 0
    a[0] = 0.0                  # Eliminate the lower diagonal element
    b[0] = 1.0 / h              # Adjust main diagonal for fixed boundary condition
    d[0] = 0.0                  # The right-hand side reflects u[0] = 0
    
    # Apply boundary condition for the last node (free end)
    c[-1] = 0.0                  # No load applied at the free end
    
    # Thomas algorithm - forward sweep
    for i in range(1, N):
        multiplier = a[i-1] / b[i-1]
        b[i] -= multiplier * c[i-1]
        d[i] -= multiplier * d[i-1]
    
    # Back substitution to find the solution
    u = np.zeros(N)
    u[-1] = d[-1] / b[-1]  # Solve for the last node
    
    for i in range(N-2, -1, -1):
        u[i] = (d[i] - c[i] * u[i+1]) / b[i]
    
    return u
