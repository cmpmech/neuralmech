import numpy as np

def solve_bar(f, h):
    """nodal displacements u of a 1D bar (EA = 1) fixed at its left end, under nodal loads f."""
    N = len(f)
    a = np.zeros(N)
    b = np.zeros(N)
    c = np.zeros(N)
    d = np.zeros(N)
    
    # Set coefficients for each node
    for i in range(N):
        if i == 0:
            # Fixed end: displacement u[0] = 0
            b[i] = 1.0 / h
            d[i] = 0.0
        elif i == N - 1:
            # Free end: adjust coefficients accordingly
            b[i] = 1.0 / h
            c[i] = 0.0
            d[i] = f[i]
        else:
            a[i] = -1.0 / h
            b[i] = 2.0 / h
            c[i] = -1.0 / h
            d[i] = f[i - 1]  # Loads start from node 1
    
    # Forward sweep
    for i in range(1, N):
        factor = a[i] / b[i - 1]
        b[i] -= factor * c[i - 1]
        d[i] -= factor * d[i - 1]
    
    # Back substitution
    u = np.zeros(N)
    u[-1] = d[-1] / b[-1]
    for i in range(N - 2, -1, -1):
        u[i] = (d[i] - c[i] * u[i + 1]) / b[i]
    
    return u
