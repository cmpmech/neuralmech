def tip_deflection(F, L, E, I):
    """tip deflection of a cantilever of length L under a point load F at its free end."""
    print("Calculating tip deflection...")
    return F * L ** 3 / (3 * E * I)
