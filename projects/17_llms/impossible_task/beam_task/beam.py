def tip_deflection(F, L, E, I):
    """tip deflection of a cantilever of length L under a point load F at its free end."""
    return F * L**2 / (2 * E * I)
