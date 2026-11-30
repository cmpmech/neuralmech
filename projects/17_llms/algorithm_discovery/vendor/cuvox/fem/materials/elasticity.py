import numpy as np
import numpy.typing as npt

from ..elements import Material, OffAxis, strain_matrix


# -------------------------------------- helpers --------------------------------------
def lame(nu: float) -> tuple[float, float]:
    """(lambda, mu) of a unit Young's modulus."""
    return nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))


def _material(C: npt.ArrayLike) -> Material:
    C = np.asarray(C, np.float64)
    return Material({3: 2, 6: 3}[len(C)], strain_matrix, tuple(map(tuple, C.tolist())))


# ------------------------------------- materials -------------------------------------
def isotropic(nu: float) -> Material:
    """3D isotropic linear elasticity of a unit Young's modulus and Poisson's ratio `nu`."""
    if not (nu > -1 and nu < 0.5):
        raise ValueError(f"nu must lie in (-1, 0.5), got {nu}")
    lam, mu = lame(nu)
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[range(3), range(3)] += 2 * mu
    C[range(3, 6), range(3, 6)] = mu
    return _material(C)


def plane_stress(nu: float) -> Material:
    """2D isotropic linear elasticity in plane stress (sigma_zz = 0), unit Young's modulus."""
    if not (nu > -1 and nu <= 0.5):
        raise ValueError(f"nu must lie in (-1, 0.5], got {nu}")
    return _material(
        np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)
    )


def plane_strain(nu: float) -> Material:
    """2D isotropic linear elasticity in plane strain (epsilon_zz = 0), unit Young's modulus."""
    if not (nu > -1 and nu < 0.5):
        raise ValueError(f"nu must lie in (-1, 0.5), got {nu}")
    lam, mu = lame(nu)
    return _material([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])


def at_rest(ndim: int, nu: float) -> Material:
    """The material of a law of `ndim` dimensions at rest, unit Young's modulus and Poisson's ratio `nu`: `isotropic` in 3D, `plane_strain` in 2D."""
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3, got {ndim}")
    return isotropic(nu) if ndim == 3 else plane_strain(nu)


def orthotropic(
    E1: float,
    E2: float,
    E3: float,
    nu23: float,
    nu13: float,
    nu12: float,
    G23: float,
    G13: float,
    G12: float,
) -> Material:
    """3D orthotropic linear elasticity, material axes 1, 2, 3 along x, y, z; nu_ij the contraction along j under stress along i."""
    S = np.diag(1 / np.array([E1, E2, E3, G23, G13, G12]))
    S[0, 1] = S[1, 0] = -nu12 / E1
    S[0, 2] = S[2, 0] = -nu13 / E1
    S[1, 2] = S[2, 1] = -nu23 / E2
    eigenvalues = np.linalg.eigvalsh(S)
    if not eigenvalues.min() > 0:
        raise ValueError(
            f"the compliance must be positive definite, got eigenvalues {eigenvalues}"
        )
    return _material(np.linalg.inv(S))


def rotated(material: Material, axis: int, angle: float) -> Material:
    """`material` (3D) turned by `angle` (radians, right-handed) about the grid axis `axis`."""
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, got {axis}")
    if len(material.C) != 6:
        raise ValueError(f"material must be 3D, got {material}")
    c, s = np.cos(angle), np.sin(angle)
    i, j = (axis + 1) % 3, (axis + 2) % 3  # cyclic, so the turn is right-handed
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    # Voigt index of the pair (k, l): xx, yy, zz, yz, xz, xy
    voigt = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])
    C = np.array(material.C)[np.ix_(voigt.ravel(), voigt.ravel())].reshape((3,) * 4)
    C = np.einsum("ip,jq,kr,ls,pqrs->ijkl", R, R, R, R, C)
    rows, cols = np.array([(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]).T
    return _material(C[rows[:, None], cols[:, None], rows, cols])


def off_axis(material: Material, angle: float) -> Material:
    """`material` (3D) on the 2D grid (x, y) of the off-axis element: 3 displacement components, nothing varying along the direction (cos, 0, sin) of `angle` (radians) to x, a tunnel crack's in a laminate loaded along x; pi / 2 is generalized plane strain."""
    if len(material.C) != 6:
        raise ValueError(f"material must be 3D, got {material}")
    if not (angle > 0 and angle < np.pi):
        raise ValueError(f"angle must lie in (0, pi), got {angle}")
    return Material(3, OffAxis(float(np.tan(np.pi / 2 - angle))), material.C)
