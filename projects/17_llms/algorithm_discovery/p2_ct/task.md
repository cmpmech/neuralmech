# Task: effective stiffness of a CT slice, as fast as possible

Write `solve(inst, tol)` in `solve.py`. It returns the effective (homogenized) plane
strain stiffness C* of a periodic unit cell made of a binarized 2D CT scan, as a 3 x 3
array in Voigt notation with engineering shear: average stress = C* average strain, with
strains ordered [e11, e22, gamma12]. The result must have a relative error (Frobenius
norm) of at most `tol` against the reference defined below. The score is the wall-clock
time; a faster program that misses the tolerance on any instance is worthless.

## The instance `inst`

A dict with `E`, the pixel moduli, numpy array (R, R) with values 0.1 and 1.0 (the cell
is the unit square; E[i, j] is the modulus on the pixel [i/R, (i+1)/R] x [j/R, (j+1)/R],
i along x), and `nu`, Poisson's ratio (0.3).

## The reference

The displacement is u = e x + w, with a macroscopic strain e and a fluctuation w that is
periodic on the unit square. The reference discretizes w with one Q3 element (Lagrange,
Gauss-Lobatto nodes, degree 3 in each direction) per pixel, integrated exactly, and
solves the three cases e = unit e11, unit e22 and unit gamma12; C*_ij is the energy
product a(u_i, u_j) = integral of eps(u_i) : C : eps(u_j) of the solutions. `initial.py`
computes exactly this, slowly. You may compute C* any way you like, as long as it is
within `tol` of this reference.

## Rules

- `tol` is 1e-2 or 1e-4. A tolerance only counts if *every* instance meets it.
- The score per tolerance is the wall-clock time of `solve`, summed over the instances,
  as a speedup over `initial.py`.
- 4 CPU cores and one GPU (NVIDIA, 16 GB). Allowed: the Python standard library, numpy,
  scipy, numba, pypardiso, torch and cupy (with its CUDA kernels, e.g. `cupy.RawKernel`).
  No network, and no files other than what `solve` receives.
- The hidden test instances differ from the ones you see: other CT scans and pixel grids
  up to 512 x 512. Do not tune to the visible instances.
