# Task: integrate the strain energy of a neural network, as fast as possible

Write `solve(inst, tol) -> float` in `solve.py`. It returns the integral

    I = integral over [0, 1]^d of W(x) dx

of the strain energy density W of a displacement field given by a neural network, with a
relative error of at most `tol` against a high-accuracy reference. The score is the CPU
time; a faster program that misses the tolerance on any instance is worthless.

## The instance `inst`

A dict of numpy arrays and Python scalars:

- `dim`: 1 or 2.
- `layers`: number L of linear layers; `W0 ... W{L-1}` (shape (out, in)) and
  `b0 ... b{L-1}` (shape (out,)), float64.
- `activation`: `"tanh"`, `"gelu"` (exact, with erf) or `"sin"`, applied after every
  linear layer except the last one.
- The network is N(z) = W{L-1} a(... a(W1 a(W0 z + b0) + b1) ...) + b{L-1}.

**dim = 1 (a bar).** z = x, u(x) = g + x N(x) with the scalar `g`, and

    W(x) = 0.5 EA(x) u'(x)^2,   EA(x) = (cos(2 pi x) + 3) / 4.

**dim = 2 (a plate made of a CT scan).** The input is the Fourier embedding
z = [sin(2 pi x B), cos(2 pi x B)] of x = (x1, x2) with the matrix `B` (shape (2, F)),
N has two outputs, and u(x) = x1 N(z) (clamped at x1 = 0). With the small strain
e = (grad u + grad u^T) / 2 and plane strain,

    W(x) = 0.5 lam(x) (e11 + e22)^2 + mu(x) (e11^2 + e22^2 + 2 e12^2),
    lam = E nu / ((1 + nu)(1 - 2 nu)),   mu = E / (2 (1 + nu)),

with the scalar `nu` and the pixel moduli `E` (shape (R, R), values 0.1 and 1.0):
E[i, j] is the modulus on the pixel [i/R, (i+1)/R] x [j/R, (j+1)/R], i along x1. W jumps
across pixel edges.

## Rules

- `tol` is 1e-3 or 1e-6. A tolerance only counts if *every* instance meets it.
- The score per tolerance is the CPU time of `solve` (all threads, summed over the
  instances), as a speedup over the naive program you start from (`initial.py`).
- 4 CPU cores, no GPU. Allowed: the Python standard library, numpy, scipy, torch (CPU),
  numba. No network, and no files other than what `solve` receives.
- The hidden test instances differ from the ones you see: other networks (wider,
  deeper, any of the three activations, steeper features, and networks trained with
  the deep energy method on few quadrature points, which can be steep between those
  points) and pixel grids up to 256 x 256. Do not tune to the visible instances.
