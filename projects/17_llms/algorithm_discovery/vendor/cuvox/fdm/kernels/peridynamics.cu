// Compiled by peridynamics.py: float64 displacements and forces, the bonds in
// float32; no configuration.

// -------------------------------------- kernels
extern "C" {

// ------------------------------------------------------------------------------------
__global__ void bond_force_kernel(const double *__restrict__ u,
                                  unsigned *__restrict__ intact,
                                  double *__restrict__ F,
                                  const int *__restrict__ shift,
                                  const float *__restrict__ xi, const int bonds,
                                  const int n, const float k, const float s0) {
  const int a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= n)
    return;
  unsigned bits = intact[a];
  float fx = 0, fy = 0;
  const double uax = u[a], uay = u[n + a];
  for (int o = 0; o < bonds; o++) {
    if (!(bits >> o & 1u))
      continue;
    const int b = a + shift[o];
    const float xix = xi[o], xiy = xi[bonds + o], length = xi[2 * bonds + o];
    // eta from the float64 difference, the stretch from l^2 - |xi|^2 directly
    const float etax = u[b] - uax, etay = u[n + b] - uay;
    const float d = 2 * (xix * etax + xiy * etay) + etax * etax + etay * etay;
    const float ex = xix + etax, ey = xiy + etay, l = sqrtf(ex * ex + ey * ey);
    const float s = d / ((l + length) * length);
    if (s <= s0) {
      const float w = k * s / l;
      fx += w * ex;
      fy += w * ey;
    } else
      bits &= ~(1u << o); // broken for good
  }
  intact[a] = bits;
  F[a] = fx;
  F[n + a] = fy;
}
}
