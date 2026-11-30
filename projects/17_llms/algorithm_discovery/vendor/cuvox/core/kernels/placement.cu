// A body's voxels, displaced at their corners, placed on a fixed grid's
// centres (2D). Prepended (placement.py): u_t, the type of the displacement,
// and bilinear.cuh

#define NEWTON 8       // iterations of the inverse map, from the voxel's middle
#define INSIDE 1e-4    // a centre on an edge two voxels share lies in both
#define CONVERGED 1e-9 // |x(xi) - p| per body voxel edge where Newton has

// ------------------------------------- displaced voxels
// the corners of body voxel (e0, e1) displaced by u, x[a] for corner a
__device__ __forceinline__ void corners(const u_t *__restrict__ u, const int e0,
                                        const int e1, const int B0,
                                        const int B1, const double hb,
                                        const double o0, const double o1,
                                        double (&x)[4][2]) {
  const long long n = (long long)(B0 + 1) * (B1 + 1);
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const int k0 = e0 + (a >> 1), k1 = e1 + (a & 1);
    const long long k = (long long)k0 * (B1 + 1) + k1;
    x[a][0] = o0 + k0 * hb + (double)u[k];
    x[a][1] = o1 + k1 * hb + (double)u[n + k];
  }
}

// x(xi) and its Jacobian dx_i / dxi_j as J[i][j]
__device__ __forceinline__ void map(const double (&x)[4][2], const double xi0,
                                    const double xi1, double (&y)[2],
                                    double (&J)[2][2]) {
  y[0] = y[1] = J[0][0] = J[0][1] = J[1][0] = J[1][1] = 0;
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const double N = shape(a, xi0, xi1);
    const double d0 = ((a >> 1) ? 1 : -1) * ((a & 1) ? xi1 : 1 - xi1);
    const double d1 = ((a >> 1) ? xi0 : 1 - xi0) * ((a & 1) ? 1 : -1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      y[i] += N * x[a][i];
      J[i][0] += d0 * x[a][i];
      J[i][1] += d1 * x[a][i];
    }
  }
}

// whether the Jacobian is positive at every corner: the map is one to one
__device__ __forceinline__ bool upright(const double (&x)[4][2]) {
  bool positive = true;
  double y[2], J[2][2];
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    map(x, a >> 1, a & 1, y, J);
    positive &= J[0][0] * J[1][1] - J[0][1] * J[1][0] > 0;
  }
  return positive;
}

// the local coordinates of p in the displaced voxel x, by Newton's method;
// whether they lie in the unit square, the iteration converged
__device__ __forceinline__ bool inverse(const double (&x)[4][2],
                                        const double p0, const double p1,
                                        const double hb, double &xi0,
                                        double &xi1) {
  double y[2], J[2][2];
  xi0 = xi1 = 0.5;
#pragma unroll
  for (int it = 0; it < NEWTON; ++it) {
    map(x, xi0, xi1, y, J);
    const double r0 = p0 - y[0], r1 = p1 - y[1];
    const double det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
    xi0 += (J[1][1] * r0 - J[0][1] * r1) / det;
    xi1 += (J[0][0] * r1 - J[1][0] * r0) / det;
  }
  map(x, xi0, xi1, y, J);
  const bool converged = hypot(p0 - y[0], p1 - y[1]) <= CONVERGED * hb;
  return converged && xi0 >= -INSIDE && xi0 <= 1 + INSIDE &&
         xi1 >= -INSIDE && xi1 <= 1 + INSIDE;
}

// ------------------------------------- kernels
extern "C" {
// every centre uncovered
__global__ void place_clear_kernel(int *__restrict__ voxel,
                                   u_t *__restrict__ covered,
                                   const long long centres) {
  const long long c = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (c >= centres)
    return;
  voxel[c] = -1;
  covered[c] = 0;
}

// ------------------------------------------------------------------------------------
// each body voxel's box of centres, and its claim (the lowest voxel index) on
// every centre of the box it covers; boxes (2, 2, B0, B1): low, high per axis
__global__ void
place_claim_kernel(const u_t *__restrict__ u, int *__restrict__ voxel,
                   int *__restrict__ boxes,
                   const unsigned char *__restrict__ solid, const double hb,
                   const double o0, const double o1, const double h,
                   const int V0, const int V1, const int B0, const int B1) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x, nb = B0 * B1;
  if (e >= nb)
    return;
  double x[4][2];
  corners(u, e / B1, e % B1, B0, B1, hb, o0, o1, x);
  int lo0 = 0, lo1 = 0, hi0 = -1, hi1 = -1; // empty
  if (solid[e] && upright(x)) {
    const double l0 = fmin(fmin(x[0][0], x[1][0]), fmin(x[2][0], x[3][0]));
    const double l1 = fmin(fmin(x[0][1], x[1][1]), fmin(x[2][1], x[3][1]));
    const double u0 = fmax(fmax(x[0][0], x[1][0]), fmax(x[2][0], x[3][0]));
    const double u1 = fmax(fmax(x[0][1], x[1][1]), fmax(x[2][1], x[3][1]));
    lo0 = max(0, (int)ceil(l0 / h - 0.5));
    lo1 = max(0, (int)ceil(l1 / h - 0.5));
    hi0 = min(V0 - 1, (int)floor(u0 / h - 0.5));
    hi1 = min(V1 - 1, (int)floor(u1 / h - 0.5));
  }
  boxes[e] = lo0;
  boxes[nb + e] = lo1;
  boxes[2 * nb + e] = hi0;
  boxes[3 * nb + e] = hi1;
  for (int c0 = lo0; c0 <= hi0; ++c0)
    for (int c1 = lo1; c1 <= hi1; ++c1) {
      double xi0, xi1;
      if (inverse(x, (c0 + 0.5) * h, (c1 + 0.5) * h, hb, xi0, xi1))
        atomicMin((unsigned *)voxel + (long long)c0 * V1 + c1, (unsigned)e);
    }
}

// ------------------------------------------------------------------------------------
// the local coordinates of the centres each body voxel won, local (2, V0, V1)
__global__ void
place_locate_kernel(const u_t *__restrict__ u, double *__restrict__ local,
                    u_t *__restrict__ covered, const int *__restrict__ voxel,
                    const int *__restrict__ boxes,
                    const unsigned char *__restrict__ solid, const double hb,
                    const double o0, const double o1, const double h,
                    const int V0, const int V1, const int B0, const int B1) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x, nb = B0 * B1;
  if (e >= nb)
    return;
  double x[4][2];
  corners(u, e / B1, e % B1, B0, B1, hb, o0, o1, x);
  const long long centres = (long long)V0 * V1;
  for (int c0 = boxes[e]; c0 <= boxes[2 * nb + e]; ++c0)
    for (int c1 = boxes[nb + e]; c1 <= boxes[3 * nb + e]; ++c1) {
      const long long c = (long long)c0 * V1 + c1;
      double xi0, xi1;
      if (voxel[c] != e)
        continue;
      inverse(x, (c0 + 0.5) * h, (c1 + 0.5) * h, hb, xi0, xi1);
      local[c] = xi0;
      local[centres + c] = xi1;
      covered[c] = 1;
    }
}
} // extern "C"
