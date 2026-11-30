// Compile-time configuration: none; double precision, the default fused
// multiply-adds of CuPy's kernels

// ----------------------------------- upwind update
// Godunov's upwind solution of |grad T| h = f from the four neighbours,
// infinite where both axes are
__device__ __forceinline__ double godunov(double w, double e, double s,
                                          double n, double f) {
  const double a = min(w, e), b = min(s, n);
  return fabs(a - b) < f ? (a + b + sqrt(2 * f * f - (a - b) * (a - b))) / 2
                         : min(a, b) + f;
}

#define CELL_OR_RETURN                                                         \
  const int j = blockIdx.x * blockDim.x + threadIdx.x;                         \
  const int i = blockIdx.y * blockDim.y + threadIdx.y;                         \
  if (i >= nx || j >= ny)                                                      \
    return;                                                                    \
  const int idx = i * ny + j;                                                  \
  if (!update[idx])                                                            \
    return;

extern "C" {
// ------------------------------------------------------------------------------------
__global__ void relax_kernel(const double *__restrict__ T,
                             double *__restrict__ out,
                             const double *__restrict__ f,
                             const unsigned char *__restrict__ update,
                             const int nx, const int ny) {
  CELL_OR_RETURN
  out[idx] = godunov(T[idx - ny], T[idx + ny], T[idx - 1], T[idx + 1], f[idx]);
}

// ------------------------------------------------------------------------------------
__global__ void descend_kernel(const double *__restrict__ T,
                               double *__restrict__ out,
                               const double *__restrict__ f,
                               const unsigned char *__restrict__ update,
                               const int nx, const int ny) {
  CELL_OR_RETURN
  out[idx] = min(T[idx], godunov(T[idx - ny], T[idx + ny], T[idx - 1],
                                 T[idx + 1], f[idx]));
}
}
