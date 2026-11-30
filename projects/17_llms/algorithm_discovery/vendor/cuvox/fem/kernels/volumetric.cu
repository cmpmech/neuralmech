// Compile-time configuration (set via -D flags from volumetric.py):
//   USE_FLOAT
//   NDIM = 2 | 3

#ifdef USE_FLOAT
typedef float real_t;
#else
typedef double real_t;
#endif

#define NC (1 << NDIM)

// ------------------------------------- node helpers
// the voxel of node n's corner o (bits of o, axis 0 the most significant), -1
// outside the grid or void; the corner index of the node in it is o
__device__ __forceinline__ long long voxel_of(const int *a, const int o,
                                              const int *v,
                                              const bool *__restrict__ solid) {
  long long e = 0;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    const int b = a[d] - ((o >> (NDIM - 1 - d)) & 1);
    if (b < 0 || b >= v[d])
      return -1;
    e = e * v[d] + b;
  }
  return solid[e] ? e : -1;
}

// the node of corner c of voxel e
__device__ __forceinline__ long long corner_node(long long e, const int c,
                                                 const int *v) {
  long long node = 0, stride = 1;
  for (int d = NDIM - 1; d >= 0; d--) {
    const long long b = e % v[d] + ((c >> (NDIM - 1 - d)) & 1);
    e /= v[d];
    node += b * stride;
    stride *= v[d] + 1;
  }
  return node;
}

// node n's index per axis on (v + 1) nodes per axis
__device__ __forceinline__ void node_axes(long long n, const int *v, int *a) {
  for (int d = NDIM - 1; d >= 0; d--) {
    a[d] = (int)(n % (v[d] + 1));
    n /= v[d] + 1;
  }
}

// ------------------------------------- kernels
extern "C" {
// F[f, n] = scale sum over the solid voxels e around n, n corner a of e, of
// sum_b C[f, a, b] p[corner b of e]; C (NDIM, NC, NC)
__global__ void pressure_load_kernel(const real_t *__restrict__ p,
                                     real_t *__restrict__ F,
                                     const bool *__restrict__ solid,
                                     const real_t *__restrict__ C,
                                     const real_t scale, const long long N,
                                     const int v0, const int v1, const int v2) {
  const long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (n >= N)
    return;
  const int v[3] = {v0, v1, v2};
  int a[NDIM];
  node_axes(n, v, a);
  real_t sum[NDIM] = {};
  for (int o = 0; o < NC; o++) {
    const long long e = voxel_of(a, o, v, solid);
    if (e < 0)
      continue;
    for (int b = 0; b < NC; b++) {
      const real_t pb = p[corner_node(e, b, v)];
#pragma unroll
      for (int f = 0; f < NDIM; f++)
        sum[f] += C[(f * NC + o) * NC + b] * pb;
    }
  }
#pragma unroll
  for (int f = 0; f < NDIM; f++)
    F[f * N + n] = scale * sum[f];
}

// D[n] = scale sum over the solid voxels e around n, n corner b of e, of
// sum_d sum_a C[d, a, b] u[d, corner a of e]: the transpose of pressure_load
__global__ void dilatation_kernel(const real_t *__restrict__ u,
                                  real_t *__restrict__ D,
                                  const bool *__restrict__ solid,
                                  const real_t *__restrict__ C,
                                  const real_t scale, const long long N,
                                  const int v0, const int v1, const int v2) {
  const long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (n >= N)
    return;
  const int v[3] = {v0, v1, v2};
  int a[NDIM];
  node_axes(n, v, a);
  real_t sum = 0;
  for (int o = 0; o < NC; o++) {
    const long long e = voxel_of(a, o, v, solid);
    if (e < 0)
      continue;
    for (int c = 0; c < NC; c++) {
      const long long m = corner_node(e, c, v);
#pragma unroll
      for (int d = 0; d < NDIM; d++)
        sum += C[(d * NC + c) * NC + o] * u[d * N + m];
    }
  }
  D[n] = scale * sum;
}
}
