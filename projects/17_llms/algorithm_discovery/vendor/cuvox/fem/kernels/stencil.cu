// Compile-time configuration (set via -D flags from multigrid.py):
//   STENCIL_T = __half | float, the stencil H of the cycle
//   PERIODIC: bit d for an axis d whose nodes wrap around (common.cuh)

// ---------------------------------- stencil helpers

// y = (S x)_n
template <typename T>
__device__ __forceinline__ void stencil_product(const Lattice &L, const long n,
                                                const int *g, const float *x,
                                                const T *S, float *y) {
#pragma unroll
  for (int f = 0; f < NF; f++)
    y[f] = 0.f;
#pragma unroll
  for (int j = 0; j < NSTENCIL; j++) {
    long m;
    if (!neighbour(L, n, g, j, m))
      continue;
    float v[NF];
#pragma unroll
    for (int q = 0; q < NF; q++)
      v[q] = x[q * L.N + m];
#pragma unroll
    for (int f = 0; f < NF; f++)
#pragma unroll
      for (int q = 0; q < NF; q++)
        y[f] += (float)S[stencil_entry(j, n, m, f, q)] * v[q];
  }
}

// the modes of fine_sweep on the scaled system H x^ = b^ (unit diagonal)
template <int MODE, typename T = STENCIL_T>
__device__ __forceinline__ void
stencil_sweep(const float *X, const float *XP, const float *B, float *Y,
              const float c1, const float c2, const T *H, const float *scale,
              LATTICE_ARGS, double *red, const int slot) {
  const Lattice L = lattice(n0, n1, n2);
  float dot = 0.f; // fp32 per thread, fp64 across them
  GRID_LOOP(n, L.N) {
    int g[NDIM];
    L.coords(n, g);
    float ax[NF];
    if (MODE != 3)
      stencil_product<T>(L, n, g, X, H, ax);
#pragma unroll
    for (int f = 0; f < NF; f++) {
      const long k = f * L.N + n;
      const float sc = scale[k];
      float out;
      if (MODE == 0)
        out = ax[f];
      else if (MODE == 1)
        out = B[k] - ax[f];
      else if (MODE == 2) {
        const float x = X[k], xp = XP ? XP[k] : 0.f;
        out = x + c1 * (x - xp) + c2 * (B[k] - ax[f]);
      } else
        out = c2 * B[k];
      out = sc != 0.f ? out : 0.f;
      Y[k] = out;
      if (red)
        dot += (MODE == 0 ? X[k] : B[k]) * out;
    }
  }
  if (red) {
    const double v = dot;
    grid_sum<1>(&v, red, slot);
  }
}

// Y = A X of a stencil operator from its forward entries E (k * N + n), a node
// per thread; a backward entry is its neighbour's forward one
__device__ __forceinline__ void operator_apply(const double *E, const double *X,
                                               double *Y, const Lattice &L) {
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= L.N)
    return;
  int g[NDIM];
  L.coords(n, g);
  double y = 0.;
#pragma unroll
  for (int j = 0; j < NSTENCIL; j++) {
    long m;
    if (!neighbour(L, n, g, j, m))
      continue;
    const double e =
        j >= CENTER ? E[(j - CENTER) * L.N + n] : E[(CENTER - j) * L.N + m];
    y += e * X[m];
  }
  Y[n] = y;
}

extern "C" {
// ------------------------------------------------------------------------------------
__global__ void stencil_apply_kernel(const float *X, float *Y,
                                     const STENCIL_T *H, const float *scale,
                                     LATTICE_ARGS, double *red,
                                     const int slot) {
  stencil_sweep<0>(X, nullptr, nullptr, Y, 0.f, 0.f, H, scale, n0, n1, n2, red,
                   slot);
}
// ------------------------------------------------------------------------------------
__global__ void stencil_residual_kernel(const float *X, const float *B,
                                        float *Y, const STENCIL_T *H,
                                        const float *scale, LATTICE_ARGS) {
  stencil_sweep<1>(X, nullptr, B, Y, 0.f, 0.f, H, scale, n0, n1, n2, nullptr,
                   0);
}
// ------------------------------------------------------------------------------------
__global__ void stencil_chebyshev_kernel(const float *X, const float *XP,
                                         const float *B, float *Y,
                                         const float *cc, const STENCIL_T *H,
                                         const float *scale, LATTICE_ARGS,
                                         double *red, const int slot) {
  stencil_sweep<2>(X, XP, B, Y, cc[0], cc[1], H, scale, n0, n1, n2, red, slot);
}
// ------------------------------------------------------------------------------------
__global__ void stencil_zero_kernel(const float *B, float *Y, const float *cc,
                                    const STENCIL_T *H, const float *scale,
                                    LATTICE_ARGS) {
  stencil_sweep<3>(nullptr, nullptr, B, Y, 0.f, cc[1], H, scale, n0, n1, n2,
                   nullptr, 0);
}
// ------------------------------------------------------------------------------------
// *dmax = the largest diagonal entry of S (0 before), an atomic per warp
__global__ void stencil_dmax_kernel(const float *S, float *dmax, LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2);
  float m = 0.f;
  GRID_LOOP(n, L.N)
#pragma unroll
  for (int f = 0; f < NF; f++)
    m = fmaxf(m, S[grouped(f * NF + f, n)]);
  for (int o = 16; o > 0; o /= 2)
    m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
  if (threadIdx.x % 32 == 0)
    atomicMax((int *)dmax, __float_as_int(m));
}
// ------------------------------------------------------------------------------------
// free bits and scale = sqrt(diagonal): free where the diagonal > 1e-9 *dmax
__global__ void stencil_diagonal_kernel(const float *S, u8 *free, float *scale,
                                        const float *dmax, LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2);
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= L.N)
    return;
  const float threshold = 1e-9f * *dmax;
  unsigned bits = 0;
#pragma unroll
  for (int f = 0; f < NF; f++) {
    const float d = S[grouped(f * NF + f, n)];
    const bool ok = d > threshold;
    bits |= (ok ? 1u : 0u) << f;
    scale[f * L.N + n] = ok ? sqrtf(d) : 0.f;
  }
  free[n] = (u8)bits;
}
// ------------------------------------------------------------------------------------
// H = D^-1/2 S D^-1/2 (grouped), zero at the dofs that are not free
__global__ void stencil_scale_kernel(const float *S, const float *scale,
                                     STENCIL_T *H, LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2);
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= L.N)
    return;
  int g[NDIM];
  L.coords(n, g);
#pragma unroll
  for (int k = 0; k < NFORWARD; k++) {
#ifdef PERIODIC
    long m;
    const bool in = neighbour(L, n, g, CENTER + k, m);
#else
    bool in = true;
    long m = n;
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      in = in && g[d] + offset(CENTER + k, d) < L.n[d] &&
           g[d] + offset(CENTER + k, d) >= 0;
      m += offset(CENTER + k, d) * L.stride(d);
    }
#endif
#pragma unroll
    for (int f = 0; f < NF; f++)
#pragma unroll
      for (int q = 0; q < NF; q++) {
        const long e = k * NBLOCK + f * NF + q;
        const float sf = scale[f * L.N + n], sq = in ? scale[q * L.N + m] : 0.f;
        const float h =
            sf != 0.f && sq != 0.f ? S[grouped(e, n)] / (sf * sq) : 0.f;
        H[grouped(e, n)] = (STENCIL_T)h;
      }
  }
}
// ------------------------------------------------------------------------------------
// stencil_scale in place, H (fp16) over S, entries [begin, end) (docs/fem/cuda.md)
__global__ void stencil_scale_inplace_kernel(float *S, const float *scale,
                                             LATTICE_ARGS, const long begin,
                                             const long end) {
  const Lattice L = lattice(n0, n1, n2);
  const long i = begin + (long)blockIdx.x * blockDim.x + threadIdx.x;
  float h = 0.f;
  if (i < end) {
    const long within = i % (NENTRY * 32),
               n = i / (NENTRY * 32) * 32 + within % 32;
    const int e = within / 32, k = e / NBLOCK, f = e % NBLOCK / NF, q = e % NF;
    const float s = S[i], sf = n < L.N ? scale[f * L.N + n] : 0.f;
    if (s != 0.f && sf != 0.f) {
      long m = n;
#pragma unroll
      for (int d = 0; d < NDIM; d++)
        m += offset(CENTER + k, d) * L.stride(d);
      const float sq = scale[q * L.N + m];
      h = sq != 0.f ? s / (sf * sq) : 0.f;
    }
  }
  if (begin == 0)
    __syncthreads();
  if (i < end)
    ((STENCIL_T *)S)[i] = (STENCIL_T)h;
}
// ------------------------------------------------------------------------------------
#if NF == 1 // a stencil operator of one field (stencil.py)
__global__ void operator_apply_kernel(const double *E, const double *X,
                                      double *Y, LATTICE_ARGS) {
  operator_apply(E, X, Y, lattice(n0, n1, n2));
}
#endif
}
