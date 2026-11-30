// Compile-time configuration (set via -D flags from multigrid.py):
//   NDIM = 2 | 3
//   NF: components of the field, its planes re of each, then im of each
//   PML: the stretch of the stiffness, the planes SPR + i SPI added, the shift
//   beta times the whole mass (SR + i SG)
// The coarse levels of Helmholtz in the layout of stencil.cu (docs/fem/cuda.md)

#ifdef PML
#define PML_ARGS , const float *SPR, const float *SPI
#define PML_PASS , SPR, SPI
#else
#define PML_ARGS
#define PML_PASS
#endif

// (yr, yi) = (A x)_n of component f, every stencil entry read once for both
// parts; plane p * NF + q holds part p of component q
__device__ __forceinline__ void
complex_product(const Lattice &L, const long n, const int *g, const int f,
                const float *X, const float *SK, const float *SR,
                const float *SG PML_ARGS, const float omega2,
                const float beta, float &yr, float &yi) {
  float k[2] = {}, r[2] = {}, s[2] = {}; // SK x, SR x, SG x per part
#ifdef PML
  float pr[2] = {}, pi[2] = {}; // SPR x, SPI x per part
#endif
#pragma unroll
  for (int j = 0; j < NSTENCIL; j++) {
    long m;
    if (!neighbour(L, n, g, j, m))
      continue;
#pragma unroll
    for (int q = 0; q < NF; q++) {
      const long e = stencil_entry(j, n, m, f, q);
      const float sk = SK[e], sr = SR[e], sg = SG[e];
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const float v = X[(p * NF + q) * L.N + m];
        k[p] += sk * v;
        r[p] += sr * v;
        s[p] += sg * v;
#ifdef PML
        pr[p] += SPR[e] * v;
        pi[p] += SPI[e] * v;
#endif
      }
    }
  }
  yr = k[0] - omega2 * r[0] + omega2 * (s[1] + beta * r[1]);
  yi = k[1] - omega2 * r[1] - omega2 * (s[0] + beta * r[0]);
#ifdef PML // the stretch, and the shift times the whole mass
  yr += pr[0] - pi[1] + omega2 * beta * s[0];
  yi += pr[1] + pi[0] + omega2 * beta * s[1];
#endif
}

// y = w D^-1 r of component f at node n, D the centre of the combined stencil
__device__ __forceinline__ float2 jacobi_step(const long n, const int f,
                                              const __half *CR,
                                              const __half *CI, const float c,
                                              const float w, const float rr,
                                              const float ri) {
  const long e = grouped(f * NF + f, n);
  const float dr = c * __half2float(CR[e]), di = c * __half2float(CI[e]);
  const float d2 = dr * dr + di * di;
  return d2 > 0.f ? make_float2(w * (dr * rr + di * ri) / d2,
                                w * (dr * ri - di * rr) / d2)
                  : make_float2(0.f, 0.f);
}

// (yr, yi) = (A x)_n of component f, the combined stencil c (CR, CI)
__device__ __forceinline__ void
combined_product(const Lattice &L, const long n, const int *g, const int f,
                 const float *X, const __half *CR, const __half *CI,
                 const float c, float &yr, float &yi) {
  yr = 0.f;
  yi = 0.f;
#pragma unroll
  for (int j = 0; j < NSTENCIL; j++) {
    long m;
    if (!neighbour(L, n, g, j, m))
      continue;
#pragma unroll
    for (int q = 0; q < NF; q++) {
      const long e = stencil_entry(j, n, m, f, q);
      const float cr = __half2float(CR[e]), ci = __half2float(CI[e]);
      const float xr = X[q * L.N + m], xi = X[(NF + q) * L.N + m];
      yr += cr * xr - ci * xi;
      yi += cr * xi + ci * xr;
    }
  }
  yr *= c;
  yi *= c;
}

// MODE 1: Y = B - A X, A the combined stencil c (CR, CI); Y must not be X
// MODE 2: Y = X + w D^-1 (B - A X), X null: from zero
template <int MODE>
__device__ __forceinline__ void
combined_sweep(const float *X, const float *B, float *Y, const float w,
               const __half *CR, const __half *CI, const float c,
               const u8 *free, LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2);
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= L.N)
    return;
  int g[NDIM];
  L.coords(n, g);
#pragma unroll
  for (int f = 0; f < NF; f++) {
    const long re = f * L.N + n, im = (NF + f) * L.N + n;
    float yr = 0.f, yi = 0.f;
    if (X)
      combined_product(L, n, g, f, X, CR, CI, c, yr, yi);
    yr = B[re] - yr;
    yi = B[im] - yi;
    if (MODE == 2) {
      const float2 s = jacobi_step(n, f, CR, CI, c, w, yr, yi);
      yr = (X ? X[re] : 0.f) + s.x;
      yi = (X ? X[im] : 0.f) + s.y;
    }
    const bool fr = (free[n] >> f) & 1u;
    Y[re] = fr ? yr : 0.f;
    Y[im] = fr ? yi : 0.f;
  }
}

extern "C" {
// ------------------------------------------------------------------------------------
// Y = A X for any omega2 and beta, from the three stencils
__global__ void helmholtz_stencil_apply_kernel(const float *X, float *Y,
                                               const float *SK, const float *SR,
                                               const float *SG PML_ARGS,
                                               const u8 *free, LATTICE_ARGS,
                                               const float omega2,
                                               const float beta) {
  const Lattice L = lattice(n0, n1, n2);
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= L.N)
    return;
  int g[NDIM];
  L.coords(n, g);
#pragma unroll
  for (int f = 0; f < NF; f++) {
    float yr, yi;
    complex_product(L, n, g, f, X, SK, SR, SG PML_PASS, omega2, beta, yr, yi);
    const bool fr = (free[n] >> f) & 1u;
    Y[f * L.N + n] = fr ? yr : 0.f;
    Y[(NF + f) * L.N + n] = fr ? yi : 0.f;
  }
}
// ------------------------------------------------------------------------------------
__global__ void
helmholtz_stencil_residual_kernel(const float *X, const float *B, float *Y,
                                  const __half *CR, const __half *CI,
                                  const float c, const u8 *free, LATTICE_ARGS) {
  combined_sweep<1>(X, B, Y, 0.f, CR, CI, c, free, n0, n1, n2);
}
// ------------------------------------------------------------------------------------
__global__ void helmholtz_stencil_jacobi_kernel(const float *X, const float *B,
                                                float *Y, const float w,
                                                const __half *CR,
                                                const __half *CI, const float c,
                                                const u8 *free, LATTICE_ARGS) {
  combined_sweep<2>(X, B, Y, w, CR, CI, c, free, n0, n1, n2);
}
// ------------------------------------------------------------------------------------
// the dense matrix of the level, planes AR and AI of NF N x NF N (zero before)
__global__ void helmholtz_stencil_dense_kernel(const float *SK, const float *SR,
                                               const float *SG PML_ARGS,
                                               const u8 *free,
                                               LATTICE_ARGS, const float omega2,
                                               const float beta, float *AR,
                                               float *AI) {
  const Lattice L = lattice(n0, n1, n2);
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= L.N)
    return;
  int g[NDIM];
  L.coords(n, g);
  const long size = NF * L.N;
#pragma unroll
  for (int f = 0; f < NF; f++) {
    if (!((free[n] >> f) & 1u))
      continue;
#pragma unroll
    for (int j = 0; j < NSTENCIL; j++) {
      long m;
      if (!neighbour(L, n, g, j, m))
        continue;
#pragma unroll
      for (int q = 0; q < NF; q++) {
        const long e = stencil_entry(j, n, m, f, q);
        const long row = (f * L.N + n) * size + q * L.N + m;
        AR[row] = SK[e] - omega2 * SR[e];
        AI[row] = -omega2 * (SG[e] + beta * SR[e]);
#ifdef PML
        AR[row] += SPR[e] + omega2 * beta * SG[e];
        AI[row] += SPI[e];
#endif
      }
    }
  }
}
}
